# Test Bed

An emulated SDN test bed for training and evaluating the routing agents. It runs on Containernet with Open vSwitch, a Ryu controller, and Prometheus and Grafana, all in Docker. A telemetry layer sits between the controller and the agent. It controls how delayed and how partial the agent's view of the network is.

## Layout

```
Test_bed/
├── Makefile                 init / traffic / probe / test / clean
├── bootstrap-machine/       one-time host setup (Docker, OVS, yq, images)
├── config/                  topologies + generators for per-topology configs
│   ├── 1_collopasedCoreTopology/   5 hosts,  4 switches
│   ├── 2_spineLeafTopology/        7 hosts,  8 switches
│   ├── 3_fatTreeTopology/         11 hosts, 11 switches
│   ├── 4_arpanetTopology/         10 hosts, 20 switches
│   └── common/              host image, Prometheus, Grafana dashboards, traffic classes
├── deploy/                  staged bring-up, run in order by init_all.sh
│   ├── 01_init_setup/       docker-compose (ryu, containernet, prometheus, grafana)
│   │   └── ryu/sdn_controller/   the Ryu app
│   ├── 02_init_deps/ … 06_init_dashboards/
│   ├── 07_init_qos/         OVS HTB queues on every switch port
│   └── 08_init_telemetry/   data-plane exporter (queues, drops, link delay)
├── traffic/                 iperf3 client schedulers (continuous / regular)
├── telemetry/               delay + masking layer the agent reads through, SDNEnv,
│   │                        action spaces, rewards, episodic traffic, baselines
│   └── configs/             presets: ideal, constant_delay, switch_jitter, partial
└── tests/
```

## Running

```bash
bash bootstrap-machine/run.sh      # once per machine, then log out and back in
make init                          # pick a topology id (1-4), Enter through the stages
make traffic                       # after the topology is up
make probe CONFIG=partial          # what the agent sees through the telemetry layer
make traffic-stop
make clean
```

The Mininet CLI is in tmux: `tmux attach -t topo_cli` (detach with `Ctrl-b d`).

## Controller API

Ryu serves the API on `localhost:8080`. Swagger UI is at `/sdn/ui`, and Grafana and Prometheus are at `localhost:3000` and `localhost:9090`.

| Method | Path | |
|---|---|---|
| GET | `/sdn/state/vector` | RL-Routing state vector (`6m+2n+14`, or `?extras=0` for `6m+2n+11`) with freshness metadata |
| GET | `/sdn/state` | full snapshot: nodes, links, queues, demand, globals and the vector |
| GET | `/sdn/state/legacy` | same snapshot with the exhaustive per-entity vector |
| GET | `/sdn/topology`, `/sdn/switches` | discovered graph / connected switches |
| GET | `/sdn/stats/ports/{dpid}`, `/sdn/stats/flows/{dpid}` | OpenFlow counters |
| POST | `/sdn/actions/{route,block,queue}` | apply a typed action (below) |
| GET | `/sdn/paths?src=d1&dst=d2&k=4` | k shortest candidate paths (hop count); without `src`/`dst`, every host pair |
| GET | `/sdn/actions` | action types with their parameters, and the active actions |
| GET / DELETE | `/sdn/actions/{id}` | inspect / remove one action |
| POST | `/sdn/reset` | remove every agent rule; `?l2=1` also clears learned L2 flows |
| POST / DELETE | `/sdn/flows` | install / remove one raw OpenFlow rule (ofctl JSON) |
| GET | `/sdn/health`, `/sdn/endpoints`, `/metrics` | health, route list, Prometheus |

The switch pipeline has three tables:

- **Table 0** classifies traffic: LLDP and ARP go to the controller, and DSCP is mapped to an egress queue.
- **Table 1** holds the routing rules.
- **Table 2** is L2 learning.

Traffic that no rule in table 1 matches falls through to L2 learning.

### Actions

Hosts are given by name (`d1` or `mn.d1`), IPv4 or MAC, and switches as `s3` or `3`. The controller finds the ports from the discovered topology. Paths must follow discovered links (the examples are for ARPANET, topology 4); `GET /sdn/paths?src=d1&dst=d2` lists valid ones.

| Action | Body | Installs |
|---|---|---|
| `route` | `{src, dst, path: [s1, s3, s2], bidirectional?, dscp?, ip_proto?}` | one rule per hop in table 1 for that src→dst pair |
| `block` | `{match?, src?, dst?, dpid? / switches?}` | a drop rule in table 1 (all switches unless `dpid` / `switches` is given) |
| `queue` | `{queue: 0-3, match?, src?, dst?, dpid? / switches?}` | a queue override in table 0, so the traffic keeps its route and changes queue |

```bash
curl -X POST localhost:8080/sdn/actions/route -d '{"src":"d1","dst":"d2","path":["s1","s3","s2"],"bidirectional":true}'
curl -X POST localhost:8080/sdn/actions/block -d '{"src":"d1","match":{"tcp_dst":5201}}'
curl -X POST localhost:8080/sdn/actions/queue -d '{"dst":"d2","queue":1}'
curl -X POST localhost:8080/sdn/reset
```

- **Replacing:** an action with the same key as an active one replaces it. The key is the src/dst pair for `route`, and the match plus switches for `block` and `queue`. So re-routing a pair is just another `route` call.
- **Make-before-break:** a route is installed with every hop except the first one, then the first hop, then the hops only the old path used are removed. Each phase waits for the switches to confirm, so packets aren't dropped mid-change.
- **Response:** every action returns its `id` and `timing.confirm_ms`.
- **Reset:** every rule the agent installs carries an agent cookie, and `/sdn/reset` deletes only those. Raw `/sdn/flows` rules are tagged too, so reset removes them as well. The base pipeline is never touched.
- **Raw rules:** a rule posted to `/sdn/flows` without `table_id` goes into table 1.

### Integer actions for the agent

`RouteActionSpace` turns a Q-network's action index into a route. It reads the candidate paths once from `/sdn/paths`. Action `a` means host pair `a // k` on candidate path `a % k`, so `num_actions = len(pairs) * k`.

```python
from telemetry import RouteActionSpace, SDNClient
sdn = SDNClient()
space = RouteActionSpace(sdn, k=4)              # every host pair; or pairs=[('d1', 'd2'), ...]
space.n                                         # num_actions
space.describe(5)                               # 'd1 -> d3 via s1-s3-s2'
space.apply(5)                                  # installs it, both directions
```

- **Fewer than k paths:** the pair's last path is repeated, so `n` stays fixed. `valid_mask()` marks the repeats with 0 for action masking.
- **Same path again:** if the chosen path is already active for that pair, nothing is sent (`skipped: True`).
- **No-op:** `noop=True` makes action 0 "change nothing".
- **Episodes:** call `space.reset()` together with `sdn.reset()`. Call `space.refresh()` after the topology changes.

### Environment for the agent

`SDNEnv` wraps everything above into `reset()` / `step(action)`. Each step applies the route the action picks, waits `step_seconds`, and observes through the telemetry layer. `step_seconds` defaults to the controller's poll interval, which is set with `SDN_POLL_INTERVAL` at `make init` (default 5 s, minimum 0.5 s). The state is the delayed view. Rewards read the true, undelayed network.

```python
from telemetry import SDNEnv
env = SDNEnv(telemetry='constant_delay', k=4)    # preset name or a config file path
state = env.reset()                              # clears agent rules, new telemetry episode
state, reward, done, info = env.step(5)          # info: action, confirm_ms, delays, dropped, ...
env.state_size, env.num_actions, env.valid_actions()
```

- **Controller URL:** `url=` or `$SDN_URL` (default `http://localhost:8080`).
- **Other options:** `pairs=`, `max_steps=`, `warmup=`. `warmup=n` observes n times at reset so the delay buffer is full from step 0.
- **Action space:** `action_space='pairs'` (default; `RouteActionSpace`, one pair per action) or `'source'` (`SourceActionSpace`, RL-Routing's one-to-many action). With `'source'`, action `i` puts every destination of `source=` (a switch or host) on its i-th shortest path, both directions, and `num_actions = h` (default 8).
- **Reward:** `reward='maxutil'` (default: `-max_utilization`, `-1` when unknown) or `'paper'` (`PaperReward`: r1 + r2 in [0, 2]). r1 is the AVGIF of route-rule rate ÷ path bottleneck over the up and down paths. r2 is `exp(-(0.5·Σ up delay + 0.5·Σ down delay))` in seconds. The parts go to `info['reward_parts']`. A callable `reward(env, obs)` or the older `reward(obs)` also works.
- **Traffic:** `traffic='train'` or `'heavy'` replays a seeded iperf3 schedule (`telemetry/traffic.py`) from every `reset()`. `train` uses bursts of N(5, 1) s at the profile rate, and `heavy` uses N(20, 2) s at 4× the rate. `traffic_seed=` and `rate_scale=` adjust it. Run `make traffic-stop` first, and call `env.close()` at the end to kill the iperf3 clients.
- **Explicit routes:** `env.step_routes({(src, dst): path})`, as used by the baselines.
- **Offline:** `synthetic=True` runs on the fake ring with no sleeping. Routes are accepted but ignored, so this only tests the loop.

The DRQN trainer `Routing_Agent/DRQN/GRU/train_testbed.py` uses it. It finds `Test_bed` relative to itself (override with `$TESTBED_DIR`), so it runs from any directory:

```bash
python3 Routing_Agent/DRQN/GRU/train_testbed.py --synthetic --episodes 5 --steps 20   # smoke test
python3 Routing_Agent/DRQN/GRU/train_testbed.py --telemetry constant_delay --pairs d1:d2 d3:d10
python3 Routing_Agent/DRQN/GRU/train_testbed.py --action-space source --source s1 --h 8 \
    --reward paper --traffic train --telemetry constant_delay
```

### Dueling DDQN (RL-Routing's agent)

`Routing_Agent/DDQN/train_dueling_ddqn.py` is the paper's agent (Algorithm 1): Dueling Double DQN with prioritized replay. It is set up the paper's way by default: the `source` action space, the `paper` reward, a 5-layer MLP with 64-wide hidden layers, one update per step, and no terminal states.

```bash
python3 Routing_Agent/DDQN/train_dueling_ddqn.py --synthetic --episodes 5 --steps 20       # smoke test
python3 Routing_Agent/DDQN/train_dueling_ddqn.py --source s1 --traffic train --telemetry constant_delay
python3 Routing_Agent/DDQN/train_dueling_ddqn.py --eval Routing_Agent/DDQN/runs/ddqn_best.pt \
    --traffic heavy --episodes 5 --csv ddqn_heavy.csv          # same CSV columns as the baselines
```

- **Outputs:** `runs/` holds `ddqn_latest.pt`, `ddqn_best.pt`, `ddqn_train.csv` (reward, r1, r2, epsilon, loss and the action histogram per episode) and `ddqn_args.json`.
- **State:** `--state full` (default) feeds values + mask + age. `--state values` feeds only the f1-f10 values, as in the paper.
- **Action history:** `--action-history K` appends the last K actions as one-hots, so the agent knows what it did even though the delayed observation can't show it yet.
- **Hyperparameters the paper leaves open:** `--gamma`, `--lr`, `--batch-size`, `--buffer`, `--target-every`, `--eps-*`, `--alpha`, `--beta`, `--beta-steps`.
- **Unit tests** (needs torch): `python3 Routing_Agent/DDQN/test_ddqn.py`.

### Baselines

`python3 -m telemetry.baselines` runs fixed policies on the same env and prints the reward and peak utilization per episode. `--csv` writes every step to a file.

- **`ospf`:** fewest hops (action 0).
- **`least-loaded`:** Dijkstra on f2 link load every step (RL-Routing's LL). It reads the agent's delayed observation, so it suffers the same telemetry delay; `--ll-true` lets it see the true state instead.
- **`random`:** a random valid action.

It takes the same `--telemetry`, `--action-space`, `--source`, `--reward`, `--traffic` and `--steps` flags as the trainer.

## Telemetry layer

```python
from telemetry import SDNClient, TelemetryConfig, TelemetryLayer

sdn = SDNClient('http://localhost:8080')
layer = TelemetryLayer(TelemetryConfig.from_file('telemetry/configs/partial.yaml'),
                       source=sdn.state_vector)

sdn.reset()                   # start of an episode: clear agent rules
layer.reset()
obs = layer.observe()         # once per agent step (>= 5 s apart, the controller poll interval)
x = obs.features()            # values + mask + scaled age, for the agent
obs.true_values               # undelayed vector, for the reward / logging
sdn.route('d1', 'd2', ['s1', 's3', 's2'], bidirectional=True)   # the action
```

Delays are counted in agent steps. Every element of the vector belongs to a link (f1–f5, f8), a switch (f6, f7), the clock (f9, f10) or the globals. Clock elements are never delayed or masked.

| Option | Values | Effect |
|---|---|---|
| `delay` | `2`, `{type: uniform, low, high}`, `{type: choice, values, probs}` | how many steps old the data is |
| `granularity` | `global`, `switch`, `entity` | what shares one delay. With `switch`, a switch's data and the data of the links it is the source of share one delay |
| `resample` | `step`, `episode` | draw a new delay every step, or once per `reset()` |
| `monotonic` | `true` | a group never goes back to data older than what it already showed |
| `drop_prob` | `0.0`–`1.0` | chance that a group's report is lost in a step |
| `hidden`, `hidden_fraction` | `[s3]`, `0.2` | switches or links that are never observed (fraction drawn per episode) |
| `fill` | `last`, `zero` | what a missing report shows: the last value with its growing age, or 0 with mask 0 |
| `seed` | int | episode `i` uses `seed + i`, so runs are reproducible |

The `Observation` has `values`, `mask`, `age_steps` and `age_s` (`None` where an element has never been observed), `true_values` and `true_mask`. Its `info` holds the delay used per group, the dropped groups, the hidden set and the controller's own `sources` freshness. At the start of an episode the buffer is short, so delays are capped by how much history exists. Call `observe()` k times before the first action if the agent should start fully delayed.

Without a running testbed, `SyntheticSource` produces a fake 4-switch ring with the same vector layout:

```bash
python3 -m telemetry --synthetic --config telemetry/configs/switch_jitter.yaml --steps 10
make test
```

## Adding a topology

1. Copy an existing folder in `config/` to `config/<N>_<name>/`, where `N` is an unused number.
2. Edit `topo-<suffix>.py` (the filename must start with `topo`).
3. Define the servers and clients in `serverHostConfig.yaml` and `clientHostConfig.yaml`. Any new service type goes in `config/common/qosProfile.yaml` first.
4. Run `make init` and pick `N`.
