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
├── telemetry/               delay + masking layer the agent reads through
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
| POST / DELETE | `/sdn/flows` | install / remove one OpenFlow rule (ofctl JSON) |
| GET | `/sdn/health`, `/sdn/endpoints`, `/metrics` | health, route list, Prometheus |

The switch pipeline has three tables:

- **Table 0** classifies traffic: LLDP and ARP go to the controller, and DSCP is mapped to an egress queue.
- **Table 1** holds the routing rules.
- **Table 2** is L2 learning.

A rule posted without `table_id` goes into table 1. Traffic that no rule in table 1 matches falls through to L2 learning.

```bash
curl -X POST localhost:8080/sdn/flows -d '{"dpid": 1, "priority": 100,
  "match": {"eth_type": 2048, "ipv4_dst": "10.0.0.2"},
  "actions": [{"type": "OUTPUT", "port": 2}]}'
```

## Telemetry layer

```python
from telemetry import SDNClient, TelemetryConfig, TelemetryLayer

sdn = SDNClient('http://localhost:8080')
layer = TelemetryLayer(TelemetryConfig.from_file('telemetry/configs/partial.yaml'),
                       source=sdn.state_vector)

layer.reset()                 # start of an episode
obs = layer.observe()         # once per agent step (>= 5 s apart, the controller poll interval)
x = obs.features()            # values + mask + scaled age, for the agent
obs.true_values               # undelayed vector, for the reward / logging
sdn.push_flow({...})          # the action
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
