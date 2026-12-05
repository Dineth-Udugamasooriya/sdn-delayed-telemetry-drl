# Quickstart

## Make

```bash
make init            # bring up a topology (pick 1-4); SDN_POLL_INTERVAL=1 make init for 1 s steps
make traffic         # start traffic
make traffic-stop    # stop traffic
make clean           # tear everything down
make probe           # live view through the telemetry layer (CONFIG=partial STEPS=12)
make test            # telemetry + action unit tests
```

## Delay / partial presets (`telemetry/configs/`)

| Preset | Effect |
|---|---|
| `ideal` | no delay, nothing missing |
| `constant_delay` | whole network 2 steps old |
| `switch_jitter` | each switch 0–3 steps old, random per step |
| `partial` | mixed delay, 10% reports lost, 20% switches hidden |

```bash
make probe CONFIG=constant_delay STEPS=10
```

## Actions + reset

```bash
curl -X POST localhost:8080/sdn/actions/route -d '{"src":"d1","dst":"d2","path":["s1","s3","s2"]}'
curl -X POST localhost:8080/sdn/actions/block -d '{"src":"d1","match":{"tcp_dst":5201}}'
curl -X POST localhost:8080/sdn/actions/queue -d '{"dst":"d2","queue":1}'
curl 'localhost:8080/sdn/paths?src=d1&dst=d2&k=4'  # candidate paths (no src/dst: all pairs)
curl localhost:8080/sdn/actions                    # types + active actions
curl -X DELETE localhost:8080/sdn/actions/3        # undo one
curl -X POST localhost:8080/sdn/reset              # remove all agent rules (?l2=1 also clears L2)
```

```python
from telemetry import RouteActionSpace, SDNClient
sdn = SDNClient()
sdn.reset()
sdn.route('d1', 'd2', ['s1', 's3', 's2'], bidirectional=True)

space = RouteActionSpace(sdn, k=4)   # int action -> (pair a//k, path a%k)
space.n; space.apply(5); space.reset()
```

## Agent environment + DRQN

```python
env = SDNEnv(telemetry='constant_delay', k=4)   # from telemetry import SDNEnv
state = env.reset(); state, reward, done, info = env.step(5)
```

```bash
python3 ../Routing_Agent/DRQN/GRU/train_testbed.py --synthetic --episodes 5 --steps 20
python3 ../Routing_Agent/DRQN/GRU/train_testbed.py --telemetry constant_delay --pairs d1:d2 d3:d10
```

## RL-Routing setup (Chen et al. 2020)

```bash
SDN_POLL_INTERVAL=1 make init      # delta t = 1 s (default 5)
make traffic-stop                  # episodic traffic replaces the continuous generator
python3 ../Routing_Agent/DRQN/GRU/train_testbed.py --action-space source --source s1 --h 8 \
    --reward paper --traffic train --telemetry constant_delay
python3 ../Routing_Agent/DDQN/train_dueling_ddqn.py --source s1 --traffic train --telemetry constant_delay
python3 ../Routing_Agent/DDQN/train_dueling_ddqn.py --eval ../Routing_Agent/DDQN/runs/ddqn_best.pt \
    --traffic heavy --episodes 3 --csv ddqn.csv
python3 -m telemetry.baselines --policy ospf least-loaded random --traffic heavy \
    --reward paper --source s1 --episodes 3 --csv baselines.csv
python3 -m telemetry.traffic --show --mode heavy     # print one episode's schedule
```

## SyntheticSource (no testbed needed)

```bash
python3 -m telemetry --synthetic --config telemetry/configs/partial.yaml --steps 10
```

```python
from telemetry import SyntheticSource, TelemetryConfig, TelemetryLayer
layer = TelemetryLayer(TelemetryConfig.from_file('telemetry/configs/partial.yaml'),
                       source=SyntheticSource())   # or SDNClient().state_vector
obs = layer.observe()
obs.features()       # agent input
obs.true_values      # undelayed, for reward
```
