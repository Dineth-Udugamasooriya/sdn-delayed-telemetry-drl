# Quickstart

## Make

```bash
make init            # bring up a topology (pick 1-4)
make traffic         # start traffic
make traffic-stop    # stop traffic
make clean           # tear everything down
make probe           # live view through the telemetry layer (CONFIG=partial STEPS=12)
make test            # telemetry unit tests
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
