"""Probe: poll the controller through the telemetry layer and print what an agent sees.

    python3 -m telemetry --config telemetry/configs/partial.yaml --steps 12
    python3 -m telemetry --synthetic --config telemetry/configs/switch_jitter.yaml
"""

import argparse
import json
import time

from .client import SDNClient
from .layer import TelemetryConfig, TelemetryLayer
from .synthetic import SyntheticSource


def main():
    ap = argparse.ArgumentParser(prog='python3 -m telemetry')
    ap.add_argument('--url', default='http://localhost:8080')
    ap.add_argument('--config', help='YAML/JSON telemetry config (default: ideal)')
    ap.add_argument('--steps', type=int, default=10)
    ap.add_argument('--interval', type=float, default=5.0,
                    help='seconds between steps; keep >= the controller poll interval (5 s)')
    ap.add_argument('--seed', type=int, help='overrides the config seed')
    ap.add_argument('--synthetic', action='store_true', help='use a fake 4-switch ring')
    ap.add_argument('--out', help='write each observation as one JSON line')
    args = ap.parse_args()

    config = TelemetryConfig.from_file(args.config) if args.config else TelemetryConfig()
    if args.seed is not None:
        config.seed = args.seed
    if args.synthetic:
        source, interval = SyntheticSource(), 0.0
    else:
        source, interval = SDNClient(args.url).state_vector, args.interval
    layer = TelemetryLayer(config, source)

    print('config: delay=%r granularity=%s resample=%s drop_prob=%.2f fill=%s seed=%s'
          % (config.delay_model, config.granularity, config.resample,
             config.drop_prob, config.fill, config.seed))
    print('%4s %6s %9s %8s %8s %8s  %s' % ('step', 'size', 'observed', 'mean_age',
                                         'max_age', 'dropped', 'hidden'))
    out = open(args.out, 'w') if args.out else None
    try:
        for i in range(args.steps):
            if i:
                time.sleep(interval)
            obs = layer.observe()
            ages = [a for a in obs.age_steps if a is not None]
            print('%4d %6d %8.0f%% %8s %8s %8d  %s' % (
                obs.step, len(obs.values), 100 * obs.observed_fraction,
                '-' if obs.mean_age is None else '%.2f' % obs.mean_age,
                max(ages) if ages else '-', len(obs.info['dropped']),
                ','.join(obs.info['hidden']) or '-'))
            if out:
                out.write(json.dumps(obs.__dict__) + '\n')
    finally:
        if out:
            out.close()


if __name__ == '__main__':
    main()
