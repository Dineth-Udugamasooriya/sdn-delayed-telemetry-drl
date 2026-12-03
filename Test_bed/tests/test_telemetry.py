import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from telemetry import (SyntheticSource, TelemetryConfig, TelemetryLayer, classify,
                       make_delay)

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'telemetry', 'configs')


def run(config, steps=10, switches=4):
    layer = TelemetryLayer(config, SyntheticSource(switches=switches, pattern='step'))
    return layer, [layer.observe() for _ in range(steps)]


def by_kind(obs, kind):
    return [i for i, n in enumerate(obs.names) if classify(n)[0] == kind]


class ClassifyTest(unittest.TestCase):

    def test_names(self):
        self.assertEqual(classify('f2.throughput_rate[s1->s2]'), ('link', 's1->s2', 's1'))
        self.assertEqual(classify('f6.up_throughput[s3]'), ('switch', 's3', 's3'))
        self.assertEqual(classify('f9.day_of_week[2]')[0], 'clock')
        self.assertEqual(classify('global.max_utilization')[0], 'global')


class DelayTest(unittest.TestCase):

    def test_ideal_is_passthrough(self):
        _, obs = run(TelemetryConfig())
        for o in obs:
            self.assertEqual(o.values, o.true_values)
            self.assertEqual(o.mask, o.true_mask)
            self.assertTrue(all(a == 0 for a in o.age_steps))

    def test_constant_delay(self):
        _, obs = run(TelemetryConfig(delay=2))
        links = by_kind(obs[0], 'link')
        for o in obs:
            expected = max(o.step - 2, 0)
            self.assertTrue(all(o.values[i] == expected for i in links))
            self.assertTrue(all(o.age_steps[i] == o.step - expected for i in links))

    def test_clock_never_delayed(self):
        _, obs = run(TelemetryConfig(delay=3, drop_prob=1.0))
        for o in obs:
            for i in by_kind(o, 'clock'):
                self.assertEqual(o.values[i], o.true_values[i])
                self.assertEqual(o.age_steps[i], 0)

    def test_switch_granularity_shares_delay(self):
        _, obs = run(TelemetryConfig(delay={'type': 'uniform', 'low': 0, 'high': 3},
                                     granularity='switch', seed=1), steps=20)
        for o in obs:
            per_switch = {}
            for i, n in enumerate(o.names):
                kind, _, reporter = classify(n)
                if kind in ('link', 'switch'):
                    per_switch.setdefault(reporter, set()).add(o.age_steps[i])
            self.assertTrue(all(len(ages) == 1 for ages in per_switch.values()))

    def test_monotonic(self):
        _, obs = run(TelemetryConfig(delay={'type': 'uniform', 'low': 0, 'high': 4},
                                     granularity='entity', seed=3), steps=40)
        last = {}
        for o in obs:
            for i in by_kind(o, 'link'):
                self.assertGreaterEqual(o.values[i], last.get(i, -1))
                last[i] = o.values[i]

    def test_seed_is_reproducible(self):
        cfg = dict(delay={'type': 'uniform', 'low': 0, 'high': 3}, granularity='entity',
                   drop_prob=0.2, hidden_fraction=0.25, seed=11)
        _, a = run(TelemetryConfig(**cfg), steps=15)
        _, b = run(TelemetryConfig(**cfg), steps=15)
        self.assertEqual([o.values for o in a], [o.values for o in b])
        self.assertEqual([o.info for o in a], [o.info for o in b])

    def test_episode_resample_fixed_within_episode(self):
        layer, obs = run(TelemetryConfig(delay={'type': 'uniform', 'low': 0, 'high': 3},
                                         granularity='switch', resample='episode',
                                         seed=5), steps=12)
        steady = [o.info['delays'] for o in obs[3:]]
        self.assertTrue(all(d == steady[0] for d in steady))
        layer.reset()
        self.assertEqual(layer.episode, 1)


class MaskTest(unittest.TestCase):

    def test_hidden_switch(self):
        _, obs = run(TelemetryConfig(hidden=['s1']))
        for o in obs:
            for i, n in enumerate(o.names):
                kind, entity, reporter = classify(n)
                if reporter == 's1':
                    self.assertEqual((o.values[i], o.mask[i], o.age_steps[i]), (0.0, 0, None))
                elif kind in ('link', 'switch'):
                    self.assertEqual(o.mask[i], 1)

    def test_hidden_fraction(self):
        _, obs = run(TelemetryConfig(hidden_fraction=0.5, seed=2), switches=6)
        self.assertEqual(len(obs[0].info['hidden']), 3)
        self.assertEqual(obs[0].info['hidden'], obs[-1].info['hidden'])

    def test_drop_holds_last_value(self):
        _, obs = run(TelemetryConfig(drop_prob=0.5, fill='last', seed=4), steps=30)
        links = by_kind(obs[0], 'link')
        aged = False
        for o in obs:
            if '*' in o.info['dropped'] and o.age_steps[links[0]] is not None:
                aged = True
                self.assertEqual(o.values[links[0]], o.step - o.age_steps[links[0]])
                self.assertEqual(o.mask[links[0]], 1)
        self.assertTrue(aged)

    def test_drop_zero_fill(self):
        _, obs = run(TelemetryConfig(drop_prob=1.0, fill='zero'))
        for o in obs:
            for i in by_kind(o, 'link'):
                self.assertEqual((o.values[i], o.mask[i]), (0.0, 0))

    def test_features_layout(self):
        _, obs = run(TelemetryConfig(delay=2))
        f = obs[-1].features()
        n = len(obs[-1].values)
        self.assertEqual(len(f), 3 * n)
        self.assertTrue(all(0.0 <= x <= 1.0 for x in f[2 * n:]))


class ConfigTest(unittest.TestCase):

    def test_presets_load(self):
        for name in sorted(os.listdir(CONFIG_DIR)):
            cfg = TelemetryConfig.from_file(os.path.join(CONFIG_DIR, name))
            _, obs = run(cfg, steps=5)
            self.assertEqual(len(obs[-1].values), len(obs[-1].true_values))

    def test_rejects_bad_options(self):
        with self.assertRaises(ValueError):
            TelemetryConfig.from_dict({'delayy': 1})
        with self.assertRaises(ValueError):
            TelemetryConfig(granularity='rack')
        with self.assertRaises(ValueError):
            make_delay({'type': 'uniform', 'low': 3, 'high': 1})


if __name__ == '__main__':
    unittest.main()
