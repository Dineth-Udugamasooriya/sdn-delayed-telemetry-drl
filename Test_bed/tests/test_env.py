import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from telemetry import SDNEnv, load_config, presets


class EnvTest(unittest.TestCase):

    def test_episode(self):
        env = SDNEnv(telemetry='switch_jitter', synthetic=True, max_steps=3, k=2)
        self.assertEqual(env.num_actions, 6 * 2)
        state = env.reset()
        self.assertEqual(len(state), env.state_size)
        for t in range(3):
            state, reward, done, info = env.step(t)
            self.assertEqual(len(state), env.state_size)
            self.assertLessEqual(reward, 0.0)
            self.assertEqual(done, t == 2)
        self.assertEqual(env.layer.episode, 0)
        env.reset()
        self.assertEqual(env.layer.episode, 1)

    def test_config_lookup(self):
        self.assertIn('partial', presets())
        self.assertEqual(load_config('constant_delay').delay_model.max_steps, 2)
        with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as fh:
            fh.write('{"delay": 3}')
        try:
            self.assertEqual(load_config(fh.name).delay_model.max_steps, 3)
        finally:
            os.unlink(fh.name)
        with self.assertRaises(ValueError):
            load_config('no_such_preset')

    def test_ring_paths(self):
        env = SDNEnv(synthetic=True, k=4)
        self.assertEqual(env.actions.paths[env.actions.pairs.index(('h1', 'h3'))],
                         [['s1', 's2', 's3'], ['s1', 's4', 's3']])


if __name__ == '__main__':
    unittest.main()
