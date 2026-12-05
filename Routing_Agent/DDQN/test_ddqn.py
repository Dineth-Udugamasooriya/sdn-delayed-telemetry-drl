"""python3 Routing_Agent/DDQN/test_ddqn.py   (needs torch)"""

import random
import sys
import unittest
from pathlib import Path

import torch

torch.set_num_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_dueling_ddqn import Agent, DuelingQ, PrioritizedReplay, SumTree  # noqa: E402


class SumTreeTest(unittest.TestCase):

    def test_find(self):
        tree = SumTree(4)
        for i, p in enumerate([1.0, 2.0, 0.0, 3.0]):
            tree.update(i, p)
        self.assertEqual(tree.total(), 6.0)
        self.assertEqual([tree.find(m) for m in (0.5, 1.5, 2.9, 3.1, 6.0)], [0, 1, 1, 3, 3])
        tree.update(1, 0.5)
        self.assertEqual(tree.total(), 4.5)


class ReplayTest(unittest.TestCase):

    def test_priorities_drive_sampling(self):
        random.seed(0)
        replay = PrioritizedReplay(8, alpha=1.0, eps=0.0)
        for i in range(8):
            replay.add(i)
        replay.update(list(range(8)), [1.0] * 7 + [7.0])     # item 7: half the mass
        _, items, weights = replay.sample(64)
        self.assertGreater(items.count(7), 20)
        rare = next(i for i, x in enumerate(items) if x != 7)
        self.assertAlmostEqual(weights[rare].item(), 1.0)
        self.assertAlmostEqual(weights[items.index(7)].item(), (1 / 7) ** replay.beta0, places=2)

    def test_wraps_around(self):
        replay = PrioritizedReplay(3)
        for i in range(5):
            replay.add(i)
        self.assertEqual(len(replay), 3)
        self.assertEqual(sorted(replay.data), [2, 3, 4])


class AgentTest(unittest.TestCase):

    def test_dueling_ignores_invalid_actions(self):
        net = DuelingQ(3, 4, [1, 1, 1, 0])
        q = net(torch.zeros(2, 3))
        self.assertEqual(q.shape, (2, 4))
        self.assertEqual(net.masked(q)[0].argmax().item() < 3, True)

    def test_learns_a_contextual_bandit(self):
        """State one-hot k: action k pays 1, everything else 0."""
        random.seed(1)
        torch.manual_seed(1)
        agent = Agent(3, 4, [1, 1, 1, 0], lr=5e-3, gamma=0.5, batch_size=16, target_every=20)
        states = torch.eye(3)
        for step in range(800):
            k = random.randrange(3)
            a = agent.act(states[k], epsilon=1.0)
            agent.replay.add((states[k], a, float(a == k), states[random.randrange(3)], False))
            agent.train_step()
        self.assertEqual([agent.act(states[k]) for k in range(3)], [0, 1, 2])
        self.assertNotIn(3, [agent.act(states[k % 3], epsilon=1.0) for k in range(60)])


if __name__ == '__main__':
    unittest.main()
