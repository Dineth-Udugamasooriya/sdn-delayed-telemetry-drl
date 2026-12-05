import math
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from telemetry import PaperReward, SDNEnv, SourceActionSpace, make_reward
from telemetry.baselines import LeastLoaded, OSPF, dijkstra, link_costs, run_episode
from telemetry.traffic import build_schedule


def pair(src, dst, s_sw, d_sw, paths):
    return {'src': src, 'dst': dst, 'src_ip': '10.0.0.%s' % src[1:], 'dst_ip': '10.0.0.%s' % dst[1:],
            'src_switch': s_sw, 'dst_switch': d_sw, 'paths': paths}


CATALOG = [
    pair('d1', 'd2', 's1', 's3', [['s1', 's2', 's3'], ['s1', 's4', 's3']]),
    pair('d0', 'd1', 's5', 's1', [['s5', 's1'], ['s5', 's4', 's1'], ['s5', 's2', 's4', 's1']]),
    pair('d2', 'd3', 's3', 's5', [['s3', 's5']]),
]


class FakeClient(object):

    def __init__(self):
        self.routes = []

    def paths(self, src=None, dst=None, k=4):
        return {'pairs': [dict(c, paths=c['paths'][:k]) for c in CATALOG]}

    def route(self, src, dst, path, bidirectional=False):
        self.routes.append((src, dst, path))
        return {'id': len(self.routes), 'timing': {'confirm_ms': 2.0}}


class SourceActionSpaceTest(unittest.TestCase):

    def test_orients_and_routes_all_destinations(self):
        space = SourceActionSpace(FakeClient(), 'd1', h=4)
        self.assertEqual(space.source_switch, 's1')
        self.assertEqual(space.pairs, [('d1', 'd0'), ('d1', 'd2')])
        self.assertEqual(space.ips[('d1', 'd0')], ('10.0.0.1', '10.0.0.0'))
        self.assertEqual(space.routes(1), {('d1', 'd0'): ['s1', 's4', 's5'],
                                           ('d1', 'd2'): ['s1', 's4', 's3']})
        # d2 has only two paths: action 2 keeps its second
        self.assertEqual(space.routes(2)[('d1', 'd2')], ['s1', 's4', 's3'])
        self.assertEqual(space.valid_mask(), [1, 1, 1, 0])
        self.assertEqual(space.n, 4)

    def test_apply_only_sends_changes(self):
        client = FakeClient()
        space = SourceActionSpace(client, 's1', h=3)
        r = space.apply(0)
        self.assertEqual((r['routes_sent'], r['timing']['confirm_ms']), (2, 4.0))
        self.assertTrue(space.apply(0)['skipped'])
        self.assertEqual(space.apply(2)['routes_sent'], 2)
        self.assertEqual(space.apply(1)['routes_sent'], 1)     # d2 already on its 2nd path
        self.assertEqual(len(client.routes), 5)


class RewardTest(unittest.TestCase):

    def env(self, bps):
        links = [{'id': 's1->s2', 'capacity_bps': 1e6, 'est_delay_s': 0.1},
                 {'id': 's2->s1', 'capacity_bps': 2e6, 'est_delay_s': None,
                  'configured_delay_s': 0.3}]
        flows = [{'table_id': 1, 'match': {'ipv4_src': '10.0.0.1', 'ipv4_dst': '10.0.0.2'},
                  'bps': bps},
                 {'table_id': 1, 'match': {'ipv4_src': '10.0.0.2', 'ipv4_dst': '10.0.0.1'},
                  'bps': bps}]
        client = SimpleNamespace(state=lambda extras=False: {'links': links},
                                 flow_stats=lambda dpid: flows if dpid == 1 else [])
        actions = SimpleNamespace(current={('d1', 'd2'): ['s1', 's2']},
                                  ips={('d1', 'd2'): ('10.0.0.1', '10.0.0.2')})
        return SimpleNamespace(client=client, actions=actions)

    def test_paper_reward(self):
        reward = PaperReward()
        r = reward(self.env(5e5), None)
        r1 = 0.5 * 0.5 + 0.5 * 0.25
        r2 = math.exp(-(0.5 * 0.1 + 0.5 * 0.3))
        self.assertAlmostEqual(reward.last['r1'], r1)
        self.assertAlmostEqual(reward.last['r2'], r2)
        self.assertAlmostEqual(r, r1 + r2)
        self.assertAlmostEqual(reward(self.env(0.0), None), r2)   # idle paths: r1 = 0

    def test_make_reward(self):
        self.assertIsInstance(make_reward('paper'), PaperReward)
        with self.assertRaises(ValueError):
            make_reward('nope')

    def test_old_reward_signature(self):
        env = SDNEnv(synthetic=True, max_steps=1, reward_fn=lambda obs: 7.0)
        env.reset()
        self.assertEqual(env.step(0)[1], 7.0)

    def test_missing_utilization_is_not_perfect(self):
        env = SDNEnv(synthetic=True, max_steps=1)
        obs = env.layer.observe()
        i = obs.names.index('global.max_utilization')
        obs.true_mask[i] = 0
        self.assertEqual(env.reward_fn(env, obs), -1.0)


class BaselineTest(unittest.TestCase):

    def test_dijkstra_avoids_loaded_link(self):
        names = ['f2.throughput_rate[s1->s2]', 'f2.throughput_rate[s2->s3]',
                 'f2.throughput_rate[s1->s4]', 'f2.throughput_rate[s4->s3]', 'global.x']
        obs = SimpleNamespace(names=names, values=[0.9, 0.1, 0.2, 0.2, 0.0], mask=[1, 1, 1, 0, 1])
        graph = link_costs(obs)
        self.assertAlmostEqual(graph['s4']['s3'], (0.9 + 0.1 + 0.2) / 3 + 1e-3)   # hidden: mean
        self.assertEqual(dijkstra(graph, 's1', 's3'), ['s1', 's4', 's3'])
        self.assertIsNone(dijkstra(graph, 's3', 's1'))

    def test_policies_on_synthetic(self):
        env = SDNEnv(synthetic=True, max_steps=3, action_space='source', source='s1', h=2,
                     reward='paper')
        for policy in (OSPF(), LeastLoaded()):
            rows = run_episode(env, policy)
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(0.0 <= r['reward'] <= 2.0 for r in rows))
            self.assertEqual(set(env.actions.current), set(env.actions.pairs))


class TrafficTest(unittest.TestCase):

    ENTRIES = [{'client': 'mn.d%d' % i, 'server_ip': '10.0.0.1', 'port': 5000 + i, 'tos': 0,
                'rate_bps': 64e3, 'udp': False} for i in range(3)]

    def test_schedule_is_deterministic(self):
        a = build_schedule(self.ENTRIES, 100, seed=3)
        self.assertEqual(a, build_schedule(self.ENTRIES, 100, seed=3))
        self.assertNotEqual(a, build_schedule(self.ENTRIES, 100, seed=4))
        self.assertTrue(all(f.start + f.duration <= 90 for f in a))

    def test_bursts_do_not_overlap_per_port(self):
        for mode in ('train', 'heavy'):
            flows = build_schedule(self.ENTRIES, 300, seed=1, mode=mode)
            for e in self.ENTRIES:
                mine = [f for f in flows if f.port == e['port']]
                for x, y in zip(mine, mine[1:]):
                    self.assertGreaterEqual(y.start, x.start + x.duration + 1.0)
        heavy = build_schedule(self.ENTRIES, 100, mode='heavy')
        self.assertEqual(heavy[0].rate, '256K')


if __name__ == '__main__':
    unittest.main()
