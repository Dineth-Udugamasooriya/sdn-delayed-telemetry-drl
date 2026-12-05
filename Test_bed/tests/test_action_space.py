import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from telemetry import RouteActionSpace

CATALOG = [
    {'src': 'd1', 'dst': 'd2', 'paths': [['s1', 's2', 's3'], ['s1', 's4', 's3'], ['s1', 's5', 's6', 's3']]},
    {'src': 'd1', 'dst': 'd3', 'paths': [['s1', 's2']]},
    {'src': 'd2', 'dst': 'd3', 'paths': []},
]


class FakeClient(object):

    def __init__(self):
        self.routes = []

    def paths(self, src=None, dst=None, k=4):
        if src is None:
            return {'pairs': [dict(c, paths=c['paths'][:k]) for c in CATALOG]}
        return next(dict(c, paths=c['paths'][:k]) for c in CATALOG
                    if (c['src'], c['dst']) == (src, dst))

    def route(self, src, dst, path, bidirectional=False):
        self.routes.append((src, dst, path, bidirectional))
        return {'id': len(self.routes)}


class RouteActionSpaceTest(unittest.TestCase):

    def test_layout(self):
        space = RouteActionSpace(FakeClient(), k=3)
        self.assertEqual(space.pairs, [('d1', 'd2'), ('d1', 'd3')])
        self.assertEqual(space.n, 6)
        self.assertEqual(space.decode(4), (1, 1))
        self.assertEqual(space.describe(1), 'd1 -> d2 via s1-s4-s3')
        self.assertEqual(space.describe(5), 'd1 -> d3 via s1-s2')
        self.assertEqual(space.valid_mask(), [1, 1, 1, 1, 0, 0])
        self.assertEqual(space.encode('d1', 'd3'), 3)
        with self.assertRaises(IndexError):
            space.decode(6)

    def test_apply_skips_unchanged(self):
        client = FakeClient()
        space = RouteActionSpace(client, k=2)
        self.assertFalse(space.apply(1)['skipped'])
        self.assertTrue(space.apply(1)['skipped'])
        self.assertFalse(space.apply(0)['skipped'])
        self.assertEqual(client.routes[0], ('d1', 'd2', ['s1', 's4', 's3'], True))
        self.assertEqual(len(client.routes), 2)
        space.reset()
        space.apply(0)
        self.assertEqual(len(client.routes), 3)

    def test_noop_and_explicit_pairs(self):
        client = FakeClient()
        space = RouteActionSpace(client, pairs=[('d1', 'd3')], k=2, noop=True)
        self.assertEqual(space.n, 3)
        self.assertTrue(space.apply(0)['skipped'])
        self.assertEqual(client.routes, [])
        self.assertEqual(space.valid_mask(), [1, 1, 0])
        space.apply(1)
        self.assertEqual(client.routes, [('d1', 'd3', ['s1', 's2'], True)])


if __name__ == '__main__':
    unittest.main()
