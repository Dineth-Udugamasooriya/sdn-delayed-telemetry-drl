import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', 'deploy', '01_init_setup', 'ryu'))

from sdn_controller import pipeline
from sdn_controller.action_manager import ActionError, ActionManager, k_shortest_paths

OFPTT_ALL = 0xff


def fake_dp(dpid, log):
    ofp = SimpleNamespace(OFPFC_ADD='add', OFPFC_DELETE='delete', OFPTT_ALL=OFPTT_ALL,
                          OFPP_ANY=0xffffffff, OFPG_ANY=0xffffffff,
                          OFPP_CONTROLLER=0xfffffffd, OFPCML_NO_BUFFER=0xffff)
    parser = SimpleNamespace(
        OFPFlowMod=lambda **kw: ('flowmod', kw.get('table_id'), kw.get('command')),
        OFPMatch=lambda **kw: kw,
        OFPActionOutput=lambda port, max_len=0: ('output', port))
    return SimpleNamespace(id=dpid, ofproto=ofp, ofproto_parser=parser,
                           send_msg=lambda msg: log.append((dpid, 'msg', msg)))


def make_manager():
    """d1 on s1, d2 on s3; two paths s1-s2-s3 and s1-s4-s3."""
    log = []
    links = [((1, 2), (2, 1)), ((2, 1), (1, 2)), ((2, 2), (3, 2)), ((3, 2), (2, 2)),
             ((1, 3), (4, 1)), ((4, 1), (1, 3)), ((4, 2), (3, 3)), ((3, 3), (4, 2))]
    hosts = {'00:00:00:00:00:01': {'dpid': 1, 'port_no': 1, 'ipv4': ['10.0.0.1'],
                                   'name': 'mn.d1'},
             '00:00:00:00:00:02': {'dpid': 3, 'port_no': 1, 'ipv4': ['10.0.0.2'],
                                   'name': 'mn.d2'}}
    app = SimpleNamespace(
        datapaths={d: fake_dp(d, log) for d in (1, 2, 3, 4)},
        topology_manager=SimpleNamespace(discover=lambda: {'links': links, 'hosts': hosts}),
        barrier_tracker=SimpleNamespace(confirm=lambda t: (log.append(('barrier', sorted(t)))
                                                           or ({d: 1.0 for d in t}, []))),
        mac_to_port={'x': {}},
        add_flow=lambda dp, pri, match, actions: log.append((dp.id, 'add_flow', pri)))
    mgr = ActionManager(app, SimpleNamespace(info=lambda *a: None, warning=lambda *a: None))
    mgr._send = lambda dp, spec, delete: log.append((dp.id, 'delete' if delete else 'add', spec))
    return mgr, log, app


def sends(log, kind):
    return [e for e in log if len(e) == 3 and e[1] == kind]


class RouteTest(unittest.TestCase):

    def test_ports_and_make_before_break(self):
        mgr, log, _ = make_manager()
        res = mgr.apply('route', {'src': 'd1', 'dst': 'd2', 'path': ['s1', 's2', 's3']})
        adds = sends(log, 'add')
        self.assertEqual([(d, s['actions'][0]['port']) for d, _, s in adds],
                         [(2, 2), (3, 1), (1, 2)])
        self.assertEqual(log[2], ('barrier', [2, 3]))
        self.assertEqual(log[-1], ('barrier', [1]))
        spec = adds[0][2]
        self.assertEqual(spec['table_id'], pipeline.TABLE_ROUTE)
        self.assertEqual(spec['match'], {'ipv4_src': '10.0.0.1', 'ipv4_dst': '10.0.0.2',
                                         'eth_type': 0x0800})
        self.assertTrue(pipeline.is_agent_cookie(spec['cookie']))
        self.assertEqual(res['switches'], ['s1', 's2', 's3'])

    def test_bidirectional(self):
        mgr, log, _ = make_manager()
        res = mgr.apply('route', {'src': '10.0.0.1', 'dst': 'mn.d2', 'path': [1, 4, 3],
                                  'bidirectional': True})
        self.assertEqual(res['rules'], 6)
        rev = [s for d, _, s in sends(log, 'add') if s['match']['ipv4_src'] == '10.0.0.2']
        self.assertEqual(len(rev), 3)

    def test_replace_same_pair(self):
        mgr, log, _ = make_manager()
        first = mgr.apply('route', {'src': 'd1', 'dst': 'd2', 'path': ['s1', 's2', 's3']})
        log.clear()
        second = mgr.apply('route', {'src': 'd1', 'dst': 'd2', 'path': ['s1', 's4', 's3']})
        self.assertEqual(second['replaced'], first['id'])
        deletes = sends(log, 'delete')
        self.assertEqual(sorted(d for d, _, _ in deletes), [1, 2, 3])
        self.assertTrue(all(s['cookie'] == pipeline.action_cookie(first['id'])
                            and s['cookie_mask'] == pipeline.COOKIE_FULL_MASK
                            for _, _, s in deletes))
        self.assertGreater(log.index(deletes[0]), max(log.index(a) for a in sends(log, 'add')))
        self.assertEqual([a['id'] for a in mgr.list()], [second['id']])

    def test_validation(self):
        mgr, log, _ = make_manager()
        bad = [{'src': 'd1', 'dst': 'd2', 'path': ['s2', 's3']},
               {'src': 'd1', 'dst': 'd2', 'path': ['s1', 's3']},
               {'src': 'd1', 'dst': 'd2', 'path': ['s1', 's2', 's1', 's3']},
               {'src': 'd9', 'dst': 'd2', 'path': ['s1', 's2', 's3']},
               {'src': 'd1', 'dst': 'd2'}]
        for params in bad:
            with self.assertRaises(ActionError):
                mgr.apply('route', params)
        with self.assertRaises(ActionError):
            mgr.apply('teleport', {})
        self.assertEqual(log, [])
        self.assertEqual(mgr._next_id, 1)


class BlockQueueTest(unittest.TestCase):

    def test_block(self):
        mgr, log, _ = make_manager()
        mgr.apply('block', {'src': 'd1', 'match': {'tcp_dst': 5201}, 'dpid': 's1'})
        (dpid, _, spec), = sends(log, 'add')
        self.assertEqual(dpid, 1)
        self.assertEqual(spec['actions'], [])
        self.assertEqual(spec['priority'], pipeline.BLOCK_PRIORITY)
        self.assertEqual(spec['match'], {'ipv4_src': '10.0.0.1', 'tcp_dst': 5201,
                                         'ip_proto': 6, 'eth_type': 0x0800})

    def test_block_needs_match(self):
        mgr, _, _ = make_manager()
        with self.assertRaises(ActionError):
            mgr.apply('block', {})

    def test_queue(self):
        mgr, log, _ = make_manager()
        mgr.apply('queue', {'dst': 'd2', 'queue': 1})
        adds = sends(log, 'add')
        self.assertEqual(sorted(d for d, _, _ in adds), [1, 2, 3, 4])
        spec = adds[0][2]
        self.assertEqual(spec['table_id'], pipeline.TABLE_CLASSIFY)
        self.assertEqual(spec['actions'], [{'type': 'SET_QUEUE', 'queue_id': 1},
                                           {'type': 'GOTO_TABLE', 'table_id': pipeline.TABLE_ROUTE}])
        with self.assertRaises(ActionError):
            mgr.apply('queue', {'dst': 'd2', 'queue': 7})


class ResetTest(unittest.TestCase):

    def test_delete_one(self):
        mgr, log, _ = make_manager()
        a = mgr.apply('block', {'dst': 'd2'})
        log.clear()
        self.assertEqual(mgr.delete(a['id'])['status'], 'deleted')
        self.assertEqual(len(sends(log, 'delete')), 4)
        self.assertIsNone(mgr.delete(a['id']))

    def test_reset(self):
        mgr, log, app = make_manager()
        mgr.apply('route', {'src': 'd1', 'dst': 'd2', 'path': ['s1', 's2', 's3']})
        mgr.apply('queue', {'dst': 'd2', 'queue': 2})
        log.clear()
        res = mgr.reset()
        self.assertEqual(res['actions_removed'], 2)
        deletes = sends(log, 'delete')
        self.assertEqual(sorted(d for d, _, _ in deletes), [1, 2, 3, 4])
        for _, _, s in deletes:
            self.assertEqual((s['cookie'], s['cookie_mask'], s['table_id']),
                             (pipeline.COOKIE_TAG, pipeline.COOKIE_TAG_MASK, OFPTT_ALL))
        self.assertEqual(mgr.list(), [])
        self.assertFalse(any(e[1] == 'add_flow' for e in log if len(e) == 3))
        self.assertEqual(app.mac_to_port, {'x': {}})

    def test_reset_l2(self):
        mgr, log, app = make_manager()
        mgr.reset(clear_l2=True)
        self.assertEqual(len([e for e in log if e[1] == 'add_flow']), 4)
        self.assertEqual(len([e for e in log if e[1] == 'msg']), 4)
        self.assertEqual(app.mac_to_port, {})


class PathsTest(unittest.TestCase):

    def test_k_shortest(self):
        ring = {1: {2: 1, 4: 2}, 2: {1: 1, 3: 2}, 3: {2: 1, 4: 2}, 4: {1: 1, 3: 2}}
        self.assertEqual(k_shortest_paths(ring, 1, 3, 4), [[1, 2, 3], [1, 4, 3]])
        self.assertEqual(k_shortest_paths(ring, 1, 2, 4), [[1, 2], [1, 4, 3, 2]])
        self.assertEqual(k_shortest_paths(ring, 1, 1, 4), [[1]])
        self.assertEqual(k_shortest_paths({1: {}, 2: {}}, 1, 2, 4), [])
        full = {a: {b: b for b in range(1, 5) if b != a} for a in range(1, 5)}
        paths = k_shortest_paths(full, 1, 2, 10)
        self.assertEqual(len(paths), 5)
        self.assertEqual(paths[0], [1, 2])
        self.assertEqual([len(p) for p in paths], sorted(len(p) for p in paths))
        self.assertTrue(all(len(set(p)) == len(p) for p in paths))

    def test_paths_endpoint_and_route(self):
        mgr, log, _ = make_manager()
        one = mgr.paths('d1', 'd2', k=4)
        self.assertEqual((one['src'], one['dst'], one['paths']),
                         ('d1', 'd2', [['s1', 's2', 's3'], ['s1', 's4', 's3']]))
        everything = mgr.paths(k=1)
        self.assertEqual([(p['src'], p['dst']) for p in everything['pairs']], [('d1', 'd2')])
        mgr.apply('route', {'src': 'd1', 'dst': 'd2', 'path': one['paths'][1]})
        self.assertEqual([d for d, _, _ in sends(log, 'add')], [4, 3, 1])
        with self.assertRaises(ActionError):
            mgr.paths('d1', None)


class CookieTest(unittest.TestCase):

    def test_kinds(self):
        a, r = pipeline.action_cookie(5), pipeline.raw_cookie(5)
        self.assertNotEqual(a, r)
        self.assertTrue(pipeline.is_agent_cookie(a) and pipeline.is_agent_cookie(r))
        self.assertFalse(pipeline.is_agent_cookie(0))


if __name__ == '__main__':
    unittest.main()
