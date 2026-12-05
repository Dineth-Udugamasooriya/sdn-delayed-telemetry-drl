"""Typed agent actions (route / block / queue) compiled to OpenFlow rules.

Every rule carries an agent cookie (pipeline.COOKIE_TAG) with the action id in
its low bits, so an action can be replaced or deleted exactly, and reset()
removes everything the agent installed without touching the base pipeline.

An action with the same key as an active one replaces it (same src/dst pair
for route, same match and switches for block/queue). Routes are installed
make-before-break: every hop except the ingress first, then the ingress, then
the hops only the old path used are removed, with a barrier after each phase.
"""

import json
import re
import time
from collections import deque

from . import pipeline

try:
    from ryu.lib import hub
    _Lock = hub.BoundedSemaphore
except (ImportError, AttributeError):
    import threading
    _Lock = threading.Lock

ETH_IPV4 = 0x0800
L4_PROTO = {'tcp': 6, 'udp': 17, 'sctp': 132}
IP_PREFIXES = ('ipv4_', 'ip_', 'tcp_', 'udp_', 'sctp_', 'icmpv4_')


class ActionError(ValueError):
    pass


def switch_id(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    text = str(value).strip()
    if text.startswith('s') and text[1:].isdigit():
        return int(text[1:])
    if text.isdigit():
        return int(text)
    raise ActionError('bad switch id %r (use 3 or "s3")' % (value,))


def normalize_match(match):
    """Add the OpenFlow prerequisites (eth_type, ip_proto) a match needs."""
    m = dict(match or {})
    for field in list(m):
        proto = field.split('_')[0]
        if proto in L4_PROTO:
            m.setdefault('ip_proto', L4_PROTO[proto])
    if any(field.startswith(IP_PREFIXES) for field in m):
        m.setdefault('eth_type', ETH_IPV4)
    return m


def resolve_host(hosts, ref):
    """Find a discovered host by name (d1 or mn.d1), IPv4 or MAC."""
    ref = str(ref)
    for mac, h in sorted(hosts.items()):
        name = h.get('name') or ''
        ips = h.get('ipv4') or []
        if ref in (mac, name, name[3:] if name.startswith('mn.') else None) or ref in ips:
            ip = ref if ref in ips else (ips[0] if ips else None)
            if ip is None:
                raise ActionError('host %s has no known IPv4 yet' % ref)
            return {'mac': mac, 'dpid': h['dpid'], 'port_no': h['port_no'],
                    'ip': ip, 'name': name or None}
    raise ActionError('unknown host %r (not discovered yet?)' % ref)


def adjacency(links):
    adj = {}
    for (a, b) in links:
        adj.setdefault(a[0], {}).setdefault(b[0], a[1])
    return adj


def _bfs(adj, src, dst, banned_nodes=(), banned_edges=()):
    prev = {src: None}
    queue = deque([src])
    while queue:
        u = queue.popleft()
        if u == dst:
            break
        for v in sorted(adj.get(u, {})):
            if v in prev or v in banned_nodes or (u, v) in banned_edges:
                continue
            prev[v] = u
            queue.append(v)
    if dst not in prev:
        return None
    path = [dst]
    while prev[path[-1]] is not None:
        path.append(prev[path[-1]])
    return path[::-1]


def k_shortest_paths(adj, src, dst, k):
    """Up to k loop-free switch paths by hop count (Yen), shortest first.
    Ties break on the dpid sequence, so the order is deterministic."""
    if src == dst:
        return [[src]]
    first = _bfs(adj, src, dst)
    if first is None:
        return []
    found, candidates = [first], []
    while len(found) < k:
        last = found[-1]
        for i in range(len(last) - 1):
            root = last[:i + 1]
            banned_edges = {(p[i], p[i + 1]) for p in found if p[:i + 1] == root}
            spur = _bfs(adj, last[i], dst, set(root[:-1]), banned_edges)
            if spur is not None:
                cand = root[:-1] + spur
                if cand not in found and cand not in candidates:
                    candidates.append(cand)
        if not candidates:
            break
        candidates.sort(key=lambda p: (len(p), p))
        found.append(candidates.pop(0))
    return found


def _host_label(host):
    return (host['name'][3:] if (host['name'] or '').startswith('mn.')
            else host['name']) or host['ip']


def candidate_paths(topo, src, dst, k):
    """k candidate paths between two hosts, as switch names."""
    s, d = resolve_host(topo['hosts'], src), resolve_host(topo['hosts'], dst)
    paths = k_shortest_paths(adjacency(topo['links']), s['dpid'], d['dpid'], k)
    return {'src': _host_label(s), 'dst': _host_label(d),
            'src_ip': s['ip'], 'dst_ip': d['ip'],
            'src_switch': 's%d' % s['dpid'], 'dst_switch': 's%d' % d['dpid'],
            'paths': [['s%d' % n for n in p] for p in paths]}


def all_candidate_paths(topo, k):
    """candidate_paths for every unordered pair of hosts with a known IPv4."""
    hosts = sorted(((h.get('name') or '~', mac) for mac, h in topo['hosts'].items()
                    if h.get('ipv4')), key=lambda t: _natural_key(t[0]))
    refs = [mac for _, mac in hosts]
    return [candidate_paths(topo, a, b, k)
            for i, a in enumerate(refs) for b in refs[i + 1:]]


def _natural_key(text):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', text)]


def compile_route(topo, src, dst, path, cookie, priority, extra_match=None):
    """Rules for one direction, ingress first: [(dpid, ofctl spec)]."""
    s, d = resolve_host(topo['hosts'], src), resolve_host(topo['hosts'], dst)
    hops = [switch_id(p) for p in path]
    if not hops:
        raise ActionError('path is empty')
    if len(set(hops)) != len(hops):
        raise ActionError('path visits a switch twice: %s' % path)
    if hops[0] != s['dpid']:
        raise ActionError('path must start at s%d, where %s is attached' % (s['dpid'], src))
    if hops[-1] != d['dpid']:
        raise ActionError('path must end at s%d, where %s is attached' % (d['dpid'], dst))

    adj = adjacency(topo['links'])
    match = normalize_match(dict(extra_match or {}, ipv4_src=s['ip'], ipv4_dst=d['ip']))
    rules = []
    for i, dpid in enumerate(hops):
        if i + 1 < len(hops):
            port = adj.get(dpid, {}).get(hops[i + 1])
            if port is None:
                raise ActionError('no discovered link s%d->s%d' % (dpid, hops[i + 1]))
        else:
            port = d['port_no']
        rules.append((dpid, {'table_id': pipeline.TABLE_ROUTE, 'priority': priority,
                             'cookie': cookie, 'match': dict(match),
                             'actions': [{'type': 'OUTPUT', 'port': port}]}))
    return rules, s, d


def _host_match(topo, params):
    match = dict(params.get('match') or {})
    if params.get('src') is not None:
        match['ipv4_src'] = resolve_host(topo['hosts'], params['src'])['ip']
    if params.get('dst') is not None:
        match['ipv4_dst'] = resolve_host(topo['hosts'], params['dst'])['ip']
    match = normalize_match(match)
    if not match:
        raise ActionError('a match (or src/dst) is required; an empty match would hit all traffic')
    return match


def _targets(params, connected):
    if params.get('dpid') is not None:
        return [switch_id(params['dpid'])]
    if params.get('switches'):
        return sorted(switch_id(s) for s in params['switches'])
    return sorted(connected)


def plan_route(topo, params, cookie, connected):
    for required in ('src', 'dst', 'path'):
        if params.get(required) in (None, '', []):
            raise ActionError('route needs %r' % required)
    extra = {}
    if params.get('dscp') is not None:
        extra['ip_dscp'] = int(params['dscp'])
    if params.get('ip_proto') is not None:
        extra['ip_proto'] = int(params['ip_proto'])
    priority = int(params.get('priority', pipeline.ROUTE_PRIORITY))
    fwd, s, d = compile_route(topo, params['src'], params['dst'], params['path'],
                              cookie, priority, extra)
    phases = [fwd[1:], fwd[:1]]
    if params.get('bidirectional'):
        rev, _, _ = compile_route(topo, params['dst'], params['src'],
                                  list(reversed(params['path'])), cookie, priority, extra)
        phases = [fwd[1:] + rev[1:], fwd[:1] + rev[:1]]
    key = ('route', s['ip'], d['ip'], extra.get('ip_dscp'), extra.get('ip_proto'))
    summary = '%s -> %s via %s%s' % (
        s['name'] or s['ip'], d['name'] or d['ip'],
        '-'.join('s%d' % switch_id(p) for p in params['path']),
        ' (both ways)' if params.get('bidirectional') else '')
    return key, [p for p in phases if p], summary


def plan_block(topo, params, cookie, connected):
    match = _host_match(topo, params)
    dpids = _targets(params, connected)
    priority = int(params.get('priority', pipeline.BLOCK_PRIORITY))
    rules = [(dpid, {'table_id': pipeline.TABLE_ROUTE, 'priority': priority,
                     'cookie': cookie, 'match': dict(match), 'actions': []})
             for dpid in dpids]
    key = ('block', json.dumps(match, sort_keys=True), tuple(dpids))
    return key, [rules], 'drop %s on %d switch(es)' % (json.dumps(match, sort_keys=True), len(dpids))


def plan_queue(topo, params, cookie, connected):
    if params.get('queue') is None:
        raise ActionError('queue needs "queue" (0-3)')
    queue = int(params['queue'])
    if queue not in pipeline.QUEUES:
        raise ActionError('queue must be one of %s' % (pipeline.QUEUES,))
    match = _host_match(topo, params)
    dpids = _targets(params, connected)
    priority = int(params.get('priority', pipeline.QUEUE_OVERRIDE_PRIORITY))
    rules = [(dpid, {'table_id': pipeline.TABLE_CLASSIFY, 'priority': priority,
                     'cookie': cookie, 'match': dict(match),
                     'actions': [{'type': 'SET_QUEUE', 'queue_id': queue},
                                 {'type': 'GOTO_TABLE', 'table_id': pipeline.TABLE_ROUTE}]})
             for dpid in dpids]
    key = ('queue', json.dumps(match, sort_keys=True), tuple(dpids))
    return key, [rules], 'queue %d for %s on %d switch(es)' % (
        queue, json.dumps(match, sort_keys=True), len(dpids))


PLANNERS = {'route': plan_route, 'block': plan_block, 'queue': plan_queue}

ACTION_TYPES = {
    'route': {'required': ['src', 'dst', 'path'],
              'optional': ['bidirectional', 'dscp', 'ip_proto', 'priority'],
              'example': {'src': 'd1', 'dst': 'd2', 'path': ['s1', 's3', 's2'],
                          'bidirectional': True}},
    'block': {'required': ['match or src/dst'],
              'optional': ['dpid', 'switches', 'priority'],
              'example': {'src': 'd1', 'dst': 'd2', 'match': {'tcp_dst': 5201}}},
    'queue': {'required': ['queue', 'match or src/dst'],
              'optional': ['dpid', 'switches', 'priority'],
              'example': {'dst': 'd2', 'queue': 1}},
}


class ActionManager(object):

    def __init__(self, app, logger):
        self.app = app
        self.logger = logger
        self._actions = {}
        self._keys = {}
        self._next_id = 1
        self._lock = _Lock()

    def list(self):
        return [self._public(a) for _, a in sorted(self._actions.items())]

    def get(self, action_id):
        action = self._actions.get(action_id)
        return None if action is None else self._public(action)

    def paths(self, src=None, dst=None, k=4):
        topo = self.app.topology_manager.discover()
        if src is None and dst is None:
            return {'k': k, 'pairs': all_candidate_paths(topo, k)}
        if src is None or dst is None:
            raise ActionError('give both src and dst, or neither for every host pair')
        return dict(candidate_paths(topo, src, dst, k), k=k)

    def apply(self, kind, params):
        planner = PLANNERS.get(kind)
        if planner is None:
            raise ActionError('unknown action type %r (one of %s)' % (kind, sorted(PLANNERS)))
        if not isinstance(params, dict):
            raise ActionError('expected a JSON object')
        with self._lock:
            connected = dict(self.app.datapaths)
            topo = self.app.topology_manager.discover()
            action_id = self._next_id
            cookie = pipeline.action_cookie(action_id)
            key, phases, summary = planner(topo, params, cookie, connected)
            dpids = sorted({dpid for phase in phases for dpid, _ in phase})
            missing = [d for d in dpids if d not in connected]
            if missing:
                raise ActionError('switch(es) not connected: %s'
                                  % ', '.join('s%d' % d for d in missing))
            self._next_id += 1

            t0, timed_out = time.time(), set()
            try:
                for phase in phases:
                    for dpid, spec in phase:
                        self._send(connected[dpid], spec, delete=False)
                    timed_out |= self._barrier({d for d, _ in phase}, connected)
            except Exception as e:
                self._delete_cookie(cookie, pipeline.COOKIE_FULL_MASK, dpids, connected)
                raise ActionError('install failed, rolled back: %s' % e)

            replaced = self._keys.get(key)
            if replaced is not None:
                old = self._actions.pop(replaced)
                self._delete_cookie(old['cookie'], pipeline.COOKIE_FULL_MASK,
                                    old['dpids'], connected)
                timed_out |= self._barrier(set(old['dpids']), connected)

            action = {'id': action_id, 'type': kind, 'params': params, 'summary': summary,
                      'cookie': cookie, 'dpids': dpids,
                      'rules': sum(len(p) for p in phases), 'created_at': time.time()}
            self._actions[action_id] = action
            self._keys[key] = action_id
            self.logger.info('Action %d applied: %s %s', action_id, kind, summary)
            return dict(self._public(action), replaced=replaced,
                        timing=self._timing(t0, len(phases) + (replaced is not None), timed_out))

    def delete(self, action_id):
        with self._lock:
            action = self._actions.pop(action_id, None)
            if action is None:
                return None
            self._keys = {k: v for k, v in self._keys.items() if v != action_id}
            connected = dict(self.app.datapaths)
            t0 = time.time()
            self._delete_cookie(action['cookie'], pipeline.COOKIE_FULL_MASK,
                                action['dpids'], connected)
            timed_out = self._barrier(set(action['dpids']), connected)
            return dict(self._public(action), status='deleted',
                        timing=self._timing(t0, 1, timed_out))

    def reset(self, clear_l2=False):
        """Remove every agent rule (actions and raw /sdn/flows pushes)."""
        with self._lock:
            connected = dict(self.app.datapaths)
            removed = len(self._actions)
            t0 = time.time()
            self._delete_cookie(pipeline.COOKIE_TAG, pipeline.COOKIE_TAG_MASK,
                                connected, connected)
            if clear_l2:
                for dp in connected.values():
                    self._clear_l2(dp)
                self.app.mac_to_port.clear()
            timed_out = self._barrier(set(connected), connected)
            self._actions.clear()
            self._keys.clear()
            self.logger.info('Reset: %d action(s) removed, L2 cleared: %s', removed, clear_l2)
            return {'status': 'reset', 'actions_removed': removed, 'l2_cleared': clear_l2,
                    'switches': len(connected), 'timing': self._timing(t0, 1, timed_out)}

    @staticmethod
    def _send(dp, spec, delete):
        from ryu.lib import ofctl_v1_3
        cmd = dp.ofproto.OFPFC_DELETE if delete else dp.ofproto.OFPFC_ADD
        ofctl_v1_3.mod_flow_entry(dp, dict(spec), cmd)

    def _delete_cookie(self, cookie, mask, dpids, connected):
        for dpid in dpids:
            dp = connected.get(dpid)
            if dp is None:
                continue
            try:
                self._send(dp, {'table_id': dp.ofproto.OFPTT_ALL, 'cookie': cookie,
                                'cookie_mask': mask, 'match': {}}, delete=True)
            except Exception as e:
                self.logger.warning('Delete on dpid=%016x failed: %s', dpid, e)

    def _clear_l2(self, dp):
        ofp, parser = dp.ofproto, dp.ofproto_parser
        dp.send_msg(parser.OFPFlowMod(
            datapath=dp, command=ofp.OFPFC_DELETE, table_id=pipeline.TABLE_L2,
            out_port=ofp.OFPP_ANY, out_group=ofp.OFPG_ANY, match=parser.OFPMatch()))
        self.app.add_flow(dp, 0, parser.OFPMatch(),
                          [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)])

    def _barrier(self, dpids, connected):
        targets = {d: connected[d] for d in dpids if d in connected}
        _, timed_out = self.app.barrier_tracker.confirm(targets)
        return set(timed_out)

    @staticmethod
    def _timing(t0, barriers, timed_out):
        return {'confirm_ms': round((time.time() - t0) * 1000, 3), 'barriers': barriers,
                'timed_out': ['s%d' % d for d in sorted(timed_out)]}

    @staticmethod
    def _public(action):
        return {'id': action['id'], 'type': action['type'], 'summary': action['summary'],
                'params': action['params'], 'switches': ['s%d' % d for d in action['dpids']],
                'rules': action['rules'], 'cookie': '0x%016x' % action['cookie'],
                'created_at': action['created_at']}
