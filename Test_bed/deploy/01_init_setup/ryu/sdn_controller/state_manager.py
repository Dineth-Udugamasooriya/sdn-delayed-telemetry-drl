"""Whole-network state snapshot (/sdn/state) and Prometheus exposition (/metrics).

Three sources are joined here:
  * OpenFlow, via MonitorManager: port/flow/queue/table stats, echo RTT, events
  * the data-plane exporter, via DataplaneClient: link capacity and configured
    delay/loss, per-queue backlog, drops and rates (Linux tc), host inventory
  * topology discovery, via TopologyManager: switches, directed links, hosts

Every feature is also emitted in a flat vector with a stable order (switches by
dpid, hosts by name, links by (src, dst), queues 0-3, then the demand matrix
and globals) and a mask that is 0 wherever a value is missing or its source is
stale, so consumers never mistake "unknown" for "zero".
"""

import collections
import time

from . import pipeline
from .rl_state import RLRoutingState

SCHEMA_VERSION = 1
STALE_AFTER = 3        # poll intervals after which a source counts as stale
CONGESTED = 0.8        # utilization above which a link counts as congested
QUEUES = pipeline.QUEUES

def _ratio(num, den):
    if num is None or not den:
        return None
    return num / den

def _clamp01(value):
    return None if value is None else min(1.0, max(0.0, value))

class StateManager(object):

    BACKLOG_WINDOW = 12   # dataplane samples, i.e. about a minute

    def __init__(self, app, monitor, topology, dataplane):
        self._delay_hist = collections.defaultdict(
            lambda: collections.deque(maxlen=self.BACKLOG_WINDOW))
        self._last_dp_sample = None
        self.app = app
        self.monitor = monitor
        self.topology = topology
        self.dataplane = dataplane

        self.rl_state = RLRoutingState()

    def _port_name(self, dpid, port_no):
        desc = self.monitor.get_port_desc(dpid).get(port_no)
        return desc['name'] if desc else 's%d-eth%d' % (dpid, port_no)

    def _port_up(self, dpid, port_no):
        desc = self.monitor.get_port_desc(dpid).get(port_no)
        return None if desc is None else desc['up']

    def _port_stat(self, dpid, port_no):
        for stat in self.monitor.get_port_stats(dpid):
            if stat['port_no'] == port_no:
                return stat
        return None

    def _egress(self, dpid, port_no, dp_fresh):
        """Capacity, delay and queue state of a switch port's egress."""
        name = self._port_name(dpid, port_no)
        port = self.dataplane.port(name) if dp_fresh else None
        out = {'port_name': name, 'capacity_bps': None, 'configured_delay_s': None,
               'configured_loss_ratio': None, 'backlog_bytes': None,
               'backlog_packets': None, 'queue_drop_pps': None,
               'queue_loss_ratio': None, 'queues': {}}
        if not port:
            return out
        out['capacity_bps'] = port.get('capacity_bps')
        out['configured_delay_s'] = port.get('delay_s')
        out['configured_loss_ratio'] = port.get('loss_ratio')
        backlog_bytes = backlog_packets = drops = sent = 0
        of_queues = {q['queue_id']: q for q in self.monitor.get_queue_stats(dpid)
                     if q['port_no'] == port_no}
        for queue_id in QUEUES:
            q = port.get('queues', {}).get(str(queue_id))
            if q is None:
                continue
            rate = self.dataplane.queue_rates.get((name, queue_id), {})
            backlog_bytes += q.get('backlog_bytes', 0)
            backlog_packets += q.get('backlog_packets', 0)
            drops += rate.get('drop_pps', 0.0)
            sent += rate.get('sent_pps', 0.0)
            tx_bps = rate.get('sent_bps')
            sent_pps, drop_pps = rate.get('sent_pps'), rate.get('drop_pps')
            out['queues'][queue_id] = {
                'min_bps': q.get('rate_bps'),
                'max_bps': q.get('ceil_bps'),
                'tx_bps': tx_bps,
                'share_of_capacity': _ratio(tx_bps, out['capacity_bps']),
                'backlog_bytes': q.get('backlog_bytes'),
                'backlog_packets': q.get('backlog_packets'),
                'drop_pps': drop_pps,
                'loss_ratio': None if drop_pps is None else
                (_ratio(drop_pps, (sent_pps or 0) + drop_pps) if (sent_pps or drop_pps) else 0.0),
                'queue_delay_s': _ratio((q.get('backlog_bytes') or 0) * 8,
                                        q.get('ceil_bps') or out['capacity_bps']),
                'borrowed_total': q.get('borrowed'),
                'openflow_tx_bps': of_queues.get(queue_id, {}).get('tx_bps'),
            }
        out.update(backlog_bytes=backlog_bytes, backlog_packets=backlog_packets,
                   queue_drop_pps=drops,
                   queue_loss_ratio=_ratio(drops, sent + drops) if sent + drops else 0.0)
        return out

    def build_state(self, include_extras=True):
        now = time.time()
        topo = self.topology.discover()
        dp_age = self.dataplane.age()
        dp_fresh = dp_age is not None and dp_age <= STALE_AFTER * self.dataplane.POLL_INTERVAL
        of_limit = STALE_AFTER * self.monitor.POLL_INTERVAL

        dpids = sorted(self.app.datapaths)
        switches = [self._switch(dpid, of_limit) for dpid in dpids]

        hosts = []
        for mac, h in sorted(topo['hosts'].items(),
                             key=lambda kv: (kv[1]['name'] or '~', kv[0])):
            stat = self._port_stat(h['dpid'], h['port_no']) or {}
            window = self.monitor.get_port_window(h['dpid'], h['port_no'])
            hosts.append({
                'id': h['name'] or mac,
                'name': h['name'], 'mac': mac,
                'ip': h['ipv4'][0] if h['ipv4'] else None,
                'switch': 's%d' % h['dpid'], 'port_no': h['port_no'],
                'ip_source': h.get('ip_source'),
                'tx_bps': stat.get('rx_bps'), 'rx_bps': stat.get('tx_bps'),
                'tx_bps_mean': window['rx_bps']['mean'],
                'rx_bps_mean': window['tx_bps']['mean'],
            })
        host_by_mac = {h['mac']: h for h in hosts}

        dp_sample = (self.dataplane.snapshot or {}).get('timestamp')
        fresh_sample = dp_fresh and dp_sample != self._last_dp_sample
        if fresh_sample:
            self._last_dp_sample = dp_sample
        links, queues = self._links(topo, hosts, dp_fresh, fresh_sample)
        demand = self._demand(topo, hosts, host_by_mac)
        glob = self._global(now, switches, links, hosts, dp_age, dp_fresh)

        state = {
            'schema_version': SCHEMA_VERSION,
            'timestamp': now,
            'sources': {
                'openflow_poll_interval_s': self.monitor.POLL_INTERVAL,
                'openflow_max_age_s': glob['openflow_max_age_s'],
                'dataplane_age_s': dp_age,
                'dataplane_fresh': dp_fresh,
                'dataplane_error': self.dataplane.last_error,
            },
            'nodes': {'switches': switches, 'hosts': hosts},
            'links': links,
            'queues': queues,
            'demand': demand,
            'global': glob,
        }
        self.rl_state.observe(links, fresh_sample)
        for link in links:
            if link['kind'] == 'trunk':
                link['trust'], link['trust_observed'] = self.rl_state.trust(link['id'])
        state['vector'] = self.rl_state.build(state, include_extras=include_extras)
        return state

    def legacy_vector(self, state):
        """The original exhaustive vector: every switch, host, link, queue and
        demand-matrix cell. Kept for comparison and for anything still reading
        it; served from /sdn/state/legacy."""
        return self._vector(state)

    def _switch(self, dpid, of_limit):
        flows = self.monitor.get_flow_stats(dpid)
        tables = {t['table_id']: t['active_count'] for t in self.monitor.get_table_stats(dpid)}
        ports = self.monitor.get_port_desc(dpid)
        rates = self.monitor.counter_rates.get(dpid, {})
        age = self.monitor.get_stats_age(dpid)
        return {
            'id': 's%d' % dpid, 'dpid': dpid,
            'flows': len(flows),
            'flows_classify': tables.get(pipeline.TABLE_CLASSIFY),
            'flows_route': tables.get(pipeline.TABLE_ROUTE),
            'flows_l2': tables.get(pipeline.TABLE_L2),
            'route_rules': sum(1 for f in flows if f.get('table_id') == pipeline.TABLE_ROUTE
                               and f['priority'] > 0),
            'packet_in_rate': rates.get('packet_in', 0.0),
            'flow_mod_rate': rates.get('flow_mod', 0.0),
            'echo_rtt_s': self.monitor.get_echo_rtt(dpid),
            'ports_up': sum(1 for p in ports.values() if p['up']) if ports else None,
            'ports_total': len(ports) if ports else None,
            'openflow_age_s': age,
            'fresh': age is not None and age <= of_limit,
        }

    def _links(self, topo, hosts, dp_fresh, fresh_sample=False):
        links, queues = [], []

        def add(kind, src, dst, egress_dpid, egress_port, ingress):
            stat = self._port_stat(egress_dpid, egress_port) or {}
            window = self.monitor.get_port_window(egress_dpid, egress_port)
            egress = self._egress(egress_dpid, egress_port, dp_fresh)
            cap = egress['capacity_bps']
            tx_bps = stat.get('tx_bps')
            wire_loss = None
            if ingress is not None and window.get('tx_packets'):
                in_window = self.monitor.get_port_window(*ingress)
                if in_window.get('rx_packets') is not None:
                    wire_loss = _clamp01(1 - in_window['rx_packets'] / window['tx_packets'])
            queue_delays = [q['queue_delay_s'] for q in egress['queues'].values()
                            if q['queue_delay_s'] is not None]
            queue_delay = max(queue_delays) if queue_delays else None

            hist = self._delay_hist['%s->%s' % (src, dst)]
            if fresh_sample and queue_delay is not None:
                hist.append(queue_delay)
            queue_delay_mean = sum(hist) / len(hist) if hist else None
            configured = egress['configured_delay_s']
            link_id = '%s->%s' % (src, dst)
            links.append({
                'id': link_id, 'kind': kind, 'src': src, 'dst': dst,
                'egress_port': egress['port_name'],
                'up': self._port_up(egress_dpid, egress_port),
                'capacity_bps': cap,
                'tx_bps': tx_bps,
                'utilization': _clamp01(_ratio(tx_bps, cap)),
                'utilization_mean': _clamp01(_ratio(window['tx_bps']['mean'], cap)),
                'utilization_max': _clamp01(_ratio(window['tx_bps']['max'], cap)),
                'utilization_p95': _clamp01(_ratio(window['tx_bps']['p95'], cap)),
                'wire_loss_ratio': wire_loss,
                'queue_drop_pps': egress['queue_drop_pps'],
                'queue_loss_ratio': egress['queue_loss_ratio'],
                'backlog_bytes': egress['backlog_bytes'],
                'backlog_packets': egress['backlog_packets'],
                'queue_delay_s': queue_delay,
                'queue_delay_mean_s': queue_delay_mean,
                'queue_delay_samples': len(hist),
                'configured_delay_s': configured,
                'configured_loss_ratio': egress['configured_loss_ratio'],
                'est_delay_s': None if configured is None else configured + (queue_delay or 0),
                'errors': (stat.get('tx_errors') or 0) + (stat.get('rx_errors') or 0)
                if stat else None,
            })
            for queue_id, q in sorted(egress['queues'].items()):
                queues.append(dict(q, id='%s#q%d' % (link_id, queue_id),
                                   link=link_id, queue=queue_id))

        for (a, b) in sorted(topo['links']):
            add('trunk', 's%d' % a[0], 's%d' % b[0], a[0], a[1], b)
        for h in hosts:
            dpid, port_no = int(h['switch'][1:]), h['port_no']
            add('access', h['switch'], h['id'], dpid, port_no, None)
        return links, queues

    def _demand(self, topo, hosts, host_by_mac):
        names = [h['id'] for h in hosts]
        index = {h['mac']: i for i, h in enumerate(hosts)}
        matrix = [[0.0] * len(hosts) for _ in hosts]
        per_class = {}
        per_dscp = {}

        for dpid in sorted(self.app.datapaths):
            for flow in self.monitor.get_flow_stats(dpid):
                match = flow.get('match', {})
                if (flow.get('table_id') == pipeline.TABLE_L2 and flow['priority'] == 1):
                    src, dst = match.get('eth_src'), match.get('eth_dst')
                    h = host_by_mac.get(src)
                    if (h and dst in index and 's%d' % dpid == h['switch']
                            and match.get('in_port') == h['port_no']):
                        matrix[index[src]][index[dst]] += flow.get('bps', 0.0)
                elif (flow.get('table_id') == pipeline.TABLE_CLASSIFY and
                        flow['priority'] == pipeline.DSCP_CLASS_PRIORITY):
                    dscp = match.get('ip_dscp')
                    queue_id = pipeline.DSCP_QUEUE_MAP.get(dscp)
                    per_class.setdefault('s%d' % dpid, {q: 0.0 for q in QUEUES})
                    if queue_id is not None:
                        per_class['s%d' % dpid][queue_id] += flow.get('bps', 0.0)
                    if dscp is not None:
                        per_dscp[int(dscp)] = (per_dscp.get(int(dscp), 0.0)
                                               + flow.get('bps', 0.0))

        return {'hosts': names, 'matrix_bps': matrix,
                'total_bps': sum(map(sum, matrix)),
                'class_bps_by_switch': per_class,
                'class_bps_by_dscp': per_dscp}

    def _global(self, now, switches, links, hosts, dp_age, dp_fresh):
        trunk = [l for l in links if l['kind'] == 'trunk']
        utils = [l['utilization'] for l in trunk if l['utilization'] is not None]
        drops = [l['queue_drop_pps'] for l in links if l['queue_drop_pps'] is not None]
        ages = [s['openflow_age_s'] for s in switches if s['openflow_age_s'] is not None]
        datapath = (self.dataplane.snapshot or {}).get('datapath', {}) if dp_fresh else {}
        last = self.monitor.last_topology_change
        loop = self.app.loop_guard.stats() if getattr(self.app, 'loop_guard', None) else {}
        arp = (self.app.arp_proxy.stats()
               if getattr(self.app, 'arp_proxy', None) else {})
        return {
            'switches_connected': len(switches),
            'hosts_known': len(hosts),
            'trunk_links_up': sum(1 for l in trunk if l['up']),
            'trunk_links_total': len(trunk),
            'max_utilization': max(utils) if utils else None,
            'mean_utilization': sum(utils) / len(utils) if utils else None,
            'congested_links': sum(1 for u in utils if u > CONGESTED),
            'total_queue_drop_pps': sum(drops) if drops else None,
            'total_backlog_bytes': sum(l['backlog_bytes'] for l in links
                                       if l['backlog_bytes'] is not None) if dp_fresh else None,
            'topology_changes': self.monitor.topology_changes,
            'seconds_since_topology_change': None if last is None else now - last,
            'datapath_lookups_lost': datapath.get('lookups_lost'),
            'datapath_lookups_missed': datapath.get('lookups_missed'),
            'datapath_flows': datapath.get('flows'),
            'openflow_max_age_s': max(ages) if ages else None,
            'dataplane_age_s': dp_age,
            'flood_tree_settled': loop.get('settled'),
            'hosts_from_inventory': sum(1 for h in hosts
                                        if h.get('ip_source') == 'inventory'),
            'hosts_unresolved': sum(1 for h in hosts if h.get('ip_source') is None),
            'arp_proxy_known_hosts': arp.get('known_hosts'),
            'arp_proxy_answered': arp.get('answered'),
            'arp_proxy_forwarded': arp.get('forwarded'),
        }

    SWITCH_FEATURES = ('flows', 'flows_classify', 'flows_route', 'flows_l2', 'route_rules',
                       'packet_in_rate', 'flow_mod_rate', 'echo_rtt_s',
                       'ports_up', 'ports_total')
    HOST_FEATURES = ('tx_bps', 'rx_bps', 'tx_bps_mean', 'rx_bps_mean')
    LINK_FEATURES = ('up', 'capacity_bps', 'tx_bps', 'utilization', 'utilization_mean',
                     'utilization_max', 'utilization_p95', 'wire_loss_ratio',
                     'queue_drop_pps', 'queue_loss_ratio', 'backlog_bytes',
                     'backlog_packets', 'queue_delay_s', 'queue_delay_mean_s', 'configured_delay_s',
                     'configured_loss_ratio', 'est_delay_s', 'errors')
    QUEUE_FEATURES = ('min_bps', 'max_bps', 'tx_bps', 'share_of_capacity', 'backlog_bytes',
                      'backlog_packets', 'drop_pps', 'loss_ratio', 'queue_delay_s',
                      'openflow_tx_bps')
    GLOBAL_FEATURES = ('switches_connected', 'hosts_known', 'trunk_links_up',
                       'trunk_links_total', 'max_utilization', 'mean_utilization',
                       'congested_links', 'total_queue_drop_pps', 'total_backlog_bytes',
                       'topology_changes', 'datapath_lookups_lost')

    def _vector(self, state):
        names, values, mask = [], [], []

        def add(name, value, fresh=True):
            names.append(name)
            ok = fresh and value is not None
            values.append(float(value) if ok else 0.0)
            mask.append(1 if ok else 0)

        for s in state['nodes']['switches']:
            for f in self.SWITCH_FEATURES:
                add('switch[%s].%s' % (s['id'], f), s[f], s['fresh'])
        for h in state['nodes']['hosts']:
            for f in self.HOST_FEATURES:
                add('host[%s].%s' % (h['id'], f), h[f])
        for l in state['links']:
            for f in self.LINK_FEATURES:
                add('link[%s].%s' % (l['id'], f), l.get(f))
        for q in state['queues']:
            for f in self.QUEUE_FEATURES:
                add('queue[%s].%s' % (q['id'], f), q[f])
        hosts = state['demand']['hosts']
        for i, src in enumerate(hosts):
            for j, dst in enumerate(hosts):
                add('demand[%s->%s].bps' % (src, dst), state['demand']['matrix_bps'][i][j])
        for f in self.GLOBAL_FEATURES:
            add('global.%s' % f, state['global'][f])
        return {'names': names, 'values': values, 'mask': mask, 'size': len(names)}

    def prometheus_text(self):
        state = self.build_state()
        samples = {}

        def put(metric, labels, value):
            if value is None or isinstance(value, str):
                return
            samples.setdefault(metric, []).append((labels, float(value)))

        for s in state['nodes']['switches']:
            for f in self.SWITCH_FEATURES:
                put('sdn_switch_' + f, {'switch': s['id']}, s[f])
        for h in state['nodes']['hosts']:
            for f in self.HOST_FEATURES:
                put('sdn_host_' + f, {'host': h['id']}, h[f])
        for l in state['links']:
            for f in self.LINK_FEATURES:
                put('sdn_link_' + f, {'link': l['id'], 'src': l['src'], 'dst': l['dst'],
                                      'kind': l['kind']}, l.get(f))
        for q in state['queues']:
            for f in self.QUEUE_FEATURES:
                put('sdn_queue_' + f, {'link': q['link'], 'queue': str(q['queue'])}, q[f])
        hosts = state['demand']['hosts']
        for i, src in enumerate(hosts):
            for j, dst in enumerate(hosts):
                put('sdn_demand_bps', {'src': src, 'dst': dst},
                    state['demand']['matrix_bps'][i][j])
        for switch, classes in state['demand']['class_bps_by_switch'].items():
            for queue_id, bps in classes.items():
                put('sdn_class_bps', {'switch': switch, 'queue': str(queue_id)}, bps)
        for f in self.GLOBAL_FEATURES:
            put('sdn_global_' + f, {}, state['global'][f])
        put('sdn_dataplane_age_seconds', {}, state['sources']['dataplane_age_s'])

        lines = []
        for metric in sorted(samples):
            lines.append('# TYPE %s gauge' % metric)
            for labels, value in samples[metric]:
                label = ','.join('%s="%s"' % (k, str(v).replace('"', '\\"'))
                                 for k, v in sorted(labels.items()))
                lines.append('%s{%s} %r' % (metric, label, value) if label
                             else '%s %r' % (metric, value))
        return '\n'.join(lines) + '\n'
