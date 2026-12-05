import time

from ryu.topology import api as topo_api

from . import pipeline

LEARNED_FLOW_PRIORITY = 1

def _format_bps(bps):
    for unit, scale in (('Gbit/s', 1e9), ('Mbit/s', 1e6), ('kbit/s', 1e3)):
        if bps >= scale:
            return '%.1f %s' % (bps / scale, unit)
    return '%d bit/s' % bps

UTIL_MID, UTIL_HIGH = 0.5, 0.8
TIER_RANK = {'host': 0, 'edge': 1, 'switch': 1, 'aggregation': 2, 'core': 3}
NODE_RADIUS = {'core': 44, 'aggregation': 40, 'edge': 36, 'switch': 38, 'host': 26}
ARC_ROLES = ('core', 'aggregation', 'edge', 'switch', 'host')
ACCESS_COLOR = '#8e8e8e'

def _arcs(role):
    return dict(('arc__' + r, 1 if r == role else 0) for r in ARC_ROLES)

def _util(bps, capacity):
    return bps / capacity if capacity else None

def _util_color(util):
    if util is None:
        return '#5794F2'
    if util >= UTIL_HIGH:
        return '#F2495C'
    if util >= UTIL_MID:
        return '#FF9830'
    return '#73BF69'

def _link_row(edge):
    return {'link': edge['detail__ports'], 'kind': edge['detail__kind'],
            'utilization': edge.pop('_util'), 'throughput_bps': edge.pop('_bps'),
            'capacity_bps': edge.pop('_cap')}

def assign_roles(neighbours, hosts_on):
    """dpid -> (role, tier). Tier is the hop distance to the nearest switch
    with hosts: 0 is edge; with depth 1 the rest is core, deeper networks get
    aggregation at 1 and core beyond. Without any hosts every switch is 'switch'."""
    tier = {d: 0 for d in neighbours if hosts_on.get(d)}
    if not tier:
        return {d: ('switch', 0) for d in neighbours}
    frontier = list(tier)
    while frontier:
        nxt = []
        for d in frontier:
            for n in neighbours.get(d, ()):
                if n not in tier:
                    tier[n] = tier[d] + 1
                    nxt.append(n)
        frontier = nxt
    depth = max(tier.values())
    roles = {}
    for d in neighbours:
        t = tier.get(d)
        if t is None:
            roles[d] = ('switch', 0)
        elif t == 0:
            roles[d] = ('edge', 0)
        elif depth >= 2 and t == 1:
            roles[d] = ('aggregation', 1)
        else:
            roles[d] = ('core', t)
    return roles

def _is_unicast(mac):
    return not int(mac.split(':')[0], 16) & 1

class TopologyManager(object):
    """Builds a Grafana Node Graph view (nodes + edges) of the network.

    Switches and links come from Ryu's topology discovery (LLDP). Hosts come
    from Ryu's host tracking, which only sees hosts that send a packet-in.
    Learned flows never expire in this app, so after a controller restart the
    existing host pairs never packet-in again. Hosts are therefore also
    derived from the learned flows' source MACs on non-link ports.
    """

    def __init__(self, app, monitor_manager, logger, dataplane=None):
        self.app = app
        self.monitor_manager = monitor_manager
        self.logger = logger
        self.dataplane = dataplane

    def discover(self):
        """Switches, directed links and attached hosts as currently known.

        links: list of ((src dpid, port), (dst dpid, port)), one per direction.
        hosts: mac -> {'dpid', 'port_no', 'ipv4': [...], 'name'}; names and
        missing IPs come from the data-plane exporter's host inventory.
        """
        switches = topo_api.get_all_switch(self.app)
        links = []
        link_ports = set()
        for link in topo_api.get_all_link(self.app):
            a = (link.src.dpid, link.src.port_no)
            b = (link.dst.dpid, link.dst.port_no)
            links.append((a, b))
            link_ports.update((a, b))

        arp = (self.app.arp_proxy.by_mac()
               if getattr(self.app, 'arp_proxy', None) else {})
        inventory = self.dataplane.hosts_by_mac() if self.dataplane else {}
        hosts = {}
        attachments = self._host_attachments(topo_api.get_all_host(self.app), link_ports)
        for mac, (dpid, port_no, ipv4) in attachments.items():
            name, inventory_ip = inventory.get(mac, (None, None))
            source = 'host-tracking' if ipv4 else None
            if not ipv4 and arp.get(mac):
                ipv4, source = [arp[mac]], 'arp'
            if not ipv4 and inventory_ip:
                ipv4, source = [inventory_ip], 'inventory'
            hosts[mac] = {'dpid': dpid, 'port_no': port_no, 'ipv4': ipv4,
                          'name': name, 'ip_source': source}
        return {'switches': switches, 'links': links,
                'link_ports': link_ports, 'hosts': hosts}

    def build_graph(self):
        topo = self.discover()
        switches = {sw.dp.id: sw for sw in topo['switches']}
        hosts = topo['hosts']
        port_rates = self._port_rates()

        pairs = sorted({tuple(sorted((a, b))) for a, b in topo['links']})
        neighbours = {dpid: set() for dpid in switches}
        for a, b in pairs:
            neighbours.setdefault(a[0], set()).add(b[0])
            neighbours.setdefault(b[0], set()).add(a[0])
        hosts_on = {}
        for host in hosts.values():
            hosts_on[host['dpid']] = hosts_on.get(host['dpid'], 0) + 1
        roles = assign_roles(neighbours, hosts_on)

        nodes = [self._switch_node(sw, roles[dpid], hosts_on.get(dpid, 0), port_rates)
                 for dpid, sw in sorted(switches.items())]
        edges, links = [], []
        for a, b in pairs:
            if TIER_RANK[roles.get(b[0], ('switch', 0))[0]] > \
                    TIER_RANK[roles.get(a[0], ('switch', 0))[0]]:
                a, b = b, a
            edge = self._link_edge(a, b, port_rates)
            edges.append(edge)
            links.append(_link_row(edge))

        for mac, host in sorted(hosts.items(), key=lambda kv: (kv[1]['name'] or '~', kv[0])):
            node, edge = self._host(mac, host, port_rates)
            nodes.append(node)
            edges.append(edge)
            links.append(_link_row(edge))

        utils = [l['utilization'] for l in links
                 if l['kind'] == 'switch link' and l['utilization'] is not None]
        return {
            'nodes': nodes,
            'edges': edges,
            'links': sorted(links, key=lambda l: -(l['utilization'] or 0)),
            'summary': {
                'switches': len(switches),
                'links': len(pairs),
                'hosts': len(hosts),
                'max_utilization': max(utils) if utils else None,
                'congested_links': sum(1 for u in utils if u >= UTIL_HIGH),
                'generated_at': time.time(),
            },
        }

    def _port_rates(self):
        rates = {}
        for dpid in list(self.app.datapaths):
            for stat in self.monitor_manager.get_port_stats(dpid):
                rates[(dpid, stat['port_no'])] = (
                    stat.get('tx_bps', 0.0), stat.get('rx_bps', 0.0))
        return rates

    def _capacity(self, dpid, port_no):
        if not self.dataplane:
            return None
        desc = self.monitor_manager.get_port_desc(dpid).get(port_no)
        name = desc['name'] if desc else 's%d-eth%d' % (dpid, port_no)
        port = self.dataplane.port(name) or {}
        return port.get('capacity_bps')

    def _switch_node(self, switch, role, n_hosts, port_rates):
        dpid = switch.dp.id
        title = 's%d' % dpid
        for port in switch.ports:
            name = port.name.decode() if isinstance(port.name, bytes) else port.name
            if '-' in name:
                title = name.split('-')[0]
                break

        flows = self.monitor_manager.get_flow_stats(dpid)
        routes = sum(1 for f in flows if f.get('table_id') == pipeline.TABLE_ROUTE
                     and f.get('priority', 0) > 0)
        learned = sum(1 for f in flows if f.get('table_id') == pipeline.TABLE_L2
                      and f.get('priority') == LEARNED_FLOW_PRIORITY)
        tx = sum(r[0] for (d, _), r in port_rates.items() if d == dpid)

        node = {
            'id': 's%d' % dpid,
            'title': title,
            'subTitle': role[0] + (' · %d host%s' % (n_hosts, 's' * (n_hosts > 1)) if n_hosts else ''),
            'mainStat': _format_bps(tx),
            'secondaryStat': 'R %d · L2 %d' % (routes, learned),
            'nodeRadius': NODE_RADIUS[role[0]],
            'detail__type': 'switch',
            'detail__role': role[0],
            'detail__dpid': '%016x' % dpid,
            'detail__flows': len(flows),
            'detail__route_rules': routes,
            'detail__l2_flows': learned,
            'detail__attachment': '',
        }
        node.update(_arcs(role[0]))
        return node

    def _host(self, mac, host, port_rates):
        dpid, port_no, ipv4 = host['dpid'], host['port_no'], host['ipv4']
        host_id = 'h-' + mac
        name = host['name'] or ''
        name = name[3:] if name.startswith('mn.') else name
        node = {
            'id': host_id,
            'title': name or (ipv4[0] if ipv4 else mac[-8:]),
            'subTitle': ', '.join(ipv4) if ipv4 else 'IP not learned',
            'mainStat': _format_bps(sum(port_rates.get((dpid, port_no), (0.0, 0.0)))),
            'secondaryStat': 's%d:%d' % (dpid, port_no),
            'nodeRadius': NODE_RADIUS['host'],
            'detail__type': 'host',
            'detail__role': 'host',
            'detail__mac': mac,
            'detail__attachment': 's%d:%d' % (dpid, port_no),
        }
        node.update(_arcs('host'))
        tx, rx = port_rates.get((dpid, port_no), (0.0, 0.0))
        cap = self._capacity(dpid, port_no)
        util = _util(max(tx, rx), cap)
        edge = {
            'id': '%s--s%d' % (host_id, dpid),
            'source': 's%d' % dpid,
            'target': host_id,
            'mainStat': _format_bps(tx + rx),
            'secondaryStat': '' if util is None else '%.0f%%' % (100 * util),
            'color': ACCESS_COLOR,
            'thickness': 1,
            'strokeDasharray': '4 3',
            'detail__kind': 'access',
            'detail__ports': 's%d:%d ↔ %s' % (dpid, port_no, node['title']),
            'detail__throughput': _format_bps(tx + rx),
            'detail__capacity': _format_bps(cap) if cap else 'unknown',
            '_util': util, '_bps': tx + rx, '_cap': cap,
        }
        return node, edge

    def _link_edge(self, a, b, port_rates):
        a_tx = port_rates.get(a, (0.0, 0.0))[0]
        b_tx = port_rates.get(b, (0.0, 0.0))[0]
        cap_a, cap_b = self._capacity(*a), self._capacity(*b)
        utils = [u for u in (_util(a_tx, cap_a), _util(b_tx, cap_b)) if u is not None]
        util = max(utils) if utils else None
        cap = cap_a or cap_b
        return {
            'id': 's%d:%d--s%d:%d' % (a[0], a[1], b[0], b[1]),
            'source': 's%d' % a[0],
            'target': 's%d' % b[0],
            'mainStat': _format_bps(a_tx + b_tx) if util is None else '%.0f%%' % (100 * util),
            'secondaryStat': _format_bps(a_tx + b_tx) if util is not None else '',
            'color': _util_color(util),
            'thickness': 2 if util is None else 2 + round(6 * min(util, 1.0)),
            'highlighted': util is not None and util >= UTIL_HIGH,
            'detail__kind': 'switch link',
            'detail__ports': 's%d:%d ↔ s%d:%d' % (a[0], a[1], b[0], b[1]),
            'detail__throughput': '%s → / %s ←' % (_format_bps(a_tx), _format_bps(b_tx)),
            'detail__capacity': _format_bps(cap) if cap else 'unknown',
            '_util': util, '_bps': a_tx + b_tx, '_cap': cap,
        }

    def _host_attachments(self, hosts, link_ports):
        """mac -> (dpid, port_no, [ipv4]) for every host on a non-link port."""
        attachments = {}
        for host in hosts:
            key = (host.port.dpid, host.port.port_no)
            if key not in link_ports:
                attachments[host.mac] = (key[0], key[1], list(host.ipv4))

        for dpid in list(self.app.datapaths):
            for flow in self.monitor_manager.get_flow_stats(dpid):
                if (flow.get('table_id') != pipeline.TABLE_L2 or
                        flow.get('priority') != LEARNED_FLOW_PRIORITY):
                    continue
                match = flow.get('match', {})
                mac = match.get('eth_src')
                in_port = match.get('in_port')
                if (mac is None or in_port is None or not _is_unicast(mac)
                        or (dpid, in_port) in link_ports or mac in attachments):
                    continue
                attachments[mac] = (dpid, in_port, [])
        return attachments
