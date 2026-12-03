import time

from ryu.topology import api as topo_api

from . import pipeline

LEARNED_FLOW_PRIORITY = 1

def _format_bps(bps):
    for unit, scale in (('Gbit/s', 1e9), ('Mbit/s', 1e6), ('kbit/s', 1e3)):
        if bps >= scale:
            return '%.1f %s' % (bps / scale, unit)
    return '%d bit/s' % bps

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
        switches = topo['switches']

        port_rates = self._port_rates()
        nodes = []
        edges = []

        for switch in switches:
            nodes.append(self._switch_node(switch))

        seen_links = set()
        for a, b in topo['links']:
            key = tuple(sorted((a, b)))
            if key in seen_links:
                continue
            seen_links.add(key)
            edges.append(self._link_edge(key[0], key[1], port_rates))

        attachments = topo['hosts']
        for mac, host in sorted(attachments.items(),
                                key=lambda kv: (kv[1]['name'] or '~', kv[0])):
            dpid, port_no, ipv4 = host['dpid'], host['port_no'], host['ipv4']
            host_id = 'h-' + mac
            nodes.append({
                'id': host_id,
                'title': host['name'] or (ipv4[0] if ipv4 else mac),
                'subTitle': mac,
                'mainStat': ', '.join(ipv4) if ipv4 else 'IP not learned yet',
                'secondaryStat': 'on s%d port %d' % (dpid, port_no),
                'arc__switch': 0,
                'arc__host': 1,
                'detail__type': 'host',
                'detail__mac': mac,
                'detail__attachment': 's%d:%d' % (dpid, port_no),
            })
            tx, rx = port_rates.get((dpid, port_no), (0.0, 0.0))
            edges.append({
                'id': '%s--s%d' % (host_id, dpid),
                'source': 's%d' % dpid,
                'target': host_id,
                'mainStat': _format_bps(tx + rx),
                'secondaryStat': 's%d:%d' % (dpid, port_no),
                'detail__kind': 'access',
                'src_dpid': dpid, 'src_port': port_no,
                'dst_dpid': None, 'dst_port': None,
            })

        return {
            'nodes': nodes,
            'edges': edges,
            'summary': {
                'switches': len(switches),
                'links': len(seen_links),
                'hosts': len(attachments),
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

    def _switch_node(self, switch):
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

        return {
            'id': 's%d' % dpid,
            'title': title,
            'subTitle': 'dpid %016x' % dpid,
            'mainStat': '%d flows' % len(flows),
            'secondaryStat': 'route %d · L2 %d' % (routes, learned),
            'arc__switch': 1,
            'arc__host': 0,
            'detail__type': 'switch',
            'detail__mac': '',
            'detail__attachment': '',
        }

    @staticmethod
    def _link_edge(a, b, port_rates):
        a_tx = port_rates.get(a, (0.0, 0.0))[0]
        b_tx = port_rates.get(b, (0.0, 0.0))[0]
        return {
            'id': 's%d:%d--s%d:%d' % (a[0], a[1], b[0], b[1]),
            'source': 's%d' % a[0],
            'target': 's%d' % b[0],
            'mainStat': _format_bps(a_tx + b_tx),
            'secondaryStat': 's%d:%d ↔ s%d:%d' % (a[0], a[1], b[0], b[1]),
            'detail__kind': 'switch link',
            'src_dpid': a[0], 'src_port': a[1],
            'dst_dpid': b[0], 'dst_port': b[1],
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
