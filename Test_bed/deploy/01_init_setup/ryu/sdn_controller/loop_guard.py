"""Keeps flooded traffic on a loop-free subset of the fabric.

Ethernet has no TTL, so a broadcast that enters a cycle never dies, and every
switch with more than one onward port multiplies it. The spine-leaf topology
has 2 independent cycles and the fat tree has 5, with nothing running spanning
tree, so a single ARP was enough to saturate the host kernel's OVS datapath.

This computes a spanning tree over the discovered switch-to-switch links and
only ever floods out tree ports plus edge (host-facing) ports. Learned unicast
is untouched and still uses whatever port it was learned on, so the redundant
links stay usable for real traffic -- which is the part 802.1D STP would take
away by blocking them outright.

Until discovery settles, flooding is suppressed entirely rather than allowed:
an undiscovered link is indistinguishable from an edge port, and flooding to
it is exactly what starts the storm. Hosts retry ARP every second, so the cost
is a brief delay, not lost connectivity.
"""

import time

from ryu.topology import api as topo_api

SETTLE_SECONDS = 3.0

class LoopGuard(object):

    def __init__(self, app, logger):
        self.app = app
        self.logger = logger
        self._tree_ports = {}   # dpid -> set of ports on spanning-tree edges
        self._edge_ports = {}   # dpid -> set of ports with no discovered link
        self._generation = -1   # topology change counter the tree was built for
        self._last_change = 0.0
        self._settled = False

    def topology_changed(self):
        self._last_change = time.time()
        self._settled = False

    def _rebuild(self):
        """Recompute the spanning tree from what topology discovery knows."""
        switches = topo_api.get_all_switch(self.app)
        links = topo_api.get_all_link(self.app)
        if not switches:
            return False

        all_ports, link_ports = {}, {}
        for sw in switches:
            all_ports[sw.dp.id] = {p.port_no for p in sw.ports}
            link_ports[sw.dp.id] = set()

        adjacency = {}
        for link in links:
            a, b = link.src, link.dst
            if a.dpid not in all_ports or b.dpid not in all_ports:
                continue
            link_ports.setdefault(a.dpid, set()).add(a.port_no)
            link_ports.setdefault(b.dpid, set()).add(b.port_no)
            adjacency.setdefault(a.dpid, {})[b.dpid] = a.port_no
            adjacency.setdefault(b.dpid, {})[a.dpid] = b.port_no

        tree = {dpid: set() for dpid in all_ports}
        if adjacency:
            root = min(all_ports)
            visited = {root}
            queue = [root]
            while queue:
                node = queue.pop(0)
                for neighbour, port in sorted(adjacency.get(node, {}).items()):
                    if neighbour in visited:
                        continue          # the edge that would close a cycle
                    visited.add(neighbour)
                    tree[node].add(port)
                    back = adjacency.get(neighbour, {}).get(node)
                    if back is not None:
                        tree[neighbour].add(back)
                    queue.append(neighbour)

        self._tree_ports = tree
        self._edge_ports = {dpid: ports - link_ports.get(dpid, set())
                            for dpid, ports in all_ports.items()}
        blocked = sum(len(link_ports[d]) - len(tree[d]) for d in all_ports)
        self.logger.info(
            'LoopGuard: %d switches, %d links, flooding limited to the '
            'spanning tree (%d link port(s) excluded from floods)',
            len(switches), len(links), blocked)
        return True

    def _ensure_current(self):
        if self._settled:
            return True
        if time.time() - self._last_change < SETTLE_SECONDS:
            return False
        if self._rebuild():
            self._settled = True
        return self._settled

    def flood_ports(self, dpid, in_port):
        """Ports a broadcast may leave by, excluding the one it arrived on.

        An empty list means "do not flood yet" -- discovery has not settled,
        and flooding blind is what causes the storm.
        """
        if not self._ensure_current():
            return []
        ports = self._edge_ports.get(dpid, set()) | self._tree_ports.get(dpid, set())
        return sorted(p for p in ports if p != in_port)

    def stats(self):
        return {
            'settled': self._settled,
            'switches': len(self._tree_ports),
            'tree_ports': {str(d): sorted(p) for d, p in self._tree_ports.items()},
            'edge_ports': {str(d): sorted(p) for d, p in self._edge_ports.items()},
        }
