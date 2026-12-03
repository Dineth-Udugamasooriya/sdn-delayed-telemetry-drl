"""Answers ARP from the controller so broadcasts never enter the fabric.

ARP is the dominant broadcast source here: the topology scripts end with
net.ping across every host pair (110 pairs on the fat tree), and the blackbox
exporters later probe every host from every host. Each of those starts with a
broadcast that, in a looped fabric, is what seeds a storm.

When the controller already knows the target's MAC it replies directly to the
requester with a packet-out, and the request is never forwarded at all. An
unknown target still falls back to flooding, which LoopGuard keeps on the
spanning tree, so this is a reduction in broadcast volume layered on top of
the loop fix rather than a replacement for it.

The IP->MAC table is learned from the ARP traffic itself, so it needs no
configuration and cannot disagree with the topology files.
"""

from ryu.lib.packet import arp
from ryu.lib.packet import ethernet
from ryu.lib.packet import ether_types
from ryu.lib.packet import packet

class ArpProxy(object):

    def __init__(self, logger):
        self.logger = logger
        self.table = {}        # ip -> mac
        self.answered = 0
        self.forwarded = 0

    def learn(self, arp_pkt):
        """Record the sender of any ARP packet; requests advertise too."""
        ip, mac = arp_pkt.src_ip, arp_pkt.src_mac
        if not ip or ip == '0.0.0.0' or not mac:
            return
        if self.table.get(ip) != mac:
            self.table[ip] = mac

    def handle(self, datapath, in_port, eth_pkt, arp_pkt):
        """Reply on the controller's behalf. True means fully handled."""
        self.learn(arp_pkt)

        if arp_pkt.opcode != arp.ARP_REQUEST:
            return False                      # replies are unicast; let them flow
        target_mac = self.table.get(arp_pkt.dst_ip)
        if target_mac is None:
            self.forwarded += 1
            return False                      # unknown: fall back to tree flood
        if target_mac == arp_pkt.src_mac:
            return False                      # host asking about itself

        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser

        reply = packet.Packet()
        reply.add_protocol(ethernet.ethernet(
            ethertype=ether_types.ETH_TYPE_ARP,
            dst=eth_pkt.src, src=target_mac))
        reply.add_protocol(arp.arp(
            opcode=arp.ARP_REPLY,
            src_mac=target_mac, src_ip=arp_pkt.dst_ip,
            dst_mac=arp_pkt.src_mac, dst_ip=arp_pkt.src_ip))
        reply.serialize()

        datapath.send_msg(parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=ofproto.OFP_NO_BUFFER,
            in_port=ofproto.OFPP_CONTROLLER,
            actions=[parser.OFPActionOutput(in_port)],
            data=reply.data))
        self.answered += 1
        return True

    def by_mac(self):
        """mac -> ip, inverted from what ARP traffic has advertised.

        This is an in-band address source: every entry was learned from a
        packet the controller saw, so it works on a fabric where there is no
        container runtime to ask. Host tracking loses a host once it stops
        sending, but an ARP binding persists, which is what makes this a
        useful fallback rather than a duplicate.
        """
        out = {}
        for ip, mac in self.table.items():
            out.setdefault(mac, ip)
        return out

    def stats(self):
        return {'known_hosts': len(self.table), 'answered': self.answered,
                'forwarded': self.forwarded}
