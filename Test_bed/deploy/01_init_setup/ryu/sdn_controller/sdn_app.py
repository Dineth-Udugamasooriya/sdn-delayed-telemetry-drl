import os
import time

from ryu.app import simple_switch_13
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER
from ryu.controller.handler import DEAD_DISPATCHER
from ryu.controller.handler import set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.ofproto import ether
from ryu.app.wsgi import WSGIApplication
from ryu.lib.packet import arp
from ryu.lib.packet import ethernet
from ryu.lib.packet import ether_types
from ryu.lib.packet import lldp
from ryu.lib.packet import packet
from ryu.topology import event as topo_event

from .monitor_manager import MonitorManager
from .topology_manager import TopologyManager
from .dataplane_client import DataplaneClient
from .barrier_tracker import BarrierTracker
from .flow_manager import FlowManager
from .action_manager import ActionManager
from .loop_guard import LoopGuard
from .arp_proxy import ArpProxy
from .state_manager import StateManager
from .rest_controller import SDNRestController
from . import pipeline
from . import sdn_instance_name

LOOP_PREVENTION = os.getenv('SDN_LOOP_PREVENTION', 'controller').lower()
ARP_PROXY = os.getenv('SDN_ARP_PROXY', '1').lower() in ('1', 'true', 'yes')

class SDNController(simple_switch_13.SimpleSwitch13):
    """L2 learning switch with a route table in front of it.

    Pipeline: table 0 classifies (LLDP, ARP, DSCP -> egress queue), table 1
    holds routing rules (/sdn/actions, /sdn/flows), and anything they do not
    match falls through to table 2, the learned L2 forwarding.
    """

    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]
    _CONTEXTS = {'wsgi': WSGIApplication}

    def __init__(self, *args, **kwargs):
        super(SDNController, self).__init__(*args, **kwargs)
        self.datapaths = {}
        self.monitor_manager = MonitorManager(self.logger)
        self.barrier_tracker = BarrierTracker(self.logger)
        self.flow_manager = FlowManager(self.logger)
        self.action_manager = ActionManager(self, self.logger)
        self.loop_guard = LoopGuard(self, self.logger)
        self.arp_proxy = ArpProxy(self.logger) if ARP_PROXY else None
        self.dataplane_client = DataplaneClient(self.datapaths, self.logger)
        self.topology_manager = TopologyManager(
            self, self.monitor_manager, self.logger, self.dataplane_client)
        self.state_manager = StateManager(
            self, self.monitor_manager, self.topology_manager, self.dataplane_client)

        wsgi = kwargs['wsgi']
        wsgi.register(SDNRestController, {sdn_instance_name: self})

        self.monitor_manager.start(self.datapaths)
        self.dataplane_client.start()
        self.logger.info(
            'SDN Controller initialized (loop prevention: %s, ARP proxy: %s)',
            LOOP_PREVENTION, 'on' if ARP_PROXY else 'off')

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser

        datapath.send_msg(parser.OFPFlowMod(
            datapath=datapath, command=ofproto.OFPFC_DELETE,
            table_id=ofproto.OFPTT_ALL, out_port=ofproto.OFPP_ANY,
            out_group=ofproto.OFPG_ANY, match=parser.OFPMatch()))

        super(SDNController, self).switch_features_handler(ev)

        self.datapaths[datapath.id] = datapath

        self._install(datapath, pipeline.TABLE_CLASSIFY, 0xFFFF,
                      parser.OFPMatch(eth_type=ether.ETH_TYPE_LLDP,
                                      eth_dst=lldp.LLDP_MAC_NEAREST_BRIDGE),
                      [parser.OFPInstructionActions(
                          ofproto.OFPIT_APPLY_ACTIONS,
                          [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                                  ofproto.OFPCML_NO_BUFFER)])])

        if LOOP_PREVENTION == 'controller' or ARP_PROXY:
            arp_action = parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                                ofproto.OFPCML_NO_BUFFER)
        else:
            arp_action = parser.OFPActionOutput(ofproto.OFPP_NORMAL)
        self._install(datapath, pipeline.TABLE_CLASSIFY, 65534,
                      parser.OFPMatch(eth_type=ether.ETH_TYPE_ARP),
                      [parser.OFPInstructionActions(
                          ofproto.OFPIT_APPLY_ACTIONS, [arp_action])])

        for dscp, queue_id in sorted(pipeline.DSCP_QUEUE_MAP.items()):
            self._install(datapath, pipeline.TABLE_CLASSIFY,
                          pipeline.DSCP_CLASS_PRIORITY,
                          parser.OFPMatch(eth_type=ether.ETH_TYPE_IP, ip_dscp=dscp),
                          [parser.OFPInstructionActions(
                              ofproto.OFPIT_APPLY_ACTIONS,
                              [parser.OFPActionSetQueue(queue_id)]),
                           parser.OFPInstructionGotoTable(pipeline.TABLE_ROUTE)])

        self._install(datapath, pipeline.TABLE_CLASSIFY, 0, parser.OFPMatch(),
                      [parser.OFPInstructionGotoTable(pipeline.TABLE_ROUTE)])
        self._install(datapath, pipeline.TABLE_ROUTE, 0, parser.OFPMatch(),
                      [parser.OFPInstructionGotoTable(pipeline.TABLE_L2)])

        self.logger.info('Switch connected: dpid=%016x', datapath.id)

    @staticmethod
    def _install(datapath, table_id, priority, match, instructions):
        datapath.send_msg(datapath.ofproto_parser.OFPFlowMod(
            datapath=datapath, table_id=table_id, priority=priority,
            match=match, instructions=instructions))

    def add_flow(self, datapath, priority, match, actions, buffer_id=None):
        """simple_switch_13's learned flows and table-miss, in the L2 table."""
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        kwargs = {'buffer_id': buffer_id} if buffer_id else {}
        datapath.send_msg(parser.OFPFlowMod(
            datapath=datapath, table_id=pipeline.TABLE_L2,
            priority=priority, match=match, instructions=inst, **kwargs))
        self.monitor_manager.count(datapath.id, 'flow_mod')

    @set_ev_cls(ofp_event.EventOFPStateChange,
                [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def _state_change_handler(self, ev):
        datapath = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            if datapath.id not in self.datapaths:
                self.logger.info('Datapath registered: %016x', datapath.id)
                self.datapaths[datapath.id] = datapath
        elif ev.state == DEAD_DISPATCHER:
            if datapath.id in self.datapaths:
                self.logger.info('Datapath unregistered: %016x', datapath.id)
                del self.datapaths[datapath.id]

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _flow_stats_reply_handler(self, ev):
        self.monitor_manager.handle_flow_stats(ev)

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def _port_stats_reply_handler(self, ev):
        self.monitor_manager.handle_port_stats(ev)

    @set_ev_cls(ofp_event.EventOFPQueueStatsReply, MAIN_DISPATCHER)
    def _queue_stats_reply_handler(self, ev):
        self.monitor_manager.handle_queue_stats(ev)

    @set_ev_cls(ofp_event.EventOFPTableStatsReply, MAIN_DISPATCHER)
    def _table_stats_reply_handler(self, ev):
        self.monitor_manager.handle_table_stats(ev)

    @set_ev_cls(ofp_event.EventOFPPortDescStatsReply, MAIN_DISPATCHER)
    def _port_desc_reply_handler(self, ev):
        self.monitor_manager.handle_port_desc(ev)

    @set_ev_cls(ofp_event.EventOFPEchoReply, MAIN_DISPATCHER)
    def _echo_reply_handler(self, ev):
        self.monitor_manager.handle_echo_reply(ev)

    @set_ev_cls(ofp_event.EventOFPBarrierReply, MAIN_DISPATCHER)
    def _barrier_reply_handler(self, ev):
        self.barrier_tracker.handle_barrier_reply(ev)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _count_packet_in(self, ev):
        self.monitor_manager.count(ev.msg.datapath.id, 'packet_in')

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev):
        """L2 learning, but flooding is constrained and ARP may be answered here.

        Overrides simple_switch_13's handler (same method name, so only this
        one is registered). OFPP_FLOOD is never used in controller mode -- it
        floods every port including the ones that close a cycle.
        """
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match['in_port']

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocols(ethernet.ethernet)[0]
        if eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return

        dst, src = eth.dst, eth.src
        dpid = format(datapath.id, 'd').zfill(16)
        self.mac_to_port.setdefault(dpid, {})
        self.mac_to_port[dpid][src] = in_port

        if self.arp_proxy is not None and eth.ethertype == ether_types.ETH_TYPE_ARP:
            arp_pkt = pkt.get_protocol(arp.arp)
            if arp_pkt is not None and self.arp_proxy.handle(
                    datapath, in_port, eth, arp_pkt):
                return

        out_port = self.mac_to_port[dpid].get(dst)
        if out_port is not None:
            actions = [parser.OFPActionOutput(out_port)]
            match = parser.OFPMatch(in_port=in_port, eth_dst=dst, eth_src=src)
            if msg.buffer_id != ofproto.OFP_NO_BUFFER:
                self.add_flow(datapath, 1, match, actions, msg.buffer_id)
                return
            self.add_flow(datapath, 1, match, actions)
        else:
            ports = (self.loop_guard.flood_ports(datapath.id, in_port)
                     if LOOP_PREVENTION == 'controller'
                     else [ofproto.OFPP_FLOOD])
            if not ports:
                return
            actions = [parser.OFPActionOutput(p) for p in ports]

        data = msg.data if msg.buffer_id == ofproto.OFP_NO_BUFFER else None
        datapath.send_msg(parser.OFPPacketOut(
            datapath=datapath, buffer_id=msg.buffer_id, in_port=in_port,
            actions=actions, data=data))

    @set_ev_cls(ofp_event.EventOFPPortStatus, MAIN_DISPATCHER)
    def _port_status_handler(self, ev):
        self.monitor_manager.count(ev.msg.datapath.id, 'port_status')

    @set_ev_cls([topo_event.EventSwitchEnter, topo_event.EventSwitchLeave,
                 topo_event.EventLinkAdd, topo_event.EventLinkDelete])
    def _topology_change_handler(self, ev):
        self.monitor_manager.topology_changed()
        self.loop_guard.topology_changed()

    def push_flow(self, flow, delete=False):
        """Install or delete one raw flow rule and time it to acknowledgement."""
        t0 = time.time()
        targets, error = self.flow_manager.push(self.datapaths, flow, delete)
        if error:
            return {'error': error}
        timing = self._confirm_installed(t0, targets)
        return {
            'flow_id': flow.get('flow_id'),
            'status': 'deleted' if delete else 'installed',
            'switches': len(targets),
            'timing': timing,
        }

    def _confirm_installed(self, t0, datapaths=None):
        """Block until every switch acknowledges the flow mods just sent.

        build_ms is controller-side only; confirm_ms also covers the barrier
        round trip, so it is the first number that means the switches have it.
        """
        datapaths = self.datapaths if datapaths is None else datapaths
        build_ms = (time.time() - t0) * 1000
        per_switch_ms, timed_out = self.barrier_tracker.confirm(datapaths)
        return {
            'build_ms': round(build_ms, 3),
            'confirm_ms': round((time.time() - t0) * 1000, 3),
            'per_switch_ms': {str(d): round(ms, 3) for d, ms in per_switch_ms.items()},
            'switches': len(datapaths),
            'confirmed': len(per_switch_ms),
            'timed_out': [str(d) for d in timed_out],
        }
