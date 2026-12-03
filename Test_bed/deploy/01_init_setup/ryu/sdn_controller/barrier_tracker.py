"""Confirms that switches have actually processed the flow rules we sent.

An OpenFlow FlowMod is unacknowledged: datapath.send_msg() only queues bytes on
the socket, so a flow push that "returned successfully" proves nothing about the
switch. OFPBarrierRequest is the standard remedy -- a switch answers it only
after it has finished processing everything sent before it on that connection,
so the reply is the acknowledgement the FlowMod itself never gives.

Waiting happens on ryu.lib.hub primitives rather than threading ones: the REST
handler runs in an eventlet greenthread, and a blocking wait there would stall
the same loop that has to read the replies, deadlocking until the timeout.
"""

import time

from ryu.lib import hub

DEFAULT_TIMEOUT = 2.0

class BarrierTracker(object):

    def __init__(self, logger):
        self.logger = logger
        self._pending = {}  # (dpid, xid) -> {'event', 'sent_at', 'elapsed_ms'}

    def confirm(self, datapaths, timeout=DEFAULT_TIMEOUT):
        """Barrier every datapath and wait. Returns (per_switch_ms, timed_out).

        per_switch_ms maps dpid -> round-trip ms for switches that answered;
        timed_out lists the dpids that did not answer within `timeout`.
        """
        if not datapaths:
            return {}, []

        keys = {}
        for dpid, datapath in list(datapaths.items()):
            try:
                req = datapath.ofproto_parser.OFPBarrierRequest(datapath)
                xid = datapath.set_xid(req)
                key = (dpid, xid)
                self._pending[key] = {'event': hub.Event(), 'sent_at': time.time(),
                                      'elapsed_ms': None}
                keys[dpid] = key
                datapath.send_msg(req)
            except Exception as e:
                self.logger.warning('Barrier to dpid=%016x failed to send: %s', dpid, e)
                self._pending.pop(keys.pop(dpid, None), None)

        deadline = time.time() + timeout
        per_switch_ms, timed_out = {}, []
        for dpid, key in keys.items():
            entry = self._pending.get(key)
            if entry is None:
                continue
            remaining = deadline - time.time()
            if remaining > 0:
                entry['event'].wait(timeout=remaining)
            if entry['elapsed_ms'] is None:
                timed_out.append(dpid)
            else:
                per_switch_ms[dpid] = entry['elapsed_ms']
            del self._pending[key]

        if timed_out:
            self.logger.warning('Barrier timeout after %.1fs from dpid(s): %s',
                                timeout, ', '.join('%016x' % d for d in timed_out))
        return per_switch_ms, timed_out

    def handle_barrier_reply(self, ev):
        key = (ev.msg.datapath.id, ev.msg.xid)
        entry = self._pending.get(key)
        if entry is None:
            return  # not ours, or already timed out and cleaned up
        entry['elapsed_ms'] = (time.time() - entry['sent_at']) * 1000
        entry['event'].set()
