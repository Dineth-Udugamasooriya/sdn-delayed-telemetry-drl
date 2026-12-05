"""Pushes raw OpenFlow rules given in Ryu's ofctl JSON dialect.

The dialect is the one ryu.app.ofctl_rest accepts, because ryu.lib.ofctl_v1_3
already translates it (match fields, actions, GOTO_TABLE, SET_QUEUE).

A rule without table_id goes to the route table, so a routing rule sees
traffic after the DSCP queue classification and before L2 learning.

Every rule is tagged with the raw agent cookie (the caller's cookie, if any,
goes in the low bits), so /sdn/reset removes it and a delete only ever touches
raw agent rules, never the base pipeline or typed actions.
"""

from ryu.lib import ofctl_v1_3

from . import pipeline

class FlowManager(object):

    def __init__(self, logger):
        self.logger = logger

    @staticmethod
    def _targets(datapaths, dpid):
        if dpid is None:
            return dict(datapaths)
        dp = datapaths.get(int(dpid))
        return {int(dpid): dp} if dp else {}

    def push(self, datapaths, flow, delete=False):
        """Install (or delete) one rule on one switch or on all of them.

        Returns (targets_dict, error). The caller barriers the targets to find
        out when the switches have actually applied it.
        """
        dpid = flow.get('dpid')
        targets = self._targets(datapaths, dpid)
        if not targets:
            return {}, ('No such switch: %s' % dpid if dpid is not None
                        else 'No switches connected')

        spec = {k: v for k, v in flow.items() if k not in ('dpid', 'flow_id')}
        for dp in targets.values():
            ofproto = dp.ofproto
            if delete:
                cmd = ofproto.OFPFC_DELETE
                spec.setdefault('out_port', ofproto.OFPP_ANY)
                spec.setdefault('out_group', ofproto.OFPG_ANY)
                spec.setdefault('table_id', ofproto.OFPTT_ALL)
                if 'cookie' in flow:
                    spec['cookie'] = pipeline.raw_cookie(flow['cookie'])
                    spec['cookie_mask'] = pipeline.COOKIE_FULL_MASK
                else:
                    spec['cookie'] = pipeline.COOKIE_TAG | pipeline.COOKIE_KIND_RAW
                    spec['cookie_mask'] = pipeline.COOKIE_FULL_MASK ^ pipeline.COOKIE_ID_MASK
            else:
                cmd = ofproto.OFPFC_ADD
                spec.setdefault('table_id', pipeline.TABLE_ROUTE)
                spec['cookie'] = pipeline.raw_cookie(flow.get('cookie', 0))
            try:
                ofctl_v1_3.mod_flow_entry(dp, spec, cmd)
            except Exception as e:
                return {}, 'Invalid flow rule for dpid=%016x: %s' % (dp.id, e)
        return targets, None
