"""The RL-Routing state vector (Chen et al., IEEE TNSE 7(4), 2020).

State is s = [f1..f10] over the switch graph, giving R^(6m+2n+11) for m
directed switch links and n switches:

    f1  link capacity rate        bw(e) / max_bw            per link
    f2  link throughput rate      tx(e) / (bw(e) * dt)      per link
    f3  link delay                                          per link
    f4  link status               1 up, 0 down              per link
    f5  link trust level          beta trust from loss       per link
    f6  upward switch throughput  avg of outgoing f2        per switch
    f7  downward switch thrpt     avg of incoming f2        per switch
    f8  link-to-switch rate       f2(e) / sum of switch's outgoing f2   per link
    f9  day of week               7-wide one-hot
    f10 part of day               4-wide one-hot

Three global scalars are appended after f10 unless extras=0, giving
6m+2n+11+3. See GLOBAL_EXTRAS.

Two notes on provenance, because neither is measured the way the paper does it:

  f3  the paper derives delay from LLDP round trips. Here propagation is the
      netem value the link was configured with, plus the measured queueing
      delay. Exact rather than estimated, but not the same measurement.
  f5  error_t(e) comes from wire_loss_ratio, which is 1 - rx/tx counted across
      the link, falling back to queue loss. The beta discounts eta and zeta are
      our choice; the paper states the form but not the values.
"""

import datetime

TRUST_DISCOUNT_GOOD = 0.9      # eta
TRUST_DISCOUNT_BAD = 0.9       # zeta
PART_OF_DAY_BOUNDS = ((6, 12), (12, 18), (18, 24), (0, 6))

GLOBAL_EXTRAS = ('max_utilization', 'congested_links', 'datapath_lookups_lost')

class RLRoutingState(object):

    def __init__(self):
        self.trust_alpha = {}
        self.trust_beta = {}

    def observe(self, links, fresh_sample):
        """Fold this interval's loss into each link's beta trust.

        Called once per data-plane sample so a fast poller cannot inflate the
        interaction count.
        """
        if not fresh_sample:
            return
        for link in links:
            error = link.get('wire_loss_ratio')
            if error is None:
                error = link.get('queue_loss_ratio')
            if error is None:
                continue
            outcome = 1.0 - min(max(float(error), 0.0), 1.0)
            link_id = link['id']
            self.trust_alpha[link_id] = (TRUST_DISCOUNT_GOOD
                                         * self.trust_alpha.get(link_id, 0.0) + outcome)
            self.trust_beta[link_id] = (TRUST_DISCOUNT_BAD
                                        * self.trust_beta.get(link_id, 0.0)
                                        + (1.0 - outcome))

    def trust(self, link_id):
        alpha = self.trust_alpha.get(link_id)
        beta = self.trust_beta.get(link_id)
        if alpha is None or beta is None:
            return 0.5, False          # neutral until the link has interacted
        return (alpha + 1.0) / (alpha + beta + 2.0), True

    def build(self, state, include_extras=True):
        links = [l for l in state.get('links', []) if l.get('kind') == 'trunk']
        links.sort(key=lambda l: l['id'])
        switches = sorted(s['id'] for s in state['nodes']['switches'])
        fresh_of = {s['id']: s.get('fresh', False) for s in state['nodes']['switches']}

        capacities = [l['capacity_bps'] for l in links if l.get('capacity_bps')]
        max_capacity = max(capacities) if capacities else None

        throughput = {l['id']: l.get('utilization') for l in links}
        outgoing, incoming = {}, {}
        for link in links:
            outgoing.setdefault(link['src'], []).append(link['id'])
            incoming.setdefault(link['dst'], []).append(link['id'])

        names, values, mask = [], [], []

        def add(name, value):
            names.append(name)
            present = value is not None
            values.append(float(value) if present else 0.0)
            mask.append(1 if present else 0)

        for link in links:
            add('f1.capacity_rate[%s]' % link['id'],
                None if not (max_capacity and link.get('capacity_bps'))
                else link['capacity_bps'] / max_capacity)
        for link in links:
            add('f2.throughput_rate[%s]' % link['id'], throughput[link['id']])
        for link in links:
            add('f3.delay_s[%s]' % link['id'], link.get('est_delay_s'))
        for link in links:
            add('f4.status[%s]' % link['id'],
                None if link.get('up') is None else (1.0 if link['up'] else 0.0))
        for link in links:
            level, seen = self.trust(link['id'])
            names.append('f5.trust[%s]' % link['id'])
            values.append(level)
            mask.append(1 if seen else 0)

        for switch in switches:
            rates = [throughput[i] for i in outgoing.get(switch, [])
                     if throughput[i] is not None]
            add('f6.up_throughput[%s]' % switch,
                sum(rates) / len(rates) if rates else None)
        for switch in switches:
            rates = [throughput[i] for i in incoming.get(switch, [])
                     if throughput[i] is not None]
            add('f7.down_throughput[%s]' % switch,
                sum(rates) / len(rates) if rates else None)

        for link in links:
            siblings = [throughput[i] for i in outgoing.get(link['src'], [])
                        if throughput[i] is not None]
            total = sum(siblings)
            own = throughput[link['id']]
            add('f8.switch_contribution[%s]' % link['id'],
                None if own is None or not total else own / total)

        now = datetime.datetime.now()
        for index in range(7):
            add('f9.day_of_week[%d]' % index, 1.0 if now.weekday() == index else 0.0)
        for index, (start, end) in enumerate(PART_OF_DAY_BOUNDS):
            inside = start <= now.hour < end
            add('f10.part_of_day[%d]' % index, 1.0 if inside else 0.0)

        paper_size = len(values)

        if include_extras:
            for metric in GLOBAL_EXTRAS:
                add('global.%s' % metric, state['global'].get(metric))

        return {'names': names, 'values': values, 'mask': mask,
                'size': len(values), 'paper_size': paper_size,
                'dims': {'links': len(links), 'switches': len(switches),
                         'formula': '6m+2n+11', 'm': len(links), 'n': len(switches)},
                'stale_switches': [s for s in switches if not fresh_of.get(s)]}
