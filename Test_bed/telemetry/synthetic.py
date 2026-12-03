"""Offline stand-in for /sdn/state/vector, in the same names and order.

Builds a bidirectional ring of n switches. pattern='wave' gives smoothly
varying utilisation; pattern='step' sets every non-clock value to the step
counter, which makes it obvious which snapshot the agent was shown.
"""

import math
import time


class SyntheticSource(object):

    def __init__(self, switches=4, pattern='wave', start=None, step_seconds=5.0):
        if pattern not in ('wave', 'step'):
            raise ValueError("pattern must be 'wave' or 'step'")
        self.switches = ['s%d' % i for i in range(1, switches + 1)]
        self.links = sorted(
            {'%s->%s' % (a, b) for i, a in enumerate(self.switches)
             for b in (self.switches[(i + 1) % switches], self.switches[i - 1]) if a != b})
        self.pattern = pattern
        self.step = 0
        self.start = time.time() if start is None else start
        self.step_seconds = step_seconds

    def _util(self, link):
        return 0.5 + 0.4 * math.sin(self.step / 6.0 + (sum(map(ord, link)) % 97) / 15.0)

    def __call__(self):
        names, values = [], []

        def add(name, value):
            names.append(name)
            values.append(float(self.step) if self.pattern == 'step' else value)

        util = {l: self._util(l) for l in self.links}
        for l in self.links:
            add('f1.capacity_rate[%s]' % l, 1.0)
        for l in self.links:
            add('f2.throughput_rate[%s]' % l, util[l])
        for l in self.links:
            add('f3.delay_s[%s]' % l, 0.005 + 0.02 * util[l] ** 4)
        for l in self.links:
            add('f4.status[%s]' % l, 1.0)
        for l in self.links:
            add('f5.trust[%s]' % l, 0.95)
        for s in self.switches:
            out = [util[l] for l in self.links if l.startswith(s + '->')]
            add('f6.up_throughput[%s]' % s, sum(out) / len(out))
        for s in self.switches:
            inc = [util[l] for l in self.links if l.endswith('->' + s)]
            add('f7.down_throughput[%s]' % s, sum(inc) / len(inc))
        for l in self.links:
            src = l.split('->')[0]
            total = sum(util[o] for o in self.links if o.startswith(src + '->'))
            add('f8.switch_contribution[%s]' % l, util[l] / total)
        for i in range(7):
            names.append('f9.day_of_week[%d]' % i)
            values.append(1.0 if i == 0 else 0.0)
        for i in range(4):
            names.append('f10.part_of_day[%d]' % i)
            values.append(1.0 if i == 0 else 0.0)
        add('global.max_utilization', max(util.values()))
        add('global.congested_links', float(sum(u > 0.8 for u in util.values())))
        add('global.datapath_lookups_lost', 0.0)

        snapshot = {'timestamp': self.start + self.step * self.step_seconds,
                    'sources': {'synthetic': True},
                    'vector': {'names': names, 'values': values,
                               'mask': [1] * len(values), 'size': len(values)}}
        self.step += 1
        return snapshot
