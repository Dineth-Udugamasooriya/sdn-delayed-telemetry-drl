"""Discrete action spaces: an int from the agent becomes routes on the switches.

Two formulations, both built from the controller's /sdn/paths (Yen's k
shortest, shortest first):

  RouteActionSpace(client, k=4)        one host pair per action
      action a -> pair a // k on candidate path a % k; n = len(pairs) * k

  SourceActionSpace(client, 's1', h=8) RL-Routing's one-to-many action
      action i -> the i-th shortest path from the source switch to every
      destination (and back); n = h          (Chen et al. 2020, Eq. 13-14)

Both keep `current`, {(src, dst): path} of what is installed, which the
rewards read, and apply_paths() for policies that pick explicit paths (the
Least Loaded baseline). Re-choosing an installed path sends nothing.
"""


def _orient(entry, source_switch):
    """Turn a /sdn/paths pair so that it starts at source_switch."""
    if entry['src_switch'] == source_switch:
        return entry
    return {'src': entry['dst'], 'dst': entry['src'], 'src_ip': entry.get('dst_ip'),
            'dst_ip': entry.get('src_ip'), 'src_switch': entry['dst_switch'],
            'dst_switch': entry['src_switch'], 'paths': [p[::-1] for p in entry['paths']]}


class _Space(object):

    def __init__(self, client, bidirectional=True):
        self.client = client
        self.bidirectional = bidirectional
        self.current = {}
        self.ips = {}

    def _install(self, src, dst, path):
        if self.current.get((src, dst)) == path:
            return None
        result = self.client.route(src, dst, path, bidirectional=self.bidirectional)
        self.current[(src, dst)] = path
        return result

    def apply_paths(self, mapping):
        """Install explicit paths, {(src, dst): [switches]}, for known pairs."""
        confirm, sent = 0.0, 0
        for (src, dst), path in mapping.items():
            result = self._install(src, dst, list(path))
            if result is not None:
                sent += 1
                confirm += (result.get('timing') or {}).get('confirm_ms') or 0.0
        return {'routes_sent': sent, 'skipped': sent == 0, 'timing': {'confirm_ms': confirm}}

    def reset(self):
        """Forget the installed paths; call together with SDNClient.reset()."""
        self.current = {}

    def endpoints(self):
        return [(src, dst, self.ips.get((src, dst))) for src, dst in self.pairs]


class RouteActionSpace(_Space):

    def __init__(self, client, pairs=None, k=4, bidirectional=True, noop=False):
        super(RouteActionSpace, self).__init__(client, bidirectional)
        self.k = int(k)
        self.noop = noop
        self._pairs = pairs
        self.refresh()

    def refresh(self):
        """Re-read the candidate paths from the controller (after a topology change)."""
        if self._pairs is None:
            catalog = self.client.paths(k=self.k)['pairs']
        else:
            catalog = [self.client.paths(src, dst, self.k) for src, dst in self._pairs]
        catalog = [c for c in catalog if c['paths']]
        if not catalog:
            raise ValueError('no host pair has a path yet (hosts or links not discovered?)')
        self.pairs = [(c['src'], c['dst']) for c in catalog]
        self.paths = [c['paths'] for c in catalog]
        self.ips = {(c['src'], c['dst']): (c.get('src_ip'), c.get('dst_ip')) for c in catalog}
        return self

    @property
    def n(self):
        return len(self.pairs) * self.k + (1 if self.noop else 0)

    def decode(self, action):
        """action -> (pair index, path index), or None for the no-op."""
        a = int(action)
        if not 0 <= a < self.n:
            raise IndexError('action %d out of range [0, %d)' % (a, self.n))
        if self.noop:
            if a == 0:
                return None
            a -= 1
        return a // self.k, a % self.k

    def encode(self, src, dst, path_index=0):
        pair = self.pairs.index((src, dst))
        return pair * self.k + path_index + (1 if self.noop else 0)

    def path(self, pair, index):
        options = self.paths[pair]
        return options[min(index, len(options) - 1)]

    def describe(self, action):
        d = self.decode(action)
        if d is None:
            return 'no-op'
        (src, dst), path = self.pairs[d[0]], self.path(*d)
        return '%s -> %s via %s' % (src, dst, '-'.join(path))

    def valid_mask(self):
        mask = [1] * self.n
        for pair, options in enumerate(self.paths):
            for i in range(len(options), self.k):
                mask[pair * self.k + i + (1 if self.noop else 0)] = 0
        return mask

    def apply(self, action):
        """Install the chosen path. Re-choosing a pair's current path sends nothing."""
        d = self.decode(action)
        if d is None:
            return {'action': int(action), 'skipped': True, 'summary': 'no-op'}
        pair, index = d
        src, dst = self.pairs[pair]
        result = self._install(src, dst, self.path(pair, index))
        if result is None:
            return {'action': int(action), 'skipped': True, 'summary': self.describe(action)}
        return dict(result, action=int(action), skipped=False)


class SourceActionSpace(_Space):
    """RL-Routing's action space for one source switch.

    Action i routes every host on the source switch to every other host on its
    i-th shortest path (both directions). A destination with fewer than i+1
    paths keeps its longest one; valid_mask() is 0 for actions that change no
    destination at all."""

    def __init__(self, client, source, h=8, bidirectional=True):
        super(SourceActionSpace, self).__init__(client, bidirectional)
        self.h = int(h)
        self.source = source
        self.refresh()

    def refresh(self):
        catalog = [c for c in self.client.paths(k=self.h)['pairs'] if c['paths']]
        switch = self.source if str(self.source).startswith('s') else None
        if switch is None:
            hits = [c['src_switch'] if c['src'] == self.source else c['dst_switch']
                    for c in catalog if self.source in (c['src'], c['dst'])]
            if not hits:
                raise ValueError('host %r not found in /sdn/paths' % self.source)
            switch = hits[0]
        entries = [_orient(c, switch) for c in catalog if switch in (c['src_switch'], c['dst_switch'])
                   and c['src_switch'] != c['dst_switch']]
        if not entries:
            raise ValueError('no destinations from %s (hosts or links not discovered?)' % switch)
        entries.sort(key=lambda e: (e['src'], e['dst']))
        self.source_switch = switch
        self.pairs = [(e['src'], e['dst']) for e in entries]
        self.paths = [e['paths'] for e in entries]
        self.ips = {(e['src'], e['dst']): (e.get('src_ip'), e.get('dst_ip')) for e in entries}
        return self

    @property
    def n(self):
        return self.h

    def routes(self, action):
        a = int(action)
        if not 0 <= a < self.h:
            raise IndexError('action %d out of range [0, %d)' % (a, self.h))
        return {pair: options[min(a, len(options) - 1)]
                for pair, options in zip(self.pairs, self.paths)}

    def describe(self, action):
        return 'path #%d from %s to %d destinations' % (int(action) + 1, self.source_switch,
                                                        len(self.pairs))

    def valid_mask(self):
        longest = max(len(options) for options in self.paths)
        return [1 if i < longest else 0 for i in range(self.h)]

    def apply(self, action):
        return dict(self.apply_paths(self.routes(action)), action=int(action))
