"""Discrete action space for the agent: an int picks a candidate path for one host pair.

    space = RouteActionSpace(SDNClient(), k=4)       # every host pair, 4 paths each
    space.n                                          # num_actions for the Q-network
    space.apply(7)                                   # pair 7 // 4, path 7 % 4

Action a (with noop=False) means pair a // k on candidate path a % k. A pair with
fewer than k distinct paths repeats its last one, so n stays len(pairs) * k for a
topology; valid_mask() marks the repeats if the agent should mask them out. With
noop=True, action 0 changes nothing and the rest shift up by one.
"""


class RouteActionSpace(object):

    def __init__(self, client, pairs=None, k=4, bidirectional=True, noop=False):
        self.client = client
        self.k = int(k)
        self.bidirectional = bidirectional
        self.noop = noop
        self._pairs = pairs
        self.current = {}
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
        path = self.path(pair, index)
        if self.current.get((src, dst)) == path:
            return {'action': int(action), 'skipped': True, 'summary': self.describe(action)}
        result = self.client.route(src, dst, path, bidirectional=self.bidirectional)
        self.current[(src, dst)] = path
        return dict(result, action=int(action), skipped=False)

    def reset(self):
        """Forget the chosen paths; call together with SDNClient.reset()."""
        self.current = {}
