"""Telemetry delay models, in agent steps.

A delay of k means the agent sees the snapshot taken k steps ago.
"""


class Delay(object):
    max_steps = 0

    def sample(self, rng):
        raise NotImplementedError


class Constant(Delay):

    def __init__(self, steps=0):
        self.steps = self.max_steps = _non_negative(steps)

    def sample(self, rng):
        return self.steps

    def __repr__(self):
        return 'Constant(%d)' % self.steps


class Uniform(Delay):

    def __init__(self, low, high):
        self.low, self.high = _non_negative(low), _non_negative(high)
        if self.low > self.high:
            raise ValueError('uniform delay needs low <= high')
        self.max_steps = self.high

    def sample(self, rng):
        return rng.randint(self.low, self.high)

    def __repr__(self):
        return 'Uniform(%d, %d)' % (self.low, self.high)


class Choice(Delay):

    def __init__(self, values, probs=None):
        self.values = [_non_negative(v) for v in values]
        if not self.values:
            raise ValueError('choice delay needs at least one value')
        if probs is not None and len(probs) != len(self.values):
            raise ValueError('choice delay needs one probability per value')
        self.probs = probs
        self.max_steps = max(self.values)

    def sample(self, rng):
        return rng.choices(self.values, weights=self.probs)[0]

    def __repr__(self):
        return 'Choice(%s)' % self.values


def make_delay(spec):
    """Build a Delay from an int, a Delay, or a dict with a 'type' key."""
    if spec is None:
        return Constant(0)
    if isinstance(spec, Delay):
        return spec
    if isinstance(spec, int):
        return Constant(spec)
    if not isinstance(spec, dict):
        raise ValueError('delay must be an int or a dict, got %r' % (spec,))
    kind = spec.get('type', 'constant')
    if kind == 'constant':
        return Constant(spec.get('steps', 0))
    if kind == 'uniform':
        return Uniform(spec['low'], spec['high'])
    if kind == 'choice':
        return Choice(spec['values'], spec.get('probs'))
    raise ValueError('unknown delay type %r' % kind)


def _non_negative(value):
    value = int(value)
    if value < 0:
        raise ValueError('delay steps must be >= 0')
    return value
