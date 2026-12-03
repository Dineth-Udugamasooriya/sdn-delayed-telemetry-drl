"""Delays and masks controller telemetry before the agent sees it.

Each push() takes a fresh /sdn/state/vector snapshot and returns what an agent
would see under the configured conditions:

  delay        how many steps old each part of the vector is (see delay.py)
  granularity  what shares one delay: 'global' (whole snapshot), 'switch'
               (a switch and the links it reports, i.e. links it is the
               source of) or 'entity' (every link and switch on its own)
  resample     'step' draws a new delay every step, 'episode' once per reset
  monotonic    a group never jumps back to data older than it already saw
  drop_prob    chance that a group's report is lost in a step
  hidden       switch or link ids that are never observed
  hidden_fraction  share of switches hidden, drawn once per episode
  fill         'last' holds the last delivered value when a report is
               missing, 'zero' returns 0 with mask 0

Time features (f9, f10) are never delayed or masked: the agent has a clock.
The undelayed vector is kept on the observation for rewards and logging.
"""

import collections
import json
import random
import re
import time
from dataclasses import dataclass, field, fields

from .delay import make_delay

NAME_RE = re.compile(r'^(f\d+)\.[^\[]+\[(.+)\]$')
LINK_FEATURES = frozenset(('f1', 'f2', 'f3', 'f4', 'f5', 'f8'))
SWITCH_FEATURES = frozenset(('f6', 'f7'))
CLOCK_FEATURES = frozenset(('f9', 'f10'))

GRANULARITIES = ('global', 'switch', 'entity')
RESAMPLE_MODES = ('step', 'episode')
FILL_MODES = ('last', 'zero')


def classify(name):
    """(kind, entity, reporting switch) of one vector element name."""
    m = NAME_RE.match(name)
    if m:
        feature, entity = m.groups()
        if feature in LINK_FEATURES:
            return 'link', entity, entity.split('->')[0]
        if feature in SWITCH_FEATURES:
            return 'switch', entity, entity
        if feature in CLOCK_FEATURES:
            return 'clock', None, None
    return 'global', None, None


def _natural(key):
    return [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', key)]


@dataclass
class TelemetryConfig:
    delay: object = 0
    granularity: str = 'global'
    resample: str = 'step'
    monotonic: bool = True
    drop_prob: float = 0.0
    hidden: list = field(default_factory=list)
    hidden_fraction: float = 0.0
    fill: str = 'last'
    seed: object = None

    def __post_init__(self):
        if self.granularity not in GRANULARITIES:
            raise ValueError('granularity must be one of %s' % (GRANULARITIES,))
        if self.resample not in RESAMPLE_MODES:
            raise ValueError('resample must be one of %s' % (RESAMPLE_MODES,))
        if self.fill not in FILL_MODES:
            raise ValueError('fill must be one of %s' % (FILL_MODES,))
        for name in ('drop_prob', 'hidden_fraction'):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError('%s must be in [0, 1]' % name)
        self.hidden = list(self.hidden or [])
        self.delay_model = make_delay(self.delay)

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError('unknown telemetry options: %s' % ', '.join(sorted(unknown)))
        return cls(**data)

    @classmethod
    def from_file(cls, path):
        with open(path) as fh:
            if str(path).endswith(('.yaml', '.yml')):
                try:
                    import yaml
                except ImportError:
                    raise SystemExit('PyYAML is needed for %s (pip install pyyaml)' % path)
                data = yaml.safe_load(fh) or {}
            else:
                data = json.load(fh)
        return cls.from_dict(data.get('telemetry', data))


@dataclass
class Observation:
    step: int
    timestamp: float
    names: list
    values: list
    mask: list
    age_steps: list
    age_s: list
    true_values: list
    true_mask: list
    info: dict

    @property
    def observed_fraction(self):
        return sum(self.mask) / len(self.mask) if self.mask else 0.0

    @property
    def mean_age(self):
        ages = [a for a in self.age_steps if a is not None]
        return sum(ages) / len(ages) if ages else None

    def features(self, include_mask=True, include_age=True, age_cap=None):
        """Flat agent input: values, then mask, then age scaled to [0, 1]."""
        cap = age_cap or self.info['max_delay'] + 1
        out = list(self.values)
        if include_mask:
            out += [float(m) for m in self.mask]
        if include_age:
            out += [min(cap if a is None else a, cap) / cap for a in self.age_steps]
        return out


class _Frame(object):
    __slots__ = ('step', 'timestamp', 'index', 'values', 'mask')

    def __init__(self, step, timestamp, names, values, mask):
        self.step = step
        self.timestamp = timestamp
        self.index = {n: i for i, n in enumerate(names)}
        self.values = list(values)
        self.mask = list(mask)


class TelemetryLayer(object):

    def __init__(self, config=None, source=None):
        self.config = config or TelemetryConfig()
        self.source = source
        self.episode = -1
        self.reset()

    @property
    def max_delay(self):
        return self.config.delay_model.max_steps

    def reset(self, seed=None):
        self.episode += 1
        if seed is None and self.config.seed is not None:
            seed = self.config.seed + self.episode
        self.rng = random.Random(seed)
        self._frames = collections.deque(maxlen=self.max_delay + 1)
        self._step = -1
        self._last_step = {}
        self._held = {}
        self._episode_delay = {}
        self._hidden = None

    def observe(self):
        if self.source is None:
            raise RuntimeError('no source configured; call push(snapshot) instead')
        return self.push(self.source())

    def push(self, snapshot):
        vector = snapshot.get('vector', snapshot)
        names, values, mask = vector['names'], vector['values'], vector['mask']
        now = snapshot.get('timestamp') or time.time()

        self._step += 1
        step = self._step
        self._frames.append(_Frame(step, now, names, values, mask))
        frames = {f.step: f for f in self._frames}
        oldest = self._frames[0].step

        meta = [classify(n) for n in names]
        if self._hidden is None:
            self._hidden = self._pick_hidden(meta)
        groups = [self._group(*m) for m in meta]

        delays, dropped, chosen = {}, [], {}
        for g in sorted({g for g in groups if g is not None}, key=_natural):
            target = max(step - self._delay_for(g), oldest)
            if self.config.monotonic:
                target = max(target, self._last_step.get(g, target))
            delays[g] = step - target
            if self.config.drop_prob and self.rng.random() < self.config.drop_prob:
                dropped.append(g)
                continue
            chosen[g] = target
            self._last_step[g] = target

        out_v, out_m, age_steps, age_s = [], [], [], []

        def emit(v, m, frame_step, frame_ts):
            out_v.append(v)
            out_m.append(m)
            age_steps.append(None if frame_step is None else step - frame_step)
            age_s.append(None if frame_ts is None else now - frame_ts)

        for i, name in enumerate(names):
            kind, entity, reporter = meta[i]
            g = groups[i]
            if g is None:
                emit(values[i], mask[i], step, now)
                continue
            hidden = entity in self._hidden or reporter in self._hidden
            if not hidden and g in chosen:
                f = frames[chosen[g]]
                j = f.index.get(name)
                if j is not None:
                    self._held[name] = (f.values[j], f.mask[j], f.step, f.timestamp)
                    emit(f.values[j], f.mask[j], f.step, f.timestamp)
                    continue
            if self.config.fill == 'last' and not hidden and name in self._held:
                emit(*self._held[name])
            else:
                emit(0.0, 0, None, None)

        return Observation(
            step=step, timestamp=now, names=list(names),
            values=out_v, mask=out_m, age_steps=age_steps, age_s=age_s,
            true_values=list(values), true_mask=list(mask),
            info={'episode': self.episode, 'delays': delays, 'dropped': dropped,
                  'hidden': sorted(self._hidden, key=_natural),
                  'max_delay': self.max_delay, 'sources': snapshot.get('sources')})

    def _group(self, kind, entity, reporter):
        if kind == 'clock':
            return None
        if self.config.granularity == 'global' or kind == 'global':
            return '*'
        return reporter if self.config.granularity == 'switch' else entity

    def _delay_for(self, group):
        if self.config.resample == 'episode':
            if group not in self._episode_delay:
                self._episode_delay[group] = self.config.delay_model.sample(self.rng)
            return self._episode_delay[group]
        return self.config.delay_model.sample(self.rng)

    def _pick_hidden(self, meta):
        hidden = set(self.config.hidden)
        if self.config.hidden_fraction > 0:
            switches = sorted({r for k, _, r in meta if r is not None}, key=_natural)
            count = int(round(self.config.hidden_fraction * len(switches)))
            hidden.update(self.rng.sample(switches, count))
        return frozenset(hidden)
