"""Episode environment for the routing agent: reset(), step(int action).

    env = SDNEnv(telemetry='constant_delay', k=4)
    state = env.reset()                       # list of floats, len env.state_size
    state, reward, done, info = env.step(5)   # action in [0, env.num_actions)

One step: apply the route the action picks, wait step_seconds (default: the
controller's poll interval, i.e. the paper's delta t) for traffic and the poll,
then observe through the telemetry layer. The agent's state is the delayed view
(values + mask + age); the rewards read the true network, so they measure what
the action actually did.

RL-Routing setup (Chen et al. 2020):

    env = SDNEnv(telemetry='constant_delay', action_space='source', source='s1',
                 h=8, reward='paper', traffic='train')

Nothing here depends on where the repository lives: presets are looked up next
to this file, and the controller URL comes from the argument or $SDN_URL.
"""

import inspect
import os
import time
from pathlib import Path

from .actions import RouteActionSpace, SourceActionSpace
from .client import SDNClient
from .layer import TelemetryConfig, TelemetryLayer
from .rewards import make_reward, max_utilization_reward
from .synthetic import SyntheticSource

CONFIG_DIR = Path(__file__).resolve().parent / 'configs'
DEFAULT_URL = 'http://localhost:8080'


def presets():
    return sorted(p.stem for p in CONFIG_DIR.glob('*.yaml'))


def load_config(config):
    """None, a TelemetryConfig, a dict, a preset name ('partial') or a file path."""
    if config is None:
        return TelemetryConfig()
    if isinstance(config, TelemetryConfig):
        return config
    if isinstance(config, dict):
        return TelemetryConfig.from_dict(config)
    path = Path(config).expanduser()
    if path.is_file():
        return TelemetryConfig.from_file(path)
    preset = CONFIG_DIR / ('%s.yaml' % config)
    if preset.is_file():
        return TelemetryConfig.from_file(preset)
    raise ValueError('telemetry config %r is neither a file nor a preset (%s)'
                     % (config, ', '.join(presets())))


def _arity(fn):
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return 2
    if any(p.kind == p.VAR_POSITIONAL for p in params):
        return 2
    return sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)


class SDNEnv(object):

    def __init__(self, url=None, telemetry='ideal', k=4, pairs=None, max_steps=100,
                 step_seconds=None, reward='maxutil', noop=False, bidirectional=True,
                 clear_l2=False, warmup=0, synthetic=False, action_space='pairs',
                 source='s1', h=8, traffic=None, traffic_seed=0, rate_scale=1.0,
                 reward_fn=None):
        self.config = load_config(telemetry)
        self.max_steps = max_steps
        self.reward_fn = make_reward(reward_fn or reward)
        self._reward_takes_env = _arity(self.reward_fn) >= 2
        self.clear_l2 = clear_l2
        self.warmup = warmup
        if synthetic:
            self.client, source_fn, self.step_seconds = _SyntheticClient(), SyntheticSource(), 0.0
        else:
            self.client = SDNClient(url or os.environ.get('SDN_URL', DEFAULT_URL))
            source_fn = self.client.state_vector
            self.step_seconds = step_seconds if step_seconds is not None else self._poll_interval()
        self.layer = TelemetryLayer(self.config, source_fn)
        if action_space == 'pairs':
            self.actions = RouteActionSpace(self.client, pairs=pairs, k=k,
                                            bidirectional=bidirectional, noop=noop)
        elif action_space == 'source':
            self.actions = SourceActionSpace(self.client, source, h=h, bidirectional=bidirectional)
        else:
            raise ValueError("action_space must be 'pairs' or 'source'")
        self.traffic = self._traffic(traffic, traffic_seed, rate_scale)
        self._episodes = 0
        self.state_size = None
        self.t = 0
        self.last_obs = None

    def _poll_interval(self):
        try:
            return float(self.client.state(extras=False)['sources']['openflow_poll_interval_s'])
        except Exception:
            return 5.0

    def _traffic(self, traffic, seed, rate_scale):
        if traffic is None or hasattr(traffic, 'start'):
            return traffic
        from .traffic import EpisodicTraffic
        seconds = self.max_steps * self.step_seconds + self.warmup * self.step_seconds
        return EpisodicTraffic(seconds, seed=seed, mode=traffic, rate_scale=rate_scale)

    @property
    def num_actions(self):
        return self.actions.n

    def valid_actions(self):
        return self.actions.valid_mask()

    def describe(self, action):
        return self.actions.describe(action)

    def reset(self):
        if self.traffic is not None:
            self.traffic.stop()
        self.client.reset(l2=self.clear_l2)
        self.actions.reset()
        if self._episodes:
            self.layer.reset()      # the layer starts on episode 0 itself
        self._episodes += 1
        self.t = 0
        if self.traffic is not None:
            self.traffic.start()
        for _ in range(self.warmup):
            self.layer.observe()
            time.sleep(self.step_seconds)
        return self._state(self.layer.observe())

    def step(self, action):
        """Apply action (an int) and advance one interval."""
        return self._advance(self.actions.apply(action), self.actions.describe(action))

    def step_routes(self, routes, label='explicit routes'):
        """Like step(), with explicit paths {(src, dst): [switches]} (baselines)."""
        return self._advance(self.actions.apply_paths(routes), label)

    def _advance(self, result, label):
        time.sleep(self.step_seconds)
        obs = self.layer.observe()
        self.t += 1
        state = self._state(obs)
        done = self.t >= self.max_steps
        reward = self._reward(obs)
        info = {'action': label, 'skipped': result.get('skipped'),
                'confirm_ms': (result.get('timing') or {}).get('confirm_ms'),
                'observed': obs.observed_fraction, 'mean_age': obs.mean_age,
                'delays': obs.info['delays'], 'dropped': obs.info['dropped']}
        parts = getattr(self.reward_fn, 'last', None)
        if parts:
            info['reward_parts'] = dict(parts)
        return state, reward, done, info

    def _reward(self, obs):
        if self._reward_takes_env:
            return self.reward_fn(self, obs)
        return self.reward_fn(obs)          # older reward(obs) signature

    def close(self):
        if self.traffic is not None:
            self.traffic.stop()

    def _state(self, obs):
        self.last_obs = obs
        features = obs.features()
        if self.state_size is None:
            self.state_size = len(features)
        elif len(features) != self.state_size:
            raise RuntimeError('state size changed %d -> %d: links or switches appeared or '
                               'vanished; wait for discovery to settle and restart'
                               % (self.state_size, len(features)))
        return features


class _SyntheticClient(object):
    """Stand-in for SDNClient over SyntheticSource's ring (h<i> on s<i>, 10.0.0.<i>).

    Routes are accepted and ignored, so this only exercises the agent loop;
    the synthetic traffic does not respond to actions."""

    def __init__(self, switches=4):
        self.n = switches
        self.calls = 0

    def _ring_paths(self, a, b):
        cw = [((a + i) % self.n) or self.n for i in range((b - a) % self.n + 1)]
        ccw = [((a - i) % self.n) or self.n for i in range((a - b) % self.n + 1)]
        return sorted([['s%d' % s for s in cw], ['s%d' % s for s in ccw]],
                      key=lambda p: (len(p), p))

    def paths(self, src=None, dst=None, k=4):
        def entry(a, b):
            return {'src': 'h%d' % a, 'dst': 'h%d' % b, 'src_ip': '10.0.0.%d' % a,
                    'dst_ip': '10.0.0.%d' % b, 'src_switch': 's%d' % a,
                    'dst_switch': 's%d' % b, 'paths': self._ring_paths(a, b)[:k]}
        if src is not None:
            return entry(int(src[1:]), int(dst[1:]))
        return {'pairs': [entry(a, b) for a in range(1, self.n + 1)
                          for b in range(a + 1, self.n + 1)]}

    def state(self, extras=True):
        links = []
        for a in range(1, self.n + 1):
            for b in (a % self.n + 1, (a - 2) % self.n + 1):
                links.append({'id': 's%d->s%d' % (a, b), 'capacity_bps': 1e6,
                              'est_delay_s': 0.01, 'configured_delay_s': 0.01})
        return {'sources': {'openflow_poll_interval_s': 0.0}, 'links': links}

    def flow_stats(self, dpid):
        return []

    def route(self, src, dst, path, bidirectional=False):
        self.calls += 1
        return {'id': self.calls, 'timing': {'confirm_ms': 0.0}}

    def reset(self, l2=False):
        return {'actions_removed': 0}
