"""RL-Routing's agent: Dueling Double DQN with prioritized experience replay.

    python3 Routing_Agent/DDQN/train_dueling_ddqn.py --synthetic --episodes 5 --steps 20
    python3 Routing_Agent/DDQN/train_dueling_ddqn.py --source s1 --traffic train \\
        --telemetry constant_delay --episodes 300
    python3 Routing_Agent/DDQN/train_dueling_ddqn.py --eval runs/ddqn_best.pt \\
        --traffic heavy --episodes 5 --csv eval.csv

Follows Chen et al. 2020, Algorithm 1:
  - action space: SourceActionSpace (i-th shortest path to every destination, h=8)
  - reward: r1 + r2 (PaperReward)
  - network: d = 5 layers, |S| -> 64 -> 64 -> 64 -> |A|, split into value and
    advantage streams after the shared layers (Dueling, Wang et al. 2016)
  - target: y = r + gamma * q(s', argmax_a' q(s', a'; w); w-)   (Double DQN)
  - replay sampled by TD error (proportional PER, Schaul et al. 2015)
  - one gradient step per environment step, target copied every C steps
  - every tuple is non-terminal (Algorithm 1, line 14); --terminal changes that

What the paper leaves open and we set: gamma, learning rate, batch size,
buffer size, C, the epsilon schedule and the PER alpha/beta.

Delayed telemetry: the state is the telemetry layer's view. By default it is
values + mask + age (--state full); --state values gives only the f1-f10
values as in the paper. --action-history K appends one-hots of the last K
actions, which a delayed observation cannot show yet (0 = paper).

Runs from any directory: Test_bed is found relative to this file (or
$TESTBED_DIR), the controller URL comes from --url or $SDN_URL.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter, deque
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

HERE = Path(__file__).resolve().parent
TESTBED_DIR = Path(os.environ.get('TESTBED_DIR', HERE.parents[1] / 'Test_bed')).resolve()
if not (TESTBED_DIR / 'telemetry').is_dir():
    sys.exit('Test_bed not found at %s; set TESTBED_DIR' % TESTBED_DIR)
sys.path.insert(0, str(TESTBED_DIR))

from telemetry import SDNEnv, presets  # noqa: E402
from telemetry.baselines import run_episode  # noqa: E402


# ---------------------------------------------------------------- network

class DuelingQ(nn.Module):
    """|S| -> 64 -> 64 -> {value: 64 -> 1, advantage: 64 -> |A|}.

    Five layers deep, 64 neurons in the hidden ones, as in the paper. Q is
    V + A - mean(A) over the valid actions only, so padding actions that are
    never taken do not shift the mean."""

    def __init__(self, input_size, num_actions, valid, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(input_size, hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU())
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.advantage = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                       nn.Linear(hidden, num_actions))
        self.register_buffer('valid', torch.tensor(valid, dtype=torch.bool))

    def forward(self, x):
        h = self.trunk(x)
        a = self.advantage(h)
        mean = a.masked_fill(~self.valid, 0.0).sum(-1, keepdim=True) / self.valid.sum()
        return self.value(h) + a - mean

    def masked(self, q):
        return q.masked_fill(~self.valid, float('-inf'))


# ---------------------------------------------------------------- replay

class SumTree(object):
    """Binary tree whose leaves hold priorities and nodes their sums."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = [0.0] * (2 * capacity)

    def update(self, index, priority):
        i = index + self.capacity
        delta = priority - self.tree[i]
        while i >= 1:
            self.tree[i] += delta
            i //= 2

    def total(self):
        return self.tree[1]

    def find(self, mass):
        """Leaf index whose cumulative range contains mass."""
        i = 1
        while i < self.capacity:
            left = 2 * i
            if mass <= self.tree[left] or self.tree[left + 1] <= 0.0:
                i = left
            else:
                mass -= self.tree[left]
                i = left + 1
        return i - self.capacity

    def get(self, index):
        return self.tree[index + self.capacity]


class PrioritizedReplay(object):
    """Proportional prioritized replay: P(i) ~ (|td_i| + eps)^alpha.

    New tuples get the current maximum priority so each is replayed at least
    once; importance weights (N * P(i))^-beta, normalised by their maximum,
    correct the bias, with beta annealed towards 1."""

    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_steps=100000, eps=1e-3):
        size = 1
        while size < capacity:
            size *= 2
        self.capacity = capacity
        self.tree = SumTree(size)
        self.data = [None] * capacity
        self.alpha, self.beta0, self.beta_steps, self.eps = alpha, beta, beta_steps, eps
        self.pos, self.size, self.max_priority, self.sampled = 0, 0, 1.0, 0

    def __len__(self):
        return self.size

    def beta(self):
        return min(1.0, self.beta0 + (1.0 - self.beta0) * self.sampled / self.beta_steps)

    def add(self, transition):
        self.data[self.pos] = transition
        self.tree.update(self.pos, self.max_priority)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        total = self.tree.total()
        segment = total / batch_size
        indices, priorities = [], []
        for k in range(batch_size):
            i = self.tree.find(random.uniform(segment * k, segment * (k + 1)))
            i = min(i, self.size - 1)
            indices.append(i)
            priorities.append(self.tree.get(i))
        beta = self.beta()
        self.sampled += 1
        probs = torch.tensor(priorities) / total
        weights = (self.size * probs).clamp(min=1e-12) ** (-beta)
        return indices, [self.data[i] for i in indices], weights / weights.max()

    def update(self, indices, td_errors):
        for i, td in zip(indices, td_errors):
            p = (abs(float(td)) + self.eps) ** self.alpha
            self.max_priority = max(self.max_priority, p)
            self.tree.update(i, p)


# ---------------------------------------------------------------- agent

class Agent(object):

    def __init__(self, input_size, num_actions, valid, lr=5e-4, gamma=0.9, batch_size=32,
                 buffer=50000, target_every=500, alpha=0.6, beta=0.4, beta_steps=100000,
                 terminal=False):
        self.num_actions = num_actions
        self.q = DuelingQ(input_size, num_actions, valid)
        self.target = DuelingQ(input_size, num_actions, valid)
        self.target.load_state_dict(self.q.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = optim.Adam(self.q.parameters(), lr=lr)
        self.replay = PrioritizedReplay(buffer, alpha, beta, beta_steps)
        self.gamma, self.batch_size, self.target_every = gamma, batch_size, target_every
        self.terminal = terminal
        self.valid_ids = [i for i, v in enumerate(valid) if v]
        self.updates = 0

    def act(self, x, epsilon=0.0):
        if random.random() < epsilon:
            return random.choice(self.valid_ids)
        with torch.no_grad():
            return self.q.masked(self.q(x.unsqueeze(0)))[0].argmax().item()

    def train_step(self):
        if len(self.replay) < self.batch_size:
            return None
        indices, batch, weights = self.replay.sample(self.batch_size)
        s = torch.stack([t[0] for t in batch])
        a = torch.tensor([t[1] for t in batch])
        r = torch.tensor([t[2] for t in batch], dtype=torch.float32)
        s2 = torch.stack([t[3] for t in batch])
        done = torch.tensor([float(t[4] and self.terminal) for t in batch])

        current = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best = self.q.masked(self.q(s2)).argmax(1, keepdim=True)        # online picks
            next_q = self.target(s2).gather(1, best).squeeze(1)             # target scores
            y = r + self.gamma * (1.0 - done) * next_q
        td = y - current
        loss = (weights * nn.functional.smooth_l1_loss(current, y, reduction='none')).mean()
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.optimizer.step()
        self.replay.update(indices, td.detach().tolist())

        self.updates += 1
        if self.updates % self.target_every == 0:
            self.target.load_state_dict(self.q.state_dict())
        return loss.item()


# ---------------------------------------------------------------- inputs

class InputBuilder(object):
    """Turns an Observation into the network input, with optional action history."""

    def __init__(self, state='full', history=0, num_actions=0):
        self.state, self.history, self.num_actions = state, history, num_actions
        self.past = deque(maxlen=max(1, history))

    def begin_episode(self):
        self.past.clear()

    def record(self, action):
        if self.history:
            self.past.append(action)

    def __call__(self, obs):
        values = obs.features(include_mask=self.state == 'full', include_age=self.state == 'full')
        x = torch.tensor(values, dtype=torch.float32)
        if not self.history:
            return x
        onehots = torch.zeros(self.history, self.num_actions)
        for i, a in enumerate(reversed(self.past)):         # row 0 = most recent action
            onehots[i, a] = 1.0
        return torch.cat([x, onehots.flatten()])


class GreedyPolicy(object):
    """Adapter so telemetry.baselines.run_episode can evaluate the agent."""
    name = 'dueling-ddqn'

    def __init__(self, agent, inputs, epsilon=0.0):
        self.agent, self.inputs, self.epsilon = agent, inputs, epsilon

    def act(self, env, obs):
        if env.t == 0:
            self.inputs.begin_episode()
        action = self.agent.act(self.inputs(obs), self.epsilon)
        self.inputs.record(action)
        return action


# ---------------------------------------------------------------- main

def build_env(args):
    pairs = [tuple(p.split(':', 1)) for p in args.pairs] if args.pairs else None
    return SDNEnv(url=args.url, telemetry=args.telemetry, k=args.k, pairs=pairs,
                  max_steps=args.steps, step_seconds=args.step_seconds, reward=args.reward,
                  synthetic=args.synthetic, action_space=args.action_space, source=args.source,
                  h=args.h, traffic=args.traffic, traffic_seed=args.traffic_seed,
                  rate_scale=args.rate_scale, warmup=args.warmup)


def save(path, agent, env, args, episode, best):
    torch.save({'model': agent.q.state_dict(), 'episode': episode, 'best_reward': best,
                'input_size': agent.q.trunk[0].in_features, 'num_actions': agent.num_actions,
                'valid': env.valid_actions(), 'pairs': env.actions.pairs,
                'paths': env.actions.paths,
                'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
               path)


def train(args, env):
    env.reset()
    n = env.num_actions
    inputs = InputBuilder(args.state, args.action_history, n)
    input_size = len(inputs(env.last_obs))
    agent = Agent(input_size, n, env.valid_actions(), lr=args.lr, gamma=args.gamma,
                  batch_size=args.batch_size, buffer=args.buffer, target_every=args.target_every,
                  alpha=args.alpha, beta=args.beta, beta_steps=args.beta_steps,
                  terminal=args.terminal)
    print('telemetry=%s action_space=%s reward=%s traffic=%s pairs=%d actions=%d '
          'input=%d step=%.1fs' % (args.telemetry, args.action_space, args.reward, args.traffic,
                                   len(env.actions.pairs), n, input_size, env.step_seconds))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'ddqn_args.json').write_text(json.dumps(vars(args), default=str, indent=2))
    log = open(args.out / 'ddqn_train.csv', 'w', newline='')
    writer = csv.writer(log)
    writer.writerow(['episode', 'reward', 'mean_r1', 'mean_r2', 'epsilon', 'loss', 'beta',
                     'actions', 'seconds'])
    steps, best = 0, float('-inf')
    try:
        for episode in range(args.episodes):
            if episode:
                env.reset()
            inputs.begin_episode()
            x = inputs(env.last_obs)
            total, parts, chosen, losses, t0 = 0.0, [], Counter(), [], time.time()
            while True:
                epsilon = max(args.eps_end, args.eps_start - (args.eps_start - args.eps_end)
                              * steps / args.eps_decay_steps)
                action = agent.act(x, epsilon)
                _, reward, done, info = env.step(action)
                inputs.record(action)
                x_next = inputs(env.last_obs)
                agent.replay.add((x, action, float(reward), x_next, done))
                for _ in range(args.updates_per_step):
                    loss = agent.train_step()
                    if loss is not None:
                        losses.append(loss)
                total += reward
                parts.append(info.get('reward_parts') or {})
                chosen[action] += 1
                steps += 1
                x = x_next
                if done:
                    break

            mean = lambda k: sum(p.get(k, 0.0) for p in parts) / len(parts)  # noqa: E731
            loss = sum(losses) / len(losses) if losses else 0.0
            histogram = ' '.join('%d:%d' % kv for kv in sorted(chosen.items()))
            writer.writerow([episode + 1, round(total, 4), round(mean('r1'), 4),
                             round(mean('r2'), 4), round(epsilon, 4), round(loss, 5),
                             round(agent.replay.beta(), 3), histogram, round(time.time() - t0, 1)])
            log.flush()
            print('episode %d/%d reward %.3f (r1 %.3f r2 %.3f) eps %.3f loss %.4f actions %s (%.0fs)'
                  % (episode + 1, args.episodes, total, mean('r1'), mean('r2'), epsilon, loss,
                     histogram, time.time() - t0))
            save(args.out / 'ddqn_latest.pt', agent, env, args, episode + 1, best)
            if total > best:
                best = total
                save(args.out / 'ddqn_best.pt', agent, env, args, episode + 1, best)
    finally:
        log.close()


def evaluate(args, env):
    ckpt = torch.load(args.eval, map_location='cpu')
    saved = ckpt['args']
    env.reset()
    if env.num_actions != ckpt['num_actions'] or env.actions.pairs != [tuple(p) for p in ckpt['pairs']]:
        sys.exit('checkpoint was trained on a different action space (%d actions, pairs %s)'
                 % (ckpt['num_actions'], ckpt['pairs']))
    inputs = InputBuilder(saved['state'], saved['action_history'], env.num_actions)
    agent = Agent(ckpt['input_size'], ckpt['num_actions'], ckpt['valid'])
    agent.q.load_state_dict(ckpt['model'])
    agent.q.eval()
    if len(inputs(env.last_obs)) != ckpt['input_size']:
        sys.exit('state size %d differs from the checkpoint (%d): same topology and telemetry '
                 'features?' % (len(inputs(env.last_obs)), ckpt['input_size']))
    policy = GreedyPolicy(agent, inputs, args.eval_epsilon)
    rows = []
    for episode in range(args.episodes):
        ep = run_episode(env, policy)
        for r in ep:
            r['episode'] = episode
        rows += ep
        total = sum(r['reward'] for r in ep)
        print('%s episode %d  reward %.3f  mean %.3f  peak util %.3f'
              % (policy.name, episode + 1, total, total / len(ep),
                 max(r['max_utilization'] for r in ep)))
    if args.csv and rows:
        keys = sorted({k for r in rows for k in r})
        with open(args.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print('wrote %d rows to %s' % (len(rows), args.csv))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    env_args = ap.add_argument_group('environment')
    env_args.add_argument('--url', help='controller URL (default $SDN_URL or http://localhost:8080)')
    env_args.add_argument('--synthetic', action='store_true', help='fake 4-switch ring, no testbed')
    env_args.add_argument('--telemetry', default='constant_delay',
                          help='preset (%s) or a config file' % ', '.join(presets()))
    env_args.add_argument('--action-space', choices=['source', 'pairs'], default='source')
    env_args.add_argument('--source', default='s1', help='designated source switch or host')
    env_args.add_argument('--h', type=int, default=8, help='paths per destination (source)')
    env_args.add_argument('--k', type=int, default=4, help='paths per pair (pairs)')
    env_args.add_argument('--pairs', nargs='*', metavar='SRC:DST', help='(pairs) host pairs')
    env_args.add_argument('--reward', choices=['paper', 'maxutil'], default='paper')
    env_args.add_argument('--traffic', choices=['train', 'heavy'],
                          help='episodic iperf3 traffic (stop `make traffic` first)')
    env_args.add_argument('--traffic-seed', type=int, default=0)
    env_args.add_argument('--rate-scale', type=float, default=1.0)
    env_args.add_argument('--steps', type=int, default=100, help='steps per episode')
    env_args.add_argument('--step-seconds', type=float, help='default: the controller poll interval')
    env_args.add_argument('--warmup', type=int, default=0, help='observations before step 0')

    agent_args = ap.add_argument_group('agent')
    agent_args.add_argument('--state', choices=['full', 'values'], default='full',
                            help='full: values + mask + age; values: f1-f10 only (paper)')
    agent_args.add_argument('--action-history', type=int, default=0,
                            help='append one-hots of the last K actions (0 = paper)')
    agent_args.add_argument('--episodes', type=int, default=300)
    agent_args.add_argument('--gamma', type=float, default=0.9)
    agent_args.add_argument('--lr', type=float, default=5e-4)
    agent_args.add_argument('--batch-size', type=int, default=32)
    agent_args.add_argument('--buffer', type=int, default=50000)
    agent_args.add_argument('--target-every', type=int, default=500, help='C: updates between target copies')
    agent_args.add_argument('--updates-per-step', type=int, default=1)
    agent_args.add_argument('--eps-start', type=float, default=1.0)
    agent_args.add_argument('--eps-end', type=float, default=0.05)
    agent_args.add_argument('--eps-decay-steps', type=int, default=20000)
    agent_args.add_argument('--alpha', type=float, default=0.6, help='PER priority exponent')
    agent_args.add_argument('--beta', type=float, default=0.4, help='PER initial IS exponent')
    agent_args.add_argument('--beta-steps', type=int, default=30000, help='updates to anneal beta to 1')
    agent_args.add_argument('--terminal', action='store_true',
                            help='stop bootstrapping at episode end (paper: never)')
    agent_args.add_argument('--seed', type=int, default=0)
    agent_args.add_argument('--out', type=Path, default=HERE / 'runs')

    eval_args = ap.add_argument_group('evaluation')
    eval_args.add_argument('--eval', type=Path, metavar='CHECKPOINT',
                           help='run the saved agent greedily instead of training')
    eval_args.add_argument('--eval-epsilon', type=float, default=0.0)
    eval_args.add_argument('--csv', help='(eval) write every step to this file')
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)        # a 64-wide MLP gains nothing from more threads
    env = build_env(args)
    try:
        if args.eval:
            evaluate(args, env)
        else:
            train(args, env)
    finally:
        env.close()


if __name__ == '__main__':
    main()
