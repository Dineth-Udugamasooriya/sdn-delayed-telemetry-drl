"""Train the GRU DRQN (encoder variant) against the SDN test bed.

    python3 Routing_Agent/DRQN/GRU/train_testbed.py --synthetic --episodes 5 --steps 20
    python3 Routing_Agent/DRQN/GRU/train_testbed.py --telemetry constant_delay --k 4
    python3 Routing_Agent/DRQN/GRU/train_testbed.py --action-space source --source s1 \
        --h 8 --reward paper --traffic train       # RL-Routing setup (Chen et al. 2020)

Runs from any directory on any machine: Test_bed is found relative to this file
(override with $TESTBED_DIR), the controller URL comes from --url or $SDN_URL,
and checkpoints go to --out (default: runs/ next to this file).

The network input at each step is the delayed observation plus a one-hot of the
previous action, so the GRU can link an action to effects that show up later.
"""

import argparse
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

HERE = Path(__file__).resolve().parent
TESTBED_DIR = Path(os.environ.get('TESTBED_DIR', HERE.parents[2] / 'Test_bed')).resolve()
if not (TESTBED_DIR / 'telemetry').is_dir():
    sys.exit('Test_bed not found at %s; set TESTBED_DIR' % TESTBED_DIR)
sys.path.insert(0, str(TESTBED_DIR))

from telemetry import SDNEnv, presets  # noqa: E402


class DRQN(nn.Module):

    def __init__(self, input_size, num_actions, encoder_size=64, hidden_size=128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_size, encoder_size), nn.ReLU())
        self.gru = nn.GRU(encoder_size, hidden_size, batch_first=True)
        self.q_head = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(),
                                    nn.Linear(64, num_actions))

    def forward(self, observations, hidden=None):
        # observations: [batch, sequence, input_size] -> q: [batch, sequence, actions]
        features, hidden = self.gru(self.encoder(observations), hidden)
        return self.q_head(features), hidden


def agent_input(state, prev_action, num_actions):
    x = torch.zeros(len(state) + num_actions)
    x[:len(state)] = torch.as_tensor(state, dtype=torch.float32)
    if prev_action is not None:
        x[len(state) + prev_action] = 1.0
    return x


class Agent(object):

    def __init__(self, input_size, num_actions, valid, lr=1e-3, gamma=0.9,
                 seq_len=12, batch_size=32, buffer_episodes=1000):
        self.num_actions = num_actions
        self.q = DRQN(input_size, num_actions)
        self.target = DRQN(input_size, num_actions)
        self.target.load_state_dict(self.q.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.seq_len, self.batch_size = gamma, seq_len, batch_size
        self.valid = torch.tensor(valid, dtype=torch.bool)
        self.valid_ids = [i for i, v in enumerate(valid) if v]
        self.replay = deque(maxlen=buffer_episodes)
        self.hidden = None

    def begin_episode(self):
        self.hidden = None

    def act(self, x, epsilon):
        """Always run the GRU so its memory follows the episode, even when exploring."""
        with torch.no_grad():
            q, self.hidden = self.q(x.view(1, 1, -1), self.hidden)
        if random.random() < epsilon:
            return random.choice(self.valid_ids)
        return q[0, -1].masked_fill(~self.valid, float('-inf')).argmax().item()

    def sample(self):
        eligible = [e for e in self.replay if len(e) >= self.seq_len]
        if not eligible:
            return None
        obs, actions, rewards, dones = [], [], [], []
        for _ in range(self.batch_size):
            episode = random.choice(eligible)
            start = random.randint(0, len(episode) - self.seq_len)
            seg = episode[start:start + self.seq_len]
            obs.append(torch.stack([seg[0][0]] + [t[3] for t in seg]))   # T+1 inputs
            actions.append([t[1] for t in seg])
            rewards.append([t[2] for t in seg])
            dones.append([t[4] for t in seg])
        return (torch.stack(obs), torch.tensor(actions), torch.tensor(rewards),
                torch.tensor(dones, dtype=torch.float32))

    def train_step(self):
        batch = self.sample()
        if batch is None:
            return None
        obs, actions, rewards, dones = batch
        q, _ = self.q(obs)
        current = q[:, :-1].gather(2, actions.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            target_q, _ = self.target(obs)
            next_q = target_q[:, 1:].masked_fill(~self.valid, float('-inf')).max(2).values
            targets = rewards + self.gamma * (1 - dones) * next_q
        loss = nn.functional.smooth_l1_loss(current, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()

    def sync_target(self):
        self.target.load_state_dict(self.q.state_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', help='controller URL (default $SDN_URL or http://localhost:8080)')
    ap.add_argument('--telemetry', default='constant_delay',
                    help='preset (%s) or a config file path' % ', '.join(presets()))
    ap.add_argument('--synthetic', action='store_true',
                    help='fake 4-switch ring; checks the loop, actions have no effect')
    ap.add_argument('--k', type=int, default=4, help='candidate paths per host pair')
    ap.add_argument('--pairs', nargs='*', metavar='SRC:DST',
                    help='host pairs to route, e.g. d1:d2 d3:d10 (default: every pair)')
    ap.add_argument('--episodes', type=int, default=1000)
    ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--step-seconds', type=float,
                    help='seconds per step (default: the controller poll interval)')
    ap.add_argument('--action-space', choices=['pairs', 'source'], default='pairs',
                    help='pairs: one host pair per action; source: i-th path to all destinations')
    ap.add_argument('--source', default='s1', help='source switch or host (--action-space source)')
    ap.add_argument('--h', type=int, default=8, help='paths per destination (--action-space source)')
    ap.add_argument('--reward', choices=['maxutil', 'paper'], default='maxutil')
    ap.add_argument('--traffic', choices=['train', 'heavy'],
                    help='replay a seeded iperf3 schedule each episode (stop `make traffic` first)')
    ap.add_argument('--traffic-seed', type=int, default=0)
    ap.add_argument('--rate-scale', type=float, default=1.0)
    ap.add_argument('--updates-per-episode', type=int, default=10)
    ap.add_argument('--target-every', type=int, default=100)
    ap.add_argument('--seq-len', type=int, default=12)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, default=HERE / 'runs')
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    pairs = [tuple(p.split(':', 1)) for p in args.pairs] if args.pairs else None
    env = SDNEnv(url=args.url, telemetry=args.telemetry, k=args.k, pairs=pairs,
                 max_steps=args.steps, step_seconds=args.step_seconds,
                 synthetic=args.synthetic, action_space=args.action_space,
                 source=args.source, h=args.h, reward=args.reward, traffic=args.traffic,
                 traffic_seed=args.traffic_seed, rate_scale=args.rate_scale)

    state = env.reset()
    n_actions = env.num_actions
    agent = Agent(env.state_size + n_actions, n_actions, env.valid_actions(),
                  seq_len=min(args.seq_len, args.steps))
    print('telemetry=%s action_space=%s reward=%s traffic=%s pairs=%d actions=%d '
          'state=%d input=%d step=%.1fs'
          % (args.telemetry, args.action_space, args.reward, args.traffic,
             len(env.actions.pairs), n_actions, env.state_size, env.state_size + n_actions,
             env.step_seconds))

    args.out.mkdir(parents=True, exist_ok=True)
    try:
        train(args, env, agent, state, n_actions)
    finally:
        env.close()


def train(args, env, agent, state, n_actions):
    epsilon, training_steps, losses = 1.0, 0, []
    for episode in range(args.episodes):
        if episode:
            state = env.reset()
        agent.begin_episode()
        x = agent_input(state, None, n_actions)
        transitions, total, t0 = [], 0.0, time.time()
        while True:
            action = agent.act(x, epsilon)
            state, reward, done, info = env.step(action)
            x_next = agent_input(state, action, n_actions)
            transitions.append((x, action, reward, x_next, done))
            total += reward
            x = x_next
            if done:
                break
        agent.replay.append(transitions)

        for _ in range(args.updates_per_episode):
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
                training_steps += 1
                if training_steps % args.target_every == 0:
                    agent.sync_target()
        epsilon = max(0.05, epsilon * 0.995)
        print('episode %d/%d reward %.3f epsilon %.3f loss %.4f last: %s (%.0fs)'
              % (episode + 1, args.episodes, total, epsilon,
                 losses[-1] if losses else 0.0, info['action'], time.time() - t0))

        torch.save({'model': agent.q.state_dict(), 'episode': episode + 1,
                    'state_size': env.state_size, 'pairs': env.actions.pairs,
                    'paths': env.actions.paths, 'k': args.k, 'h': args.h,
                    'action_space': args.action_space, 'reward': args.reward,
                    'telemetry': args.telemetry},
                   args.out / 'drqn_latest.pt')


if __name__ == '__main__':
    main()
