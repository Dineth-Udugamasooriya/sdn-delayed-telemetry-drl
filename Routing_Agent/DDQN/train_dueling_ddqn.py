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
"""
    A binary SumTree used to efficiently store and retrieve priorities.

    Each leaf node stores the priority of an experience.
    Each internal node stores the sum of the priorities of its children.

    This allows us to:
        1. Calculate the total priority in O(1) using the root node.
        2. Update a priority in O(log N).
        3. Find an experience using a cumulative priority value in O(log N).

    Tree structure (for capacity = 4):

                    [1] Root: Total priority
                   /   \
                 [2]   [3]       Internal nodes
                /  \   /  \
              [4] [5][6] [7]    Leaf nodes (priorities)

    The tree is stored as an array rather than using actual node objects.
    Index 0 is unused to simplify parent/child calculations.

    For a tree with N leaves:
        - Root node: index 1
        - Internal nodes: indices 1 to N-1
        - Leaf nodes: indices N to 2N-1

    Parent of node i: i // 2
    Left child of node i: 2 * i
    Right child of node i: 2 * i + 1
"""

class SumTree(object):
    """Binary tree whose leaves hold priorities and nodes their sums."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = [0.0] * (2 * capacity)  # Allocate an array to represent the binary SumTree.
        # We need:
        #   - capacity - 1 internal nodes
        #   - capacity leaf nodes
        #
        # Total = 2 * capacity - 1 usable nodes.
        #
        # We allocate 2 * capacity positions because index 0 is unused.
        #
        # Initially, all priorities and priority sums are zero.

    # Update the priority of a leaf and propagate the change up the tree.
    def update(self, index, priority):
        i = index + self.capacity # add capacity to get the leaf index in the tree
        delta = priority - self.tree[i] # Calculate how much the priority has changed.
        # Propagate the change up the tree to update the sums of the parent nodes.
        # # Walk up to root: parent of node i is (i - 1) // 2
        while i >= 1:
            self.tree[i] += delta
            i //= 2

    # Get the total priority of the tree, which is stored at the root node (index 1).
    def total(self):
        return self.tree[1] 

    # Find the leaf index whose cumulative sum contains the given mass.
    def find(self, mass):
        """Leaf index whose cumulative range contains mass."""
        i = 1
        while i < self.capacity:
            left = 2 * i
            # Compare the mass with the left child's priority to decide whether to go left or right in the tree.
            # tree[left + 1] = right < 0.0 is a check to ensure that we don't go to a right child that has no priority (i.e., If the right child is empty stay left).
            if mass <= self.tree[left] or self.tree[left + 1] <= 0.0:
                i = left
            # If the mass is greater than the left child's priority, we subtract the left child's priority from the mass and move to the right child.
            else:
                mass -= self.tree[left]
                i = left + 1

        # Return the index of the leaf in the data array, which is the leaf index minus the capacity.
        return i - self.capacity

    # Get the priority of a leaf given its index in the data array.
    def get(self, index):
        return self.tree[index + self.capacity]


class PrioritizedReplay(object):
    """
    Proportional Prioritized Experience Replay (PER).

    Unlike uniform experience replay, PER samples experiences
    according to their priorities.

    Priority calculation:

        p_i = (|TD error_i| + epsilon) ^ alpha

    Sampling probability:

        P(i) = p_i / sum(p_j)

    Experiences with larger TD errors receive higher priorities
    and are therefore more likely to be sampled.

    Importance Sampling (IS) weights are used to compensate for
    the bias introduced by prioritized sampling:

        w_i = (N * P(i)) ^ (-beta)

    The weights are normalized by dividing by the maximum weight.

    Beta is gradually increased towards 1 to reduce sampling bias
    as training progresses.

    Newly added experiences receive the current maximum priority
    so that they have a high probability of being sampled at least
    once before their priority is updated.
    """

    def __init__(self, capacity, alpha=0.6, beta=0.4, beta_steps=100000, eps=1e-3):
        # Round the SumTree capacity up to the nearest power of two.
        #
        # Example:
        #   Replay buffer capacity = 1000
        #   SumTree capacity = 1024
        #
        # A power-of-two number of leaves creates a complete binary
        # tree, simplifying traversal and ensuring every leaf is at
        # the same depth.
        size = 1 
        while size < capacity:
            size *= 2 

        self.capacity = capacity

        # Create the SumTree used to store and retrieve priorities.
        #
        # Note that the SumTree can have more leaves than the actual
        # replay buffer capacity when capacity is not a power of two.
        self.tree = SumTree(size)

        # Store the actual experiences separately from the priorities.
        #
        # Each position contains a transition, typically:
        # (state, action, reward, next_state, done)
        #
        # The SumTree stores only the priorities, while this array
        # stores the corresponding experience data.
        self.data = [None] * capacity 

        # alpha controls how strongly prioritization affects sampling.
        #
        # alpha = 0: Uniform sampling (all experiences equally likely).
        # alpha = 1: Full prioritization based on raw priorities.
        self.alpha = alpha

        # beta controls the strength of importance sampling correction.
        #
        # beta starts at beta0 and gradually increases towards 1.
        # At beta = 1, the importance sampling correction fully
        # compensates for the bias introduced by prioritized sampling.
        self.beta0 = beta

         # Number of sampling steps over which beta is annealed to 1.
        self.beta_steps = beta_steps

        # Small positive constant added to TD errors.
        #
        # This prevents experiences with zero TD error from receiving
        # zero priority and becoming impossible to sample.
        self.eps = eps

        # Number of sampling steps over which beta is annealed to 1.
        self.beta_steps = beta_steps

        
        # Position where the next experience will be inserted.
        #
        # The replay buffer uses a circular array. Once it reaches
        # capacity, new experiences overwrite the oldest ones.
        self.pos = 0

        # Number of currently stored experiences.
        self.size = 0

        # Maximum priority encountered so far.
        #
        # New experiences receive this priority to encourage their
        # initial sampling before their TD error is known.
        self.max_priority = 1.0

        # Number of sampling operations performed.
        #
        # Used to gradually increase beta during training.
        self.sampled = 0

    def __len__(self):
        return self.size

    def beta(self):
        """
        Calculate the current importance sampling exponent.

        Beta is linearly annealed from beta0 towards 1.

        Formula:

            beta = beta0 + (1 - beta0) * progress

        Once beta reaches 1, it remains at 1.
        """
        return min(1.0, self.beta0 + (1.0 - self.beta0) * self.sampled / self.beta_steps)

    def add(self, transition):
        """
        Add a new experience to the replay buffer.

        New experiences are assigned the maximum priority so that
        they have a high chance of being sampled.

        Args:
            transition: Experience tuple containing state, action,
                        reward, next_state and done.
        """
        # Store the actual experience at the current insertion position.
        self.data[self.pos] = transition

        # Assign the current maximum priority to the new experience.
        #
        # Since we do not yet know its TD error, assigning the maximum
        # priority gives the new experience a chance to be sampled.
        self.tree.update(self.pos, self.max_priority)

        # Move the insertion position forward.
        #
        # Modulo ensures that the buffer wraps around when it reaches
        # its capacity, overwriting the oldest experience.
        self.pos = (self.pos + 1) % self.capacity

        # Increase the number of stored experiences.
        #
        # Never allow the size to exceed the buffer capacity.
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """
        Sample a batch of experiences using prioritized sampling.

        The total priority is divided into equally sized segments.
        One random priority value is selected from each segment.

        This technique is called stratified sampling.

        Returns:
            indices: Indices of sampled experiences.
            experiences: Sampled transition tuples.
            weights: Normalized importance sampling weights.
        """

        # Get the total priority from the root of the SumTree.
        total = self.tree.total()

        # Divide the total priority range into batch_size segments.
        #
        # Example:
        #   Total priority = 100
        #   Batch size = 4
        #
        #   Segment 1: [0, 25]
        #   Segment 2: [25, 50]
        #   Segment 3: [50, 75]
        #   Segment 4: [75, 100]
        #
        # One sample is drawn randomly from each segment.
        segment = total / batch_size

        # Store the sampled experience indices and their priorities.
        indices, priorities = [], []

        # Perform stratified sampling.
        for k in range(batch_size):

            # Generate a random value within the current segment.
            #
            # This value represents a cumulative priority (mass)
            # that will be used to search the SumTree.
            mass = random.uniform(
                segment * k,
                segment * (k + 1)
            )

            # Find the experience whose cumulative priority range
            # contains the sampled mass.
            i = self.tree.find(mass)

            # Ensure the selected index does not exceed the range
            # of currently stored experiences.
            #
            # Particularly useful while the buffer is not full,
            # because the SumTree may have unused leaves.
            i = min(i, self.size - 1)

            # Save the experience index and its corresponding priority.
            indices.append(i)
            priorities.append(self.tree.get(i))

        # Calculate the current beta value.
        beta = self.beta()

        # Increment the number of sampling operations.
        #
        # This gradually increases beta towards 1 in future calls.
        self.sampled += 1

        # Calculate the probability of selecting each sampled experience.
        #
        # P(i) = priority_i / total_priority
        #
        # These probabilities are used to calculate importance weights.
        probs = torch.tensor(priorities) / total

        # Calculate the importance sampling weights.
        #
        # w_i = (N * P(i)) ^ (-beta)
        #
        # N represents the number of currently stored experiences.
        #
        # Experiences with lower sampling probabilities receive
        # larger importance weights.
        #
        # clamp() prevents division-by-zero or extremely small
        # probability values from causing numerical instability.
        weights = (
            (self.size * probs).clamp(min=1e-12)
        ) ** (-beta)

        # Normalize the weights so that the largest weight is 1.
        #
        # This helps maintain numerical stability during training.
        return (
            indices,
            [self.data[i] for i in indices],
            weights / weights.max()
        )

    def update(self, indices, td_errors):
        """
        Update the priorities of sampled experiences using their
        newly calculated TD errors.

        Args:
            indices: Indices of experiences sampled from the buffer.
            td_errors: Corresponding TD errors calculated by the RL agent.

        Priority formula:

            p_i = (|TD error_i| + epsilon) ^ alpha

        Experiences with larger TD errors receive higher priorities,
        making them more likely to be sampled in future training steps.
        """

        # Update the priority of each sampled experience.
        for i, td in zip(indices, td_errors):

            # Convert the TD error into a positive priority.
            #
            # Absolute value ensures priority is positive regardless
            # of whether the TD error is positive or negative.
            #
            # epsilon prevents the priority from becoming zero.
            #
            # alpha controls how strongly the TD error influences
            # the final priority.
            p = (abs(float(td)) + self.eps) ** self.alpha

            # Update the maximum priority encountered so far.
            #
            # This value will be assigned to newly added experiences.
            self.max_priority = max(self.max_priority, p)

            # Update the SumTree and propagate the priority change
            # towards the root.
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
