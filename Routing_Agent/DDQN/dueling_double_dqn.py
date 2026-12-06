import torch
import torch.nn as nn
import random
import torch.optim as optim

class DuelingDDQn(nn.Module):
    def __init__(self, input_size, action_size, hidden_size=64):
        """ super(DuelingDDQn, self).__init__()
        self.input_size = input_size
        self.action_size = action_size """
        super().__init__()

        # Shared feature extraction layer. This layer processes the input state and
        # extracts relevant features that will be used by both the value and advantage streams.
        self.feature = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),

            nn.Linear(hidden_size, hidden_size),
            nn.ReLU()
        )

        # Value stream: estimates the value of being in a given state.
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)  # Output is a single value representing V(s)
        )

        # Advantage stream: estimates the advantage of each action in a given state.
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size)  # Output is a vector of advantages for each action
        )

    def forward(self, x):
        # Pass the input through the shared feature extraction layer
        features = self.feature(x)

        # Compute the value and advantage streams
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Combine value and advantage to get Q-values
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values

'''
Prioritized Experience Replay
Using a SumTree data structure to efficiently sample experiences based on their priority, which is determined by the TD error. 
This allows the agent to learn more effectively from important experiences.
'''

class SumTree(object):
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

