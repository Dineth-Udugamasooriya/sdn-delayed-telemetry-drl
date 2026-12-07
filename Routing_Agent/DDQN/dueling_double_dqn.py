import torch
import torch.nn as nn
import random
import torch.optim as optim
import time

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
        probs = torch.tensor(priorities, dtype=torch.float32) / total
        weights = (self.size * probs).clamp(min=1e-12) ** (-beta)
        return indices, [self.data[i] for i in indices], weights / weights.max()

    def update(self, indices, td_errors):
        for i, td in zip(indices, td_errors):
            p = (abs(float(td)) + self.eps) ** self.alpha
            self.max_priority = max(self.max_priority, p)
            self.tree.update(i, p)

class DuelingDDQNAgent:

    def __init__(self, input_size, num_actions, lr=5e-4, gamma=0.9, batch_size=32,
                     buffer=50000, target_every=500, alpha=0.6, beta=0.4, beta_steps=100000):
            
            self.num_actions = num_actions

            # Initialize the Dueling Double DQN networks: the main Q-network and the target network. 
            self.q = DuelingDDQn(input_size, num_actions)
            self.target = DuelingDDQn(input_size, num_actions)

            # Initialize target network with online network parameters.
            self.target.load_state_dict(self.q.state_dict())
            self.target.requires_grad_(False)

            self.optimizer = optim.Adam(self.q.parameters(), lr=lr)

            # Initialize the Prioritized Experience Replay buffer with the specified parameters.
            self.replay = PrioritizedReplay(buffer, alpha, beta, beta_steps)

            self.gamma, self.batch_size, self.target_every = gamma, batch_size, target_every
            
            # Number of updates performed, used to determine when to update the target network.
            self.updates = 0

    def act(self, state, epsilon):
        if random.random() < epsilon:
            return random.randint(0, self.num_actions - 1)
        else:
            state = self._prepare_state(state)
            with torch.no_grad():
                q_values = self.q(state.unsqueeze(0))
                return q_values.argmax().item()

    def _prepare_state(self, state):
        """
        Convert an input state into a float32 tensor.
        """

        if not isinstance(state, torch.Tensor):
            state = torch.as_tensor(state, dtype=torch.float32)
        else:
            state = state.detach().to(dtype=torch.float32)

        return state

    def remember(self, state, action, reward, next_state, done):
        """
        Store an experience in Prioritized Replay.

        Transition format:
            (state, action, reward, next_state, done)
        """

        # Store independent CPU copies of the states.
        state = self._prepare_state(state).cpu().clone()
        next_state = self._prepare_state(next_state).cpu().clone()

        transition = (
            state,
            int(action),
            float(reward),
            next_state,
            bool(done)
        )

        self.replay.add(transition)

    def train_step(self):
        if len(self.replay) < self.batch_size:
            return None

        indices, transitions, weights = self.replay.sample(self.batch_size)
        states = torch.stack([t[0] for t in transitions])
        actions = torch.tensor([t[1] for t in transitions], dtype=torch.long)
        rewards = torch.tensor([t[2] for t in transitions], dtype=torch.float32)
        next_states = torch.stack([t[3] for t in transitions], dtype=torch.float32)
        dones = torch.tensor([t[4] for t in transitions], dtype=torch.float32)

        # Compute current Q values
        q_values = self.q(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q values using Double DQN
        with torch.no_grad():
            next_q_values = self.q(next_states)
            next_actions = next_q_values.argmax(dim=1)
            '''
            y=r+γ(1−d)Qtarget(s′,argmax Qonline(s′,a))
            '''
            target_q_values = self.target(next_states).gather(1, next_actions.unsqueeze(1)).squeeze(1) # gather(...) takes the target-network score for the action selected by the online network.
            target_q_values = rewards + (self.gamma * target_q_values * (1 - dones))

        # Compute TD errors and loss
        td_errors = target_q_values - q_values
        loss = (weights * nn.functional.smooth_l1_loss(q_values, target_q_values, reduction='none')).mean()

        # Optimize the model
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0) # precaution against excessively large gradients.
        self.optimizer.step()

        # Update priorities in the replay buffer
        self.replay.update(indices, td_errors.detach().tolist())

        self.updates += 1

        # Update the target network periodically
        if self.updates % self.target_every == 0:
            self.target.load_state_dict(self.q.state_dict())

        return loss.item()


state_size = 10  # Example state size, adjust as needed
num_actions = 4  # Example number of actions, adjust as needed

# Initialize the agent.
agent = DuelingDDQNAgent(
    input_size=state_size,
    num_actions=num_actions,
    lr=5e-4,
    gamma=0.9,
    batch_size=32,
    buffer=50000,
    target_every=500
)

# Training configuration.
num_episodes = 1000

# Maximum timestamps in each episode.
episode_length = 100

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.995

for episode in range(num_episodes):

    state = env.reset() #Kalindu (Before moving to reset env + traffic scripts)
    done = False

    episode_reward = 0

    #Each episode contains a fixed number of timestamps (steps).
    for timestamp in range(episode_length):

        # Select an action.
        action = agent.act(state, epsilon)

        # Execute the action in the environment.
        next_state, reward, done, info = env.step(action) #Kalindu

        # Store the experience.
        agent.remember(
            state,
            action,
            reward,
            next_state,
            done
        )

        # Train the agent.
        metrics = agent.train_step()

        state = next_state
        episode_reward += reward
        if not done:
            time.sleep(1)

    # Decay exploration probability.
    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )

    print(
        f"Episode: {episode + 1}, "
        f"Reward: {episode_reward:.2f}, "
        f"Epsilon: {epsilon:.3f}"
    )
