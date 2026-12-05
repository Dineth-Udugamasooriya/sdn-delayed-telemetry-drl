from collections import deque
from random import random

import torch
import torch.nn as nn
import torch.optim as optim

class DRQN(nn.Module):
    def __init__(
        self,
        input_size,
        num_actions,
        encoder_size=64,
        hidden_size=128
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_size, encoder_size),
            nn.ReLU()
        )

        self.gru = nn.GRU(
            input_size=encoder_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.q_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, num_actions)
        )

    def forward(self, observations, hidden=None):
        # observations: [batch, sequence, input_size]
        encoded = self.encoder(observations)

        # features: [batch, sequence, hidden_size]
        features, hidden = self.gru(encoded, hidden)

        # q_values: [batch, sequence, num_actions]
        q_values = self.q_head(features)

        return q_values, hidden

def env_step(state, action):
    # Placeholder for the environment's step function
    # This should return the next state, reward, done flag, and any additional info
    next_state = state  # Replace with actual next state computation
    reward = 0.0        # Replace with actual reward computation
    done = False        # Replace with actual termination condition
    return next_state, reward, done

def reset():
    # Placeholder for the environment's reset function
    # This should return the initial state and any additional info
    initial_state = torch.zeros(1, 10)  # Replace with actual initial state
    # info = {}           # Replace with any additional info if needed
    return initial_state

# # This is not useful becuase of the encoder, but it is kept for compatibility with the rest of the codebase.
# def preprocess_observation(observation):
#     # Placeholder for observation preprocessing
#     # This should convert the raw observation into a suitable format for the model
#     processed_observation = observation  # Replace with actual preprocessing logic
#     return processed_observation

'''
CORE OF THE DRQN MODEL
'''

# Online and the target networks
q_network = DRQN(input_size=10, num_actions=4)  # Example sizes; adjust as needed

target_network = DRQN(input_size=10, num_actions=4)  # Example sizes; adjust as needed

# Initialize the target network with the same weights as the online network
target_network.load_state_dict(q_network.state_dict())
target_network.eval()  # Set the target network to evaluation mode
target_network.requires_grad_(False)  # Freeze the target network's parameters

'''
Action Selection
'''
def choose_action(state, epsilon):
    if torch.rand(1).item() < epsilon:
        # Explore: choose a random action
        return torch.randint(0, 4, (1,)).item()  # Assuming 4 actions
    else:
        # Exploit: choose the best action based on Q-values
        with torch.no_grad():
            # [features] -> [batch=1, sequence=1, features]
            observation = state.unsqueeze(0).unsqueeze(0)

            q_values, _ = q_network(observation)

            # Select Q-values from the latest time step.
            return q_values[0, -1].argmax().item()

'''
Episode replay buffer
'''
replay_buffer = deque(maxlen=1000)  # Placeholder for the replay buffer

sequence_length = 12  # Length of the sequence for DRQN (THis is really important, adjust after inspecting the test bed)
batch_size = 32 # determine how many experiences to sample from the replay buffer for each training step

def sample_sequences():

    # Only use episodes long enough for a complete sequence.
    eligible_episodes = [
        episode
        for episode in replay_buffer
        if len(episode) >= sequence_length
    ]

    if len(eligible_episodes) < batch_size:
        return None

    observations_batch = []
    actions_batch = []
    rewards_batch = []
    dones_batch = []

    for _ in range(batch_size):

        episode = random.choice(eligible_episodes)

        start = random.randint(
            0,
            len(episode) - sequence_length
        )

        segment = episode[
            start : start + sequence_length
        ]

        '''
        Transitions looks like this:
        (state, action, reward, next_state, done)
        T[0] = state, T[1] = action, T[2] = reward, T[3] = next_state, T[4] = done
        '''

        # T transitions require T+1 observations.
        observations = [segment[0][0]] # The first observation is the state before the first action in the segment.

        # Then we add the next observations from the transitions in the segment.
        for transition in segment:
            observations.append(transition[3])

        actions = [transition[1] for transition in segment]
        rewards = [transition[2] for transition in segment]
        dones = [transition[4] for transition in segment]

        observations_batch.append(
            torch.stack(observations)
        )

        actions_batch.append(actions)
        rewards_batch.append(rewards)
        dones_batch.append(dones)

    observations_batch = torch.stack(observations_batch)

    actions_batch = torch.tensor(
        actions_batch, dtype=torch.long
    )

    rewards_batch = torch.tensor(
        rewards_batch, dtype=torch.float32
    )

    dones_batch = torch.tensor(
        dones_batch, dtype=torch.float32
    )

    return (
        observations_batch,
        actions_batch,
        rewards_batch,
        dones_batch
    )

'''
Training step
'''
gamma = 0.9

# Optimizer for the Q-network
optimizer = optim.Adam(q_network.parameters(), lr=0.001) # Adjust the neural networks's weights to reduce the loss

def train_step():

    batch = sample_sequences()

    if batch is None:
        return None

    observations, actions, rewards, dones = batch

    # Process the complete sequence using the online network.
    q_values, _ = q_network(observations)

    # Extract Q-values for actions actually taken.
    current_q = q_values[:, :-1, :].gather(
        dim=2,
        index=actions.unsqueeze(-1)
    ).squeeze(-1)

    # Calculate target Q-values.
    with torch.no_grad():

        target_q_values, _ = target_network(observations)

        # Q-values of the next observations.
        next_q = target_q_values[:, 1:, :].max(
            dim=2
        ).values

        targets = rewards + gamma * (1 - dones) * next_q

    # Calculate TD loss.
    loss = nn.functional.smooth_l1_loss(
        current_q,
        targets
    )

    # Backpropagation.
    optimizer.zero_grad()

    loss.backward()

    # Prevent exploding gradients.
    nn.utils.clip_grad_norm_(
        q_network.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    return loss.item()

'''
Training hyperparameters
'''

epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.05

episodes = 1000
max_steps = 100

batch_size = 32

target_update_frequency = 100
updates_per_episode = 10  # Number of training steps per episode

# ============ Training Loop =============

training_steps = 0

episode_rewards = []
losses = []

'''
Training loop

1. 1 episode = 100 steps
2. Each step, the agent takes an action and receives a reward and next state.

At this moment dones are not used, because after 100 steps the episode is terminated. But in the future, we can use dones to terminate the episode early if the agent reaches a terminal state.
3. The agent stores the experience in the replay buffer.
'''

for episode_number in range(episodes):

    state = reset()

    total_reward = 0.0

    # Store transitions in temporal order.
    episode_transitions = []

    for time_step in range(max_steps):

        action = choose_action(state, epsilon)

        '''
        !!! Add a time delay between taking an action for the proper place
        '''

        next_state, reward, done = env_step(
            state, action
        )

        total_reward += reward

        # Store the transition.
        episode_transitions.append(
            (
                state.clone(),
                action,
                reward,
                next_state.clone(),
                done
            )
        )

        state = next_state

        if done:
            break

    # Add the completed episode to replay.
    replay_buffer.append(episode_transitions)

    # Train using sampled contiguous sequences.
    for _ in range(updates_per_episode):

        loss = train_step()

        if loss is not None:

            losses.append(loss)
            training_steps += 1

            # Update target network periodically.
            if training_steps % target_update_frequency == 0:

                target_network.load_state_dict(
                    q_network.state_dict()
                )

    # Decay exploration rate.
    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )

    episode_rewards.append(total_reward)

    print(
        f"Episode {episode_number + 1}/{episodes}, "
        f"Reward: {total_reward:.2f}, "
        f"Epsilon: {epsilon:.4f}, "
        f"Loss: {losses[-1] if losses else 0:.4f}"
    )