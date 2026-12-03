# Robust Deep Reinforcement Learning-Based Routing for Software-Defined Networks Under Delayed Telemetry
Recurrent Deep Reinforcement Learning (DRL) routing framework for Software-Defined Networks (SDNs) designed to maintain optimal traffic routing under delayed and partial network telemetry.

## Overview

Software-Defined Networking (SDN) enables centralized network management by separating the control plane from the data plane. Through a logically centralized controller, network operators can monitor network conditions and dynamically adjust routing decisions based on telemetry such as link utilization, latency, and congestion.

However, network telemetry is not always immediately representative of the effects of recently executed control actions.

When a routing action is issued, changes in the data plane may take time to propagate and become observable through subsequent telemetry measurements. Consequently, the controller may receive network measurements that reflect an earlier network condition rather than the state resulting from its most recent action.

This creates a **delayed telemetry problem**, where the reinforcement learning (RL) agent makes routing decisions using observations that may not accurately represent the current network state.

This project investigates how recurrent deep reinforcement learning can address this challenge by incorporating temporal information from previous observations and actions.

## Research Problem

Conventional DRL-based routing approaches typically assume that the state observed after an action provides a sufficiently accurate representation of the resulting network condition.

Under delayed telemetry, this assumption may not hold.

For example:

1. The RL agent observes the current network conditions.
2. The agent selects and executes a routing action.
3. The SDN environment takes time to reflect the effects of that action.
4. The controller collects telemetry before those effects are fully observable.
5. The agent receives an observation that may represent an earlier network condition.

If the agent treats this observation as the immediate next state, it may incorrectly associate the observed network conditions and resulting reward with the action it just executed.

This can introduce inconsistencies into the agent's learning process and negatively affect routing decisions.

## Research Objective

The primary objective is to investigate a robust DRL-based routing approach that accounts for delayed network telemetry.

The proposed direction is to leverage recurrent neural networks to learn temporal dependencies between network observations and previously executed routing actions.

Rather than relying exclusively on the latest telemetry measurement, the agent can use historical information to maintain a representation of network evolution and make more informed routing decisions.

## Proposed Approach

### Recurrent Deep Q-Network (DRQN)

The initial approach explores a Deep Recurrent Q-Network (DRQN), incorporating a recurrent neural network into the Deep Q-Network (DQN) architecture.

The recurrent component enables the agent to process sequences of observations and actions, allowing it to learn temporal relationships that may be useful when telemetry is delayed.

The recurrent agent maintains temporal context through its hidden state, allowing decisions to incorporate information from previous time steps.

## Technology Stack

The project primarily uses the following technologies:

- **Python** – Core implementation and experimentation.
- **PyTorch** – Neural network and DRQN implementation.
- **Deep Reinforcement Learning** – Learning routing policies.
- **Software-Defined Networking** – Network control and telemetry collection.
- **SDN Controller (Ryu)** – Integration with the network control plane.
- **Mininet** – Network emulation and experimentation.

*The technology stack may evolve as the research progresses.*

## Research Scope

The initial research focuses specifically on **delayed network telemetry** and its impact on DRL-based routing decisions.

Other challenges, such as missing or partially observable telemetry, are potential extensions and are not part of the initial research scope.

## Project Status

<ins>Under Development</ins>

This repository contains an ongoing research implementation. The proposed architecture, experimental setup, and implementation details may evolve as the research progresses.
