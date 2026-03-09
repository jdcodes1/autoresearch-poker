"""
DQN training script for no-limit Texas Hold'em.
The agent modifies this file: architecture, hyperparameters, training loop.
"""

import time
import numpy as np
from rlcard.agents import DQNAgent
from rlcard.utils import reorganize
from prepare import (
    make_env, evaluate_bb_per_hand, get_device,
    TIME_BUDGET, EVAL_HANDS, SEED,
)

# ── Hyperparameters (agent edits these) ──────────────────────────────────────
MLP_LAYERS = [128, 128]
LEARNING_RATE = 3e-4
REPLAY_MEMORY_SIZE = 50_000
REPLAY_MEMORY_INIT_SIZE = 500
BATCH_SIZE = 128
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 10_000
UPDATE_TARGET_EVERY = 2000
DISCOUNT_FACTOR = 0.99
TRAIN_EVERY = 1
# ─────────────────────────────────────────────────────────────────────────────

def main():
    total_start = time.time()
    device = get_device()
    env = make_env(seed=SEED)

    # Create DQN agent
    agent = DQNAgent(
        num_actions=env.num_actions,
        state_shape=env.state_shape[0],
        mlp_layers=MLP_LAYERS,
        learning_rate=LEARNING_RATE,
        replay_memory_size=REPLAY_MEMORY_SIZE,
        replay_memory_init_size=REPLAY_MEMORY_INIT_SIZE,
        batch_size=BATCH_SIZE,
        epsilon_start=EPSILON_START,
        epsilon_end=EPSILON_END,
        epsilon_decay_steps=EPSILON_DECAY_STEPS,
        update_target_estimator_every=UPDATE_TARGET_EVERY,
        discount_factor=DISCOUNT_FACTOR,
        train_every=TRAIN_EVERY,
        device=device,
    )

    # Set agents: DQN as player 0, random as player 1
    from rlcard.agents import RandomAgent
    random_opponent = RandomAgent(num_actions=env.num_actions)
    env.set_agents([agent, random_opponent])

    # Count parameters
    num_params = sum(p.numel() for p in agent.q_estimator.qnet.parameters())

    # ── Training loop (wall-clock bounded) ───────────────────────────────
    print(f"Training on {device} for {TIME_BUDGET}s...")
    train_start = time.time()
    num_episodes = 0

    while time.time() - train_start < TIME_BUDGET:
        # Run one episode
        trajectories, payoffs = env.run(is_training=True)

        # Reorganize into transitions and feed to agent
        trajectories = reorganize(trajectories, payoffs)
        for ts in trajectories[0]:
            agent.feed(ts)

        num_episodes += 1

    training_seconds = time.time() - train_start

    # ── Evaluation ───────────────────────────────────────────────────────
    print(f"Evaluating over {EVAL_HANDS} hands...")
    eval_env = make_env(seed=SEED + 1000)
    bb_per_hand = evaluate_bb_per_hand(eval_env, agent, num_hands=EVAL_HANDS)

    total_seconds = time.time() - total_start

    # ── Summary ──────────────────────────────────────────────────────────
    print("---")
    print(f"bb_per_hand:      {bb_per_hand:.6f}")
    print(f"training_seconds: {training_seconds:.1f}")
    print(f"total_seconds:    {total_seconds:.1f}")
    print(f"num_episodes:     {num_episodes}")
    print(f"num_params:       {num_params}")
    print(f"mlp_layers:       {MLP_LAYERS}")

if __name__ == "__main__":
    main()
