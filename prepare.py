"""
Fixed evaluation harness for autoresearch-poker.
DO NOT MODIFY this file — the agent only modifies train.py.

Provides:
- make_env(seed)              — creates rlcard no-limit-holdem environment
- make_random_opponent(env)   — returns a RandomAgent
- evaluate_bb_per_hand(agent, num_hands) — ground-truth metric
- get_device()                — returns best available torch device
"""

import torch
import numpy as np
import rlcard
from rlcard.agents import RandomAgent

# ── Fixed constants ──────────────────────────────────────────────────────────
TIME_BUDGET = 300        # 5 minutes training wall clock
EVAL_HANDS = 50_000      # hands for evaluation (~±0.08 bb/hand 95% CI)
ENV_ID = 'no-limit-holdem'
SEED = 42
NUM_ACTIONS = None       # set lazily after env creation
# ─────────────────────────────────────────────────────────────────────────────


def get_device():
    """Return the best available torch device (MPS > CUDA > CPU)."""
    if torch.backends.mps.is_available():
        return torch.device('mps')
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def make_env(seed=SEED):
    """Create and return an rlcard no-limit-holdem environment."""
    env = rlcard.make(ENV_ID, config={'seed': seed})
    global NUM_ACTIONS
    NUM_ACTIONS = env.num_actions
    return env


def make_random_opponent(env):
    """Return a RandomAgent compatible with the given environment."""
    return RandomAgent(num_actions=env.num_actions)


def evaluate_bb_per_hand(env, agent, num_hands=EVAL_HANDS):
    """
    Evaluate agent against a random opponent over num_hands hands.
    Returns average big blinds won per hand (higher = better).

    The agent plays as player 0. The random opponent plays as player 1.
    In no-limit-holdem the big blind is 2 chips (small blind=1, big blind=2).
    """
    random_opponent = make_random_opponent(env)
    env.set_agents([agent, random_opponent])

    big_blind = 2  # rlcard no-limit-holdem default
    total_payoff = 0.0

    for _ in range(num_hands):
        trajectories, payoffs = env.run(is_training=False)
        total_payoff += payoffs[0]

    bb_per_hand = total_payoff / (num_hands * big_blind)
    return bb_per_hand
