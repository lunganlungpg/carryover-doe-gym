"""Sequential design of crossover trials as a Gymnasium environment."""

import gymnasium as gym

from .env import CrossoverEnv
from .model import Precision, Trial
from .policies import (
    FEATURES,
    FixedPlan,
    LinearPolicy,
    Rollout,
    cross_entropy,
    evaluate,
    features,
    greedy,
    random_policy,
    run,
    williams,
)

gym.register(id="carryovergym/Crossover-v0", entry_point="carryovergym.env:CrossoverEnv")

__all__ = [
    "FEATURES",
    "CrossoverEnv",
    "FixedPlan",
    "LinearPolicy",
    "Precision",
    "Rollout",
    "Trial",
    "cross_entropy",
    "evaluate",
    "features",
    "greedy",
    "random_policy",
    "run",
    "williams",
]
__version__ = "0.1.0"
