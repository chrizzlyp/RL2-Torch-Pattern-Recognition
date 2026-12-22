import gymnasium as gym
from gymnasium.vector import SyncVectorEnv
from scipy.stats import qmc

import numpy as np

from typing import List, Dict, Any
import random

from agents.actor_critic import RL2ActorCritic
from agents.feature_extractor import RL2GRUFeatureExtractor
from utils.normalizers import RunningMeanStd1DNormalizer

from train import train_rl2_ppo

from ant_v5 import AntEnv, WIND_RANGE, GA_RANGE  # Ant-v5 with the extra parameters wind_mag and ga

import os

# Environment: Ant with a horizontal wind on the torso AND a changed gravitational acceleration.
#   wind_mag in [-5, 5]: < 0 pushes the ant to the left, > 0 to the right (the direction of the forward reward)
#   ga       in [8, 10]: gravitational acceleration in m/s^2 (Earth: 9.81)
# Observation: 27 values (qpos without x, y + qvel). The contact/external forces `cfrc_ext` are left out, because
# they contain the applied wind force and would reveal the task directly (see ant_v5.py).
# Action: 8 torques in [-1, 1]; episodes end when the ant's torso leaves z in [0.2, 1.0] or after 1000 steps.

ENV_KWARGS = {"include_cfrc_ext_in_observation": False}
OBS_DIM = 27

gym.register(
    'AntWithWindGA-v1',
    AntEnv,
    max_episode_steps=1000
)


def sample_tasks_train(num_envs: int = 4) -> List[Dict[str, Any]]:
    """
    Random task configurations: wind_mag ~ U[-5, 5], ga ~ U[8, 10].
    Each task is a dictionary that can be passed as kwargs to the environment.
    """
    tasks = []
    for _ in range(num_envs):
        tasks.append({
            "wind_mag": random.uniform(*WIND_RANGE),
            "ga": random.uniform(*GA_RANGE),
        })
    return tasks


def sample_tasks_eval(num_envs: int = 32, seed: int = 1) -> List[Dict[str, Any]]:
    """
    Deterministic evaluation tasks: scrambled Halton points mapped to wind_mag in [-5, 5] and ga in [8, 10].
    A fixed seed gives the same task set on every call, so eval results are comparable across runs.
    """
    u = qmc.Halton(d=2, scramble=True, seed=seed).random(num_envs)
    wind_values = WIND_RANGE[0] + (WIND_RANGE[1] - WIND_RANGE[0]) * u[:, 0]
    ga_values = GA_RANGE[0] + (GA_RANGE[1] - GA_RANGE[0]) * u[:, 1]

    return [
        {"wind_mag": float(w), "ga": float(g)}
        for w, g in zip(wind_values, ga_values)
    ]


def make_envs(task_configs: List[Dict[str, Any]]):
    def make_env(config):
        return lambda: gym.make("AntWithWindGA-v1", **config, **ENV_KWARGS)
    return SyncVectorEnv([make_env(cfg) for cfg in task_configs])


def ant_model_factory(h_dim=256):
    """
    Creates an RL² model specifically for Ant with wind and gravity.
    """
    # 1. Dimensions of Ant-v5
    state_dim = OBS_DIM
    action_dim = 8  # torques of the 8 hip and ankle hinges

    # 2. Normalizers
    state_norm = RunningMeanStd1DNormalizer(shape=(state_dim,), max_samples=5000)
    reward_norm = RunningMeanStd1DNormalizer(shape=(1,), max_samples=5000)

    # 3. Feature extractor: RL² sees state, previous action, previous reward, and done
    feature_extractor = RL2GRUFeatureExtractor(
        state_dim=state_dim,
        action_dim=action_dim,
        h_dim=h_dim,
        is_discrete=False,
        state_norm=state_norm,
        reward_norm=reward_norm
    )

    # 4. Actor-Critic model
    model = RL2ActorCritic(
        feat_extractor=feature_extractor,
        actor_mlp=(64, 64),
        critic_mlp=(64, 64)
    )

    return model


if __name__ == "__main__":

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    save_path = os.path.join(project_root, "checkpoints", "ant_wind_ga.pt")

    trained_model = train_rl2_ppo(
        model_factory=lambda: ant_model_factory(h_dim=256),
        sample_tasks_train=sample_tasks_train,
        make_envs_train=make_envs,
        sample_tasks_eval=sample_tasks_eval,
        make_envs_eval=make_envs,
        action_dim=8, action_low=-1, action_high=1,
        h_dim=256,
        is_discrete=False,
        num_envs=4,
        save_path=save_path,
        horizon=2000,
        total_updates=3000,
        eval_tasks_count=32,   # train_rl2_ppo calls sample_tasks_eval(eval_tasks_count); 10 by default
        )
