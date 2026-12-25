"""
Shared code for the hidden state analysis of the RL² agents

Usage in a notebook inside experiments/analysis/<method>/<system>/:

    sys.path.insert(0, os.path.abspath("../.."))
    from analysis_utils import SYSTEMS, load_model, collect_avg_hidden_states

    system = SYSTEMS["cartpole"]
    model = load_model(system)
"""

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from scipy.stats import qmc
from sklearn.covariance import LedoitWolf

# Project folders, independent of the folder the notebook runs in
ANALYSIS_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = ANALYSIS_DIR.parent
ROOT_DIR = EXPERIMENTS_DIR.parent
# Trained RL² models (.pt) in the project's checkpoints/
MODEL_DIR = ROOT_DIR / "checkpoints"
# Results of the analysis notebooks (cluster models, probes, hidden states, scores)
CHECKPOINT_DIR = ANALYSIS_DIR / "checkpoints"

# The system files live in experiments/, the agent and utils in the project root
for path in (ROOT_DIR, EXPERIMENTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import ant_wind_ga
import cartpole_wind
import halfcheetah_action
import hopper_wind_ga
import pendulum_wind


@dataclass(frozen=True)
class System:
    model_factory: Callable
    make_envs: Callable
    sample_tasks_eval: Callable  # evenly spaced tasks
    sample_tasks_train: Callable  # random tasks as in training
    checkpoint: str  # file name in checkpoints/
    # Task parameter: the environment variable that defines a task, or a tuple of several
    parameter_name: str | tuple
    is_discrete: bool
    action_dim: int
    action_low: Optional[float] = None
    action_high: Optional[float] = None


SYSTEMS = {
    "cartpole": System(
        model_factory=cartpole_wind.cartpole_model_factory,
        make_envs=cartpole_wind.make_envs,
        sample_tasks_eval=cartpole_wind.sample_tasks_eval,
        sample_tasks_train=cartpole_wind.sample_tasks_train,
        checkpoint="cartpole_wind.pt",
        parameter_name="wind_mag",
        is_discrete=True,
        action_dim=2,
    ),
    "pendulum": System(
        model_factory=pendulum_wind.pendulum_model_factory,
        make_envs=pendulum_wind.make_envs,
        sample_tasks_eval=pendulum_wind.sample_tasks_eval,
        sample_tasks_train=pendulum_wind.sample_tasks_train,
        checkpoint="pendulum_wind.pt",
        parameter_name="wind_torque",
        is_discrete=False,
        action_dim=1,
        action_low=-2.0,
        action_high=2.0,
    ),
    "halfcheetah": System(
        model_factory=halfcheetah_action.halfcheetah_model_factory,
        make_envs=halfcheetah_action.make_envs,
        sample_tasks_eval=halfcheetah_action.sample_tasks_eval,
        sample_tasks_train=halfcheetah_action.sample_tasks_train,
        checkpoint="halfcheetah.pt",
        parameter_name="a_m",
        is_discrete=False,
        action_dim=6,
        action_low=-1.0,
        action_high=1.0,
    ),
    # Two task parameters: wind on the torso and gravitational acceleration
    "hopper": System(
        model_factory=hopper_wind_ga.hopper_model_factory,
        make_envs=hopper_wind_ga.make_envs,
        sample_tasks_eval=hopper_wind_ga.sample_tasks_eval,
        sample_tasks_train=hopper_wind_ga.sample_tasks_train,
        checkpoint="hopper_wind_ga.pt",
        parameter_name=("wind_mag", "ga"),
        is_discrete=False,
        action_dim=3,
        action_low=-1.0,
        action_high=1.0,
    ),
    "ant": System(
        model_factory=ant_wind_ga.ant_model_factory,
        make_envs=ant_wind_ga.make_envs,
        sample_tasks_eval=ant_wind_ga.sample_tasks_eval,
        sample_tasks_train=ant_wind_ga.sample_tasks_train,
        checkpoint="ant_wind_ga.pt",
        parameter_name=("wind_mag", "ga"),
        is_discrete=False,
        action_dim=8,
        action_low=-1.0,
        action_high=1.0,
    ),
}


def set_seeds(seed):
    """CartPole, Hopper and Ant sample their random tasks with random, Pendulum and HalfCheetah with np.random"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def task_parameters(system, task_configs):
    """Task parameter of every task config (e.g. the wind magnitude) as an array.

    Shape (n,) for one parameter, (n, d) for d parameters, in the order of `parameter_name`.
    """
    if isinstance(system.parameter_name, str):
        return np.array([cfg[system.parameter_name] for cfg in task_configs])
    return np.array([[cfg[name] for name in system.parameter_name] for cfg in task_configs])


def load_model(system):
    """Create the RL2 model of a system and load its trained weights"""
    model = system.model_factory()
    checkpoint = torch.load(
        MODEL_DIR / system.checkpoint, map_location=torch.device("cpu")
    )

    # Support both checkpoint formats
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    # Evaluation mode: the state and reward normalizers are not updated during the rollouts
    model.eval()
    return model


def select_action(system, policy_out):
    """
    Discrete: the action with the highest logit
    Continuous: the mean of the policy, squashed into the action range like in training
    """
    if system.is_discrete:
        return torch.argmax(policy_out, dim=-1).squeeze(0)

    mu, _ = policy_out
    mu = mu.squeeze(0)

    if system.action_low is None or system.action_high is None:
        return mu

    scale = (system.action_high - system.action_low) / 2.0
    bias = (system.action_high + system.action_low) / 2.0
    return scale * torch.tanh(mu) + bias


def collect_avg_hidden_states(model, system, envs, seed, steps=3000):
    """Play every task of envs for steps and average the GRU hidden state per task.

    The hidden state starts at zero and is not reset between episodes, because the task
    (e.g. the wind) stays the same. The last action and reward are passed on after an
    episode ends and only the done flag marks the episode boundary. The seed fixes the
    initial states of the environments so the rollout is reproducible.

    Returns an array of shape (number of tasks, h_dim).
    """
    num_envs = envs.num_envs
    h_dim = model.feat_extractor.h_dim

    obs, _ = envs.reset(seed=seed)

    hidden_state = torch.zeros(1, num_envs, h_dim)
    if system.is_discrete:
        prev_action = torch.zeros(num_envs, dtype=torch.long)
    else:
        prev_action = torch.zeros(num_envs, system.action_dim)
    prev_reward = torch.zeros(num_envs, 1)
    prev_done = torch.ones(num_envs, 1)

    # Sum of the hidden states over all steps one row per task
    hidden_sum = np.zeros((num_envs, h_dim), dtype=np.float64)

    with torch.no_grad():
        for _ in range(steps):
            policy_out, _, hidden_state = model(
                torch.tensor(obs).view(1, num_envs, -1).float(),
                prev_action.unsqueeze(0),
                prev_reward.view(1, num_envs, 1),
                prev_done.view(1, num_envs, 1),
                hidden_state,
            )

            hidden_sum += hidden_state.squeeze(0).cpu().numpy()

            action = select_action(system, policy_out)
            obs, reward, terminated, truncated, _ = envs.step(action.cpu().numpy())

            # Update the RL2 context (no reset of action and reward after an episode ends)
            done = np.logical_or(terminated, truncated)
            prev_action = action
            prev_reward = torch.tensor(reward, dtype=torch.float32).unsqueeze(1)
            prev_done = torch.tensor(done, dtype=torch.float32).unsqueeze(1)

    # The model computes in float32, so the average is stored in float32 as well
    return (hidden_sum / steps).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Trials as in training, shared by K-Means, the linear probe and constrained Ward clustering.
# The code is taken from the constrained Ward notebook of Z. Fang.
# ---------------------------------------------------------------------------------------------

def make_task_set(bounds, n, seed=0):
    """Draw task-parameter vectors that cover a box evenly.

    One parameter: an evenly spaced grid, end points included.  Several parameters: a scrambled
    Halton sequence (even coverage for any number of points).

    Parameters
    ----------
    bounds : dict[str, tuple[float, float]]
        {parameter name: (low, high)}, d entries.  The names must be keyword arguments of the
        environment.
    n : int
        Number of tasks K to generate.
    seed : int, default 0
        Seed of the scrambled Halton sequence (ignored when d == 1).

    Returns
    -------
    keys : list[str], length d
        Parameter names, in the order of the columns of `theta`.
    theta : ndarray, shape (n, d)
        One task per row, in the original units (low <= value <= high).
    """
    keys = list(bounds)
    lo = np.array([bounds[k][0] for k in keys], dtype=float)
    hi = np.array([bounds[k][1] for k in keys], dtype=float)
    if len(keys) == 1:
        u = np.linspace(0.0, 1.0, n)[:, None]
    else:
        u = qmc.Halton(d=len(keys), scramble=True, seed=seed).random(n)
    return keys, lo + u * (hi - lo)


@torch.no_grad()
def collect(model, system, tasks, n_trials, steps=1024, stride=4, seed=0):
    """Roll out `n_trials` independent trials for every task and store the GRU hidden states.

    The hidden state starts at zero in every trial and is not reset at episode boundaries. The
    agent acts deterministically (`select_action`), so this works for all systems.

    Parameters
    ----------
    model : torch.nn.Module
        RL2 policy of the system.
    system : analysis_utils.System
        System that creates the environments and defines the action space.
    tasks : list[dict], length K
        One dict of environment keyword arguments per task, e.g. {"wind_mag": 1.3}.
    n_trials : int
        Independent trials per task.
    steps : int, default 1024
        Length of a trial in environment steps (several episodes follow each other in a trial).
    stride : int, default 4
        Store every `stride`-th step, because h[t + 1] is highly correlated with h[t].
    seed : int, default 0
        Seed for the environment reset and for torch.

    Returns
    -------
    dict of ndarray
        N = K * n_trials * S rows, with S = ceil(steps / stride) stored steps per trial.
            "h"         (N, H)  hidden state after the model processed step t
            "task_idx"  (N,)    task index in 0 .. K-1
            "trial"     (N,)    trial index in 0 .. n_trials-1
            "t"         (N,)    step inside the trial (0, stride, 2 * stride, ...)
            "prev_done" (N,)    1.0 at t = 0 and on the step right after an episode ended
    """
    model.eval()
    K = len(tasks)
    n_env = K * n_trials
    envs = system.make_envs([dict(task) for task in tasks for _ in range(n_trials)])

    torch.manual_seed(seed)
    obs, _ = envs.reset(seed=seed)

    h = None
    if system.is_discrete:
        prev_a = torch.zeros(n_env, dtype=torch.long)
    else:
        prev_a = torch.zeros(n_env, system.action_dim)
    prev_r = np.zeros(n_env, dtype=np.float32)
    prev_done = np.ones(n_env, dtype=np.float32)

    store_steps = list(range(0, steps, stride))
    H = np.zeros((n_env, len(store_steps), model.h_dim), dtype=np.float32)
    PD = np.zeros((n_env, len(store_steps)), dtype=np.float32)

    j = 0
    for t in range(steps):
        policy_out, _, h = model(
            torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0),
            prev_a.unsqueeze(0),
            torch.as_tensor(prev_r).view(1, n_env, 1),
            torch.as_tensor(prev_done).view(1, n_env, 1),
            h,
        )
        action = select_action(system, policy_out)

        if t % stride == 0:
            H[:, j] = h.squeeze(0).cpu().numpy()
            PD[:, j] = prev_done
            j += 1

        obs, reward, terminated, truncated, _ = envs.step(action.cpu().numpy())
        prev_a = action
        prev_r = np.asarray(reward, dtype=np.float32)
        prev_done = np.logical_or(terminated, truncated).astype(np.float32)
    envs.close()

    S = len(store_steps)
    return {
        "h": H.reshape(-1, model.h_dim),
        "task_idx": np.repeat(np.repeat(np.arange(K), n_trials), S),
        "trial": np.repeat(np.tile(np.arange(n_trials), K), S),
        "t": np.tile(np.asarray(store_steps), n_env),
        "prev_done": PD.reshape(-1),
    }


def select(data, mask):
    """Keep only the rows of every array in `data` where `mask` is True."""
    return {key: values[mask] for key, values in data.items()}


# Ranges of steps within a trial for the evaluation of single hidden states over time, the same
# for all analysis methods (the last range is open-ended)
TIME_BINS = [0, 32, 64, 128, 256, 512, 1024, 10 ** 9]


def task_means(trial_means, trial_counts, trials=None):
    """Average hidden state of every task over its trials.

    The average of every trial is weighted by its number of kept hidden states, so the result is
    the average of all kept hidden states of the task in these trials.

    Parameters
    ----------
    trial_means : ndarray, shape (K, n_trials, H)
        Average hidden state of every task and trial.
    trial_counts : ndarray, shape (K, n_trials)
        Number of kept hidden states of every task and trial.
    trials : ndarray of bool, shape (n_trials,), optional
        Trials to use; all trials if None.

    Returns
    -------
    ndarray, shape (K, H)
    """
    if trials is None:
        trials = np.ones(trial_means.shape[1], dtype=bool)
    weights = trial_counts[:, trials].astype(np.float64)
    sums = (trial_means[:, trials].astype(np.float64) * weights[:, :, None]).sum(axis=1)
    return sums / weights.sum(axis=1, keepdims=True)


def within_task_whitening(hidden_states, task_idx):
    """Whitening matrix of the covariance of the hidden states around the mean of their task.

    All tasks share one covariance, estimated with Ledoit-Wolf shrinkage so that it can be
    inverted even if some hidden units hardly change. After multiplying with the returned matrix,
    the Euclidean distance is the Mahalanobis distance. K-Means and the OOD score use it.

    Parameters
    ----------
    hidden_states : ndarray, shape (N, H)
    task_idx : ndarray of int, shape (N,)
        Task (0 .. K-1) of every hidden state.

    Returns
    -------
    L : ndarray, shape (H, H)
        Cholesky factor of the inverse covariance (inverse covariance = L @ L.T).
    """
    hidden_states = np.asarray(hidden_states, dtype=np.float64)
    K = int(task_idx.max()) + 1
    means = np.stack([hidden_states[task_idx == k].mean(axis=0) for k in range(K)])
    deviations = hidden_states - means[task_idx]
    precision = LedoitWolf(assume_centered=True).fit(deviations).precision_
    return np.linalg.cholesky(precision)
