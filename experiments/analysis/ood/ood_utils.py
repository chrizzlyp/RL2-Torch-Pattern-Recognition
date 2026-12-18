"""Code for the tasks outside the training range (out-of-distribution, OOD)

The agent plays tasks whose environment parameter lies outside the range it was trained on. A
single score tells whether a hidden state is unlike the hidden states of the training range: the
squared Mahalanobis distance to the nearest task mean (Lee et al., 2018). Every evenly spaced task
has its own mean, and all tasks share one covariance, the covariance of the hidden states around
the mean of their task. The score works on the whole hidden state, so it is the same for the
linear probe and for constrained Ward.

Usage in a notebook inside experiments/analysis/ood/<system>/:

    sys.path.insert(0, os.path.abspath("../.."))
    sys.path.insert(0, os.path.abspath(".."))
    from ood_utils import ood_tasks, fit_mahalanobis, mahalanobis_score
"""

import dataclasses

import numpy as np
from gymnasium.vector import VectorWrapper
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

from analysis_utils import collect

# Tasks outside the training range: the edge of the range times these factors, on both sides
OOD_FACTORS = np.round(np.arange(1.1, 1.85, 0.1), 2)


def ood_tasks(parameter_name, high, factors=OOD_FACTORS):
    """Tasks outside the training range [-high, high], on both sides.

    Parameters
    ----------
    parameter_name : str
        Keyword argument of the environment, e.g. "wind_mag".
    high : float
        Upper edge of the training range (the range is symmetric around 0).
    factors : ndarray, shape (F,)
        Multiples of the edge, all larger than 1.

    Returns
    -------
    values : ndarray, shape (2F,)
        Environment parameters in increasing order, from -high * max(factors) to high * max(factors).
    factors : ndarray, shape (2F,)
        Factor of every task.
    tasks : list[dict], length 2F
        One dict of environment keyword arguments per task.
    """
    factors = np.asarray(factors, dtype=float)
    task_factors = np.concatenate([factors[::-1], factors])
    values = np.concatenate([-high * factors[::-1], high * factors])
    return values, task_factors, [{parameter_name: float(value)} for value in values]


def fit_mahalanobis(hidden_states, task_idx):
    """Mean of every task and the shared covariance of the hidden states around their task mean.

    The covariance is estimated with Ledoit-Wolf shrinkage, so that it can be inverted even if
    some hidden units hardly change.

    Parameters
    ----------
    hidden_states : ndarray, shape (N, H)
    task_idx : ndarray of int, shape (N,)
        Task (0 .. K-1) of every hidden state.

    Returns
    -------
    means_w : ndarray, shape (K, H)
        Task means, multiplied with L.
    L : ndarray, shape (H, H)
        Cholesky factor of the inverse covariance (inverse covariance = L @ L.T), so that the
        Mahalanobis distance becomes a Euclidean distance after multiplying with L.
    """
    hidden_states = np.asarray(hidden_states, dtype=np.float64)
    K = int(task_idx.max()) + 1
    means = np.stack([hidden_states[task_idx == k].mean(axis=0) for k in range(K)])
    deviations = hidden_states - means[task_idx]
    precision = LedoitWolf(assume_centered=True).fit(deviations).precision_
    L = np.linalg.cholesky(precision)
    return means @ L, L


def mahalanobis_score(hidden_states, means_w, L, chunk=50_000):
    """Squared Mahalanobis distance of every hidden state to the nearest task mean.

    Parameters
    ----------
    hidden_states : ndarray, shape (N, H)
    means_w, L : from `fit_mahalanobis`
    chunk : int
        Rows per step, so that the memory stays small for many hidden states.

    Returns
    -------
    ndarray, shape (N,)
    """
    hidden_states = np.asarray(hidden_states, dtype=np.float64)
    mean_norms = (means_w ** 2).sum(axis=1)
    scores = np.empty(len(hidden_states))
    for start in range(0, len(hidden_states), chunk):
        Z = hidden_states[start:start + chunk] @ L
        d2 = (Z ** 2).sum(axis=1)[:, None] - 2 * Z @ means_w.T + mean_norms[None]
        scores[start:start + chunk] = d2.min(axis=1)
    return scores


def per_trial_mean(values, data, num_tasks, num_trials):
    """Average of a value over the rows of every task and trial.

    Parameters
    ----------
    values : ndarray, shape (N,) or (N, H)
        One value or vector per row of `data`.
    data : dict of ndarray
        Rows with "task_idx" and "trial", as returned by `collect` (after `select`).

    Returns
    -------
    ndarray, shape (num_tasks, num_trials) or (num_tasks, num_trials, H)
    """
    values = np.asarray(values, dtype=np.float64)
    trial_id = data["task_idx"] * num_trials + data["trial"]
    counts = np.bincount(trial_id, minlength=num_tasks * num_trials)
    if values.ndim == 1:
        sums = np.bincount(trial_id, weights=values, minlength=num_tasks * num_trials)
        return (sums / counts).reshape(num_tasks, num_trials)
    sums = np.zeros((num_tasks * num_trials, values.shape[1]))
    np.add.at(sums, trial_id, values)
    return (sums / counts[:, None]).reshape(num_tasks, num_trials, -1)


def auroc(in_scores, out_scores):
    """Probability that a task outside the range has a higher score than a task inside it."""
    labels = np.r_[np.zeros(len(in_scores)), np.ones(len(out_scores))]
    return roc_auc_score(labels, np.r_[in_scores, out_scores])


def threshold_95(in_scores):
    """Threshold below which 95 % of the scores inside the training range lie."""
    return np.quantile(in_scores, 0.95)


def fpr_at_95(in_scores, out_scores):
    """Share of the tasks outside the range that are not detected (FPR@95).

    The threshold keeps 95 % of the tasks inside the range below it.
    """
    return np.mean(np.asarray(out_scores) <= threshold_95(in_scores))


class EpisodeReturns(VectorWrapper):
    """Records the return of every finished episode of every environment of a vector environment.

    In the vector environment, the step right after an episode ended only resets the environment
    (reward 0), so it is not counted as a step of the new episode.
    """

    def __init__(self, env):
        super().__init__(env)
        self.episodes = []  # (environment index, return, length)
        self._return = np.zeros(self.num_envs)
        self._length = np.zeros(self.num_envs, dtype=int)
        self._after_done = np.zeros(self.num_envs, dtype=bool)

    def reset(self, **kwargs):
        self._return[:] = 0.0
        self._length[:] = 0
        self._after_done[:] = False
        return self.env.reset(**kwargs)

    def step(self, actions):
        obs, reward, terminated, truncated, info = self.env.step(actions)
        counted = ~self._after_done
        self._return[counted] += np.asarray(reward)[counted]
        self._length[counted] += 1
        done = np.logical_or(terminated, truncated)
        for i in np.flatnonzero(done):
            self.episodes.append((i, self._return[i], self._length[i]))
            self._return[i] = 0.0
            self._length[i] = 0
        self._after_done = done
        return obs, reward, terminated, truncated, info


def collect_with_returns(model, system, tasks, n_trials, steps=1024, stride=4, seed=0):
    """`collect` that also records the return of every finished episode.

    The hidden states are exactly the same as with `collect`. The last episode of a trial is
    usually cut off by the end of the trial and is not recorded.

    Returns
    -------
    data : dict of ndarray
        As returned by `collect`.
    episodes : dict of ndarray, one row per finished episode
        "task_idx", "trial", "return", "length".
    """
    recorders = []

    def make_envs(task_configs):
        envs = EpisodeReturns(system.make_envs(task_configs))
        recorders.append(envs)
        return envs

    data = collect(
        model, dataclasses.replace(system, make_envs=make_envs), tasks, n_trials, steps, stride, seed
    )
    episodes = recorders[0].episodes
    env_idx = np.array([e[0] for e in episodes], dtype=int)
    return data, {
        "task_idx": env_idx // n_trials,
        "trial": env_idx % n_trials,
        "return": np.array([e[1] for e in episodes], dtype=float),
        "length": np.array([e[2] for e in episodes], dtype=int),
    }


def mean_return_per_task(episodes, num_tasks):
    """Average return of the finished episodes of every task, NaN for a task without one."""
    sums = np.bincount(episodes["task_idx"], weights=episodes["return"], minlength=num_tasks)
    counts = np.bincount(episodes["task_idx"], minlength=num_tasks)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
