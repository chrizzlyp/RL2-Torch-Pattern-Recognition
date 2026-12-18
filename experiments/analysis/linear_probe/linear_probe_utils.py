"""Linear probe specific code for the hidden state analysis

The linear probe predicts the task parameter from a single hidden state with a ridge regression.
It is fitted on the single hidden states of all trials of the evenly spaced tasks. The
regularization strength λ is chosen by leave-one-task-out cross-validation: all hidden states of a
task are left out together, because the hidden states of the same task are very similar.

All hidden states of a task have the same value, so a ridge regression on any set of whole tasks
only needs a few sums per task (`task_statistics`). This makes the cross-validation fast, also for
170,000 hidden states.

Usage in a notebook inside experiments/analysis/linear_probe/<system>/:

    sys.path.insert(0, os.path.abspath(".."))
    from linear_probe_utils import ALPHAS, fit_probe
"""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PROBE_COLOR = "#eb6834"

# Tested values of λ, evenly spaced on a log scale from 10^-4 to 10^4
ALPHAS = np.logspace(-4, 4, 33)


def task_statistics(X, y, groups):
    """Number of rows, sum and Gram matrix of the hidden states of every task, and its value.

    The hidden states are shifted by their overall mean first. This does not change the probe,
    but keeps the variance of nearly constant hidden units precise.

    Parameters
    ----------
    X : ndarray, shape (N, H)
        Hidden states.
    y : ndarray, shape (N,)
        Task parameter of every row, the same for all rows of a task.
    groups : ndarray of int, shape (N,)
        Task of every row.

    Returns
    -------
    dict
        "tasks" (K,), "shift" (H,), "counts" (K,), "sums" (K, H), "grams" (K, H, H), "values" (K,)
    """
    tasks = np.unique(groups)
    shift = X.mean(axis=0)
    h_dim = X.shape[1]
    counts = np.zeros(len(tasks))
    sums = np.zeros((len(tasks), h_dim))
    grams = np.zeros((len(tasks), h_dim, h_dim))
    values = np.zeros(len(tasks))
    for i, task in enumerate(tasks):
        rows = groups == task
        if not np.all(y[rows] == y[rows][0]):
            raise ValueError("All rows of a task need the same value")
        shifted = X[rows] - shift
        counts[i] = rows.sum()
        sums[i] = shifted.sum(axis=0)
        grams[i] = shifted.T @ shifted
        values[i] = y[rows][0]
    return dict(tasks=tasks, shift=shift, counts=counts, sums=sums, grams=grams, values=values)


def ridge_weights(statistics, train, alphas=ALPHAS):
    """Weights and intercepts of the ridge regression on the rows of the tasks `train`, for every λ.

    The same model as make_pipeline(StandardScaler(), Ridge(alpha=λ)) fitted on these rows: every
    hidden unit is standardized with the mean and standard deviation of the training rows, so the
    penalty treats all units the same. One eigendecomposition ZᵀZ = V diag(e) Vᵀ gives the solution
    for every λ: w(λ) = V diag(1 / (e + λ)) Vᵀ Zᵀ (y - ȳ).

    Parameters
    ----------
    statistics : dict
        Output of `task_statistics`.
    train : ndarray of bool, shape (K,)
        Tasks to fit on.
    alphas : ndarray, shape (A,)

    Returns
    -------
    weights : ndarray, shape (A, H)
    intercepts : ndarray, shape (A,)
        Prediction of a shifted hidden state x = h - shift: weights @ x + intercepts.
    """
    counts, sums = statistics["counts"][train], statistics["sums"][train]
    grams, values = statistics["grams"][train], statistics["values"][train]

    n = counts.sum()
    mean = sums.sum(axis=0) / n
    covariance = grams.sum(axis=0) / n - np.outer(mean, mean)
    scale = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    scale[scale == 0] = 1.0  # constant units, as in StandardScaler
    y_mean = counts @ values / n
    cross = values @ sums / n - mean * y_mean  # covariance of every unit with the value

    # Standardized hidden states z = (x - mean) / scale: ZᵀZ and Zᵀ(y - ȳ) of the training rows
    eigenvalues, V = np.linalg.eigh(n * covariance / np.outer(scale, scale))
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    projected = V.T @ (n * cross / scale)
    weights = (projected[None, :] / (eigenvalues[None, :] + np.asarray(alphas)[:, None])) @ V.T / scale
    intercepts = y_mean - weights @ mean
    return weights, intercepts


def _cv_squared_errors(X, groups, statistics, tasks, alphas):
    """Leave-one-task-out sum of squared errors of every λ, using only the tasks in `tasks`."""
    squared_errors = np.zeros(len(alphas))
    for i in np.nonzero(tasks)[0]:
        train = tasks.copy()
        train[i] = False
        weights, intercepts = ridge_weights(statistics, train, alphas)
        rows = groups == statistics["tasks"][i]
        predicted = (X[rows] - statistics["shift"]) @ weights.T + intercepts  # (rows, A)
        squared_errors += ((predicted - statistics["values"][i]) ** 2).sum(axis=0)
    return squared_errors


def cv_errors(X, y, groups, alphas=ALPHAS):
    """Leave-one-task-out mean squared error of every λ.

    Parameters
    ----------
    X : ndarray, shape (N, H)
        Single hidden states.
    y : ndarray, shape (N,)
        Task parameter of every hidden state.
    groups : ndarray of int, shape (N,)
        Task of every hidden state; the hidden states of a task are left out together.
    alphas : ndarray, shape (A,)

    Returns
    -------
    ndarray, shape (A,)
    """
    statistics = task_statistics(X, y, groups)
    all_tasks = np.ones(len(statistics["tasks"]), dtype=bool)
    # The matrices are small, so a single BLAS thread is much faster than many competing ones
    with threadpool_limits(limits=1, user_api="blas"):
        return _cv_squared_errors(X, groups, statistics, all_tasks, alphas) / len(y)


def fit_probe(X, y, groups, alphas=ALPHAS):
    """Choose λ by leave-one-task-out cross-validation and fit the probe on all hidden states.

    Returns
    -------
    probe : sklearn Pipeline
        StandardScaler followed by Ridge with the selected λ, fitted on all rows.
    selected_alpha : float
    mse_per_alpha : ndarray, shape (A,)
        Leave-one-task-out mean squared error of every λ.
    """
    mse_per_alpha = cv_errors(X, y, groups, alphas)
    selected_alpha = float(alphas[np.argmin(mse_per_alpha)])
    probe = make_pipeline(StandardScaler(), Ridge(alpha=selected_alpha)).fit(X, y)
    return probe, selected_alpha, mse_per_alpha


def leave_one_task_out_predictions(X, y, groups, alphas=ALPHAS):
    """Predict the hidden states of every task with a probe fitted only on the other tasks.

    The probe of every task also chooses its λ only with the other tasks.

    Returns
    -------
    ndarray, shape (N,)
    """
    statistics = task_statistics(X, y, groups)
    num_tasks = len(statistics["tasks"])
    predicted = np.zeros(len(y))
    with threadpool_limits(limits=1, user_api="blas"):
        for i in range(num_tasks):
            others = np.arange(num_tasks) != i
            best = np.argmin(_cv_squared_errors(X, groups, statistics, others, alphas))
            weights, intercepts = ridge_weights(statistics, others, np.asarray(alphas)[best:best + 1])
            rows = groups == statistics["tasks"][i]
            predicted[rows] = (X[rows] - statistics["shift"]) @ weights[0] + intercepts[0]
    return predicted


def outside_training_range(X_train, X):
    """Rows of X with at least one hidden unit outside the range of that unit in X_train.

    A cheap check for single hidden states outside the training data. The distance to the nearest
    training hidden state would be too expensive for up to 170,000 rows.

    Parameters
    ----------
    X_train : ndarray, shape (N, H)
    X : ndarray, shape (M, H)

    Returns
    -------
    ndarray of bool, shape (M,)
    """
    return ((X < X_train.min(axis=0)) | (X > X_train.max(axis=0))).any(axis=1)
