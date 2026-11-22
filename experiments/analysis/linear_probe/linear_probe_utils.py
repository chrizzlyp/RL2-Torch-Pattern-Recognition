"""Linear probe specific code for the hidden state analysis

The linear probe predicts the task parameter from the average hidden state of a trial with a
ridge regression. It is fitted on the average hidden states of all trials of the evenly spaced
tasks. The regularization strength λ is chosen by leave-one-task-out cross-validation: all trials
of a task are left out together, because the trials of the same task are very similar.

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


def ridge_predictions(X_train, y_train, X_test, alphas=ALPHAS):
    """Predictions of a ridge regression for every λ, fitted on standardized hidden states.

    Every hidden unit is standardized with the mean and standard deviation of the training rows,
    so the penalty treats all units the same. One eigendecomposition ZᵀZ = V diag(e) Vᵀ gives the
    solution for every λ: w(λ) = V diag(1 / (e + λ)) Vᵀ Zᵀ (y - ȳ), and the intercept is ȳ. This is
    the same model as make_pipeline(StandardScaler(), Ridge(alpha=λ)).

    Parameters
    ----------
    X_train : ndarray, shape (N, H)
    y_train : ndarray, shape (N,)
    X_test : ndarray, shape (M, H)
    alphas : ndarray, shape (A,)

    Returns
    -------
    ndarray, shape (A, M)
        Prediction of every test row for every λ.
    """
    scaler = StandardScaler().fit(X_train)
    Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)
    y_mean = y_train.mean()

    eigenvalues, V = np.linalg.eigh(Z_train.T @ Z_train)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    projected = V.T @ (Z_train.T @ (y_train - y_mean))                       # (H,)
    weights = (projected[None, :] / (eigenvalues[None, :] + np.asarray(alphas)[:, None])) @ V.T  # (A, H)
    return y_mean + weights @ Z_test.T


def cv_errors(X, y, groups, alphas=ALPHAS):
    """Leave-one-task-out mean squared error of every λ.

    Parameters
    ----------
    X : ndarray, shape (N, H)
        Average hidden state of every trial.
    y : ndarray, shape (N,)
        Task parameter of every trial.
    groups : ndarray of int, shape (N,)
        Task of every trial; the trials of a task are left out together.
    alphas : ndarray, shape (A,)

    Returns
    -------
    ndarray, shape (A,)
    """
    squared_errors = np.zeros(len(alphas))
    # The matrices are small, so a single BLAS thread is much faster than many competing ones
    with threadpool_limits(limits=1, user_api="blas"):
        for task in np.unique(groups):
            test = groups == task
            predicted = ridge_predictions(X[~test], y[~test], X[test], alphas)
            squared_errors += ((predicted - y[test][None, :]) ** 2).sum(axis=1)
    return squared_errors / len(y)


def fit_probe(X, y, groups, alphas=ALPHAS):
    """Choose λ by leave-one-task-out cross-validation and fit the probe on all trials.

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
    """Predict the trials of every task with a probe fitted only on the other tasks.

    The probe of every task also chooses its λ only with the other tasks.

    Returns
    -------
    ndarray, shape (N,)
    """
    predicted = np.zeros(len(y))
    for task in np.unique(groups):
        test = groups == task
        probe, _, _ = fit_probe(X[~test], y[~test], groups[~test], alphas)
        predicted[test] = probe.predict(X[test])
    return predicted
