"""Constrained Ward clustering of the hidden states

Based on the notebook hidden_states_clustering_cartpole_wind.ipynb by Z. Fang. The tasks are
clustered, so all hidden states of a task belong to the same cluster, and only clusters of
neighbouring tasks can be merged.

Usage in a notebook inside experiments/analysis/constrained_ward/<system>/:

    sys.path.insert(0, os.path.abspath("../.."))
    sys.path.insert(0, os.path.abspath(".."))
    from constrained_ward_utils import make_task_set, collect, cv_select
"""

import pickle
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingRegressor

# The trials are shared by all analysis methods, so they are collected in analysis_utils
from analysis_utils import TIME_BINS, collect, make_task_set, select

# Color of constrained Ward in all plots: third categorical slot, after K-Means (blue, #2a78d6)
# and the linear probe (orange, #eb6834), so the three methods can be told apart in the thesis
WARD_COLOR = "#1baf7a"


def to_unit(theta, bounds):
    """Scale task parameters to [0, 1] per parameter, so that distances are comparable.

    Parameters
    ----------
    theta : array_like, shape (d,) or (M, d)
        Parameter vector(s) in the original units.
    bounds : dict[str, tuple[float, float]]
        {parameter name: (low, high)}, d entries, in the same order as the columns of `theta`.

    Returns
    -------
    ndarray, same shape as `theta`
        (theta - low) / (high - low), column by column.
    """
    lo = np.array([b[0] for b in bounds.values()], dtype=float)
    hi = np.array([b[1] for b in bounds.values()], dtype=float)
    return (np.asarray(theta, dtype=float) - lo) / (hi - lo)


def task_graph(theta_u, n_neighbors=None):
    """Boolean adjacency matrix of tasks that are neighbours in parameter space.

    One parameter: a chain of the tasks sorted by their value.  Several parameters: a symmetrised
    k-nearest-neighbour graph, with the number of neighbours raised until the graph is connected.

    Parameters
    ----------
    theta_u : ndarray, shape (K, d)
        Task parameters scaled to [0, 1] (see `to_unit`).
    n_neighbors : int or None, default None
        Starting number of neighbours per task when d > 1 (None -> 2 * d + 2).  Ignored if d == 1.

    Returns
    -------
    adj : ndarray of bool, shape (K, K)
        Symmetric; adj[i, j] is True if tasks i and j are neighbours.  The diagonal is False.
    """
    K, d = theta_u.shape
    adj = np.zeros((K, K), dtype=bool)
    if d == 1:
        o = np.argsort(theta_u[:, 0])
        adj[o[:-1], o[1:]] = True
        return adj | adj.T
    D = ((theta_u[:, None] - theta_u[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    order = np.argsort(D, axis=1)
    k = n_neighbors or 2 * d + 2
    while True:
        adj[:] = False
        rows = np.repeat(np.arange(K), k)
        adj[rows, order[:, :k].ravel()] = True
        adj |= adj.T
        if connected_components(adj, directed=False)[0] == 1 or k >= K - 1:
            return adj
        k += 1


@dataclass
class Projector:
    """Affine map from hidden states to the whitened LDA space: z = (x - xbar) @ A.

    Attributes
    ----------
    xbar : ndarray, shape (H,)
        Mean of the hidden states the projector was fitted on.
    A : ndarray, shape (H, D)
        LDA directions followed by whitening (A = B @ Sigma^(-1/2)).  D = number of LDA directions.
    """
    xbar: np.ndarray
    A: np.ndarray

    def __call__(self, X):
        """Project hidden states.

        Parameters
        ----------
        X : array_like, shape (N, H) or (H,)
            Hidden state(s).

        Returns
        -------
        ndarray, shape (N, D) or (D,)
            Whitened coordinates, float64.
        """
        return (np.asarray(X, dtype=np.float64) - self.xbar) @ self.A


def fit_projector(X, task_idx, dim=4):
    """LDA on the task labels, then whiten with the pooled within-task covariance.

    Parameters
    ----------
    X : array_like, shape (N, H)
        Hidden states.
    task_idx : ndarray of int, shape (N,)
        Task index (0 .. K-1) of every row; used as the class label for LDA.
    dim : int, default 4
        Number of LDA directions to keep.  The result has D = min(dim, H, K - 1) directions, because
        LDA has at most K - 1 useful directions.

    Returns
    -------
    Projector
        With xbar of shape (H,) and A of shape (H, D).
    """
    X = np.asarray(X, dtype=np.float64)
    lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(X, task_idx)
    dim = int(min(dim, lda.scalings_.shape[1], len(np.unique(task_idx)) - 1))
    B = lda.scalings_[:, :dim]
    xbar = X.mean(0)
    Z = (X - xbar) @ B

    K = int(task_idx.max()) + 1
    cnt = np.bincount(task_idx, minlength=K).astype(float)
    mu = np.zeros((K, dim))
    np.add.at(mu, task_idx, Z)
    mu /= np.maximum(cnt, 1)[:, None]
    Zc = Z - mu[task_idx]
    W = Zc.T @ Zc / len(Zc)
    evals, evecs = np.linalg.eigh(W)
    Wih = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-12))) @ evecs.T
    return Projector(xbar=xbar, A=B @ Wih)


def task_stats(Z, task_idx, K):
    """Per-task sufficient statistics of the projected hidden states.

    Parameters
    ----------
    Z : ndarray, shape (N, D)
        Projected (whitened) hidden states.
    task_idx : ndarray of int, shape (N,)
        Task index (0 .. K-1) of every row.
    K : int
        Number of tasks.

    Returns
    -------
    n : ndarray, shape (K,)
        Number of rows of each task.
    s : ndarray, shape (K, D)
        Sum of the rows of each task.
    q : ndarray, shape (K,)
        Sum of the squared norms |z|^2 of the rows of each task.
    """
    n = np.bincount(task_idx, minlength=K).astype(float)
    s = np.zeros((K, Z.shape[1]))
    np.add.at(s, task_idx, Z)
    q = np.bincount(task_idx, weights=(Z ** 2).sum(1), minlength=K)
    return n, s, q



def cluster_sse(labels, n, s, q):
    """Total within-cluster squared error of a clustering of the tasks.

    For a cluster c the error is sum(q) - |sum(s)|^2 / sum(n) over its tasks, i.e. the squared
    distance of all its rows to the cluster mean.

    Parameters
    ----------
    labels : ndarray of int, shape (K,)
        Cluster index (0 .. k-1) of every task.
    n : ndarray, shape (K,)
        Rows per task (see `task_stats`).
    s : ndarray, shape (K, D)
        Sum of the rows per task.
    q : ndarray, shape (K,)
        Sum of squared norms per task.

    Returns
    -------
    float
        Sum of the errors of all clusters.
    """
    k = labels.max() + 1
    N = np.bincount(labels, weights=n, minlength=k)
    Q = np.bincount(labels, weights=q, minlength=k)
    S = np.zeros((k, s.shape[1]))
    np.add.at(S, labels, s)
    return float((Q - (S ** 2).sum(1) / np.maximum(N, 1e-12)).sum())


def _relabel(labels, theta_u):
    """Number the clusters by the position of their tasks along the first parameter.

    Parameters
    ----------
    labels : ndarray of int, shape (K,)
        Cluster ids (any integers, not necessarily consecutive).
    theta_u : ndarray, shape (K, d)
        Task parameters scaled to [0, 1]; only column 0 is used.

    Returns
    -------
    ndarray of int, shape (K,)
        Ids 0 .. k-1, increasing with the mean value of the first parameter of the cluster's tasks.
    """
    ids = np.unique(labels)
    pos = [theta_u[labels == i, 0].mean() for i in ids]
    new = np.empty_like(labels)
    for r, i in enumerate(np.argsort(pos)):
        new[labels == ids[i]] = r
    return new



def constrained_ward(n, s, adj, k_max):
    """Agglomerative clustering of the tasks (Ward criterion) that may only merge clusters that touch
    in the task graph.

    Starts with one cluster per task and repeatedly merges the two touching clusters whose merge
    increases the squared error least.

    Parameters
    ----------
    n : ndarray, shape (K,)
        number of examples (hidden states) per task (see `task_stats`).
    s : ndarray, shape (K, D)
        Sum of the rows per task.
    adj : ndarray of bool, shape (K, K)
        Task graph (see `task_graph`); must be connected.
    k_max : int
        Largest number of clusters to return.

    Returns
    -------
    dict[int, ndarray]
        {k: labels} for k = min(k_max, K), ..., 1; labels has shape (K,) with ids 0 .. k-1.

    Raises
    ------
    ValueError
        If the task graph is not connected.
    """
    K = len(n)
    cnt, sm = n.copy(), s.copy()
    A = adj.copy()
    np.fill_diagonal(A, False)
    alive = np.ones(K, dtype=bool) # if this cluster exists 
    labels = np.arange(K)
    out = {}
    if K <= k_max:
        out[K] = labels.copy()
    for m in range(K, 1, -1):  # m clusters alive -> m - 1
        mean = sm / np.maximum(cnt, 1e-12)[:, None] # cluster means [K, D]
        d2 = ((mean[:, None] - mean[None]) ** 2).sum(-1) # distances between each pair of cluster mean [K, K]
        cost = d2 * (cnt[:, None] * cnt[None] / np.maximum(cnt[:, None] + cnt[None], 1e-12)) # compute pairwise cost
        cost[~(A & alive[:, None] & alive[None])] = np.inf
        a, b = np.unravel_index(np.argmin(cost), cost.shape) # pick the pair with lowest merge cost 
        if not np.isfinite(cost[a, b]):
            raise ValueError("task graph is not connected")
        cnt[a] += cnt[b] # merge b into a: counts are added 
        sm[a] += sm[b] # sums are added
        A[a] |= A[b] # a inherits all of b's neighbourhoods
        A[:, a] |= A[:, b] # a inherits all of b's neighbourhoods
        A[a, a] = False  #
        alive[b] = False
        A[b] = False
        A[:, b] = False
        labels[labels == b] = a # Every cluster labelled b is relabelled a
        if m - 1 <= k_max:
            out[m - 1] = labels.copy()
    return {k: np.unique(v, return_inverse=True)[1] for k, v in out.items()}



def refine(labels, n, s, q, adj, max_sweeps=50):
    """Local search: move a task on a cluster border to the neighbouring cluster if that lowers the
    squared error and keeps the cluster it leaves connected.  Repeats until nothing moves.

    Parameters
    ----------
    labels : ndarray of int, shape (K,)
        Starting clustering (ids 0 .. k-1).  Not modified.
    n : ndarray, shape (K,)
        Rows per task.
    s : ndarray, shape (K, D)
        Sum of the rows per task.
    q : ndarray, shape (K,)
        Sum of squared norms per task.  Not used here (its total cancels when two clusterings are
        compared); kept so that the signature matches `cluster_sse`.
    adj : ndarray of bool, shape (K, K)
        Task graph.
    max_sweeps : int, default 50
        Maximum number of passes over all tasks.

    Returns
    -------
    ndarray of int, shape (K,)
        Refined labels (a copy), same number of clusters.
    """
    labels = labels.copy()
    k = labels.max() + 1
    N = np.bincount(labels, weights=n, minlength=k)
    S = np.zeros((k, s.shape[1]))
    np.add.at(S, labels, s)
    def sse(Ncl, Scl):
        """Squared error of one cluster up to the constant sum(q): -|sum(s)|^2 / sum(n).

        Parameters
        ----------
        Ncl : float
            Number of rows in the cluster.
        Scl : ndarray, shape (D,)
            Sum of the rows in the cluster.

        Returns
        -------
        float
        """
        return -(Scl ** 2).sum() / max(Ncl, 1e-12)  # the constant sum(q) cancels in deltas

    def stays_connected(members):
        """Whether the given tasks form one connected piece of the task graph.

        Parameters
        ----------
        members : ndarray of int, shape (m,)
            Task indices.

        Returns
        -------
        bool
            True if m <= 1 or the subgraph of `adj` on `members` is connected.
        """
        if len(members) <= 1:
            return True
        return connected_components(adj[np.ix_(members, members)], directed=False)[0] == 1

    for _ in range(max_sweeps):
        moved = False
        for i in range(len(labels)):
            a = labels[i]
            if (labels == a).sum() == 1:
                continue
            best_b, best_gain = None, -1e-9
            for b in np.unique(labels[adj[i]]):
                if b == a:
                    continue
                before = sse(N[a], S[a]) + sse(N[b], S[b])
                after = sse(N[a] - n[i], S[a] - s[i]) + sse(N[b] + n[i], S[b] + s[i])
                if after - before < best_gain:
                    best_b, best_gain = b, after - before
            if best_b is None:
                continue
            rest = np.where((labels == a) & (np.arange(len(labels)) != i))[0]
            if not stays_connected(rest):
                continue
            N[a] -= n[i]; S[a] -= s[i]; N[best_b] += n[i]; S[best_b] += s[i]
            labels[i] = best_b
            moved = True
        if not moved:
            break
    return labels


def cluster_tasks(n, s, q, adj, k_max, theta_u, do_refine=True):
    """Cluster the tasks for every k: build with constrained Ward, then refine each k.

    Parameters
    ----------
    n : ndarray, shape (K,)
        Rows per task (see `task_stats`).
    s : ndarray, shape (K, D)
        Sum of the rows per task.
    q : ndarray, shape (K,)
        Sum of squared norms per task.
    adj : ndarray of bool, shape (K, K)
        Task graph.
    k_max : int
        Largest number of clusters.
    theta_u : ndarray, shape (K, d)
        Task parameters scaled to [0, 1]; only used to number the clusters.
    do_refine : bool, default True
        Apply `refine` after the Ward build.

    Returns
    -------
    dict[int, ndarray]
        {k: labels} for k = min(k_max, K), ..., 1; labels has shape (K,), ids 0 .. k-1 ordered by
        position along the first parameter.
    """
    parts = constrained_ward(n, s, adj, k_max)
    if do_refine:
        parts = {k: refine(v, n, s, q, adj) for k, v in parts.items()}
    return {k: _relabel(v, theta_u) for k, v in parts.items()}


def heldout_score(Z, task_idx, labels, means):
    """Median squared distance of held-out samples to the mean of their task's cluster.

    The median is used instead of the mean because a few held-out trials can lie very far away
    and would otherwise decide the score alone.  In HalfCheetah, for example, the cheetah turns
    onto its back in 3 of 360 trials; their squared distances are about 10^5 times larger than
    the others, so the mean was almost the same for every k.

    Parameters
    ----------
    Z : ndarray, shape (M, D)
        Held-out projected (whitened) hidden states.
    task_idx : ndarray of int, shape (M,)
        Task index (0 .. K-1) of every row.
    labels : ndarray of int, shape (K,)
        Cluster of every task.
    means : ndarray, shape (k, D)
        Cluster means (see `cluster_means`).

    Returns
    -------
    float
        Median over the M rows of |z - means[labels[task]]|^2.  If the model is perfect, the
        distances follow a chi-squared distribution with D degrees of freedom, whose median is
        about D - 2/3 (3.36 for D = 4).
    """
    return float(np.median(((Z - means[labels[task_idx]]) ** 2).sum(1)))


def cluster_means(labels, n, s):
    """Mean of the projected hidden states of every cluster.

    Parameters
    ----------
    labels : ndarray of int, shape (K,)
        Cluster of every task (ids 0 .. k-1).
    n : ndarray, shape (K,)
        Rows per task.
    s : ndarray, shape (K, D)
        Sum of the rows per task.

    Returns
    -------
    ndarray, shape (k, D)
        Sum of s over the cluster's tasks divided by the sum of n.
    """
    k = labels.max() + 1
    cnt = np.bincount(labels, weights=n, minlength=k)
    sm = np.zeros((k, s.shape[1]))
    np.add.at(sm, labels, s)
    return sm / cnt[:, None]


def cv_select(X, task_idx, trial, K, adj, theta_u, dim=4, k_max=10, n_folds=3, explained=0.95):
    """Choose the number of clusters with trial-wise cross-validation.

    Fold f holds out the trials with `trial % n_folds == f`.  For each fold the projector, the
    clusters and their means are fitted on the other trials and scored on the held-out ones
    (`heldout_score`, the median squared distance).  The chosen k is the smallest whose held-out
    score, averaged over the folds, is within
    (1 - explained) of the total gain from k = 1 to the best k.  The reference curve is k-means on
    the task means with NO neighbour constraint, i.e. what the constraint costs.

    Parameters
    ----------
    X : ndarray, shape (N, H)
        Hidden states (rows to fit on).
    task_idx : ndarray of int, shape (N,)
        Task index (0 .. K-1) of every row.
    trial : ndarray of int, shape (N,)
        Trial index of every row, used to build the folds.
    K : int
        Number of tasks.
    adj : ndarray of bool, shape (K, K)
        Task graph.
    theta_u : ndarray, shape (K, d)
        Task parameters scaled to [0, 1].
    dim : int, default 4
        Number of LDA directions.
    k_max : int, default 10
        Largest number of clusters tried (capped at K).
    n_folds : int, default 3
        Number of cross-validation folds.
    explained : float, default 0.95
        Fraction of the total gain the chosen k must reach.

    Returns
    -------
    dict
        "k"        int                chosen number of clusters
        "ks"       (k_max,)           1, 2, ..., k_max (k_max capped at K)
        "opt_mean" (k_max,)           held-out score of the constrained clusters, mean over folds
        "opt_std"  (k_max,)           ... standard deviation over folds
        "ref_mean" (k_max,)           held-out score of the unconstrained k-means reference
        "ref_std"  (k_max,)           ... standard deviation over folds
    """
    k_max = min(k_max, K)
    folds = trial % n_folds
    opt = np.zeros((n_folds, k_max)) # constrained score 
    ref = np.zeros((n_folds, k_max)) # reference score
    for f in range(n_folds):
        tr, va = folds != f, folds == f
        proj = fit_projector(X[tr], task_idx[tr], dim)
        Ztr, Zva = proj(X[tr]), proj(X[va])
        n, s, q = task_stats(Ztr, task_idx[tr], K)
        parts = cluster_tasks(n, s, q, adj, k_max, theta_u)
        task_mean = s / n[:, None]
        for k in range(1, k_max + 1):
            lab = parts[k]
            opt[f, k - 1] = heldout_score(Zva, task_idx[va], lab, cluster_means(lab, n, s))
            km = KMeans(k, n_init=5, random_state=0).fit(task_mean, sample_weight=n)
            ref[f, k - 1] = heldout_score(Zva, task_idx[va], km.labels_, cluster_means(km.labels_, n, s))

    mean = opt.mean(0)
    floor = mean.min()
    total = mean[0] - floor
    if total <= 1e-9:
        k_star = 1
    else:
        k_star = int(np.where(mean - floor <= (1.0 - explained) * total)[0][0]) + 1
    return {"k": k_star, "ks": np.arange(1, k_max + 1), "opt_mean": mean, "opt_std": opt.std(0),
            "ref_mean": ref.mean(0), "ref_std": ref.std(0)}


@dataclass
class ClusterModel:
    """Deployable model: projector + cluster means + the cluster of every fitted task.

    Attributes
    ----------
    projector : Projector
        Maps hidden states (H,) to whitened coordinates (D,).
    means : ndarray, shape (k, D)
        Cluster means in the whitened space.
    task_labels : ndarray of int, shape (K,)
        Cluster (0 .. k-1) of every fitted task.
    theta_u : ndarray, shape (K, d)
        Fitted tasks, parameters scaled to [0, 1].
    bounds : dict[str, tuple[float, float]]
        {parameter name: (low, high)}, d entries.
    cluster_adj : ndarray of bool, shape (k, k)
        cluster_adj[a, b] is True if some task of cluster a is a neighbour of some task of cluster b.
    """
    projector: Projector
    means: np.ndarray        # (k, dim) cluster means in whitened space
    task_labels: np.ndarray  # (K,) cluster of every fitted task
    theta_u: np.ndarray      # (K, d) fitted tasks, scaled to [0, 1]
    bounds: dict             # {parameter name: (lo, hi)}
    cluster_adj: np.ndarray  # (k, k) clusters that touch each other

    @property
    def k(self):
        """Number of clusters (int)."""
        return len(self.means)

    def cluster_of_theta(self, theta):
        """Cluster of task-parameter vector(s): the cluster of the nearest fitted task.

        Parameters
        ----------
        theta : array_like, shape (d,) or (M, d)
            Parameters in the original units.

        Returns
        -------
        ndarray of int, shape (M,)
            Cluster index of every vector (M = 1 for a single vector of shape (d,)).
        """
        u = to_unit(np.atleast_2d(theta), self.bounds)
        d2 = ((u[:, None] - self.theta_u[None]) ** 2).sum(-1)
        return self.task_labels[d2.argmin(1)]

    def project(self, h):
        """Project hidden states into the whitened LDA space.

        Parameters
        ----------
        h : array_like, shape (N, H) or (H,)
            Hidden state(s).

        Returns
        -------
        ndarray, shape (N, D) or (D,)
        """
        return self.projector(h)

    def sqdist_from_z(self, Z):
        """Squared Euclidean distance of projected states to every cluster mean.

        Parameters
        ----------
        Z : ndarray, shape (N, D)
            Projected states (2-D; use Z[None] for a single state).

        Returns
        -------
        ndarray, shape (N, k)
            d2[i, c] = |Z[i] - means[c]|^2.
        """
        return ((Z[:, None, :] - self.means[None]) ** 2).sum(-1)

    def predict_from_z(self, Z):
        """Nearest cluster mean for already projected states.

        Parameters
        ----------
        Z : ndarray, shape (N, D)
            Projected states.

        Returns
        -------
        ndarray of int, shape (N,)
            Index of the nearest cluster mean.
        """
        return self.sqdist_from_z(Z).argmin(1)

    def predict(self, h):
        """Assign hidden states to clusters (hard assignment).

        Parameters
        ----------
        h : ndarray, shape (N, H)
            Hidden states (2-D; use h[None] for a single state).

        Returns
        -------
        ndarray of int, shape (N,)
            Index (0 .. k-1) of the nearest cluster mean in the whitened space.
        """
        return self.predict_from_z(self.project(h))

    def predict_proba(self, h):
        """Soft assignment: posterior over clusters under unit-variance Gaussians with equal priors.

        Parameters
        ----------
        h : ndarray, shape (N, H)
            Hidden states (2-D).

        Returns
        -------
        ndarray, shape (N, k)
            softmax(-0.5 * squared distance) over the clusters; every row sums to 1.
        """
        d2 = self.sqdist_from_z(self.project(h))
        p = np.exp(-0.5 * (d2 - d2.min(1, keepdims=True)))
        return p / p.sum(1, keepdims=True)

    def ood_score(self, h):
        """Out-of-distribution score: squared distance to the nearest cluster mean.

        Roughly chi-square distributed with D degrees of freedom for states from the fitted tasks, so
        values far above D indicate a hidden state that none of the clusters explains.

        Parameters
        ----------
        h : ndarray, shape (N, H)
            Hidden states (2-D).

        Returns
        -------
        ndarray, shape (N,)
        """
        return self.sqdist_from_z(self.project(h)).min(1)

    def save(self, path):
        """Pickle the model.

        Parameters
        ----------
        path : str
            Output file.
        """
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        """Load a model written by `save`.

        Parameters
        ----------
        path : str
            Pickle file.

        Returns
        -------
        ClusterModel
        """
        with open(path, "rb") as f:
            return pickle.load(f)


def fit_cluster_models(X, task_idx, theta_u, bounds, adj, k_max, dim=4):
    """Fit the projector once and return the cluster model of every k.

    Parameters
    ----------
    X : ndarray, shape (N, H)
        Hidden states to fit on.
    task_idx : ndarray of int, shape (N,)
        Task index (0 .. K-1) of every row.
    theta_u : ndarray, shape (K, d)
        Task parameters scaled to [0, 1].
    bounds : dict[str, tuple[float, float]]
        {parameter name: (low, high)}, d entries; stored in the models.
    adj : ndarray of bool, shape (K, K)
        Task graph.
    k_max : int
        Largest number of clusters.
    dim : int, default 4
        Number of LDA directions.

    Returns
    -------
    dict[int, ClusterModel]
        {k: model} for k = 1, ..., min(k_max, K).
    """
    K = len(theta_u)
    proj = fit_projector(X, task_idx, dim)
    n, s, q = task_stats(proj(X), task_idx, K)
    models = {}
    for k, labels in cluster_tasks(n, s, q, adj, k_max, theta_u).items():
        cadj = np.zeros((k, k), dtype=bool)
        ii, jj = np.where(adj)
        cadj[labels[ii], labels[jj]] = True
        np.fill_diagonal(cadj, False)
        models[k] = ClusterModel(projector=proj, means=cluster_means(labels, n, s), task_labels=labels,
                                 theta_u=theta_u, bounds=bounds, cluster_adj=cadj)
    return models


T_BINS = TIME_BINS  # bin edges (step in trial) for accuracy-by-time; last bin open-ended


def _probe(Xtr, ytr, Xte, max_train=60000, seed=0):
    """Fit a gradient-boosting regressor on (Xtr, ytr) and predict for Xte.
    In this case, the gradient-boosting regressor predict the wind values of unseen tasks

    Parameters
    ----------
    Xtr : ndarray, shape (Ntr, F)
        Training features.
    ytr : ndarray, shape (Ntr,)
        Training target (one task parameter).
    Xte : ndarray, shape (Nte, F)
        Test features.
    max_train : int, default 60000
        Random subsample of the training rows if there are more.
    seed : int, default 0
        Seed for the subsample and the regressor.

    Returns
    -------
    ndarray, shape (Nte,)
        Predicted target for every test row.
    """
    rng = np.random.default_rng(seed)
    if len(Xtr) > max_train:
        i = rng.choice(len(Xtr), max_train, replace=False)
        Xtr, ytr = Xtr[i], ytr[i]
    return HistGradientBoostingRegressor(max_iter=200, random_state=seed).fit(Xtr, ytr).predict(Xte)


def evaluate(cm, dev, test, dev_theta, test_theta, keys, t0, n_local=3):
    """Score the cluster model on unseen tasks and probe `h` for the task parameters.

    A prediction is correct if it equals the cluster of the task's true parameters (cluster of the
    nearest fitted task).  "Adjacent" also accepts clusters that touch the true one.  "Interior"
    keeps only rows whose `n_local` nearest fitted tasks all belong to the true cluster, i.e. rows
    far from any cluster border.  Metrics use rows with t >= t0 unless stated otherwise.

    Parameters
    ----------
    cm : ClusterModel
        Fitted model.
    dev : dict[str, ndarray]
        Data of the fitting tasks (from `collect`, N_dev rows); used to train the probes.
    test : dict[str, ndarray]
        Data of the unseen tasks (from `collect`, N_test rows).
    dev_theta : ndarray, shape (K, d)
        Parameters of the fitting tasks in the original units.
    test_theta : ndarray, shape (T_test, d)
        Parameters of the unseen tasks in the original units (T_test = number of unseen tasks).
    keys : list[str], length d
        Parameter names.
    t0 : int
        Rows with step t < t0 are ignored in the headline metrics and the probes.
    n_local : int, default 3
        Number of nearest fitted tasks used to define "interior".

    Returns
    -------
    res : dict
        "k" (int); "acc", "acc_adjacent", "acc_interior", "frac_interior" (float);
        "by_t": list of {"t_lo", "t_hi", "n", "acc", "acc_adjacent"}, one per bin of T_BINS;
        "probe": {"h": {parameter name: {"mae": float, "r2": float}}}.
    aux : dict
        "Zt"   (N_test, D)  whitened test states
        "pred" (N_test,)    assigned cluster
        "true" (N_test,)    true cluster
        "late" (N_test,)    bool, t >= t0
        "conf" (k, k)       confusion matrix on the late rows, rows (true cluster) sum to 1
        "probe_pred"        {"h": (M, d)} probe predictions, M = late.sum()
        "probe_theta" (M, d) true parameters of the late rows
    """
    Zt = cm.project(test["h"])
    pred = cm.predict_from_z(Zt)
    th = test_theta[test["task_idx"]]
    true = cm.cluster_of_theta(th)
    late = test["t"] >= t0  # ignore the first t0 steps 

    u = to_unit(th, cm.bounds)  
    near = np.argsort(((u[:, None] - cm.theta_u[None]) ** 2).sum(-1), axis=1)[:, :n_local]
    interior = (cm.task_labels[near] == true[:, None]).all(1)
    adjacent = cm.cluster_adj[true, pred] | (true == pred)

    res = {"k": int(cm.k),
           "acc": float((pred == true)[late].mean()),
           "acc_adjacent": float(adjacent[late].mean()),
           "acc_interior": float((pred == true)[late & interior].mean()),
           "frac_interior": float(interior[late].mean())}

    by_t = []
    for lo, hi in zip(T_BINS[:-1], T_BINS[1:]):
        mk = (test["t"] >= lo) & (test["t"] < hi)
        if mk.sum():
            by_t.append({"t_lo": lo, "t_hi": min(hi, int(test["t"].max()) + 1), "n": int(mk.sum()),
                         "acc": float((pred == true)[mk].mean()),
                         "acc_adjacent": float(adjacent[mk].mean())})
    res["by_t"] = by_t

    conf = np.zeros((cm.k, cm.k))
    np.add.at(conf, (true[late], pred[late]), 1)
    conf = conf / np.maximum(conf.sum(1, keepdims=True), 1)

    # probe: hidden state h -> each task parameter
    dev_late = (dev["t"] >= t0) & (dev["prev_done"] == 0)
    dev_th = dev_theta[dev["task_idx"]]
    Xtr, Xte = dev["h"][dev_late], test["h"][late]
    probe, probe_pred = {}, []
    for j, key in enumerate(keys):
        p = _probe(Xtr, dev_th[dev_late, j], Xte)
        y = th[late, j]
        probe[key] = {"mae": float(np.abs(p - y).mean()),
                      "r2": float(1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())}
        probe_pred.append(p)
    res["probe"] = {"h": probe}

    return res, {"Zt": Zt, "pred": pred, "true": true, "late": late, "conf": conf,
                 "probe_pred": {"h": np.stack(probe_pred, 1)}, "probe_theta": th[late]}


def make_figure(cm, cv, res, aux, test, keys, T0, max_pts=6000, seed=0):
    """Six-panel summary figure.

    Parameters
    ----------
    cm : ClusterModel
        Fitted model (provides bounds, fitted tasks, cluster labels and means).
    cv : dict
        Output of `cv_select` (panel a).
    res : dict
        First output of `evaluate` (panels d, e, f).
    aux : dict
        Second output of `evaluate` (panels c, d).
    test : dict[str, ndarray]
        Data of the unseen tasks.  Not used here; kept so all plotting inputs are passed together.
    keys : list[str], length d
        Parameter names (d = 1 or 2 are plotted in panel b; with d > 2 only the first two).
    T0 : int
        Step threshold used in `evaluate` (shown in the titles).
    max_pts : int, default 6000
        Maximum number of points drawn in the scatter of panel (c), subsampled at random.
    seed : int, default 0
        Seed of that subsample.

    Returns
    -------
    matplotlib.figure.Figure
        2 x 3 grid of panels.
    """
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(2, 3, figsize=(18, 9.5))
    k, cmap = cm.k, plt.get_cmap("tab10")
    lo = np.array([b[0] for b in cm.bounds.values()]); hi = np.array([b[1] for b in cm.bounds.values()])
    th_fit = cm.theta_u * (hi - lo) + lo

    a = ax[0, 0]
    a.errorbar(cv["ks"], cv["opt_mean"], cv["opt_std"], marker="o", label="neighbour-constrained clusters")
    a.errorbar(cv["ks"], cv["ref_mean"], cv["ref_std"], marker="s", ls="--", label="k-means, no constraint")
    a.axvline(k, color="k", ls=":", label=f"chosen k = {k}")
    a.set(xlabel="number of clusters k", ylabel="held-out median squared distance (whitened)", title="(a) choosing k on held-out trials")
    a.legend(); a.grid(alpha=0.3)

    b = ax[0, 1]
    if len(keys) == 1:
        b.scatter(th_fit[:, 0], cm.task_labels, c=cm.task_labels, cmap="tab10", vmin=0, vmax=9, s=40)
        b.set(xlabel=keys[0], ylabel="cluster", yticks=range(k))
    else:
        b.scatter(th_fit[:, 0], th_fit[:, 1], c=cm.task_labels, cmap="tab10", vmin=0, vmax=9, s=45)
        b.set(xlabel=keys[0], ylabel=keys[1])
    b.set_title("(b) fitted tasks in parameter space, colour = cluster")
    b.grid(alpha=0.3)

    idx = np.where(aux["late"])[0]
    idx = rng.choice(idx, min(max_pts, len(idx)), replace=False)
    Z = aux["Zt"][idx]
    c = ax[0, 2]
    c.scatter(Z[:, 0], Z[:, 1], c=aux["true"][idx], cmap="tab10", vmin=0, vmax=9, s=6, alpha=0.6)
    c.scatter(cm.means[:, 0], cm.means[:, 1], marker="X", s=140, c="k", edgecolors="w", label="cluster means")
    c.set(xlabel="component 1", ylabel="component 2", title="(c) unseen tasks, whitened LDA space (colour = true cluster)")
    c.legend()

    d = ax[1, 0]
    im = d.imshow(aux["conf"], vmin=0, vmax=1, cmap="Blues")
    for i in range(k):
        for j in range(k):
            d.text(j, i, f"{aux['conf'][i, j]:.2f}", ha="center", va="center",
                   color="w" if aux["conf"][i, j] > 0.5 else "k", fontsize=9)
    d.set_xticks(range(k), [f"c{i}" for i in range(k)]); d.set_yticks(range(k), [f"c{i}" for i in range(k)])
    d.set(xlabel="assigned cluster", ylabel="true cluster", title=f"(d) confusion, unseen tasks, t >= {T0}  (acc {res['acc']:.2f})")
    plt.colorbar(im, ax=d)

    e = ax[1, 1]
    xs = [f"{r['t_lo']}-{r['t_hi']}" for r in res["by_t"]]
    e.plot(xs, [r["acc"] for r in res["by_t"]], marker="o", label="exact cluster")
    e.plot(xs, [r["acc_adjacent"] for r in res["by_t"]], marker="s", label="true or adjacent cluster")
    e.set(ylim=(0, 1.02), xlabel="step in trial t", ylabel="accuracy", title="(e) how fast the cluster can be detected")
    e.legend(); e.grid(alpha=0.3)

    f = ax[1, 2]
    f.bar(np.arange(len(keys)), [res["probe"]["h"][key]["mae"] / (hi[j] - lo[j]) for j, key in enumerate(keys)], 0.5)
    f.set_xticks(range(len(keys)), keys)
    f.set(ylabel="MAE / parameter range", title="(f) how well each parameter can be read out from h")
    f.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    return fig
