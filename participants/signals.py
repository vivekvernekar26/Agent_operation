"""
signals.py - Clustering and regression for file location prior.

Public API:
    file_prior(sim) -> {cell: probability}  (sums to 1)

Steps:
  1. DBSCAN clustering on sigint_pings.csv (x=col, y=row).
     Take the densest cluster, spread a Gaussian over the grid.
  2. Regression: strength = a + b*log10(d) + c*foliage on ping_calibration.csv.
     Invert for each listening post to estimate distance, compute likelihood ring.
  3. Fuse: file_prior = normalize(cluster * regression * intel_file_prior)
     with a small floor so ML never zeroes a cell.
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

SIZE = 8
FLOOR = 1e-4   # small floor so no cell is completely zeroed by ML


def _all_cells():
    return [(r, c) for r in range(1, SIZE + 1) for c in range(1, SIZE + 1)]


# ---------------------------------------------------------------------------
# 1. Clustering (DBSCAN / KMeans)
# ---------------------------------------------------------------------------

def cluster_prior(sim):
    """
    Load sigint_pings.csv, cluster, return {cell: weight}.
    Uses DBSCAN first; falls back to KMeans(k=2) if no large cluster found.
    """
    cells = _all_cells()
    result = {c: 1.0 for c in cells}

    try:
        df = pd.read_csv(sim.map_path("sigint_pings.csv"))
        # x = column, y = row (as given in plan)
        X = df[["x", "y"]].values

        from sklearn.cluster import DBSCAN, KMeans

        # Try DBSCAN
        db = DBSCAN(eps=1.5, min_samples=3).fit(X)
        labels = db.labels_
        unique, counts = np.unique(labels[labels >= 0], return_counts=True)

        if len(unique) > 0:
            # Pick the densest cluster
            best_label = unique[np.argmax(counts)]
            cluster_pts = X[labels == best_label]
        else:
            # Fallback: KMeans k=2
            km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(X)
            # Pick cluster with more points
            lbl_counts = np.bincount(km.labels_)
            best_label = np.argmax(lbl_counts)
            cluster_pts = X[km.labels_ == best_label]

        if len(cluster_pts) == 0:
            return result

        # Center and spread of cluster
        cx, cy = cluster_pts[:, 0].mean(), cluster_pts[:, 1].mean()
        sx = max(cluster_pts[:, 0].std(), 0.5)
        sy = max(cluster_pts[:, 1].std(), 0.5)

        # Gaussian over grid (note: col=x, row=y)
        for (r, c) in cells:
            dx = (c - cx) / sx
            dy = (r - cy) / sy
            result[(r, c)] = float(np.exp(-0.5 * (dx**2 + dy**2)))

    except Exception as e:
        print(f"[signals] clustering WARNING: {e}")

    return result


# ---------------------------------------------------------------------------
# 2. Regression: strength = a + b*log10(d) + c*foliage
# ---------------------------------------------------------------------------

def _fit_regression(sim):
    """
    Fit log-distance model on ping_calibration.csv.
    Returns (a, b, c, r2, rmse) or None on failure.
    """
    try:
        df = pd.read_csv(sim.data_path("ping_calibration.csv"))
        d = df["distance"].values
        f = df["foliage"].values
        s = df["strength_dbm"].values

        # Features: [1, log10(d), foliage]
        log_d = np.log10(np.maximum(d, 0.01))
        A = np.column_stack([np.ones(len(d)), log_d, f])

        # Least-squares fit
        coeffs, residuals, rank, sv = np.linalg.lstsq(A, s, rcond=None)
        a, b, c = coeffs

        # R-squared
        s_pred = A @ coeffs
        ss_res = np.sum((s - s_pred) ** 2)
        ss_tot = np.sum((s - s.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
        rmse = np.sqrt(ss_res / len(s))

        return a, b, c, r2, rmse
    except Exception as e:
        print(f"[signals] regression fit WARNING: {e}")
        return None


def regression_prior(sim):
    """
    For each listening post, invert the fitted model to estimate distance to
    the file, then spread a Gaussian ring over the grid.
    Returns {cell: weight}.
    """
    cells = _all_cells()
    result = {c: 1.0 for c in cells}

    try:
        fit = _fit_regression(sim)
        if fit is None:
            return result

        a, b, c_coef, r2, rmse = fit
        print(f"[signals] Regression: a={a:.2f} b={b:.2f} c={c_coef:.2f}  R²={r2:.3f}  RMSE={rmse:.3f}")

        posts_df = pd.read_csv(sim.map_path("listening_posts.csv"))

        # For each post, estimate distance to file
        ring_weights = {cell: 1.0 for cell in cells}
        for _, post in posts_df.iterrows():
            pr, pc = int(post["row"]), int(post["col"])
            foliage = float(post["foliage"])
            strength = float(post["strength_dbm"])

            # Invert: log10(d) = (strength - a - c*foliage) / b
            if abs(b) < 1e-6:
                continue
            log_d_est = (strength - a - c_coef * foliage) / b
            d_est = 10 ** log_d_est
            d_est = max(0.1, min(d_est, 20.0))  # clamp

            # Gaussian ring at d_est from post
            sigma = max(rmse * 0.5, 0.8)
            for cell in cells:
                dist = np.sqrt((cell[0] - pr)**2 + (cell[1] - pc)**2)
                ring_weights[cell] *= float(np.exp(-0.5 * ((dist - d_est) / sigma)**2))

        # Normalize
        total = sum(ring_weights.values())
        if total > 0:
            result = {c: v / total * len(cells) for c, v in ring_weights.items()}
        else:
            result = ring_weights

    except Exception as e:
        print(f"[signals] regression_prior WARNING: {e}")

    return result


# ---------------------------------------------------------------------------
# 3. Fused file prior
# ---------------------------------------------------------------------------

def file_prior(sim, intel_file_prior=None):
    """
    Fuse cluster + regression + intel_file_prior into a single prior.

    Parameters
    ----------
    sim               : Sim object
    intel_file_prior  : {cell: p} from intel.py (optional)

    Returns
    -------
    {cell: probability}, sums to 1.
    """
    cells = _all_cells()

    cluster = cluster_prior(sim)
    regression = regression_prior(sim)

    if intel_file_prior is None:
        intel_w = {c: 1.0 for c in cells}
    else:
        # Scale up so it has meaningful weight
        max_p = max(intel_file_prior.values()) if intel_file_prior else 1e-9
        intel_w = {c: intel_file_prior.get(c, 1e-4) / max_p for c in cells}

    fused = {}
    for cell in cells:
        w = (cluster.get(cell, FLOOR) *
             regression.get(cell, FLOOR) *
             intel_w.get(cell, FLOOR))
        fused[cell] = max(w, FLOOR)

    # Normalize
    total = sum(fused.values())
    return {c: v / total for c, v in fused.items()}
