"""
olofsson.py  (SilvaScan, task P3-02)

Sampling design and estimators following Olofsson et al. (2014),
"Good practices for estimating area and assessing accuracy of land change",
Remote Sensing of Environment 148, 42-57.

The idea: draw STRATIFIED random points, label them by hand on high-resolution
imagery (the reference), then estimate the accuracy and the true clear-cut area
with uncertainty intervals. Because the sample is NOT proportional to area, the
correct points cannot simply be counted: each point is weighted by the size of
its stratum.

Contents:
  sample_size(...)  - how many points in total (equation 13 of the paper)
  allocate(...)     - how many points in each stratum
  estimate(...)     - confusion matrix in area proportions, accuracy
                      (overall / user's / producer's), F1, IoU, adjusted area, with SE
  bootstrap(...)    - uncertainty interval for user's and producer's accuracy, F1 and IoU

Conventions:
  stratum   : array (n_points,) with the stratum of each point
  map_label : array (n_points,) with the class of the map (0/1) at the point
  ref_label : array (n_points,) with the class of the manual reference (0/1)
  N_h       : dict {stratum: number of pixels of the stratum in the sampling frame}
"""
import numpy as np


# ---------------------------------------------------------------------------
# 1. How many points in total
# ---------------------------------------------------------------------------
def sample_size(W, U, se_target=0.01, N=None):
    """
    Equation (13) of Olofsson et al. (2014).
      W         : stratum weights (N_h / N), summing to 1
      U         : ASSUMED user's accuracy of each stratum
      se_target : target standard error of overall accuracy (e.g. 0.01 = 1 percentage point)
      N         : total number of units in the frame (optional; without it the approximation is used)
    Returns n (float; round it up).
    """
    W = np.asarray(W, float)
    U = np.asarray(U, float)
    S = np.sqrt(U * (1 - U))
    num = np.sum(W * S) ** 2
    den = se_target ** 2 + (np.sum(W * S ** 2) / N if N else 0.0)
    return num / den


# ---------------------------------------------------------------------------
# 2. How many points in each stratum
# ---------------------------------------------------------------------------
def allocate(N_h, n_total, U=None, n_min=50):
    """
    Practical allocation recommended by Olofsson: a fixed minimum for every stratum
    (50-100 for rare strata), and the rest by variability (Neyman):
    proportional to W_h * sqrt(U_h (1 - U_h)). Without U, the rest is proportional to N_h.
    Returns an array of integers, in the same order as N_h.
    """
    N_h = np.asarray(N_h, float)
    base = np.minimum(n_min, N_h)
    if base.sum() > n_total:
        raise ValueError("n_total is smaller than the sum of the minimums (n_min x number of strata)")

    if U is None:
        w = N_h.copy()
    else:
        U = np.asarray(U, float)
        w = (N_h / N_h.sum()) * np.sqrt(U * (1 - U))

    n = base.copy()
    remaining = n_total - n.sum()
    for _ in range(20):  # redistribute if a stratum reaches its cap N_h
        room = N_h - n
        ww = w * (room > 1e-9)
        if remaining <= 1e-9 or ww.sum() == 0:
            break
        add = np.minimum(remaining * ww / ww.sum(), room)
        n += add
        remaining = n_total - n.sum()

    n_int = np.floor(n + 1e-9).astype(int)
    short = int(n_total - n_int.sum())
    for i in np.argsort(-(n - n_int)):
        if short <= 0:
            break
        if n_int[i] < N_h[i]:
            n_int[i] += 1
            short -= 1
    return n_int


# ---------------------------------------------------------------------------
# 3. Stratified estimators
# ---------------------------------------------------------------------------
def _est(z, stratum, N_h):
    """
    Stratified estimator of a population mean or proportion:
        z_hat = sum_h W_h * zbar_h
    with variance  sum_h W_h^2 * s_h^2 / n_h   (for a binary z, the paper's formula with n_h - 1).
    """
    N_tot = float(sum(N_h.values()))
    est, var = 0.0, 0.0
    for s, Nh in N_h.items():
        zh = z[stratum == s]
        n = len(zh)
        if n < 2:
            raise ValueError(f"Stratum {s!r} has {n} points; at least 2 are needed.")
        W = Nh / N_tot
        est += W * zh.mean()
        var += W ** 2 * zh.var(ddof=1) / n
    return est, var


def _ratio(y, x, stratum, N_h):
    """
    Ratio estimator R = Y/X (user's or producer's accuracy) and its standard error,
    by linearization: z = y - R*x. It is equivalent to the paper's formulas, but also works
    when the map classes cut across the strata (e.g. the U-Net map scored on strata built from Hansen).
    """
    Y, _ = _est(y, stratum, N_h)
    X, _ = _est(x, stratum, N_h)
    if X == 0:
        return np.nan, np.nan
    R = Y / X
    _, var_z = _est(y - R * x, stratum, N_h)
    return R, np.sqrt(var_z) / X


def _point_metrics(map_label, ref_label, stratum, N_h, positive=1):
    m = (map_label == positive).astype(float)
    r = (ref_label == positive).astype(float)
    p11, _ = _est(m * r, stratum, N_h)   # clear-cut in both the map and the reference
    p1_, _ = _est(m, stratum, N_h)       # clear-cut in the map
    p_1, _ = _est(r, stratum, N_h)       # clear-cut in the reference
    with np.errstate(divide="ignore", invalid="ignore"):
        user = p11 / p1_ if p1_ > 0 else np.nan
        prod = p11 / p_1 if p_1 > 0 else np.nan
        f1 = 2 * p11 / (p1_ + p_1) if (p1_ + p_1) > 0 else np.nan
        iou = p11 / (p1_ + p_1 - p11) if (p1_ + p_1 - p11) > 0 else np.nan
    return np.array([user, prod, f1, iou])


def estimate(map_label, ref_label, stratum, N_h, pixel_area_ha=0.01, positive=1):
    """
    Estimates with standard errors (SE) for the clear-cut class. 95% interval = estimate +/- 1.96 * SE.
      pixel_area_ha : 10 m x 10 m = 100 m2 = 0.01 ha
    """
    map_label = np.asarray(map_label)
    ref_label = np.asarray(ref_label)
    stratum = np.asarray(stratum)

    m = (map_label == positive).astype(float)
    r = (ref_label == positive).astype(float)
    agree = (map_label == ref_label).astype(float)
    both = m * r
    N_tot = float(sum(N_h.values()))

    oa, var_oa = _est(agree, stratum, N_h)
    p11, var_p11 = _est(both, stratum, N_h)
    p1_, var_p1_ = _est(m, stratum, N_h)
    p_1, var_p_1 = _est(r, stratum, N_h)
    ua, se_ua = _ratio(both, m, stratum, N_h)
    pa, se_pa = _ratio(both, r, stratum, N_h)

    # confusion matrix in proportions of the total area (row = map, column = reference)
    cm = [[1 - p1_ - p_1 + p11, p_1 - p11],
          [p1_ - p11, p11]]

    return {
        "overall_accuracy": oa, "overall_accuracy_se": np.sqrt(var_oa),
        "users_accuracy": ua, "users_accuracy_se": se_ua,
        "producers_accuracy": pa, "producers_accuracy_se": se_pa,
        "f1": 2 * p11 / (p1_ + p_1) if (p1_ + p_1) > 0 else np.nan,
        "iou": p11 / (p1_ + p_1 - p11) if (p1_ + p_1 - p11) > 0 else np.nan,
        "confusion_proportions": cm,
        # true clear-cut area estimated from the reference (ha), for the sampling frame only
        "area_ref_ha": p_1 * N_tot * pixel_area_ha,
        "area_ref_ha_se": np.sqrt(var_p_1) * N_tot * pixel_area_ha,
        # mapped clear-cut area estimated from the sample (if the exact pixel count is known, use that)
        "area_map_ha_est": p1_ * N_tot * pixel_area_ha,
    }


BOOTSTRAP_METRICS = ("users_accuracy", "producers_accuracy", "f1", "iou")


def bootstrap_draws(map_label, ref_label, stratum, N_h, n_boot=2000, seed=42, positive=1):
    """
    Stratified bootstrap: resample the points within each stratum n_boot times and
    return an array (n_boot, 4) with user's accuracy, producer's accuracy, F1 and IoU
    of every resample (column order as in BOOTSTRAP_METRICS).

    The resampled points depend only on stratum, N_h, n_boot and seed, not on the
    labels. So two maps scored on the same points with the same seed use the same
    resamples, and row b of their arrays can be compared (paired bootstrap).
    """
    map_label = np.asarray(map_label)
    ref_label = np.asarray(ref_label)
    stratum = np.asarray(stratum)
    rng = np.random.default_rng(seed)
    idx_by_h = [np.where(stratum == s)[0] for s in N_h]

    res = np.empty((n_boot, 4))
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in idx_by_h])
        res[b] = _point_metrics(map_label[idx], ref_label[idx], stratum[idx], N_h, positive)
    return res


def bootstrap(map_label, ref_label, stratum, N_h, n_boot=2000, seed=42, positive=1):
    """
    Stratified bootstrap (points are resampled within each stratum) of user's accuracy,
    producer's accuracy, F1 and IoU. Returns {metric: (median, low95, high95)}.
    """
    res = bootstrap_draws(map_label, ref_label, stratum, N_h, n_boot, seed, positive)
    out = {}
    for j, name in enumerate(BOOTSTRAP_METRICS):
        col = res[:, j]
        out[name] = (np.nanmedian(col), np.nanpercentile(col, 2.5), np.nanpercentile(col, 97.5))
    return out