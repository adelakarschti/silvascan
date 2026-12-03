"""
olofsson.py  (SilvaScan, task P3-02)

Design de esantionare si estimatori dupa Olofsson et al. (2014),
"Good practices for estimating area and assessing accuracy of land change",
Remote Sensing of Environment 148, 42-57.

Ideea: tragem puncte aleatoare STRATIFICATE (straturile = clase ale hartilor),
le etichetam manual pe imagini de rezolutie mare (referinta), apoi estimam
acuratetea si aria reala de clear-cut cu intervale de incertitudine.
Pentru ca esantionul NU e proportional cu aria, nu ne e permis sa numaram
simplu punctele corecte: fiecare punct trebuie ponderat cu marimea stratului lui.

Continut:
  sample_size(...)  - cate puncte in total (formula 13 din articol)
  allocate(...)     - cate puncte in fiecare strat
  estimate(...)     - matrice de confuzie in proportii de arie, acuratete
                      (overall / user / producer), F1, IoU, aria ajustata, cu SE
  bootstrap(...)    - interval de incertitudine pentru F1 si IoU

Conventii:
  stratum   : vector (n_puncte,) cu eticheta stratului fiecarui punct
  map_label : vector (n_puncte,) cu clasa prezisa de harta (0/1) in dreptul punctului
  ref_label : vector (n_puncte,) cu clasa din etichetarea manuala (0/1)
  N_h       : dict {strat: numar de pixeli din strat in cadrul de esantionare}
"""
import numpy as np


# ---------------------------------------------------------------------------
# 1. Cate puncte in total
# ---------------------------------------------------------------------------
def sample_size(W, U, se_target=0.01, N=None):
    """
    Formula (13) din Olofsson et al. (2014).
      W         : ponderile straturilor (N_h / N), suma = 1
      U         : acuratetea de utilizator ASUMATA pentru fiecare strat
      se_target : eroarea standard dorita pentru acuratetea globala (ex. 0.01 = 1 punct procentual)
      N         : nr. total de unitati din cadru (optional; daca lipseste se foloseste aproximarea)
    Returneaza n (float; rotunjeste in sus).
    """
    W = np.asarray(W, float)
    U = np.asarray(U, float)
    S = np.sqrt(U * (1 - U))
    num = np.sum(W * S) ** 2
    den = se_target ** 2 + (np.sum(W * S ** 2) / N if N else 0.0)
    return num / den


# ---------------------------------------------------------------------------
# 2. Cate puncte in fiecare strat
# ---------------------------------------------------------------------------
def allocate(N_h, n_total, U=None, n_min=50):
    """
    Alocare practica recomandata de Olofsson: un minim fix pentru fiecare strat
    (50-100 pentru straturile rare), iar restul pe baza variabilitatii (Neyman):
    proportional cu W_h * sqrt(U_h (1 - U_h)). Daca U lipseste, restul e proportional cu N_h.
    Returneaza un vector de intregi, in aceeasi ordine cu N_h.
    """
    N_h = np.asarray(N_h, float)
    base = np.minimum(n_min, N_h)
    if base.sum() > n_total:
        raise ValueError("n_total e mai mic decat suma minimurilor (n_min x nr. straturi)")

    if U is None:
        w = N_h.copy()
    else:
        U = np.asarray(U, float)
        w = (N_h / N_h.sum()) * np.sqrt(U * (1 - U))

    n = base.copy()
    remaining = n_total - n.sum()
    for _ in range(20):  # redistribuie daca un strat atinge plafonul N_h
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
# 3. Estimatori stratificati
# ---------------------------------------------------------------------------
def _est(z, stratum, N_h):
    """
    Estimator stratificat al unei medii/proportii populationale:
        z_hat = sum_h W_h * zbar_h
    cu varianta  sum_h W_h^2 * s_h^2 / n_h   (pentru z binar = formula din articol, cu n_h - 1).
    """
    N_tot = float(sum(N_h.values()))
    est, var = 0.0, 0.0
    for s, Nh in N_h.items():
        zh = z[stratum == s]
        n = len(zh)
        if n < 2:
            raise ValueError(f"Stratul {s!r} are {n} puncte; sunt necesare cel putin 2.")
        W = Nh / N_tot
        est += W * zh.mean()
        var += W ** 2 * zh.var(ddof=1) / n
    return est, var


def _ratio(y, x, stratum, N_h):
    """
    Estimator de raport R = Y/X (acuratete de utilizator sau de producator) si eroarea lui standard,
    prin liniarizare: z = y - R*x. E echivalent cu formulele din articol, dar functioneaza
    si cand clasele hartii taie straturile (ex.: evaluam U-Net pe straturi facute din prag + RF).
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
    p11, _ = _est(m * r, stratum, N_h)   # clear-cut si in harta, si in referinta
    p1_, _ = _est(m, stratum, N_h)       # clear-cut in harta
    p_1, _ = _est(r, stratum, N_h)       # clear-cut in referinta
    with np.errstate(divide="ignore", invalid="ignore"):
        user = p11 / p1_ if p1_ > 0 else np.nan
        prod = p11 / p_1 if p_1 > 0 else np.nan
        f1 = 2 * p11 / (p1_ + p_1) if (p1_ + p_1) > 0 else np.nan
        iou = p11 / (p1_ + p_1 - p11) if (p1_ + p_1 - p11) > 0 else np.nan
    return np.array([user, prod, f1, iou])


def estimate(map_label, ref_label, stratum, N_h, pixel_area_ha=0.01, positive=1):
    """
    Estimari cu eroare standard (SE) pentru clasa clear-cut. Intervalul 95% = estimare +/- 1.96 * SE.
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

    # matricea de confuzie in proportii din aria totala (rand = harta, coloana = referinta)
    cm = [[1 - p1_ - p_1 + p11, p_1 - p11],
          [p1_ - p11, p11]]

    return {
        "overall_accuracy": oa, "overall_accuracy_se": np.sqrt(var_oa),
        "users_accuracy": ua, "users_accuracy_se": se_ua,
        "producers_accuracy": pa, "producers_accuracy_se": se_pa,
        "f1": 2 * p11 / (p1_ + p_1) if (p1_ + p_1) > 0 else np.nan,
        "iou": p11 / (p1_ + p_1 - p11) if (p1_ + p_1 - p11) > 0 else np.nan,
        "confusion_proportions": cm,
        # aria reala de clear-cut estimata din referinta (ha) -- doar pentru cadrul de esantionare
        "area_ref_ha": p_1 * N_tot * pixel_area_ha,
        "area_ref_ha_se": np.sqrt(var_p_1) * N_tot * pixel_area_ha,
        # aria clear-cut din harta, estimata din esantion (daca stii numarul exact de pixeli, foloseste-l pe acela)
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
    Bootstrap stratificat (reesantionam punctele in interiorul fiecarui strat) pentru
    acuratete de utilizator, de producator, F1 si IoU. Returneaza {metrica: (mediana, low95, high95)}.
    """
    res = bootstrap_draws(map_label, ref_label, stratum, N_h, n_boot, seed, positive)
    out = {}
    for j, name in enumerate(BOOTSTRAP_METRICS):
        col = res[:, j]
        out[name] = (np.nanmedian(col), np.nanpercentile(col, 2.5), np.nanpercentile(col, 97.5))
    return out