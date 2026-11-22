"""Phase 3.1: Exact 1D Dynamic Programming Whorl Decoders (constant-gap & elastic-spacing).

Replaces rigid lattice fcomb (NO) and greedy NMS (optional check for FI/SE) by globally
maximizing sum(score[i] - lam - spacing_penalty) with sub-bin parabolic refinement.
"""
import numpy as np


def _subbin(h, zb, idx):
    if len(idx) == 0:
        return np.zeros(0, dtype=np.float64)
    dz = float(zb[1] - zb[0])
    out = np.empty(len(idx), dtype=np.float64)
    n = len(h)
    for k, i in enumerate(idx):
        if 0 < i < n - 1:
            a, b, c = float(h[i - 1]), float(h[i]), float(h[i + 1])
            den = a - 2.0 * b + c
            if den < -1e-9:
                off = float(np.clip(0.5 * (a - c) / den, -0.45, 0.45))
                out[k] = float(zb[i]) + off * dz
                continue
        out[k] = float(zb[i])
    return out


def dp_const(score, zb, lam: float, dist_bins: int, z_min: float = 0.0, top: float = 1e6, subbin: bool = True):
    """Exact O(L) 1D DP: maximize sum_{k} (score[i_k] - lam) s.t. i_{k} - i_{k-1} >= dist_bins."""
    sc = np.asarray(score, dtype=np.float64)
    z0 = float(zb[0])
    dz = float(zb[1] - zb[0])
    i_start = max(0, int(np.ceil((z_min - z0 - 1e-9) / dz)))
    i_end = min(len(sc), int(np.floor((top - z0 + 1e-9) / dz)) + 1)
    if i_end <= i_start:
        return np.zeros(0, dtype=np.float64)

    sub = sc[i_start:i_end] - lam
    n = len(sub)
    dp = np.zeros(n + 1, dtype=np.float64)
    take = np.zeros(n, dtype=bool)
    d = max(1, int(dist_bins))

    for i in range(n):
        prev = dp[i + 1 - d] if i + 1 >= d else 0.0
        cand = prev + float(sub[i])
        if cand > dp[i]:
            dp[i + 1] = cand
            take[i] = True
        else:
            dp[i + 1] = dp[i]

    sel = []
    i = n - 1
    while i >= 0:
        if take[i]:
            sel.append(i_start + i)
            i -= d
        else:
            i -= 1
    sel.reverse()
    idx = np.array(sel, dtype=np.int64)
    if subbin:
        return _subbin(sc, zb, idx)
    return zb[idx].astype(np.float64)


def dp_elastic(score, zb, lam: float, d_min: int = 9, d_max: int = 16, d_pref: float = 11.0,
               kappa: float = 0.005, gap_pen: float = 0.05, z_min: float = 1.2, top: float = 1e6):
    """Elastic quasi-periodic 1D DP for Norway spruce: snaps to local evidence peaks while preferring ~11 cm cadence."""
    sc = np.asarray(score, dtype=np.float64)
    z0 = float(zb[0])
    dz = float(zb[1] - zb[0])
    i_start = max(0, int(np.ceil((z_min - z0 - 1e-9) / dz)))
    i_end = min(len(sc), int(np.floor((top - z0 + 1e-9) / dz)) + 1)
    if i_end <= i_start:
        return np.zeros(0, dtype=np.float64)

    sub = sc[i_start:i_end]
    n = len(sub)
    neg_inf = -1e12
    # dp[i]: best score ENDING with a whorl placed AT i; pref_best[i]: max(0.0, max_{j<=i} dp[j])
    dp = np.full(n, neg_inf, dtype=np.float64)
    back = np.full(n, -1, dtype=np.int32)
    pref_val = np.zeros(n, dtype=np.float64)
    pref_idx = np.full(n, -1, dtype=np.int32)

    pen = np.array([kappa * ((d - d_pref) ** 2) for d in range(d_min, d_max + 1)], dtype=np.float64)

    for i in range(n):
        best_prev = 0.0
        best_j = -1
        # Option 1: jump from within preferred window [i-d_max .. i-d_min]
        j_hi = i - d_min
        if j_hi >= 0:
            j_lo = max(0, i - d_max)
            # Check slice d in [d_min..min(i, d_max)]
            for idx_d, j in enumerate(range(j_hi, j_lo - 1, -1)):
                v = dp[j] - pen[idx_d]
                if v > best_prev:
                    best_prev = v
                    best_j = j
        # Option 2: start fresh or jump across a long silent gap (> d_max)
        if i - d_max - 1 >= 0:
            gv = pref_val[i - d_max - 1] - gap_pen
            if gv > best_prev:
                best_prev = gv
                best_j = int(pref_idx[i - d_max - 1])

        dp[i] = best_prev + float(sub[i]) - lam
        back[i] = best_j

        prev_pv = pref_val[i - 1] if i > 0 else 0.0
        prev_pi = pref_idx[i - 1] if i > 0 else -1
        if dp[i] > prev_pv:
            pref_val[i] = dp[i]
            pref_idx[i] = i
        else:
            pref_val[i] = prev_pv
            pref_idx[i] = prev_pi

    cur = int(pref_idx[n - 1])
    if cur < 0 or pref_val[n - 1] <= 0.0:
        return np.zeros(0, dtype=np.float64)
    sel = []
    while cur >= 0:
        sel.append(i_start + cur)
        cur = int(back[cur])
    sel.reverse()
    return zb[np.array(sel, dtype=np.int64)].astype(np.float64)
