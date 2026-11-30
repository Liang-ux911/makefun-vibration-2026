# SPDX-License-Identifier: MIT
"""Vibration Trend Classification and Onset Estimation.

Reads one JSON case per .in file ({"timestamps": [...], "values": [...]}) from
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  All changes are upward baseline departures.

Method (standard library only, deterministic):
  1. Low-cluster split (largest gap in sorted log10 values) -> candidate
     inactive floor readings; sustained low runs are inactive blocks.
  2. Rules A/B on active readings (glitches counted, floor excluded).
  3. Hampel-style isolated-glitch removal for trend analysis.
  4. Windowed upper-quartile (q75) level curve in log10 space -- robust to
     recurring operating levels, cycles and heavy-tailed noise.
  5. Robust piecewise model selection on the level curve
     (constant / step / rise / spike) with an effect-size gate.
  6. Rule C (short elevated tail) check; onset refined at point level as
     the first persistent departure from the pre-change baseline band.
"""

import bisect
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

# --- tunables (log10 units unless noted) ---
GAP_MIN = 0.18          # min sorted-log10 gap for a low-cluster split
LOW_RATIO = 0.35        # low-cluster median <= LOW_RATIO * upper median
BLOCK_MIN_LEN = 3       # inactive block: run length ...
BLOCK_MIN_SPAN = 2.0    # ... or time span (days)
GLITCH_DEV = 0.40       # isolated deviation (log10) for glitch flag
GLITCH_DEV_END = 0.60   # endpoint glitch deviation
SHIFT_MIN = 0.065       # min level shift to call a change (~16%)
SHIFT_SIG = 2.5         # ... or SHIFT_SIG * window noise scale
SLOPE_MIN = 0.0008      # min tail slope for sustained_rise (log10/day)
PEN = 1.0               # model-selection penalty multiplier


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def quantile(xs, p):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    if n == 1:
        return s[0]
    k = (n - 1) * p
    f = int(math.floor(k))
    c = int(math.ceil(k))
    if f == c:
        return s[f]
    return s[f] * (c - k) + s[c] * (k - f)


def mad_sigma(xs, center=None):
    """Robust sigma from MAD; 0.0 for empty/degenerate input."""
    if not xs:
        return 0.0
    c = median(xs) if center is None else center
    return 1.4826 * median([abs(x - c) for x in xs])


def theil_sen_slope(xs, ys):
    """Median pairwise slope; xs strictly increasing-ish.  Inputs are
    subsampled to <=48 points so the O(n^2) pairwise cost stays bounded
    even for 30000-point series."""
    n = len(xs)
    if n < 2:
        return 0.0
    if n > 48:
        stride = n / 48.0
        idx = [int(k * stride) for k in range(48)]
        xs = [xs[i] for i in idx]
        ys = [ys[i] for i in idx]
        n = len(xs)
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if dx > 1e-12:
                slopes.append((ys[j] - ys[i]) / dx)
    return median(slopes) if slopes else 0.0


def linfit(xs, ys):
    """Least-squares (slope, intercept); slope 0 if degenerate."""
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-18:
        return 0.0, my
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return b, my - b * mx


def l1_cost_const(ys):
    c = median(ys)
    return sum(abs(y - c) for y in ys), c


def _essentially_separated(t, is_low):
    """True when the low cluster is really a pre-change baseline: nearly
    all lows precede the first high, the high segment is long enough to
    confirm a change (>=14d) and the low segment itself is substantial
    (>=6 points spanning >=10d).  The dev-3 / Rule-B shape (long floor,
    short active burst <14d) is NOT separated by this test."""
    low_t = [t[i] for i in range(len(t)) if is_low[i]]
    high_t = [t[i] for i in range(len(t)) if not is_low[i]]
    if not low_t or not high_t:
        return True
    first_high = min(high_t)
    frac_after = sum(1 for x in low_t if x > first_high) / len(low_t)
    high_span = max(high_t) - min(high_t)
    low_span = max(low_t) - min(low_t)
    return (frac_after <= 0.15 and high_span >= 14.0
            and len(low_t) >= 6 and low_span >= 10.0)


def _interleaving(is_low):
    """Fraction of low points with a high point within +-3 indices."""
    n = len(is_low)
    lows = [i for i in range(n) if is_low[i]]
    if not lows:
        return 0.0
    hit = 0
    for i in lows:
        for j in range(max(0, i - 3), min(n, i + 4)):
            if not is_low[j]:
                hit += 1
                break
    return hit / len(lows)


def find_low_threshold(t, values):
    """Threshold separating a low cluster (floor / low operating level).

    Two candidates -- largest sorted-log gap and 1-D 2-means on log10
    values (robust to single glitches bridging the inter-cluster gap) --
    scored by separation over pooled within-cluster spread; the better
    split wins.  Splits that are really the pre/post sides of a genuine
    change are rejected.  Returns None for unimodal distributions."""
    n = len(values)
    if n < 8:
        return None
    logs = [math.log10(max(v, 1e-12)) for v in values]
    candidates = []

    def consider(thr):
        if thr is None:
            return
        lo = [logs[i] for i in range(n) if values[i] < thr]
        hi = [logs[i] for i in range(n) if values[i] >= thr]
        if len(lo) < 2 or len(hi) < 5:
            return
        if median([10 ** x for x in lo]) > LOW_RATIO * median([10 ** x for x in hi]):
            return
        sep = abs(sum(hi) / len(hi) - sum(lo) / len(lo))
        if sep < 0.35:
            return
        # pooled spread by std (not MAD): a multimodal remainder cluster
        # must not score as tight just because its median band is narrow
        def _std(xs):
            mu = sum(xs) / len(xs)
            return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))
        pooled = max(_std(lo), _std(hi), 0.02)
        is_low = [v < thr for v in values]
        if _essentially_separated(t, is_low):
            return
        candidates.append((sep / pooled, thr))

    # candidate 1: largest sorted-log gap
    slogs = sorted(logs)
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        g = slogs[i + 1] - slogs[i]
        if g > best_gap:
            best_gap, best_i = g, i
    if best_i >= 1 and best_gap >= 0.30:
        consider(10 ** (0.5 * (slogs[best_i] + slogs[best_i + 1])))

    # candidate 2: 2-means
    c1, c2 = quantile(logs, 0.2), quantile(logs, 0.8)
    if c2 - c1 > 1e-9:
        assign = [0] * n
        for _ in range(30):
            changed = False
            for i, x in enumerate(logs):
                a = 0 if abs(x - c1) <= abs(x - c2) else 1
                if a != assign[i]:
                    assign[i] = a
                    changed = True
            g1 = [logs[i] for i in range(n) if assign[i] == 0]
            g2 = [logs[i] for i in range(n) if assign[i] == 1]
            if not g1 or not g2:
                break
            nc1, nc2 = sum(g1) / len(g1), sum(g2) / len(g2)
            done = abs(nc1 - c1) < 1e-12 and abs(nc2 - c2) < 1e-12 and not changed
            c1, c2 = nc1, nc2
            if done:
                break
        if c1 > c2:
            c1, c2 = c2, c1
        if c2 - c1 >= 0.45:
            consider(10 ** (0.5 * (c1 + c2)))

    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def inactive_blocks(t, values, thr):
    """Indices belonging to sustained low runs (inactive periods)."""
    n = len(values)
    inactive = set()
    if thr is None:
        return inactive
    i = 0
    while i < n:
        if values[i] < thr:
            j = i
            while j + 1 < n and values[j + 1] < thr:
                j += 1
            if (j - i + 1) >= BLOCK_MIN_LEN or (t[j] - t[i]) >= BLOCK_MIN_SPAN:
                inactive.update(range(i, j + 1))
            i = j + 1
        else:
            i += 1
    return inactive


def glitch_flags(y):
    """Isolated-point glitches in a log10 series (time order)."""
    n = len(y)
    flags = [False] * n
    if n < 5:
        return flags
    for i in range(n):
        left = y[max(0, i - 3):i]
        right = y[i + 1:i + 4]
        nb = left + right
        if len(nb) < 3:
            continue
        # heterogeneous neighbourhood (operating-level switching, step
        # edge): an isolated point cannot be told from a level switch
        if max(nb) - min(nb) > 0.45:
            continue
        med = median(nb)
        sig = mad_sigma(nb, med)
        dev = abs(y[i] - med)
        if left and right:
            # isolated only if both sides agree with each other
            if abs(median(left) - median(right)) > 0.30:
                continue
            if dev > max(GLITCH_DEV, 5.0 * sig + 0.05):
                flags[i] = True
        else:
            if dev > max(GLITCH_DEV_END, 6.0 * sig + 0.05):
                flags[i] = True
    return flags


def build_windows(tt, yy, level_q=0.5):
    """Sliding time windows over the trend series.

    Returns list of dicts with center time, level (the level_q quantile of
    log10 values), q75/median/q25, point count and time span.  Windows
    hold >=5 points when possible.  level_q is 0.5 for unimodal series
    (median: immune to restart transients) and 0.75+ when recurring
    operating levels make the median mix-dependent."""
    n = len(tt)
    if n == 0:
        return []
    span = tt[-1] - tt[0]
    # >=7d windows average out daily/weekly cycles; widen when sparse so
    # each window still holds ~5 points, but cap at 12d so short spikes
    # are not diluted (very long spans keep W bounded via span/40)
    if span > 0:
        width = max(7.0, min(span * 5.0 / max(n, 1), 12.0), span / 40.0)
    else:
        width = 7.0
    min_pts = 5 if n >= 60 else (4 if n >= 30 else 3)
    step = width / 2.0
    wins = []
    start = tt[0]
    while start <= tt[-1] + 1e-9:
        end = start + width
        a = bisect.bisect_left(tt, start)
        b = bisect.bisect_left(tt, end)
        seg = yy[a:b]
        seg_t = tt[a:b]
        if len(seg) >= min_pts:
            wins.append({
                "c": 0.5 * (seg_t[0] + seg_t[-1]),
                "lvl": quantile(seg, level_q),
                "q75": quantile(seg, 0.75),
                "med": median(seg),
                "q25": quantile(seg, 0.25),
                "n": len(seg),
                "t0": seg_t[0],
                "t1": seg_t[-1],
            })
        if end > tt[-1] and start > tt[0]:
            break
        start += step
        if len(wins) > 80:  # safety cap; width already bounds this
            break
    if len(wins) < 4:
        # fall back to fixed-count windows
        wins = []
        per = max(5, n // 8)
        i = 0
        while i < n:
            seg = yy[i:i + per]
            seg_t = tt[i:i + per]
            if len(seg) >= 3:
                wins.append({
                    "c": 0.5 * (seg_t[0] + seg_t[-1]),
                    "lvl": quantile(seg, level_q),
                    "q75": quantile(seg, 0.75),
                    "med": median(seg),
                    "q25": quantile(seg, 0.25),
                    "n": len(seg),
                    "t0": seg_t[0],
                    "t1": seg_t[-1],
                })
            i += per
    return wins


def model_select(wins):
    """Pick among constant/step/rise/spike on window q75 levels.

    Returns (kind, info) where kind in {'const','step','rise','spike'}."""
    L = [w["lvl"] for w in wins]
    C = [w["c"] for w in wins]
    W = len(L)
    if W < 4:
        return "const", {}
    # noise scale of window levels: MAD of residuals from a rolling
    # median-of-3 (tracks steps/rises, so the trend itself does not
    # inflate the estimate the way successive differences would)
    resid = []
    for i in range(W):
        nb = L[max(0, i - 1):i + 2]
        resid.append(abs(L[i] - median(nb)))
    sig = 1.4826 * median(resid) if resid else 0.0
    sig = max(sig, 0.02)
    pen = PEN * sig * math.log(max(W, 3))

    cost0, base0 = l1_cost_const(L)
    best = ("const", cost0, {})

    # step: two constants, second higher by a non-negligible margin
    for k in range(2, W - 1):
        c1, m1 = l1_cost_const(L[:k])
        c2, m2 = l1_cost_const(L[k:])
        if m2 - m1 < SHIFT_MIN:
            continue
        cost = c1 + c2 + pen * 2
        if cost < best[1]:
            best = ("step", cost, {"k": k, "pre": m1, "post": m2,
                                    "shift": m2 - m1, "sig": sig})

    # rise: constant then linear (Theil-Sen on windows), slope > 0
    for k in range(2, W - 2):
        c1, m1 = l1_cost_const(L[:k])
        slope = theil_sen_slope(C[k:], L[k:])
        if slope <= 0:
            continue
        # robust intercept: median residual
        inter = median([L[i] - slope * C[i] for i in range(k, W)])
        if (slope * C[-1] + inter) - m1 < SHIFT_MIN:
            continue
        c2 = sum(abs(L[i] - (slope * C[i] + inter)) for i in range(k, W))
        cost = c1 + c2 + pen * 3
        if cost < best[1]:
            best = ("rise", cost, {"k": k, "pre": m1, "slope": slope,
                                    "inter": inter, "sig": sig,
                                    "shift": (slope * C[-1] + inter) - m1})

    # spike: constant, higher constant, constant near first
    for k1 in range(2, W - 3):
        c1, m1 = l1_cost_const(L[:k1])
        for k2 in range(k1 + 1, W - 1):
            c2, m2 = l1_cost_const(L[k1:k2])
            if m2 - m1 < SHIFT_MIN:
                continue
            c3, m3 = l1_cost_const(L[k2:])
            # a spike recovers mostly toward the earlier baseline;
            # otherwise the shape is a step, not a spike
            if m3 - m1 > 0.5 * (m2 - m1):
                continue
            cost = c1 + c2 + c3 + pen * 2
            if cost < best[1]:
                best = ("spike", cost, {"k": k1, "k2": k2, "pre": m1,
                                         "peak": m2, "post": m3,
                                         "shift": m2 - m1, "sig": sig})
    return best[0], best[2]


def rolling_quantile(yy, w, q):
    """Centered rolling quantile (window w points)."""
    n = len(yy)
    h = w // 2
    out = []
    for i in range(n):
        seg = yy[max(0, i - h):min(n, i + h + 1)]
        out.append(quantile(seg, q))
    return out


def refine_onset(tt, yy, split_time, kind, level_q=0.5, reg_lo=None, reg_hi=None):
    """Locate the departure point near the window split by exhaustive
    two-segment least-squares on the smoothed series: two constants for
    step/spike (jump), a continuous hinge (flat, then rising line from
    the baseline) for rise.  A short walk-back over a departure band
    then dates ramps from where they leave baseline."""
    n = len(tt)
    w = 5 if n >= 40 else 3
    sm = rolling_quantile(yy, w, level_q)
    # search region around the window split
    lo_t = reg_lo if reg_lo is not None else split_time - 30.0
    hi_t = reg_hi if reg_hi is not None else split_time + 30.0
    reg = [i for i in range(n) if lo_t <= tt[i] <= hi_t]
    if len(reg) < 12:
        c = min(range(n), key=lambda i: abs(tt[i] - split_time))
        reg = list(range(max(0, c - 10), min(n, c + 11)))
    if len(reg) > 140:  # subsample evenly; resolution stays << 4d
        stride = len(reg) / 140.0
        reg = [reg[int(k * stride)] for k in range(140)]
    m = len(reg)
    xs = [tt[i] for i in reg]
    ys = [sm[i] for i in reg]
    # prefix sums for O(1) segment SSE (const and linear)
    px = [0.0]; py = [0.0]; pxx = [0.0]; pxy = [0.0]; pyy = [0.0]
    for x, y in zip(xs, ys):
        px.append(px[-1] + x); py.append(py[-1] + y)
        pxx.append(pxx[-1] + x * x); pxy.append(pxy[-1] + x * y)
        pyy.append(pyy[-1] + y * y)

    def const_sse(a, b):
        cnt = b - a
        if cnt <= 0:
            return 0.0
        sy = py[b] - py[a]
        return (pyy[b] - pyy[a]) - sy * sy / cnt

    def line_sse(a, b):
        """(SSE, slope, intercept) of the least-squares line on [a, b)."""
        cnt = b - a
        if cnt < 3:
            return const_sse(a, b), 0.0, (py[b] - py[a]) / max(cnt, 1)
        sx, sy = px[b] - px[a], py[b] - py[a]
        sxx = pxx[b] - pxx[a]
        sxy = pxy[b] - pxy[a]
        syy = pyy[b] - pyy[a]
        den = cnt * sxx - sx * sx
        if den <= 1e-12:
            return const_sse(a, b), 0.0, sy / cnt
        slope = (cnt * sxy - sx * sy) / den
        inter = (sy - slope * sx) / cnt
        sse = syy - 2 * slope * sxy - 2 * inter * sy \
            + slope * slope * sxx + 2 * slope * inter * sx + cnt * inter * inter
        return max(sse, 0.0), slope, inter

    best_j, best_cost, best_fit = None, None, None
    scored = []
    for j in range(3, m - 2):
        if kind == "rise":
            c1, s1, b1 = line_sse(0, j)
            c2, s2, b2 = line_sse(j, m)
            if s2 <= s1 or s2 <= 0:
                continue
            cost = c1 + c2
            fit = (s1, b1, s2, b2)
        else:
            # upward jump only
            if (py[m] - py[j]) / (m - j) <= py[j] / j:
                continue
            cost = const_sse(0, j) + const_sse(j, m)
            fit = None
        scored.append((cost, j, fit))
        if best_cost is None or cost < best_cost:
            best_cost, best_j, best_fit = cost, j, fit
    if kind != "rise" and scored and best_cost is not None:
        # among near-optimal jumps prefer the one nearest the window
        # split (a distant transient must not steal a small step)
        near = [(abs(xs[j] - split_time), j, fit)
                for cost, j, fit in scored if cost <= best_cost * 1.10 + 1e-12]
        if near:
            near.sort()
            best_j, best_fit = near[0][1], near[0][2]
    if best_j is None:
        c = min(range(n), key=lambda i: abs(tt[i] - split_time))
        return tt[c], c
    idx = reg[best_j]
    if kind == "rise" and best_fit is not None:
        # Date the rise from where the post-kink curve, extrapolated
        # back, meets the pre-kink baseline line.  A quadratic through
        # Date the rise from where the post-kink curve, extrapolated
        # back, meets the pre-kink baseline line: a quadratic through
        # the post segment first (accelerating rises), else the two
        # lines' intersection.
        s1, b1, s2, b2 = best_fit
        root = None
        post_x, post_y = xs[best_j:], ys[best_j:]
        if len(post_x) >= 6:
            xc = post_x[0]
            S = [0.0] * 5
            T = [0.0] * 3
            for x, y in zip(post_x, post_y):
                u = x - xc
                p = 1.0
                for e in range(5):
                    S[e] += p
                    if e < 3:
                        T[e] += p * y
                    p *= u
            A = [[S[0], S[1], S[2], T[0]], [S[1], S[2], S[3], T[1]],
                 [S[2], S[3], S[4], T[2]]]
            ok = True
            for col in range(3):
                piv = max(range(col, 3), key=lambda r: abs(A[r][col]))
                if abs(A[piv][col]) < 1e-14:
                    ok = False
                    break
                A[col], A[piv] = A[piv], A[col]
                for r in range(col + 1, 3):
                    f = A[r][col] / A[col][col]
                    for cc in range(col, 4):
                        A[r][cc] -= f * A[col][cc]
            if ok:
                c = [0.0] * 3
                for r in (2, 1, 0):
                    c[r] = (A[r][3] - sum(A[r][k] * c[k]
                                          for k in range(r + 1, 3))) / A[r][r]
                qa, qb, qcc = c[2], c[1] - s1, c[0] - (b1 + s1 * xc)
                if qa > 1e-12:
                    disc = qb * qb - 4 * qa * qcc
                    if disc >= 0:
                        cand = [xc + r for r in
                                ((-qb - math.sqrt(disc)) / (2 * qa),
                                 (-qb + math.sqrt(disc)) / (2 * qa))
                                if xs[best_j] - 18.0 <= xc + r <= xs[best_j] + 2.0]
                        if cand:
                            root = max(cand)
                elif abs(qb) > 1e-12:
                    r = -qcc / qb
                    if xs[best_j] - 18.0 <= xc + r <= xs[best_j] + 2.0:
                        root = xc + r
        if root is None and s2 - s1 > 1e-9:
            x_star = (b1 - b2) / (s2 - s1)
            if xs[best_j] - 15.0 <= x_star <= xs[best_j] + 2.0:
                root = x_star
        if root is not None:
            root = min(max(root, tt[0]), tt[-1])
            oidx = next((i for i in range(n) if tt[i] >= root), n - 1)
            return root, oidx
    # walk back over a departure band (<=4d) so ramps date from their
    # start, without letting pre-change noise bumps pull onset early
    pre_sm = sm[:idx]
    if len(pre_sm) >= 4:
        base = median(pre_sm[-min(len(pre_sm), 25):])
        sig = max(mad_sigma(pre_sm[-min(len(pre_sm), 25):], base), 0.02)
        low_band = base + max(0.05, 1.8 * sig)
        cross_t = tt[idx]
        while idx > 0 and sm[idx - 1] > low_band and tt[idx - 1] >= cross_t - 4.0:
            idx -= 1
    if idx > 0:
        return 0.5 * (tt[idx - 1] + tt[idx]), idx
    return tt[idx], idx


def confirmed_ok(active_t, onset):
    """Confirmed-change support: >=6 active strictly before onset spanning
    >=10d, >=7 at/after spanning >=14d (overall A/B already checked)."""
    before = [x for x in active_t if x < onset]
    after = [x for x in active_t if x >= onset]
    if len(before) < 6 or (before[-1] - before[0]) < 10.0:
        return False
    if len(after) < 7 or (after[-1] - after[0]) < 14.0:
        return False
    return True


def rule_c(t, values, active_idx, trend_idx, wins, thr=None):
    """Rule C: clear upward departure only at the very end, 2-5 elevated
    active readings (glitches excluded), tail within 7 days by the
    midpoint rule.  Returns the first elevated tail time if C applies,
    else None.  The pre-tail series must itself be flat -- a departure
    that is merely the end of an earlier change is not Rule C."""
    if not wins:
        return None
    # map original index -> position in full active list
    pos = {idx: p for p, idx in enumerate(active_idx)}
    at = [t[i] for i in active_idx]
    if len(trend_idx) < 10:
        return None
    ty = {i: math.log10(max(values[i], 1e-12)) for i in trend_idx}
    for m in (5, 4, 3, 2):
        if len(trend_idx) <= m + 6:
            continue
        suffix = trend_idx[-m:]
        pre = trend_idx[:-m]
        pre_y = [ty[i] for i in pre]
        suf_y = [ty[i] for i in suffix]
        base_q75 = quantile(pre_y, 0.75)
        base_med = median(pre_y)
        # cap sigma: bimodal operating levels inflate the pooled MAD,
        # which must not mask a clear (x1.8+) tail departure
        sig = min(max(mad_sigma(pre_y), 0.02), 0.12)
        gate = max(0.08, 2.2 * sig)
        if thr is not None:
            # level-aware: a tail point is elevated if it clears the
            # band of its own operating level's pre-tail points
            log_thr = math.log10(max(thr, 1e-12))
            pre_lo = [y for y in pre_y if y < log_thr]
            pre_hi = [y for y in pre_y if y >= log_thr]
            def _elev(y):
                grp = pre_lo if y < log_thr else pre_hi
                if len(grp) < 4:
                    grp = pre_y
                g = max(0.08, 2.2 * min(max(mad_sigma(grp), 0.02), 0.12))
                return y > median(grp) + g
            above = sum(1 for y in suf_y if _elev(y))
            if above < m - 1:
                continue
        else:
            if median(suf_y) <= base_med + gate:
                continue
            above = sum(1 for y in suf_y if y > base_med + gate)
            if above < m - 1:
                continue
        # pre-tail flatness: window levels before the suffix must not
        # themselves contain a change-sized excursion
        suf_t0 = t[suffix[0]]
        pre_lv = [w["lvl"] for w in wins if w["t1"] <= suf_t0 + 1e-9]
        if len(pre_lv) >= 4 and (max(pre_lv) - min(pre_lv)) > max(0.12, 2.0 * gate):
            continue
        # time rule on FULL active timestamps (glitches kept)
        p_first = pos[suffix[0]]
        if p_first == 0:
            continue
        t_last_pre = at[p_first - 1]
        t_first_suf = at[p_first]
        t_last = at[-1]
        if t_last - 0.5 * (t_last_pre + t_first_suf) >= 7.0:
            continue
        # exception: return to an earlier high regime
        earlier_peak = max(w["lvl"] for w in wins[:-1]) if len(wins) > 1 else base_q75
        if median(suf_y) <= earlier_peak + 0.03:
            continue
        # exception: restart transient (gap/inactive before, decaying)
        gap_before = t_first_suf - t_last_pre
        decaying = suf_y[0] > suf_y[-1] + 0.03
        raw_between = [k for k in range(pre[-1] + 1, suffix[0])]
        inactive_between = any(k not in pos for k in raw_between)
        if decaying and (gap_before > 5.0 or inactive_between):
            continue
        return t_first_suf
    return None


def solve(t, values):
    n = len(t)
    if n == 0 or len(values) != n:
        return "insufficient_data", None
    t0, t1 = t[0], t[-1]

    thr = find_low_threshold(t, values)
    inactive = inactive_blocks(t, values, thr)
    active_idx = [i for i in range(n) if i not in inactive]

    # Rules A and B (precedence regardless of shape)
    if len(active_idx) < 15:
        return "insufficient_data", None
    at = [t[i] for i in active_idx]
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    ay = [math.log10(max(values[i], 1e-12)) for i in active_idx]
    gflags = glitch_flags(ay)
    trend_idx = [active_idx[i] for i in range(len(active_idx)) if not gflags[i]]
    if len(trend_idx) < 8:
        return "no_change", None
    tt = [t[i] for i in trend_idx]
    yy = [math.log10(max(values[i], 1e-12)) for i in trend_idx]

    # recurring operating levels in the trend set -> track an upper
    # quantile (median would follow the mix proportion, not the level)
    level_q = 0.5
    if thr is not None:
        low_frac = sum(1 for i in trend_idx if values[i] < thr) / len(trend_idx)
        if low_frac > 0.60:
            level_q = 0.9
        elif low_frac > 0.10:
            level_q = 0.75
    wins = build_windows(tt, yy, level_q)
    kind, info = model_select(wins)
    sig_w = info.get("sig", 0.03)
    shift_gate = max(SHIFT_MIN, SHIFT_SIG * sig_w)

    label = "no_change"
    onset = None
    onset_idx = None

    if kind in ("step", "rise", "spike") and info.get("shift", 0.0) >= shift_gate:
        k = info["k"]
        split_time = wins[k]["t0"] if k < len(wins) else tt[-1]
        # onset search region: jumps localize within +-2 windows; a
        # rise kink needs wide context to separate drift from departure
        if kind == "rise":
            reg_lo, reg_hi = split_time - 45.0, split_time + 45.0
        else:
            pad = 2
            reg_lo = wins[max(0, k - pad)]["t0"] if wins else None
            reg_hi = wins[min(len(wins) - 1, k + pad)]["t1"] if wins else None
        pre_y = [yy[i] for i in range(len(tt)) if tt[i] < split_time]
        if len(pre_y) < 4:
            pre_y = yy[:max(4, len(yy) // 4)]
        base_level = median(pre_y)
        sig_p = max(mad_sigma(pre_y), 0.02)
        onset, onset_idx = refine_onset(tt, yy, split_time, kind, level_q,
                                        reg_lo, reg_hi)

        if kind == "spike":
            # require mostly-recovered end at point level too
            post_y = yy[onset_idx:]
            tail_y = post_y[-max(4, len(post_y) // 3):] if post_y else []
            peak_y = quantile(post_y, 0.9) if post_y else base_level
            tail_level = median(tail_y) if tail_y else base_level
            if peak_y - base_level >= shift_gate and \
                    tail_level - base_level < 0.5 * (peak_y - base_level):
                label = "spike_recovery"
            else:
                # not recovered -> treat as step/rise by post-onset shape
                label = _step_or_rise(tt, yy, onset_idx, sig_w, level_q)
                if label == "sustained_rise":
                    onset, onset_idx = refine_onset(
                        tt, yy, split_time, "rise", level_q,
                        split_time - 45.0, split_time + 45.0)
        else:
            label = _step_or_rise(tt, yy, onset_idx, sig_w, level_q)
            # if shape disagrees with the window model, re-locate the
            # onset with the matching point-level model (jump vs kink)
            if (label == "sustained_rise") != (kind == "rise"):
                kind2 = "rise" if label == "sustained_rise" else "step"
                lo2, hi2 = (split_time - 45.0, split_time + 45.0) \
                    if kind2 == "rise" else (reg_lo, reg_hi)
                onset, onset_idx = refine_onset(tt, yy, split_time,
                                                kind2, level_q, lo2, hi2)

        if label in CHANGES:
            # spike needs elevation+recovery inside post-onset group:
            # at least 3 elevated points spanning >=2 days before recovery
            if label == "spike_recovery":
                elev = [tt[i] for i in range(onset_idx, len(tt))
                        if yy[i] > base_level + max(0.06, 2.0 * sig_p)]
                if len(elev) < 3 or (elev[-1] - elev[0]) < 2.0:
                    label = "no_change"
                    onset = None
            # confirmed-change support; ambiguous zone is excluded from
            # tests, but avoid calling a change on a bare tail here --
            # Rule C below handles 2-5 point tails.
            if label in CHANGES and not confirmed_ok(at, onset):
                after = [x for x in at if x >= onset]
                if len(after) <= 5:
                    label = "no_change"  # let Rule C decide
                    onset = None

    if label == "no_change":
        # window model may dilute a short spike; try the point-level scan
        scan = spike_scan(tt, yy, level_q)
        if scan is not None:
            s_onset, s_idx = scan
            if confirmed_ok(at, s_onset):
                label, onset, onset_idx = "spike_recovery", s_onset, s_idx

    # Rule C: a bare elevated tail is insufficient_data, unless an
    # earlier confirmed change was already found above
    c_time = rule_c(t, values, active_idx, trend_idx, wins, thr)
    if c_time is not None and (label == "no_change" or onset is None
                               or onset >= c_time - 2.0):
        return "insufficient_data", None

    if label == "no_change":
        return "no_change", None

    onset = min(max(onset, t0), t1)
    return label, onset


def _step_or_rise(tt, yy, onset_idx, sig_w, level_q=0.5):
    """Distinguish step_stable vs sustained_rise from post-onset shape.

    Split the post-onset span into time thirds (levels from the smoothed
    series).  A step -- even via a finite ramp -- is flat across the
    second half (last third ~= middle third); a sustained rise keeps
    climbing through the end (last third clearly above middle third)."""
    n = len(tt)
    if onset_idx is None or n - onset_idx < 6:
        return "step_stable"
    w = 5 if n >= 40 else 3
    sm = rolling_quantile(yy, w, level_q)
    t_start, t_end = tt[onset_idx], tt[-1]
    span = t_end - t_start
    if span <= 0:
        return "step_stable"
    # equal-count thirds (robust to sampling gaps that would empty a
    # time-based third)
    post = list(range(onset_idx, n))
    thirds = [[], [], []]
    for r, i in enumerate(post):
        thirds[min(2, r * 3 // len(post))].append(sm[i])
    if any(len(x) < 2 for x in thirds):
        return "step_stable"
    f_lvl, m_lvl, t_lvl = (median(x) for x in thirds)
    gate = max(0.05, 1.8 * sig_w)
    tail_slope = theil_sen_slope(
        [tt[i] for i in range(onset_idx, n) if tt[i] >= t_start + span / 2],
        [sm[i] for i in range(onset_idx, n) if tt[i] >= t_start + span / 2])
    if t_lvl - m_lvl > gate and tail_slope > SLOPE_MIN:
        return "sustained_rise"
    if t_lvl - f_lvl > 2.2 * gate and t_lvl - m_lvl > 0.6 * gate \
            and tail_slope > SLOPE_MIN:
        return "sustained_rise"
    return "step_stable"


def spike_scan(tt, yy, level_q=0.5):
    """Point-level spike detector (supplements window model selection,
    which can dilute short spikes).  Returns (onset, onset_idx) or None."""
    n = len(tt)
    if n < 20:
        return None
    w = 7 if n >= 40 else 5
    sm = rolling_quantile(yy, w, level_q)
    base = quantile(sm, 0.35)
    # noise of the smoothed series from successive differences (the
    # pooled MAD is inflated by operating-level bimodality)
    diffs = [abs(sm[i + 1] - sm[i]) for i in range(n - 1)]
    sig = max(1.4826 * median(diffs) / math.sqrt(2.0) if diffs else 0.03, 0.015)
    sig = min(sig, 0.04)  # level switching inflates diffs; cap the gate
    gate = max(0.08, 4.0 * sig)
    peak_i = max(range(n), key=lambda i: sm[i])
    peak = sm[peak_i]
    if peak - base < gate:
        return None
    # elevated run around the peak on the smoothed series
    thr = base + 0.6 * gate
    a = peak_i
    while a > 0 and sm[a - 1] > thr:
        a -= 1
    b = peak_i
    while b < n - 1 and sm[b + 1] > thr:
        b += 1
    elev = [i for i in range(a, b + 1) if yy[i] > base + 0.5 * gate]
    if len(elev) < 4 or (tt[elev[-1]] - tt[elev[0]]) < 3.0:
        return None
    # recovery: last fifth back near baseline
    tail = yy[-max(4, n // 5):]
    if median(tail) - base >= 0.35 * (peak - base):
        return None
    # restart transient: peak near the start of the run and decaying,
    # right after a long gap or at the series start
    gap_before = tt[a] - tt[a - 1] if a > 0 else 0.0
    if (a <= 2 or gap_before > 5.0) and sm[b] < peak - 0.03 and peak_i - a <= 2:
        return None
    # onset: walk back over a lower band (at most 4 days)
    j = a
    low_band = base + max(0.025, 0.9 * sig)
    while j > 0 and sm[j - 1] > low_band and tt[j - 1] >= tt[a] - 4.0:
        j -= 1
    onset = 0.5 * (tt[j - 1] + tt[j]) if j > 0 else tt[j]
    return onset, j


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = solve(t, v)
    if label not in LABELS:
        label, onset = "no_change", None
    if label in CHANGES:
        if onset is None or not math.isfinite(onset):
            onset = t[0] if t else 0.0
        onset = min(max(float(onset), t[0]), t[-1]) if t else float(onset)
    else:
        onset = None
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            process_file(in_path, out_path)
        except Exception:
            # never crash a case: emit a valid fallback answer
            try:
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(json.dumps(
                        {"label": "no_change", "onset_time": None}) + "\n")
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
