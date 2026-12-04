from __future__ import annotations

import numpy as np
import pandas as pd

import fed3


def actogram(t, y, clock_start=None, bin_s=300.0, pellets=None):
    """Binned signal by day and time of day."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    nb = int(round(86400.0 / bin_s))
    bin_s = 86400.0 / nb
    if clock_start is not None:
        cs = pd.Timestamp(clock_start)
        midnight = cs.normalize()
        off = (cs - midnight).total_seconds()
    else:
        midnight, off = None, 0.0
    a = t + off
    if a.size == 0:
        return None
    d_lo, d_hi = int(np.floor(a.min() / 86400.0)), int(np.floor(a.max() / 86400.0))
    nd = d_hi - d_lo + 1
    idx = np.floor((a - d_lo * 86400.0) / bin_s).astype(np.int64)
    flat = np.full(nd * nb, np.nan)
    s = np.bincount(idx, weights=y, minlength=nd * nb)
    c = np.bincount(idx, minlength=nd * nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        flat = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    days = flat[: nd * nb].reshape(nd, nb)
    nxt = np.vstack([days[1:], np.full((1, nb), np.nan)])
    M = np.hstack([days, nxt])
    if midnight is not None:
        labels = [(midnight + pd.Timedelta(days=d_lo + i)).strftime("%a %d %b") for i in range(nd)]
    else:
        labels = [f"Day {i + 1}" for i in range(nd)]
    tx, tr = [], []
    if pellets is not None and len(pellets):
        p = np.asarray(pellets, float) + off
        p = p[(p >= a.min() - 1) & (p <= a.max() + 1)]
        pd_ = np.floor(p / 86400.0).astype(int) - d_lo
        ph = (p - (pd_ + d_lo) * 86400.0) / 3600.0
        for row, h in zip(pd_, ph):
            if 0 <= row < nd:
                tx.append(h)
                tr.append(row)
            if 0 <= row - 1 < nd:
                tx.append(h + 24.0)
                tr.append(row - 1)
    return {"day_labels": labels, "x": (np.arange(2 * nb) + 0.5) * bin_s / 3600.0, "M": M,
            "ticks_x": np.asarray(tx), "ticks_row": np.asarray(tr, int), "has_clock": midnight is not None,
            "bin_s": bin_s}


def dark_spans_48h(lights_on_h, lights_off_h):
    """Dark-phase spans (hours) on the 0-48 h axis of a double-plotted actogram."""
    if lights_on_h is None or lights_off_h is None or lights_on_h == lights_off_h:
        return []
    out = []
    for base in (0.0, 24.0):
        if lights_off_h < lights_on_h:
            out.append((base + lights_off_h, base + lights_on_h))
        else:
            out.append((base + lights_off_h, base + 24.0 + lights_on_h))
            if base == 0.0:
                out.append((0.0, lights_on_h))
    return [(max(0.0, a), min(48.0, b)) for a, b in out if min(48.0, b) > max(0.0, a)]


def _window_mean(t, y, a, b):
    m = (t >= a) & (t < b) & np.isfinite(y)
    return float(np.mean(y[m])) if m.sum() >= 2 else np.nan


def meal_responses(m, max_gap_s=60.0, min_pellets=1, base=(-300.0, -30.0), resp=(0.0, 600.0),
                   lights_on_h=None, lights_off_h=None):
    """One row per meal of a group member (dict from group_analysis.make_member, with its"""
    cols = ["recording", "animal", "group", "onset_s", "pellets", "grams", "duration_s", "base", "after",
            "response", "hour_of_day", "dark"]
    if m.get("t") is None or not len(m.get("pellets", [])):
        return pd.DataFrame(columns=cols)
    t, y = m["t"], m["y"]
    meals = fed3.find_meals(m["pellets"], max_gap_s, min_pellets)
    rows = []
    for _, r in meals.iterrows():
        on = float(r["onset"])
        if on + base[0] < t[0] or on + resp[1] > t[-1]:
            continue
        b = _window_mean(t, y, on + base[0], on + base[1])
        a = _window_mean(t, y, on + resp[0], on + resp[1])
        hod, dark = np.nan, None
        if m.get("cs") is not None:
            ts = pd.Timestamp(m["cs"]) + pd.Timedelta(seconds=on)
            hod = ts.hour + ts.minute / 60.0 + ts.second / 3600.0
            if lights_on_h is not None and lights_off_h is not None:
                dark = bool((lights_off_h <= hod < lights_on_h) if lights_off_h < lights_on_h
                            else (hod >= lights_off_h or hod < lights_on_h))
        rows.append({"recording": m["name"], "animal": m["animal"] or m["name"], "group": m["group"],
                     "onset_s": on, "pellets": int(r["n_pellets"]), "grams": int(r["n_pellets"]) * m["grams"],
                     "duration_s": float(r["duration_s"]), "base": b, "after": a, "response": a - b,
                     "hour_of_day": hod, "dark": dark})
    return pd.DataFrame(rows, columns=cols)


def slope_stats(df):
    """Per animal: n meals, Spearman rho and least-squares slope of response on meal size"""
    from scipy import stats as ss
    per = []
    df = df.copy()
    for c_ in ("response", "pellets"):
        df[c_] = pd.to_numeric(df[c_], errors="coerce")
    for (g, an), sub in df.groupby(["group", "animal"], sort=False):
        sub = sub[np.isfinite(sub["response"].to_numpy(float))]
        row = {"group": g, "animal": an, "meals": int(len(sub)), "rho": np.nan, "p (rho)": np.nan,
               "slope per pellet": np.nan, "mean response": float(sub["response"].mean()) if len(sub) else np.nan}
        if len(sub) >= 3 and sub["pellets"].nunique() >= 2:
            rho, p = ss.spearmanr(sub["pellets"], sub["response"])
            sl = np.polyfit(sub["pellets"].to_numpy(float), sub["response"].to_numpy(float), 1)[0]
            row.update({"rho": float(rho), "p (rho)": float(p), "slope per pellet": float(sl)})
        per.append(row)
    per = pd.DataFrame(per)
    grp = []
    if not per.empty:
        for g, sub in per.groupby("group", sort=False):
            v = sub["slope per pellet"].to_numpy(float)
            v = v[np.isfinite(v)]
            r = {"group": g, "animals with a slope": int(v.size),
                 "mean slope per pellet": float(v.mean()) if v.size else np.nan,
                 "SEM": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else np.nan,
                 "t-test p (slope = 0)": np.nan}
            if v.size >= 3:
                r["t-test p (slope = 0)"] = float(ss.ttest_1samp(v, 0.0).pvalue)
            grp.append(r)
    return per, pd.DataFrame(grp)


EVENT_KINDS = ["Meal start", "Meal end", "Every pellet", "Isolated pellets", "Marked event"]


def event_onsets(m, kind, max_gap_s=300.0, min_pellets=1, isolation_s=45.0, label=None):
    """Event times (s on the member's axis)."""
    p = np.sort(np.asarray(m.get("pellets", []), float))
    if kind in ("Meal start", "Meal end"):
        meals = fed3.find_meals(p, max_gap_s, min_pellets)
        return meals["onset" if kind == "Meal start" else "offset"].to_numpy(float) if len(meals) else np.zeros(0)
    if kind == "Every pellet":
        return p
    if kind == "Isolated pellets":
        if p.size == 0:
            return p
        gap = np.r_[np.inf, np.diff(p)]
        return p[gap > isolation_s]
    ev = [t for t, lab in (m.get("events") or []) if label is None or lab == label]
    return np.asarray(sorted(ev), float)


def event_response(t, y, onsets, pre, post, renorm=(-200.0, 0.0), base=(-100.0, -50.0), resp=(0.0, 50.0), dt=None):
    """One animal's events: each trace minus its own pre-event mean (`renorm`), then averaged."""
    mat, tax, kept = fed3.aligned_matrix(t, y, onsets, pre, post, baseline=renorm, dt=dt)
    if mat.shape[0] == 0:
        return {"tax": tax, "curve": np.full(tax.size, np.nan), "n": 0, "pre": np.nan, "post": np.nan,
                "delta": np.nan, "deltas": np.zeros(0), "kept": kept}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bm = (tax >= base[0]) & (tax <= base[1])
        rm = (tax >= resp[0]) & (tax <= resp[1])
        pre_v = np.nanmean(mat[:, bm], axis=1)
        post_v = np.nanmean(mat[:, rm], axis=1)
        d = post_v - pre_v
        return {"tax": tax, "curve": np.nanmean(mat, axis=0), "n": int(mat.shape[0]),
                "pre": float(np.nanmean(pre_v)), "post": float(np.nanmean(post_v)), "delta": float(np.nanmean(d)),
                "deltas": d, "kept": kept, "mat": mat}


def hourly_profile(t, y, clock_start, lights_on_h):
    """Mean signal in each hour of the light-dark cycle, ZT 0-23 (ZT 0 = lights on), averaged over days."""
    if clock_start is None or lights_on_h is None:
        return np.full(24, np.nan), np.zeros(24, int)
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    cs = pd.Timestamp(clock_start)
    hod = ((cs - cs.normalize()).total_seconds() + t[ok]) / 3600.0
    zt = np.floor((hod - lights_on_h) % 24.0).astype(int) % 24
    s = np.bincount(zt, weights=y[ok], minlength=24)
    c = np.bincount(zt, minlength=24)
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return means, c


def cosinor(hours, values, period=24.0):
    """Single-component cosinor fit, values = M + A cos(2 pi (h - phi) / period)."""
    h = np.asarray(hours, float)
    v = np.asarray(values, float)
    ok = np.isfinite(h) & np.isfinite(v)
    h, v = h[ok], v[ok]
    out = {"mesor": np.nan, "amplitude": np.nan, "acrophase": np.nan, "r2": np.nan, "p": np.nan, "n": int(h.size)}
    if h.size < 4:
        return out
    w = 2 * np.pi / period
    X = np.column_stack([np.ones_like(h), np.cos(w * h), np.sin(w * h)])
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    fit = X @ beta
    ss_res = float(np.sum((v - fit) ** 2))
    ss_tot = float(np.sum((v - v.mean()) ** 2))
    amp = float(np.hypot(beta[1], beta[2]))
    phase = float((np.arctan2(beta[2], beta[1]) / w) % period)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    p = np.nan
    if h.size > 3 and ss_res > 0:
        from scipy import stats as ss
        F = ((ss_tot - ss_res) / 2) / (ss_res / (h.size - 3))
        p = float(ss.f.sf(F, 2, h.size - 3))
    out.update(mesor=float(beta[0]), amplitude=amp, acrophase=phase, r2=float(r2), p=p)
    return out


__all__ = ["actogram", "dark_spans_48h", "meal_responses", "slope_stats", "event_onsets", "event_response",
           "hourly_profile", "cosinor", "EVENT_KINDS"]
