#!/usr/bin/env python3
"""
baseline.py
===========

Normalising a recording to a BASELINE PERIOD you choose instead of the whole
recording, and measuring a response against that baseline. Pure numpy, no
Streamlit, so the single-recording view, the group view and the tests share it.

Why
---
A z-score over the whole recording uses the mean and SD of everything,
responses included. A big, long response raises the SD and shifts the mean,
so the same peak gets a smaller z the more of it is inside the normalisation
window. Example: 5 min of flat baseline, then a peak that returns to baseline
3 min later. Over the whole 8 min the peak may reach z = 2; against the 5 min
of baseline alone (the period with no response) it may reach z = 8. Only the
baseline-only number answers "how far did the signal move from where it was
before the event?". This is the usual definition in event-related photometry
(baseline window before each event; e.g. Simpson et al. 2024, Neuron;
Martianova et al. 2019, JoVE).

Definitions (baseline = the `length` seconds that END at `end`)
--------------------------------------------------------------
  mean_b, sd_b   mean and SD of dF/F over the baseline
  z_b(t)         (dF/F(t) - mean_b) / sd_b
  % change(t)    (1 + dF/F(t)) / (1 + mean_b) - 1, i.e. the change of the
                 motion-corrected fluorescence relative to its baseline level
                 (dF/F is a fraction here; the app's columns are in percent)
"""

from __future__ import annotations

import numpy as np

MIN_BASELINE_SAMPLES = 5


def window_mask(t, end, length):
    t = np.asarray(t, float)
    return (t >= end - length) & (t < end)


def baseline_stats(t, y, end, length):
    """Mean, SD and size of y in the baseline [end - length, end)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    m = window_mask(t, end, length) & np.isfinite(y)
    n = int(m.sum())
    if n < MIN_BASELINE_SAMPLES:
        return {"ok": False, "n": n, "mean": np.nan, "sd": np.nan, "start": end - length, "end": end,
                "covered_sec": 0.0}
    yy = y[m]
    covered = float(t[m].max() - t[m].min()) if n > 1 else 0.0
    return {"ok": True, "n": n, "mean": float(yy.mean()), "sd": float(yy.std(ddof=1)), "start": end - length,
            "end": end, "covered_sec": covered}


def z_to_baseline(y, stats):
    y = np.asarray(y, float)
    if not stats.get("ok") or not np.isfinite(stats["sd"]) or stats["sd"] <= 0:
        return np.full_like(y, np.nan)
    return (y - stats["mean"]) / stats["sd"]


def pct_change_dff(dff_percent, mean_percent):
    """% change of the corrected fluorescence from the baseline, for dF/F given in percent."""
    d = np.asarray(dff_percent, float)
    return ((1.0 + d / 100.0) / (1.0 + mean_percent / 100.0) - 1.0) * 100.0


def smooth_by_time(t, y, sec):
    """Centred running mean over `sec` seconds (NaN-aware); unchanged when sec <= 0."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if sec is None or sec <= 0 or y.size < 3:
        return y.copy()
    dt = np.nanmedian(np.diff(t)) if t.size > 1 else 1.0
    k = int(max(1, round(sec / dt)))
    if k <= 1:
        return y.copy()
    ok = np.isfinite(y)
    ker = np.ones(k)
    s = np.convolve(np.where(ok, y, 0.0), ker, mode="same")
    c = np.convolve(ok.astype(float), ker, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / c
    out[c == 0] = np.nan
    return out


def measure_response(t, dff_percent, base_a, base_b, resp_a, resp_b, direction="auto", smooth_sec=1.0,
                     return_z=1.0, onset_z=2.0):
    """
    Measure a response against a baseline you choose.

    baseline  = [base_a, base_b)   e.g. the dip before a peak, or the minutes before an event
    response  = [resp_a, resp_b]   where to look for the peak / dip
    Times in the result are relative to resp_a (the start of the response window).

    Returns a dict:
      baseline_mean_pct, baseline_sd_pct, baseline_n
      direction ("up" / "down"), peak_time_s, peak_dff_pct (dF/F at the peak as recorded),
      peak_change_pct  % change of the corrected fluorescence from the baseline level,
      peak_z           (peak - baseline mean) / baseline SD,
      mean_z, auc_z    mean z and area (z x s) over the response window,
      onset_s          first time |z| >= onset_z in the peak's direction,
      tau_s            time to reach 63.2 % (1 - 1/e) of the change from the baseline to the peak
                       (the time constant used in Lowell-lab papers for rises and falls),
      return_s         first time after the peak that |z| <= return_z (None if never),
      duration_s       return_s - onset_s,
      peak_z_whole_window  the same peak z-scored over baseline + response together,
      ok, message
    """
    t = np.asarray(t, float)
    y = np.asarray(dff_percent, float)
    out = {"ok": False, "message": ""}
    base_b = float(base_b)
    b = baseline_stats(t, y, base_b, base_b - float(base_a))
    out.update(baseline_mean_pct=b["mean"], baseline_sd_pct=b["sd"], baseline_n=b["n"])
    if not b["ok"]:
        out["message"] = "The baseline period holds too few samples (is it inside the recording?)."
        return out
    if not np.isfinite(b["sd"]) or b["sd"] <= 0:
        out["message"] = "The signal is flat during the baseline (SD = 0), so z cannot be computed."
        return out
    ys = smooth_by_time(t, y, smooth_sec)
    r = (t >= resp_a) & (t <= resp_b) & np.isfinite(ys)
    if r.sum() < 3:
        out["message"] = "The response window holds too few samples (is it inside the recording?)."
        return out
    tr, yr = t[r], ys[r]
    z = (yr - b["mean"]) / b["sd"]
    if direction == "auto":
        direction = "up" if np.nanmax(z) >= -np.nanmin(z) else "down"
    i = int(np.nanargmax(z) if direction == "up" else np.nanargmin(z))
    sgn = 1.0 if direction == "up" else -1.0
    peak_v = float(yr[i])
    onset = None
    hit = np.flatnonzero(sgn * z[: i + 1] >= onset_z)
    if hit.size:
        onset = float(tr[hit[0]] - resp_a)
    tau = None
    target = b["mean"] + 0.632 * (peak_v - b["mean"])
    hit = np.flatnonzero(sgn * (yr[: i + 1] - target) >= 0)
    if hit.size:
        tau = float(tr[hit[0]] - resp_a)
    ret = None
    back = np.flatnonzero(np.abs(z[i:]) <= return_z)
    if back.size:
        ret = float(tr[i + back[0]] - resp_a)
    dt = np.diff(tr)
    auc = float(np.nansum(0.5 * (z[1:] + z[:-1]) * dt)) if tr.size > 1 else 0.0
    lo, hi = min(base_a, resp_a), max(base_b, resp_b)
    whole = (t >= lo) & (t <= hi) & np.isfinite(y)
    wm, ws = float(np.mean(y[whole])), float(np.std(y[whole], ddof=1))
    out.update(
        ok=True, direction=direction, peak_time_s=float(tr[i] - resp_a), peak_dff_pct=peak_v,
        peak_change_pct=float(pct_change_dff(peak_v, b["mean"])), peak_z=float(z[i]),
        mean_z=float(np.nanmean(z)), auc_z=auc, onset_s=onset, tau_s=tau, return_s=ret,
        duration_s=(ret - onset) if (ret is not None and onset is not None) else None,
        whole_mean_pct=wm, whole_sd_pct=ws,
        peak_z_whole_window=float((peak_v - wm) / ws) if ws > 0 else np.nan,
    )
    if ret is None:
        out["message"] = (f"The signal had not returned to within {return_z:g} SD of the baseline by the end of "
                          "the response window.")
    return out


def peak_vs_baseline(t, dff_percent, end, length, response_sec, direction="auto", smooth_sec=1.0,
                     return_z=1.0, onset_z=2.0):
    """measure_response with baseline = the `length` s before `end` and response = `end` .. `end` +
    `response_sec` (times relative to `end`)."""
    return measure_response(t, dff_percent, end - length, end, end, end + response_sec, direction,
                            smooth_sec, return_z, onset_z)


def light_transitions(clock_start, t_min, t_max, hour):
    """Recording times (s) at which the wall clock reads `hour` (e.g. 10.0 = 10:00), inside [t_min, t_max]."""
    if clock_start is None or hour is None:
        return []
    import pandas as pd
    cs = pd.Timestamp(clock_start)
    first = cs.normalize() + pd.Timedelta(hours=float(hour))
    out = []
    k = int(np.floor((t_min - (first - cs).total_seconds()) / 86400.0))
    while True:
        x = (first - cs).total_seconds() + 86400.0 * k
        if x > t_max:
            break
        if x >= t_min:
            out.append(float(x))
        k += 1
    return out


def transition_responses(t, dff_percent, times, pre_s, post_s, win_s, unit="pct", smooth_s=0.0, n_grid=None):
    """
    Cut the signal around each time in `times` (e.g. every lights off) and normalise each piece to
    its own baseline, the `pre_s` seconds before it.

    unit "pct": % change of the corrected fluorescence from the baseline level, (1+y)/(1+b)-1;
    unit "z"  : (y - baseline mean) / baseline SD.
    Returns dict: x_min (grid, minutes from the transition), curves (list), mean, sem,
    rows (per transition: label, baseline mean/SD, change = mean over [0, win_s] minus baseline,
    peak and its time, tau to 63 % of the change).
    """
    t = np.asarray(t, float)
    y = smooth_by_time(t, np.asarray(dff_percent, float), smooth_s)
    dt = float(np.nanmedian(np.diff(t))) if t.size > 1 else 1.0
    step = max(dt, (pre_s + post_s) / (n_grid or 1500))
    grid = np.arange(-pre_s, post_s + step * 0.5, step)
    curves, rows = [], []
    for k, x0 in enumerate(times):
        b = baseline_stats(t, y, x0, pre_s)
        if not b["ok"] or not b["sd"] > 0 or b["covered_sec"] < 0.8 * pre_s:
            continue
        sel = (t >= x0 - pre_s) & (t <= x0 + post_s) & np.isfinite(y)
        if (t[sel] > x0).sum() < 3:
            continue
        v = np.interp(grid, t[sel] - x0, y[sel], left=np.nan, right=np.nan)
        v[(grid > (t[sel].max() - x0)) | (grid < (t[sel].min() - x0))] = np.nan
        cur = (v - b["mean"]) / b["sd"] if unit == "z" else pct_change_dff(v, b["mean"])
        curves.append(cur)
        w = (grid >= 0) & (grid <= win_s) & np.isfinite(cur)
        change = float(np.mean(cur[w])) if w.any() else np.nan
        post = (grid >= 0) & np.isfinite(cur)
        if post.any():
            sgn = 1.0 if change >= 0 else -1.0
            j = int(np.argmax(sgn * np.where(post, cur, -np.inf)))
            peak, tpk = float(cur[j]), float(grid[j])
            hit = np.flatnonzero(post & (sgn * cur >= sgn * 0.632 * peak))
            tau = float(grid[hit[0]]) if hit.size else np.nan
        else:
            peak = tpk = tau = np.nan
        rows.append({"label": f"#{k + 1}", "at_s": float(x0), "baseline mean dF/F (%)": b["mean"],
                     "baseline SD dF/F (%)": b["sd"], f"change, first {win_s / 60:g} min": change,
                     "peak / dip": peak, "time of peak (min)": tpk / 60.0, "tau 63 % (min)": tau / 60.0})
    if curves:
        M = np.vstack(curves)
        with np.errstate(invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(M, axis=0)
                nn = np.sum(np.isfinite(M), axis=0)
                sem = np.where(nn > 1, np.nanstd(M, axis=0, ddof=1) / np.sqrt(np.maximum(nn, 1)), np.nan)
    else:
        mean = sem = np.full(grid.size, np.nan)
    return {"x_min": grid / 60.0, "curves": curves, "mean": mean, "sem": sem, "rows": rows}


def describe(res, length):
    """One plain-language sentence for a peak_vs_baseline result."""
    if not res.get("ok"):
        return res.get("message", "")
    word = "peak" if res["direction"] == "up" else "dip"
    s = (f"The {word} came {res['peak_time_s']:.1f} s after the baseline ended: dF/F {res['peak_change_pct']:+.1f} % "
         f"from the baseline level, z = {res['peak_z']:+.2f} against the {length / 60:g}-min baseline alone. "
         f"Normalised over baseline + response together it would read z = {res['peak_z_whole_window']:+.2f}")
    s += (", because the response itself then inflates the SD and moves the mean." if
          abs(res["peak_z_whole_window"]) < abs(res["peak_z"]) else ".")
    if res.get("return_s") is not None:
        s += f" It was back within 1 SD of the baseline {res['return_s']:.1f} s after the baseline ended."
    return s


__all__ = ["window_mask", "baseline_stats", "z_to_baseline", "pct_change_dff", "smooth_by_time", "measure_response", "light_transitions", "transition_responses",
           "peak_vs_baseline", "describe"]
