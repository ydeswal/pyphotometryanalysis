"""Fluctuation and ultradian-rhythm measures for long recordings."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, periodogram

GRID_SEC = 30.0
MORLET_W0 = 6.0
MORLET_FOURIER = 4 * np.pi / (MORLET_W0 + np.sqrt(2 + MORLET_W0 ** 2))
MORLET_CDELTA = 0.776


def to_grid(t, y, step=GRID_SEC):
    """Mean of y in regular bins of `step` seconds (NaN where a bin is empty)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < 3:
        return np.zeros(0), np.zeros(0)
    t, y = t[ok], y[ok]
    t0 = np.floor(t.min() / step) * step
    idx = ((t - t0) // step).astype(np.int64)
    n = int(idx.max()) + 1
    s = np.bincount(idx, weights=y, minlength=n)
    c = np.bincount(idx, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    return t0 + (np.arange(n) + 0.5) * step, g


def moving_mean(y, window_pts, trailing=False):
    """NaN-aware moving mean over `window_pts` grid points; centred, or past-only (trailing)."""
    y = np.asarray(y, float)
    k = int(max(1, round(window_pts)))
    if k <= 1 or y.size == 0:
        return y.copy()
    ok = np.isfinite(y)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, y, 0.0))])
    cc = np.concatenate([[0], np.cumsum(ok)])
    i = np.arange(y.size)
    if trailing:
        lo, hi = np.clip(i - k + 1, 0, y.size), i + 1
    else:
        lo, hi = np.clip(i - k // 2, 0, y.size), np.clip(i - k // 2 + k, 0, y.size)
    n = cc[hi] - cc[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
    m[~ok] = np.nan
    return m


def dark_mask(tg, clock_start, lights_off_h, lights_on_h):
    """True where the clock time of each grid point is in the dark phase (lights off -> lights on)."""
    if clock_start is None:
        return None
    cs = pd.Timestamp(clock_start)
    h0 = cs.hour + cs.minute / 60 + cs.second / 3600 + cs.microsecond / 3.6e9
    hod = (h0 + np.asarray(tg, float) / 3600.0) % 24.0
    off, on = float(lights_off_h) % 24, float(lights_on_h) % 24
    if off < on:
        return (hod >= off) & (hod < on)
    return (hod >= off) | (hod < on)


def segments(mask):
    """(start, stop) index pairs of runs where mask is True."""
    m = np.asarray(mask, bool)
    if not m.any():
        return []
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _fill_short_gaps(y, max_pts):
    """Linear fill of NaN runs up to max_pts long; longer runs stay NaN."""
    y = np.asarray(y, float).copy()
    nan = ~np.isfinite(y)
    if not nan.any() or nan.all():
        return y
    idx = np.arange(y.size)
    for a, b in segments(nan):
        if b - a <= max_pts and a > 0 and b < y.size:
            y[a:b] = np.interp(idx[a:b], [a - 1, b], [y[a - 1], y[b]])
    return y


def variability(y):
    """SD (n-1) and robust range (95th - 5th percentile) of the finite values."""
    v = np.asarray(y, float)
    v = v[np.isfinite(v)]
    if v.size < 10:
        return {"sd": np.nan, "range_95_5": np.nan, "n": int(v.size)}
    p5, p95 = np.percentile(v, [5, 95])
    return {"sd": float(np.std(v, ddof=1)), "range_95_5": float(p95 - p5), "n": int(v.size)}


def detect_peaks(ys, step, prominence):
    """Peaks and troughs of a smoothed grid series (each run without gaps on its own).
    Returns peak indices, prominences (peak height above the higher of its two flanking troughs), and trough indices."""
    peaks, proms, troughs = [], [], []
    for a, b in segments(np.isfinite(ys)):
        seg = ys[a:b]
        if seg.size < 5:
            continue
        p, pr = find_peaks(seg, prominence=prominence)
        tr, _ = find_peaks(-seg, prominence=prominence)
        peaks += list(p + a)
        proms += list(pr["prominences"])
        troughs += list(tr + a)
    return np.asarray(peaks, int), np.asarray(proms, float), np.asarray(troughs, int)


def peak_measures(peaks, proms, in_phase, hours_in_phase, step, seg_id):
    """Rate, amplitude and interval regularity of the peaks that fall in one phase."""
    sel = in_phase[peaks] if peaks.size else np.zeros(0, bool)
    p, pr = peaks[sel], proms[sel]
    out = {"n_peaks": int(p.size), "peaks_per_h": float(p.size / hours_in_phase) if hours_in_phase > 0 else np.nan,
           "amplitude": float(np.median(pr)) if pr.size else np.nan, "interval_min": np.nan, "interval_cv": np.nan}
    if p.size >= 3:
        same = (seg_id[p[1:]] == seg_id[p[:-1]])
        iv = (np.diff(p) * step / 60.0)[same]
        if iv.size >= 2:
            out["interval_min"] = float(np.mean(iv))
            out["interval_cv"] = float(np.std(iv, ddof=1) / np.mean(iv))
    return out


def _background(fr, p, f_lo, f_hi):
    """Smooth 'no rhythm' spectrum: a curve (quadratic in log-log) fitted around the band.
    Drift, bleaching residue and slow biology all give a spectrum that simply rises towards long periods, so
    'the highest point in the band' exists in every recording; a rhythm is a peak ABOVE this curve."""
    use = (fr > 0) & (p > 0) & (fr >= f_lo / 6.0) & (fr <= f_hi * 6.0)
    if use.sum() < 12:
        return None
    lx, ly = np.log(fr[use]), np.log(p[use])
    keep = np.ones(lx.size, bool)
    co = None
    for _ in range(3):   # refit without points far above the curve, so a real peak does not lift it
        co = np.polyfit(lx[keep], ly[keep], 2)
        resid = ly - np.polyval(co, lx) - 0.5772   # E[log(chi2_2 / 2)] = -0.5772 (Euler's constant)
        new = resid < np.log(7.0)
        if new.sum() < 12 or np.array_equal(new, keep):
            break
        keep = new
    return lambda f: np.exp(np.polyval(co, np.log(f)) + 0.5772)


def spectrum(ys, step, in_phase, band_h=(1.0, 4.0), min_len_h=None, max_gap_pts=20, alpha=0.05):
    """Power spectrum of the phase's runs (linear trend removed, Hann window, density scaling).
    Band power is the variance carried by rhythms with periods inside band_h (units squared); relative power
    is that variance divided by all variance with periods from 2 grid steps up to the run length.

    The main period is reported only when its peak stands above the smooth background spectrum of the same
    recording (power-law fit, as for red-noise tests: Torrence & Compo 1998; Donoghue et al. 2020), corrected for
    the number of frequencies searched in the band. `peak_period_h` is the untested highest point."""
    y = _fill_short_gaps(ys, max_gap_pts)
    need = int(round((min_len_h if min_len_h else band_h[1]) * 3600.0 / step))
    fs = 1.0 / step
    f = np.linspace(0.0, fs / 2.0, 8193)
    lo_f, hi_f = 1.0 / (band_h[1] * 3600.0), 1.0 / (band_h[0] * 3600.0)
    acc_p, w_sum, used_h = None, 0.0, 0.0
    best, m_tot, best_f = 0.0, 0, np.nan
    for a, b in segments(in_phase & np.isfinite(y)):
        if b - a < need:
            continue
        fr, p = periodogram(y[a:b], fs=fs, window="hann", detrend="linear", scaling="density")
        bg = _background(fr, p, lo_f, hi_f)
        nb = (fr >= lo_f) & (fr <= hi_f)
        if bg is not None and nb.any():
            ratio = p[nb] / bg(fr[nb])
            m_tot += int(nb.sum())
            if ratio.max() > best:
                best, best_f = float(ratio.max()), float(fr[nb][np.argmax(ratio)])
        p = np.interp(f, fr, p)
        w = float(b - a)
        acc_p = p * w if acc_p is None else acc_p + p * w
        w_sum += w
        used_h += w * step / 3600.0
    if acc_p is None:
        return {"ok": False, "hours_used": 0.0}
    psd = acc_p / w_sum
    inb = (f >= lo_f) & (f <= hi_f)
    band = float(np.trapezoid(psd[inb], f[inb]))
    total = float(np.trapezoid(psd[1:], f[1:]))
    raw = float(1.0 / f[inb][np.argmax(psd[inb])] / 3600.0) if inb.any() and np.any(psd[inb] > 0) else np.nan
    # the largest of m exponential(1) ratios (Hann-windowed neighbours are correlated, so m is conservative)
    p_peak = float(1.0 - (1.0 - np.exp(-best)) ** m_tot) if m_tot else np.nan
    sig = bool(np.isfinite(p_peak) and p_peak < alpha)
    return {"ok": True, "freq": f, "psd": psd, "band_power": band, "total_power": total,
            "relative_band": band / total if total > 0 else np.nan,
            "dominant_period_h": float(1.0 / best_f / 3600.0) if sig else np.nan, "peak_period_h": raw,
            "period_p": p_peak, "peak_over_background": best if m_tot else np.nan,
            "hours_used": used_h}


def autocorr(ys, step, in_phase, max_lag_h=6.0):
    """Autocorrelation pooled over the phase's runs (each run's mean removed). r(lag) = sum(x_i x_{i+lag}) /
    sum(x_i^2) over pairs inside the same run."""
    L = int(round(max_lag_h * 3600.0 / step))
    num = np.zeros(L + 1)
    pairs = np.zeros(L + 1)
    den = 0.0
    n_den = 0
    for a, b in segments(in_phase & np.isfinite(ys)):
        x = ys[a:b]
        if x.size < 20:
            continue
        x = x - x.mean()
        den += float(np.sum(x * x))
        n_den += x.size
        m = min(L, x.size - 1)
        for k in range(m + 1):
            num[k] += float(np.dot(x[:x.size - k], x[k:]))
            pairs[k] += x.size - k
    if den <= 0:
        return {"ok": False}
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (num / np.maximum(pairs, 1)) / (den / n_den)
    r[pairs < 10] = np.nan
    return {"ok": True, "lag_h": np.arange(L + 1) * step / 3600.0, "r": r}


def rhythmicity(lag_h, r, min_lag_h=0.5, max_lag_h=None, min_prominence=0.05):
    """Rhythmicity index: height of the first clear autocorrelation peak (prominence >= min_prominence) after the
    first clear dip, with lag between min_lag_h and max_lag_h. Returns (index, lag in h); (0, nan) when the
    autocorrelation never rises again."""
    ok = np.isfinite(r)
    if ok.sum() < 5:
        return np.nan, np.nan
    last = np.flatnonzero(ok)[-1] + 1
    rr = r[:last].copy()
    rr[~np.isfinite(rr)] = np.interp(np.flatnonzero(~np.isfinite(rr)), np.flatnonzero(np.isfinite(rr)),
                                     rr[np.isfinite(rr)]) if (~np.isfinite(rr)).any() else rr[~np.isfinite(rr)]
    lg = lag_h[:last]
    tr, _ = find_peaks(-rr, prominence=min_prominence)
    tr = tr[lg[tr] > 0]
    if tr.size == 0:
        return 0.0, np.nan
    pk, _ = find_peaks(rr, prominence=min_prominence)
    keep = (pk > tr[0]) & (lg[pk] >= min_lag_h)
    if max_lag_h is not None:
        keep &= lg[pk] <= max_lag_h
    pk = pk[keep]
    if pk.size == 0:
        return 0.0, np.nan
    return float(rr[pk[0]]), float(lg[pk[0]])


def morlet_cwt(y, step, periods_h):
    """Continuous wavelet transform, complex Morlet (w0 = 6), Torrence & Compo (1998).
    Returns power |W|^2 (units squared), Fourier periods (h) and the cone-of-influence period (h) per point."""
    x = np.asarray(y, float)
    n = x.size
    xm = x - np.mean(x)
    npad = int(2 ** np.ceil(np.log2(n)) * 2)
    xp = np.zeros(npad)
    xp[:n] = xm
    xf = np.fft.fft(xp)
    k = np.arange(1, npad // 2 + 1) * (2 * np.pi / (npad * step))
    w = np.r_[0.0, k, -k[:(npad - 1) // 2][::-1]]
    scales = np.asarray(periods_h, float) * 3600.0 / MORLET_FOURIER
    W = np.empty((scales.size, n), complex)
    for j, s in enumerate(scales):
        daughter = np.sqrt(2 * np.pi * s / step) * np.pi ** -0.25 * np.exp(-0.5 * (s * w - MORLET_W0) ** 2)
        daughter[w <= 0] = 0.0
        W[j] = np.fft.ifft(xf * daughter)[:n]
    coi = MORLET_FOURIER / np.sqrt(2) * step * np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)) / 3600.0
    return np.abs(W) ** 2, np.asarray(periods_h, float), coi, scales


def band_power_over_time(power, scales, periods_h, step, band_h):
    """Scale-averaged wavelet power (variance carried by the band at each moment), Torrence & Compo eq. 24."""
    sel = (periods_h >= band_h[0]) & (periods_h <= band_h[1])
    if not sel.any():
        return np.full(power.shape[1], np.nan)
    dj = np.mean(np.diff(np.log2(scales))) if scales.size > 1 else 1.0
    return dj * step / MORLET_CDELTA * np.sum(power[sel] / scales[sel, None], axis=0)


def analyse_recording(t, y, clock_start, lights_off_h, lights_on_h, smooth_min=10.0, var_smooth_min=5.0,
                      trailing=False, prominence_sd=0.5, band_h=(1.0, 4.0), split_phases=True, step=GRID_SEC):
    """All measures for one recording, per phase ('light', 'dark') or for the 'whole' recording."""
    tg, g = to_grid(t, y, step)
    if tg.size < 20:
        return None
    sd_all = float(np.nanstd(g, ddof=1))
    ys = moving_mean(g, smooth_min * 60.0 / step, trailing)
    yv = moving_mean(g, var_smooth_min * 60.0 / step, trailing)
    dark = dark_mask(tg, clock_start, lights_off_h, lights_on_h) if split_phases else None
    phases = {"whole": np.ones(tg.size, bool)} if dark is None else {"light": ~dark, "dark": dark}
    fin = np.isfinite(ys)
    change = np.r_[False, fin[1:] != fin[:-1]]
    if dark is not None:
        change |= np.r_[False, dark[1:] != dark[:-1]]
    seg_id = np.cumsum(change)
    prom = prominence_sd * sd_all if np.isfinite(sd_all) and sd_all > 0 else np.inf
    pk, pr, tr = detect_peaks(ys, step, prom)
    out = {"t": tg, "grid": g, "smooth": ys, "dark": dark, "peaks": pk, "prominences": pr, "troughs": tr,
           "sd_recording": sd_all, "prominence_threshold": prom, "phases": {}}
    for name, mask in phases.items():
        valid = mask & np.isfinite(g)
        hours = float(valid.sum() * step / 3600.0)
        res = {"hours": hours}
        res.update(variability(yv[mask]))
        res.update(peak_measures(pk, pr, mask, hours, step, seg_id))
        sp = spectrum(g, step, mask, band_h)
        res["spectrum"] = sp
        res["band_power"] = sp.get("band_power", np.nan)
        res["relative_band"] = sp.get("relative_band", np.nan)
        res["dominant_period_h"] = sp.get("dominant_period_h", np.nan)
        res["peak_period_h"] = sp.get("peak_period_h", np.nan)
        res["period_p"] = sp.get("period_p", np.nan)
        ac = autocorr(yv, step, mask)
        res["acf"] = ac
        if ac.get("ok"):
            ri, lag = rhythmicity(ac["lag_h"], ac["r"], min_lag_h=0.5 * band_h[0], max_lag_h=1.5 * band_h[1])
        else:
            ri, lag = np.nan, np.nan
        res["rhythmicity"] = ri
        res["acf_period_h"] = lag
        out["phases"][name] = res
    return out
