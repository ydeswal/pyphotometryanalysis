from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    from scipy.signal import find_peaks as _find_peaks
except Exception:
    _find_peaks = None

DETAIL_OPTIONS = {
    "Fast (4,000 points per trace)": 4_000,
    "Balanced (12,000 points per trace)": 12_000,
    "Fine (40,000 points per trace)": 40_000,
    "Every point (slow for long recordings)": 0,
}
DEFAULT_DETAIL = "Balanced (12,000 points per trace)"

_CONFIG = {"scrollZoom": False, "displaylogo": False, "responsive": True,
           "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
_CEIL_COLOR = "#c2410c"
_FLOOR_COLOR = "#1d4ed8"
_RULER_COLORS = ("#0f766e", "#7c3aed")


def fmt_hms(seconds, decimals=2):
    """Seconds -> [-]HH:MM:SS.ss"""
    if seconds is None or not np.isfinite(seconds):
        return "n/a"
    sign = "-" if seconds < 0 else ""
    s = round(abs(float(seconds)), decimals)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    width = 3 + decimals if decimals else 2
    return f"{sign}{int(h):02d}:{int(m):02d}:{sec:0{width}.{decimals}f}"


def fmt12(ts, decimals=1, date=True, seconds=True):
    """A wall-clock time in 12-hour form, e.g. '2026-11-04 3:57:31.6 PM'."""
    if ts is None or pd.isna(ts):
        return ""
    ts = pd.Timestamp(ts)
    h = ts.hour % 12 or 12
    out = f"{h}:{ts.minute:02d}"
    if seconds:
        out += f":{ts.second:02d}"
        if decimals:
            frac = int(ts.microsecond // 10 ** (6 - decimals))
            out += "." + str(frac).zfill(decimals)
    out += " AM" if ts.hour < 12 else " PM"
    return (ts.strftime("%Y-%m-%d ") + out) if date else out


def fmt_clock(clock_start, seconds, date=True, decimals=2):
    """Wall-clock time of `seconds` into a recording, 12-hour with AM/PM."""
    if clock_start is None or seconds is None or not np.isfinite(seconds):
        return ""
    ts = pd.Timestamp(clock_start) + pd.Timedelta(seconds=float(seconds))
    return fmt12(ts, decimals=decimals, date=date)


def iso_to_12h(values, with_date="md"):
    """Vectorised: ISO clock strings 'YYYY-MM-DD HH:MM:SS.fff' -> 12-hour"""
    v = np.asarray(values).astype(str)
    out = v.astype(object)
    if v.size == 0:
        return out
    w = v.dtype.itemsize // 4
    if w < 19:
        return out
    ch = np.ascontiguousarray(v).view("U1").reshape(-1, w)
    good = (ch[:, 4] == "-") & (ch[:, 13] == ":") & np.isin(ch[:, 11], list("012")) \
        & np.char.isdigit(ch[:, 12])
    if not good.any():
        return out
    g = ch[good]
    hh = g[:, 11].astype(int) * 10 + g[:, 12].astype(int)
    h12 = hh % 12
    h12[h12 == 0] = 12
    rest = np.ascontiguousarray(g[:, 13:]).view(f"U{w - 13}").ravel()
    rest = np.char.rstrip(rest)
    t12 = np.char.add(np.char.add(h12.astype(str), rest), np.where(hh < 12, " AM", " PM"))
    if with_date == "md":
        pre = np.ascontiguousarray(g[:, 5:11]).view("U6").ravel()
    elif with_date == "ymd":
        pre = np.ascontiguousarray(g[:, 0:11]).view("U11").ravel()
    else:
        pre = None
    out[good] = (np.char.add(pre, t12) if pre is not None else t12).astype(object)
    return out


def parse_tod(text):
    """'7:00 PM', '7pm', '19:00', '7:30 am', '19' -> hours after midnight (float), or None."""
    import re
    t = str(text or "").strip().lower().replace(".", "")
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(am|pm|a|p)?", t)
    if not m:
        return None
    h, mi, se, ap = int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0), m.group(4)
    if mi > 59 or se > 59:
        return None
    if ap:
        if not 1 <= h <= 12:
            return None
        h = h % 12 + (12 if ap.startswith("p") else 0)
    elif h > 24:
        return None
    return (h % 24) + mi / 60 + se / 3600


def fmt_tod(hours):
    """19.5 -> '7:30 PM'."""
    h = float(hours) % 24
    hh, mm = int(h), int(round((h - int(h)) * 60))
    if mm == 60:
        hh, mm = (hh + 1) % 24, 0
    return f"{hh % 12 or 12}:{mm:02d} {'AM' if hh < 12 else 'PM'}"


def clock_start_of(df, settings=None):
    """Wall-clock time of time_sec = 0 for a processed DataFrame, or None."""
    if df is not None and "clock_time" in df.columns and len(df):
        try:
            first = pd.Timestamp(str(df["clock_time"].iloc[0]))
            return first - pd.Timedelta(seconds=float(df["time_sec"].iloc[0]))
        except (ValueError, TypeError):
            pass
    start = (settings or {}).get("start_clock_local")
    if start:
        try:
            ts = pd.Timestamp(start)
            off = (settings or {}).get("crop_start_sec_original_timeline") \
                if (settings or {}).get("cropped") else 0.0
            return ts + pd.Timedelta(seconds=float(off or 0.0))
        except (ValueError, TypeError):
            return None
    return None


_STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200,
          10800, 14400, 21600, 43200, 86400, 172800]


def time_ticks(xmin, xmax, clock_start=None, target=8):
    """Tick positions (seconds) and labels: elapsed HH:MM:SS or wall clock."""
    if not (np.isfinite(xmin) and np.isfinite(xmax)) or xmax <= xmin:
        return None, None
    span = xmax - xmin
    step = next((s for s in _STEPS if span / s <= target), _STEPS[-1])
    if clock_start is None:
        first = math.ceil(xmin / step) * step
        vals = np.arange(first, xmax + 1e-9, step)
        return vals, [fmt_hms(v, 0) for v in vals]
    c0 = pd.Timestamp(clock_start)
    abs0 = (c0 - c0.normalize()).total_seconds() + xmin
    first = math.ceil(abs0 / step) * step
    vals = np.arange(first, abs0 + span + 1e-9, step) - abs0 + xmin
    import timeparse as tp
    anchor = tp.anchor_for(c0)
    t_lo, t_hi = c0 + pd.Timedelta(seconds=float(xmin)), c0 + pd.Timedelta(seconds=float(xmax))
    days = t_hi.normalize() != t_lo.normalize() or t_lo.normalize() != anchor.normalize()
    labels = []
    for v in vals:
        ts = (c0 + pd.Timedelta(seconds=float(v))).round("ms")
        lab = fmt12(ts, decimals=0, date=False, seconds=step < 60)
        if ts.hour == 0 and ts.minute == 0 and ts.second == 0 or v == vals[0]:
            if days:
                lab = f"<b>Day {tp.day_of(ts, anchor)}</b> · {ts:%a %b} {ts.day}<br>" + lab
            else:
                lab = ts.strftime("%b %d<br>") + lab
        labels.append(lab)
    return vals, labels


TIME_LABEL_OPTIONS = ["Clock + recording time", "Clock time", "Recording time"]
TIME_LABELS = TIME_LABEL_OPTIONS[0]
LIGHTS_OFF_H, LIGHTS_ON_H = 10.0, 22.0
SM_CHOICES = ["Automatic", "On", "Off"]
SM_MODE = SM_CHOICES[0]
SM_WINDOW = ""
SM_SHOW_SIGNAL = True
SM_TRAILING = False
SM_ALIGN = ["Centred (around each point)", "Past only (points before)"]


def tag_sm(fig, x_sec=1.0, names=None, selector=None):
    """Mark dF/F or z line traces so a sliding mean can be drawn over them (x_sec = seconds per x unit)."""
    for tr in fig.data:
        if tr.type not in ("scatter", "scattergl") or tr.fill not in (None, "none"):
            continue
        if names is not None and (tr.name or "") not in names:
            continue
        if selector is not None and not selector(tr):
            continue
        meta = dict(tr.meta) if isinstance(tr.meta, dict) else {}
        meta["sm"] = float(x_sec)
        tr.meta = meta
    return fig


def _sm_traces(fig):
    return [k for k, tr in enumerate(fig.data) if isinstance(tr.meta, dict) and "sm" in tr.meta
            and tr.x is not None and tr.y is not None and len(tr.y) >= 5]


def sliding_mean(x_sec, y, window_sec, trailing=False):
    """Sliding mean over a time window: centred (x ± w/2), or past only (x - w, x]. Works with uneven sampling and
    gaps."""
    x = np.asarray(x_sec, float)
    y = np.asarray(y, float)
    if x.size == 0 or not window_sec or window_sec <= 0:
        return y
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    ok = np.isfinite(ys) & np.isfinite(xs)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, ys, 0.0))])
    cc = np.concatenate([[0], np.cumsum(ok)])
    if trailing:
        lo = np.searchsorted(xs, xs - window_sec, side="right")
        hi = np.searchsorted(xs, xs, side="right")
    else:
        lo = np.searchsorted(xs, xs - window_sec / 2.0, side="left")
        hi = np.searchsorted(xs, xs + window_sec / 2.0, side="right")
    n = cc[hi] - cc[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
    m[~ok] = np.nan
    out = np.empty_like(m)
    out[order] = m
    return out


def _span_sec(fig, idx):
    lo, hi = np.inf, -np.inf
    for k in idx:
        tr = fig.data[k]
        try:
            x = np.asarray(tr.x, float) * tr.meta["sm"]
        except (TypeError, ValueError):
            continue
        if x.size:
            lo, hi = min(lo, np.nanmin(x)), max(hi, np.nanmax(x))
    return hi - lo if np.isfinite(hi - lo) else 0.0


def _parse_window(text):
    txt = str(text or "").strip().lower()
    if not txt or txt.startswith("auto"):
        return None
    try:
        if ":" in txt:
            parts = [float(p) for p in txt.split(":")]
            sec = 0.0
            for p in parts:
                sec = sec * 60 + p
            return sec
        if txt.endswith("min"):
            return float(txt[:-3]) * 60
        if txt.endswith("h"):
            return float(txt[:-1]) * 3600
        return float(txt.rstrip("s"))
    except ValueError:
        return -1.0


def sm_controls(fig, key, container=None):
    """Compact per-graph sliding-mean row (defaults from the sidebar). -> (on, window_sec, show_signal, trailing)."""
    idx = _sm_traces(fig)
    if not idx:
        return False, 0.0, True, False
    import signal_check as sc
    span = _span_sec(fig, idx)
    rec_on, rec_w, _why = sc.recommend_smoothing(span)
    gw = _parse_window(SM_WINDOW)
    default_w = gw if gw and gw > 0 else rec_w
    default_on = rec_on if SM_MODE == "Automatic" else SM_MODE == "On"
    sig = (SM_MODE, SM_WINDOW, SM_SHOW_SIGNAL, SM_TRAILING)
    if st.session_state.get(f"{key}_smsig") != sig:
        st.session_state[f"{key}_smsig"] = sig
        st.session_state[f"{key}_smon"] = bool(default_on)
        st.session_state[f"{key}_smw"] = fmt_hms(default_w, 0)
        st.session_state[f"{key}_smsg"] = bool(SM_SHOW_SIGNAL)
        st.session_state[f"{key}_smtr"] = bool(SM_TRAILING)
    where = container if container is not None else st
    c = where.columns([1.15, 0.95, 1.05, 1.25, 2.6])
    on = c[0].toggle("〰 Sliding mean", key=f"{key}_smon",
                     help="Draw a sliding mean over the dF/F or z line. Change the window for this graph here; "
                          "the default for every graph is in the sidebar (Graph display).")
    w_txt = c[1].text_input("Window", key=f"{key}_smw", disabled=not on, label_visibility="collapsed",
                            help="H:MM:SS, e.g. 0:00:10 or 0:30:00")
    trailing = c[2].checkbox("Past only", key=f"{key}_smtr", disabled=not on,
                             help="Average only the points BEFORE each moment (a trailing window). Never uses later "
                                  "data, but every change appears half a window later. Off: the window is centred "
                                  "on each point, so peaks stay at their true time.")
    show_sig = c[3].checkbox("Show the signal too", key=f"{key}_smsg", disabled=not on)
    w = _parse_window(w_txt)
    if on and (w is None or w <= 0):
        c[4].caption(":red[Window not understood; use H:MM:SS]")
        return False, 0.0, True, False
    if on:
        c[4].caption(f"Each point = mean of the {fmt_hms(w, 0)} " + ("before it." if trailing else "around it."))
    return bool(on), float(w or 0.0), bool(show_sig), bool(trailing)


def apply_sm(fig, on, window_sec, show_signal=True, trailing=False):
    if not on or not window_sec:
        return fig
    for k in _sm_traces(fig):
        tr = fig.data[k]
        try:
            xs = np.asarray(tr.x, float) * tr.meta["sm"]
            ys = np.asarray(tr.y, float)
        except (TypeError, ValueError):
            continue
        m = sliding_mean(xs, ys, window_sec, trailing)
        line = tr.line.to_plotly_json() if tr.line is not None else {}
        colr = line.get("color") or (tr.marker.color if tr.marker is not None and isinstance(tr.marker.color, str)
                                     else None)
        width = max(2.4, float(line.get("width") or 1.5) + 1.0)
        name = (tr.name or "signal")
        new = dict(type=tr.type, x=tr.x, y=m, mode="lines", name=f"{name} · sliding mean",
                   line=dict(color=colr, width=width, dash=line.get("dash")), xaxis=tr.xaxis, yaxis=tr.yaxis,
                   legendgroup=tr.legendgroup or name, showlegend=tr.showlegend,
                   hovertemplate=f"{name} · sliding mean ({fmt_hms(window_sec, 0)}"
                                 f"{', past only' if trailing else ''}): %{{y:.3g}}<extra></extra>")
        if show_signal:
            tr.update(opacity=0.35, line=dict(width=min(float(line.get("width") or 1.0), 1.0)),
                      showlegend=False if tr.showlegend is False else tr.showlegend)
            fig.add_trace(go.Scattergl(**{k2: v for k2, v in new.items() if k2 != "type"}) if tr.type == "scattergl"
                          else go.Scatter(**{k2: v for k2, v in new.items() if k2 != "type"}))
        else:
            tr.update(y=m, name=new["name"], line=new["line"], hovertemplate=new["hovertemplate"])
    return fig


def plot(fig, key, container=None, **kwargs):
    """st.plotly_chart with the sliding-mean row for graphs that have tagged dF/F or z lines."""
    where = container if container is not None else st
    on, w, sig, trail = sm_controls(fig, key, container)
    apply_sm(fig, on, w, sig, trail)
    kwargs.setdefault("width", "stretch")
    return where.plotly_chart(fig, key=key, **kwargs)


def axis_ticks(xmin, xmax, clock_start=None, mode=None, rec_offset=0.0, target=8):
    """Tick positions (seconds) and labels for a time axis, following the sidebar choice"""
    mode = mode or TIME_LABELS
    if clock_start is None or mode == "Recording time":
        vals, labels = time_ticks(xmin, xmax, None, target)
        if vals is not None and rec_offset:
            labels = [fmt_hms(v + rec_offset, 0) for v in vals]
        return vals, labels
    vals, labels = time_ticks(xmin, xmax, clock_start, target)
    if vals is not None and mode.startswith("Clock +"):
        labels = [f"{lab}<br><span style='color:#64748b'>{fmt_hms(v + rec_offset, 0)}</span>"
                  for lab, v in zip(labels, vals)]
    return vals, labels


def axis_title_for(clock_start, mode=None, rec_name="time into recording"):
    mode = mode or TIME_LABELS
    if clock_start is None or mode == "Recording time":
        return f"{rec_name[0].upper() + rec_name[1:]} (h:m:s)"
    if mode.startswith("Clock +"):
        return f"Clock time  ·  <span style='color:#64748b'>{rec_name} (h:m:s)</span>"
    return "Clock time"


def minmax_indices(y, max_points):
    """Indices that keep, for each of ~max_points/4 bins, the first, last,"""
    y = np.asarray(y, dtype=float)
    n = y.size
    if not max_points or n <= max_points:
        return None
    nb = max(1, int(max_points) // 4)
    b = int(math.ceil(n / nb))
    nb = int(math.ceil(n / b))
    pad = nb * b - n
    yp = np.concatenate([y, np.full(pad, np.nan)]) if pad else y
    blk = yp.reshape(nb, b)
    finite = np.isfinite(blk)
    any_f = finite.any(axis=1)
    base = np.arange(nb) * b
    hi = np.where(finite, blk, -np.inf).argmax(axis=1)
    lo = np.where(finite, blk, np.inf).argmin(axis=1)
    first_f = finite.argmax(axis=1)
    last_f = b - 1 - finite[:, ::-1].argmax(axis=1)
    has_nan = (~finite).any(axis=1)
    first_nan = (~finite).argmax(axis=1)
    parts = [base[any_f] + hi[any_f], base[any_f] + lo[any_f],
             base[any_f] + first_f[any_f], base[any_f] + last_f[any_f],
             base[has_nan] + first_nan[has_nan], base[~any_f]]
    idx = np.unique(np.concatenate(parts))
    return idx[idx < n]


def heatmap_arrays(x, z, max_cols=2000, decimals=4):
    """x and z for a go.Heatmap that every Plotly / Streamlit version draws the same way:"""
    z = np.asarray(z, dtype=float)
    if z.ndim == 1:
        z = z[None, :]
    x = np.asarray(x, dtype=float) if x is not None else np.arange(z.shape[1], dtype=float)
    z = np.where(np.isfinite(z), z, np.nan)
    ncol = z.shape[1]
    if max_cols and ncol > max_cols:
        k = int(np.ceil(ncol / max_cols))
        m = (ncol // k) * k
        with np.errstate(invalid="ignore"):
            import warnings as _w
            with _w.catch_warnings():
                _w.simplefilter("ignore", RuntimeWarning)
                zz = np.nanmean(z[:, :m].reshape(z.shape[0], -1, k), axis=2)
        xx = x[:m].reshape(-1, k).mean(axis=1)
        if m < ncol:
            with _w.catch_warnings():
                _w.simplefilter("ignore", RuntimeWarning)
                zz = np.hstack([zz, np.nanmean(z[:, m:], axis=1, keepdims=True)])
            xx = np.r_[xx, x[m:].mean()]
        z, x = zz, xx
    zl = [[None if not np.isfinite(v) else round(float(v), decimals) for v in row] for row in z]
    return x.tolist(), zl


def gap_positions(x, step=None, factor=50.0):
    """Indices i where x[i+1] - x[i] is a real gap in the data (far longer than the usual step)."""
    try:
        x = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return np.zeros(0, int)
    if x.size < 3:
        return np.zeros(0, int)
    d = np.diff(x)
    fin = d[np.isfinite(d) & (d > 0)]
    if fin.size == 0:
        return np.zeros(0, int)
    base = float(step) if step else float(np.median(fin))
    return np.flatnonzero(d > factor * base)


def break_at(arrays, pos):
    """Insert NaN after each index in pos, so lines are not drawn across gaps."""
    if pos is None or len(pos) == 0:
        return arrays
    out = []
    for a in arrays:
        if a is None:
            out.append(None)
            continue
        a = np.asarray(a)
        fill = np.nan if a.dtype.kind in "fc" else None
        if fill is None:
            a = a.astype(object)
        out.append(np.insert(a, np.asarray(pos) + 1, fill))
    return out


def lighten_figure(fig, max_points):
    """Decimate every long line trace in place. Marker-only traces (lick"""
    if not max_points:
        return fig
    for tr in fig.data:
        if tr.type not in ("scatter", "scattergl"):
            continue
        mode = tr.mode or "lines"
        if "lines" not in mode or tr.fill in ("toself", "tonext", "tonexty", "tonextx"):
            continue
        if tr.x is None or tr.y is None:
            continue
        n = len(tr.y)
        if len(tr.x) != n:
            continue
        try:
            yy = np.asarray(tr.y, dtype=float)
        except (TypeError, ValueError):
            continue
        try:
            xx = np.asarray(tr.x, dtype=float)
        except (TypeError, ValueError):
            xx = None
        d = np.diff(xx) if xx is not None and n > 2 else np.zeros(0)
        d = d[np.isfinite(d) & (d > 0)]
        step = float(np.median(d)) if d.size else None
        if getattr(tr.line, "shape", None) in ("hv", "vh", "hvh", "vhv"):
            step = None
        extras = {}
        for attr in ("customdata", "text", "hovertext"):
            v = getattr(tr, attr)
            if v is not None and not isinstance(v, str) and len(v) == n:
                extras[attr] = np.asarray(v)
        x_out, y_out = np.asarray(tr.x), yy
        if n > max_points:
            idx = minmax_indices(yy, max_points)
            if idx is not None:
                x_out, y_out = x_out[idx], yy[idx]
                extras = {k: v[idx] for k, v in extras.items()}
        pos = np.zeros(0, int)
        if step and xx is not None:
            bucket = (float(np.nanmax(xx)) - float(np.nanmin(xx))) / max(1, max_points // 2)
            thr = max(50.0 * step, 4.0 * bucket if n > max_points else 0.0)
            pos = gap_positions(np.asarray(x_out, dtype=float), step=thr, factor=1.0)
        if n <= max_points and len(pos) == 0:
            continue
        keys = list(extras)
        arrs = break_at([x_out, y_out] + [extras[k] for k in keys], pos)
        upd = {"x": arrs[0], "y": arrs[1]}
        upd.update({k: arrs[2 + i] for i, k in enumerate(keys)})
        tr.update(upd)
    return fig


def rank_extremes(t, y, n=10, min_sep_sec=60.0, highest=True):
    """The n highest peaks (or lowest troughs) as DISTINCT events: local extrema"""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    cols = ["rank", "idx", "time_sec", "value"]
    if ok.sum() == 0:
        return pd.DataFrame(columns=cols)
    v = np.where(ok, y if highest else -y, -np.inf)
    if _find_peaks is not None:
        cand = _find_peaks(v)[0]
    else:
        mid = (v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:])
        cand = np.flatnonzero(mid) + 1
    fin = np.flatnonzero(ok)
    cand = np.unique(np.concatenate([cand, [fin[0], fin[-1], int(np.argmax(v))]]))
    cand = cand[np.isfinite(v[cand])]
    order = cand[np.argsort(-v[cand], kind="stable")]
    picked = []
    for i in order:
        if all(abs(t[i] - t[p]) >= min_sep_sec for p in picked):
            picked.append(int(i))
            if len(picked) >= n:
                break
    out = pd.DataFrame({"idx": picked, "time_sec": t[picked], "value": y[picked]})
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def excursion_bounds(t, y, i, baseline, max_half_sec):
    """Time span of the excursion containing sample i: outward from i while the"""
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    sign = 1.0 if y[i] >= baseline else -1.0
    lo_lim = t[i] - max_half_sec
    hi_lim = t[i] + max_half_sec
    j0 = int(np.searchsorted(t, lo_lim, side="left"))
    j1 = int(np.searchsorted(t, hi_lim, side="right"))
    seg = sign * (y[j0:j1] - baseline) > 0
    k = i - j0
    left = seg[:k + 1][::-1]
    stop = np.flatnonzero(~left)
    lo = i - (stop[0] - 1 if stop.size else k)
    right = seg[k:]
    stop = np.flatnonzero(~right)
    hi = i + (stop[0] - 1 if stop.size else right.size - 1)
    lo = max(lo, 0)
    hi = min(hi, len(t) - 1)
    return float(t[lo]), float(t[hi])


def _blank(x, y, spans):
    y = np.array(y, dtype=float, copy=True)
    x = np.asarray(x, dtype=float)
    for lo, hi in spans:
        y[(x >= lo) & (x <= hi)] = np.nan
    return y


def _trace_axes(tr):
    return (tr.xaxis or "x"), (tr.yaxis or "y")


def _line_traces(fig, min_points=20):
    out = []
    for k, tr in enumerate(fig.data):
        if tr.type not in ("scatter", "scattergl") or tr.y is None or tr.x is None:
            continue
        if "lines" not in (tr.mode or "lines") or tr.fill not in (None, "none"):
            continue
        if tr.visible in (False, "legendonly") or len(tr.y) < min_points:
            continue
        try:
            np.asarray(tr.x, dtype=float)
        except (TypeError, ValueError):
            continue
        out.append(k)
    return out


def _peak_controls(fig, key, trace_k, x_unit_sec, clock_start, default_markers, compact=False):
    """UI + figure edits for one trace. Returns (t, y_after_removal, label)."""
    tr = fig.data[trace_k]
    label = tr.name or "signal"
    t = np.asarray(tr.x, dtype=float) * x_unit_sec
    y = np.asarray(tr.y, dtype=float)
    ver_key = f"{key}_pk_ver"
    st.session_state.setdefault(ver_key, 0)

    c = st.columns(2) * 2 if compact else st.columns(4)
    show_ceil = c[0].checkbox("Mark ceiling (highest)", value=default_markers, key=f"{key}_pk_sc")
    show_floor = c[1].checkbox("Mark floor (lowest)", value=default_markers, key=f"{key}_pk_sf")
    n_list = c[2].selectbox("List top", [5, 10, 20], index=0, key=f"{key}_pk_n")
    sep = c[3].number_input("Min. gap between events (s)", 1.0, 36000.0, 60.0, 10.0,
                            key=f"{key}_pk_sep",
                            help="Two extremes closer than this count as one event.")
    c2 = st.columns(2) + [st] if compact else st.columns([1, 1, 2])
    max_half = c2[0].number_input("Removal reaches at most ± (s)", 0.5, 36000.0, 60.0, 5.0,
                                  key=f"{key}_pk_half",
                                  help="A removed event is blanked from where the trace "
                                       "leaves its median to where it returns, but never "
                                       "further than this either side.")
    refit = c2[1].checkbox("Refit y-axis to what's left", value=True, key=f"{key}_pk_refit")
    if c2[2].button("Restore all removed", key=f"{key}_pk_reset"):
        st.session_state[ver_key] += 1
    ver = st.session_state[ver_key]

    hi = rank_extremes(t, y, n_list, sep, highest=True)
    lo = rank_extremes(t, y, n_list, sep, highest=False)

    def _table(df):
        return pd.DataFrame({
            "Remove": False, "#": df["rank"].to_numpy(),
            "Value": df["value"].round(4).to_numpy(),
            "Elapsed": [fmt_hms(v) for v in df["time_sec"]],
            "Clock": [fmt_clock(clock_start, v) for v in df["time_sec"]],
        })

    cfg = {"Remove": st.column_config.CheckboxColumn(
        "Remove", help="Blank this event from the graph; the marker moves to the next one.")}
    e1, e2 = (st.container(), st.container()) if compact else st.columns(2)
    with e1:
        st.markdown(f"**Highest peaks (ceilings)** · {label}")
        ed_hi = st.data_editor(_table(hi), key=f"{key}_pk_hi_{ver}", hide_index=True,
                               disabled=["#", "Value", "Elapsed", "Clock"], column_config=cfg,
                               width="stretch")
    with e2:
        st.markdown(f"**Lowest troughs (floors)** · {label}")
        ed_lo = st.data_editor(_table(lo), key=f"{key}_pk_lo_{ver}", hide_index=True,
                               disabled=["#", "Value", "Elapsed", "Clock"], column_config=cfg,
                               width="stretch")

    finite = y[np.isfinite(y)]
    baseline = float(np.median(finite)) if finite.size else 0.0
    spans = []
    for table, ed in ((hi, ed_hi), (lo, ed_lo)):
        for r, rem in enumerate(ed["Remove"].to_numpy()):
            if rem and r < len(table):
                spans.append(excursion_bounds(t, y, int(table["idx"].iloc[r]), baseline, max_half))
    y2 = _blank(t, y, spans) if spans else y
    if spans:
        tr.update(y=y2)

    ok = np.isfinite(y2) & np.isfinite(t)
    xa, ya = _trace_axes(tr)
    if ok.any():
        i_max = int(np.flatnonzero(ok)[np.argmax(y2[ok])])
        i_min = int(np.flatnonzero(ok)[np.argmin(y2[ok])])
        for show, i, name, col, sym in ((show_ceil, i_max, "Ceiling", _CEIL_COLOR, "triangle-down"),
                                        (show_floor, i_min, "Floor", _FLOOR_COLOR, "triangle-up")):
            if not show:
                continue
            fig.add_trace(go.Scatter(
                x=[t[i] / x_unit_sec], y=[y2[i]], mode="markers+text", xaxis=xa, yaxis=ya,
                marker=dict(size=13, color=col, symbol=sym, line=dict(color="#fff", width=1)),
                text=[f"{name} {y2[i]:.3g}"],
                textposition="middle right", cliponaxis=False,
                textfont=dict(color=col, size=11), name=f"{name} ({label})", showlegend=False,
                hovertemplate=(f"{name}: %{{y:.5g}}<br>{fmt_hms(t[i])}"
                               + (f"<br>{fmt_clock(clock_start, t[i])}" if clock_start is not None else "")
                               + "<extra></extra>"),
            ))
        msg = (f"Current ceiling **{y2[i_max]:.4g}** at {fmt_hms(t[i_max])}"
               + (f" ({fmt_clock(clock_start, t[i_max], date=False)})" if clock_start is not None else "")
               + f" · floor **{y2[i_min]:.4g}** at {fmt_hms(t[i_min])}"
               + (f" ({fmt_clock(clock_start, t[i_min], date=False)})" if clock_start is not None else ""))
        if spans:
            msg += f" · {len(spans)} event(s) removed from the display"
        st.caption(msg)

    m = st.columns(2) * 2 if compact else st.columns(4)
    fl_on = m[0].checkbox("Fix y floor", key=f"{key}_pk_flon")
    fl = m[1].number_input("Floor", value=float(np.nanmin(y2)) if ok.any() else 0.0,
                           format="%.4f", disabled=not fl_on, key=f"{key}_pk_fl_{len(spans)}")
    ce_on = m[2].checkbox("Fix y ceiling", key=f"{key}_pk_ceon")
    ce = m[3].number_input("Ceiling", value=float(np.nanmax(y2)) if ok.any() else 1.0,
                           format="%.4f", disabled=not ce_on, key=f"{key}_pk_ce_{len(spans)}")
    if ok.any() and (fl_on or ce_on or (refit and spans)):
        lo_v, hi_v = float(np.nanmin(y2)), float(np.nanmax(y2))
        pad = 0.06 * (hi_v - lo_v if hi_v > lo_v else max(abs(hi_v), 1.0))
        rng = [fl if fl_on else lo_v - pad, ce if ce_on else hi_v + pad]
        if rng[0] < rng[1]:
            fig.layout["yaxis" + ya[1:]].update(range=rng, autorange=False)
        else:
            st.error("The y ceiling must be above the y floor.")
    st.caption("Display only: removed events and fixed axes change what is drawn, not the "
               "processed data, z-scores or downloads.")
    return t, y2, label


def hover_time_strings(x, clock_start=None, show_recording=True):
    """Two string arrays for x in seconds: wall clock 'h:MM:SS.s AM' and time into"""
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    ms = np.where(ok, np.round(x * 1000.0), 0).astype("int64")
    n = x.size

    def _hms_part(dt64, start, stop):
        s = np.datetime_as_string(dt64, unit="ms")
        if s.dtype.itemsize // 4 != 23:
            return np.array([v[start:stop] for v in s.tolist()], dtype=object)
        return np.ascontiguousarray(s.view("U1").reshape(-1, 23)[:, start:stop]) \
            .view(f"U{stop - start}").ravel()

    clock = np.full(n, "", dtype=object)
    if clock_start is not None:
        c0 = pd.Timestamp(clock_start)
        if c0.tzinfo is not None:
            c0 = c0.tz_localize(None)
        c0 = np.datetime64(c0.to_datetime64(), "ms")
        hms = _hms_part(c0 + ms.astype("timedelta64[ms]"), 11, 21)
        ch = np.ascontiguousarray(np.asarray(hms).astype("U10")).view("U1").reshape(-1, 10)
        hh = ch[:, 0].astype(int) * 10 + ch[:, 1].astype(int)
        h12 = hh % 12
        h12[h12 == 0] = 12
        rest = np.ascontiguousarray(ch[:, 2:]).view("U8").ravel()
        clock = np.char.add(np.char.add(h12.astype(str), rest),
                            np.where(hh < 12, " AM", " PM")).astype(object)
    rec = np.full(n, "", dtype=object)
    if show_recording:
        a = np.abs(ms)
        hours = (a // 3_600_000).astype(str)
        hours = np.char.zfill(hours, 2)
        mmss = _hms_part(np.datetime64(0, "ms") + (a % 3_600_000).astype("timedelta64[ms]"), 14, 21)
        rec = np.char.add(np.char.add(np.where(ms < 0, "-", ""), np.char.add(hours, ":")),
                          mmss.astype(str)).astype(object)
    clock[~ok] = ""
    rec[~ok] = ""
    return clock, rec


def add_time_hover(fig, clock_start=None, show_recording=True):
    """Put the wall-clock time and the time into the recording at the top of"""
    import re
    if clock_start is None and not show_recording:
        return fig
    done = set()
    for tr in fig.data:
        if tr.type not in ("scatter", "scattergl", "bar") or tr.x is None or tr.y is None:
            continue
        if tr.visible in (False, "legendonly"):
            continue
        if tr.type != "bar" and "lines" not in (tr.mode or "lines"):
            continue
        if tr.type != "bar" and tr.fill not in (None, "none"):
            continue
        if tr.type == "bar" and tr.orientation == "h":
            continue
        ax = tr.xaxis or "x"
        if ax in done:
            continue
        try:
            x = np.asarray(tr.x, dtype=float)
        except (TypeError, ValueError):
            continue
        if x.size == 0 or len(tr.y) != x.size:
            continue
        clock, rec = hover_time_strings(x, clock_start, show_recording)
        old = tr.customdata
        cols = [clock, rec]
        shift = 2
        if old is not None and not isinstance(old, str) and len(old) == x.size:
            o = np.asarray(old, dtype=object)
            o = o.reshape(x.size, -1)
            cols += [o[:, j] for j in range(o.shape[1])]
        cd = np.empty((x.size, len(cols)), dtype=object)
        for j, c in enumerate(cols):
            cd[:, j] = c
        head = []
        if clock_start is not None:
            head.append("<b>%{customdata[0]}</b>")
        if show_recording:
            head.append("recording %{customdata[1]}")
        body = tr.hovertemplate
        if body:
            body = re.sub(r"customdata\[(\d+)\]", lambda m: f"customdata[{int(m.group(1)) + shift}]", body)
            body = body.replace("<extra></extra>", "")
        else:
            body = f"{tr.name or 'value'}: %{{y:.4g}}"
        tr.update(customdata=cd, hovertemplate=" · ".join(head) + "<br>" + body + "<extra></extra>")
        done.add(ax)
    if done:
        hide_unified_title(fig)
    return fig


def hide_unified_title(fig):
    """Blank the x value plotly puts on top of a unified hover box (we show our own time)."""
    try:
        fig.update_xaxes(unifiedhovertitle=dict(text=" "))
    except (ValueError, TypeError):
        pass
    return fig


def _streamlit_version():
    try:
        return tuple(int(p) for p in st.__version__.split(".")[:2])
    except (ValueError, AttributeError):
        return (0, 0)


def csv_bytes(df):
    """CSV text for a download: 7 significant digits for signals, full precision for time columns."""
    d = df.copy()
    for c in d.columns:
        col = d[c]
        if col.dtype.kind != "f":
            continue
        name = str(c).lower()
        if name.endswith(("_unix",)) or name == "clock_unix":
            fmt = "%.3f"
        elif name in ("time_sec", "elapsed_sec") or name.endswith(("_sec", "_s")):
            fmt = "%.4f"
        else:
            continue
        v = col.to_numpy(dtype=float)
        txt = np.char.mod(fmt, np.nan_to_num(v, nan=0.0)).astype(object)
        txt[~np.isfinite(v)] = ""
        d[c] = txt
    return d.to_csv(index=False, float_format="%.7g").encode("utf-8")


def download_button(label, data, *args, **kwargs):
    """st.download_button that builds the file only when it is clicked (Streamlit >= 1.52 takes"""
    if callable(data) and _streamlit_version() < (1, 52):
        data = data()
    return st.download_button(label, data=data, *args, **kwargs)


@st.fragment
def chart_block(fig, key, *, max_points=12_000, clock_start=None, x_unit_sec=1.0,
                peaks=False, peak_default_on=False, config=None, ruler=True, compact=False,
                event_counts=None, time_hover=None, pick_key=None, pick_label="🎯 Select by dragging",
                pick_default=False, mark=None):
    """Show one Plotly figure with an optional peaks panel and two-click time"""
    fig = go.Figure(fig)
    st.session_state.setdefault(f"{key}_pts", [])
    _on, _w, _sig, _tr = sm_controls(fig, f"{key}_sm")
    apply_sm(fig, _on, _w, _sig, _tr)

    bar = st.columns(([1, 1] if compact else [1, 1, 3]) if not pick_key else
                     ([1, 1, 1.4] if compact else [1, 1, 1.5, 2]))
    if st.session_state.pop(f"{key}_pick_reset", False):
        st.session_state[f"{key}_pick"] = False
    elif pick_key and pick_default and st.session_state.get(pick_key) is None:
        st.session_state[f"{key}_pick"] = True
    pick_on = bar[2].toggle(pick_label, key=f"{key}_pick",
                            help="Then drag across the graph over the stretch to use (the baseline, or the "
                                 "response window, as chosen above the graph).") if pick_key else False
    ruler_on = bar[0].toggle("📏 Ruler", key=f"{key}_ruler",
                             help="Click two points on the graph to measure the time between them.",
                             disabled=pick_on) \
        if ruler else False
    ruler_on = ruler_on and not pick_on
    mark_on = False
    free = bar[2] if not pick_key and not compact else bar[3] if pick_key and not compact else None
    if mark is not None and clock_start is not None and x_unit_sec == 1.0 and free is not None and not pick_on:
        mark_on = free.toggle("📍 Add event", key=f"{key}_mark",
                              help="Click the graph at the moment something happened (pup in, food in ...). "
                                   "The event is added to 📍 Events and shows on every graph.")
    if mark_on:
        ruler_on = False
        mk = st.columns([1.4, 1.4, 2.2], vertical_alignment="bottom")
        mk_name = mk[0].text_input("Event name", "Event", key=f"{key}_mk_name")
        mk_period = mk[1].checkbox("A period (click start, then end)", key=f"{key}_mk_period")
        mk_first = st.session_state.get(f"{key}_mk_first")
        mk[2].caption(f"Now click the end of **{mk_name}**." if mk_period and mk_first is not None else
                      f"Click the graph where **{mk_name}** {'started' if mk_period else 'happened'}.")
    peaks_on = bar[1].toggle("▲▼ Peaks", value=bool(peak_default_on), key=f"{key}_peaks",
                             help="Highest peaks and lowest troughs; remove them one by one.") \
        if peaks else False

    lines = _line_traces(fig)
    target_t = target_y = None
    target_label = ""
    if peaks_on and lines:
        names = [fig.data[k].name or f"trace {k}" for k in lines]
        pref = next((i for i, nm in enumerate(names)
                     if any(s in nm.lower() for s in ("z", "dff", "df/f"))), 0)
        with st.container(border=True):
            pick = st.selectbox("Trace", range(len(lines)), index=pref,
                                format_func=lambda i: names[i], key=f"{key}_pk_tr") \
                if len(lines) > 1 else 0
            target_t, target_y, target_label = _peak_controls(
                fig, key, lines[pick], x_unit_sec, clock_start, default_markers=True,
                compact=compact)
    elif (ruler_on or mark_on) and lines:
        tr = fig.data[lines[0]]
        target_t = np.asarray(tr.x, float) * x_unit_sec
        target_y = np.asarray(tr.y, float)
        target_label = tr.name or "signal"

    pts = st.session_state[f"{key}_pts"]
    if ruler_on:
        top = st.columns([4, 1])
        top[0].caption("Click a point on the trace, then a second one. A third click "
                       "starts a new measurement. For finer timing, narrow the visual "
                       "crop window so more points are drawn.")
        if top[1].button("Clear", key=f"{key}_clear"):
            st.session_state[f"{key}_pts"] = pts = []
            st.session_state.pop(f"{key}_last", None)
        for i, p in enumerate(pts[:2]):
            _ws_vline(fig, p / x_unit_sec, color=_RULER_COLORS[i], width=2, dash="dash")
        if len(pts) == 2:
            _ws_vline(fig, (min(pts) / x_unit_sec, max(pts) / x_unit_sec), fillcolor="rgba(15,118,110,0.08)")

    lighten_figure(fig, max_points)
    if time_hover and x_unit_sec == 1.0:
        add_time_hover(fig, clock_start, show_recording="recording" in str(time_hover))
    cfg = dict(config or _CONFIG)
    if pick_on:
        st.caption("Drag across the graph over the stretch you want to use.")
        fig.update_layout(dragmode="select", selectdirection="h")
        ev = st.plotly_chart(fig, width="stretch", config=cfg, key=f"{key}_pickchart",
                             on_select="rerun", selection_mode=("box",))
        try:
            sel = ev.selection if hasattr(ev, "selection") else ev.get("selection", {})
            boxes = sel.get("box", []) if isinstance(sel, dict) else getattr(sel, "box", [])
            box = boxes[0].get("x") if boxes else None
        except Exception:
            box = None
        if box and len(box) == 2:
            lo, hi = sorted(float(v) * x_unit_sec for v in box)
            fp = (round(lo, 3), round(hi, 3))
            if fp != st.session_state.get(f"{key}_picklast") and hi > lo:
                st.session_state[f"{key}_picklast"] = fp
                st.session_state[pick_key] = fp
                st.rerun()
        return
    if mark_on and mk_period and mk_first is not None:
        _ws_vline(fig, mk_first, color="#dc2626", width=2, dash="dash")
    if ruler_on or mark_on:
        for k in _line_traces(fig, min_points=2):
            fig.data[k].update(mode="lines+markers", marker=dict(size=6, opacity=0),
                               selected=dict(marker=dict(opacity=0)),
                               unselected=dict(marker=dict(opacity=0)))
        fig.update_layout(clickmode="event+select", dragmode="pan")
        ev = st.plotly_chart(fig, width="stretch", config=cfg, key=f"{key}_chart",
                             on_select="rerun", selection_mode="points")
        sel = getattr(getattr(ev, "selection", None), "points", None) or \
            (ev.get("selection", {}).get("points", []) if isinstance(ev, dict) else [])
        if sel:
            p0 = sel[0]
            fp = (p0.get("curve_number"), p0.get("point_index"), p0.get("x"))
            if fp != st.session_state.get(f"{key}_last"):
                st.session_state[f"{key}_last"] = fp
                try:
                    xv = float(p0["x"]) * x_unit_sec
                except (KeyError, TypeError, ValueError):
                    xv = None
                if xv is not None and np.isfinite(xv) and mark_on:
                    import events as evx
                    if mk_period and mk_first is None:
                        st.session_state[f"{key}_mk_first"] = xv
                        st.rerun()
                    a_, b_ = (sorted((mk_first, xv)) if mk_period else (xv, None))
                    st.session_state.pop(f"{key}_mk_first", None)
                    evx.add(mk_name, evx.clock_text(mark, clock_start, a_),
                            evx.clock_text(mark, clock_start, b_) if b_ is not None and b_ > a_ else "", str(mark))
                    st.toast(f"📍 {mk_name} added at {fmt_clock(clock_start, a_, date=False)}")
                    st.rerun()
                elif xv is not None and np.isfinite(xv):
                    st.session_state[f"{key}_pts"] = [xv] if len(pts) >= 2 else pts + [xv]
                    st.rerun(scope="fragment")
        if mark_on:
            return
        _ruler_readout(pts, clock_start, target_t, target_y, target_label, event_counts)
    else:
        st.plotly_chart(fig, width="stretch", config=cfg, key=f"{key}_chart")


def _ruler_readout(pts, clock_start, t, y, label, event_counts=None):
    if not pts:
        return
    if len(pts) == 1:
        st.info(f"First point: **{fmt_hms(pts[0])}**"
                + (f" ({fmt_clock(clock_start, pts[0])})" if clock_start is not None else "")
                + ". Click a second point.")
        return
    a, b = sorted(pts[:2])
    d = b - a

    def _pt(v):
        return f"**{fmt_hms(v)}**" + (f" (clock {fmt_clock(clock_start, v, date=False)})"
                                      if clock_start is not None else "")
    st.markdown(f"📏 Point 1 {_pt(a)} → Point 2 {_pt(b)}  \n"
                f"**Time between: {fmt_hms(d)}**")
    extra = f"Δt = {d:,.2f} s = {d / 60:,.3f} min = {d / 3600:,.4f} h"
    if t is not None and y is not None:
        m = (t >= a) & (t <= b) & np.isfinite(y)
        if m.any():
            extra += (f" · {label} between the points: mean {np.mean(y[m]):.4g}, "
                      f"min {np.min(y[m]):.4g}, max {np.max(y[m]):.4g} ({int(m.sum())} samples)")
    for lab, times, grams in (event_counts or []):
        tt = np.asarray(times, float)
        k = int(((tt >= a) & (tt <= b)).sum())
        st.markdown(f"**{lab.capitalize()} between the points: {k}**"
                    + (f" ({k * grams:.2f} g)" if grams else "")
                    + (f" · {k / (d / 3600):.1f} per hour" if d > 0 else ""))
    st.caption(extra)


def panel_types(df, roi):
    """Graph types available for a processed DataFrame -> (column, unit, is_peak_type)."""
    c = df.columns
    out = {}

    def first(*names):
        return next((n for n in names if n in c), None)

    dff = first(f"{roi}_dFF_percent")
    if dff:
        out["dF/F (%)"] = (dff, "%", True)
    elif first(f"{roi}_dFF"):
        out["dF/F (ratio)"] = (f"{roi}_dFF", "", True)
    if first(f"{roi}_z_dFF"):
        out["z-score (dF/F)"] = (f"{roi}_z_dFF", "z", True)
        out["z-score, running mean"] = (f"{roi}_z_dFF", "z", True)
    for label, cand, unit in (("ΔF (465 − fitted 405)", (f"{roi}_deltaF",), "V"),
                              ("465 raw", (f"{roi}_sig_raw",), "V"),
                              ("405 raw", (f"{roi}_uv_raw",), "V"),
                              ("465 filtered", (f"{roi}_sig_filt", f"{roi}_sig_filt_10Hz_lowpass"), "V"),
                              ("405 fitted to 465", (f"{roi}_uv_fit",), "V"),
                              ("F0 baseline", (f"{roi}_F0_0p001Hz",), "V")):
        col = first(*cand)
        if col:
            out[label] = (col, unit, False)
    return out


def _panel_series(df, roi, kind, smooth_sec):
    col, unit, is_peak = panel_types(df, roi)[kind]
    t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    if kind == "dF/F (%)" and col.endswith("_dFF"):
        y = y * 100.0
    if kind == "z-score, running mean":
        s = pd.Series(y, index=pd.to_timedelta(t - np.nanmin(t), unit="s"))
        y = s.rolling(pd.Timedelta(seconds=max(1.0, smooth_sec)), center=True,
                      min_periods=1).mean().to_numpy(float)
    return t, y, unit, is_peak


RAW_BOTH = "Raw 465 + 405"
WS_LAYOUTS = ("Side by side", "Top / bottom", "Grid 2×2")
RAW_FULL_SCALE = (0.0, 3.3)


def _ws_grid(layout, n):
    """(rows, cols, [(row, col) for each panel]) for a workspace layout."""
    if layout == "Top / bottom":
        return n, 1, [(i + 1, 1) for i in range(n)]
    if layout == "Grid 2×2" and n > 2:
        return 2, 2, [(i // 2 + 1, i % 2 + 1) for i in range(n)]
    return 1, n, [(1, i + 1) for i in range(n)]


def _ws_vline(fig, x, fillcolor=None, **line):
    """A vertical line at x (or a band when x is (start, end) seconds and fillcolor is given) in every
    subplot; add_vline alone draws only in the first one."""
    axes = [k for k in fig.layout if k.startswith("xaxis")] or ["xaxis"]
    for ax in axes:
        anchor = getattr(fig.layout[ax], "anchor", None) or "y"
        ref = dict(xref=ax.replace("axis", ""), yref=f"{anchor} domain", y0=0, y1=1)
        if fillcolor:
            fig.add_shape(type="rect", x0=x[0], x1=x[1], fillcolor=fillcolor, line_width=0,
                          layer="below", **ref)
        else:
            fig.add_shape(type="line", x0=x, x1=x, line=line, **ref)


def render_workspace(results, roi, prepare_df, colors=None, max_points=12_000,
                     height=430, config=None):
    """2-4 graphs in one linked figure: side by side, top / bottom or a 2 x 2 grid."""
    if not results:
        st.info("Run an analysis first.")
        return
    colors = colors or {}
    names = [str(r["name"]) for r in results]
    starts = {i: clock_start_of(r["df"], r.get("settings")) for i, r in enumerate(results)}
    has_clock = all(v is not None for v in starts.values())

    c = st.columns([0.9, 1.6, 1.2, 1.2, 1.3])
    n = int(c[0].segmented_control("Graphs", [2, 3, 4], default=2, key="ws_n2") or 2)
    layout = c[1].segmented_control(
        "Layout", list(WS_LAYOUTS), default=WS_LAYOUTS[0], key="ws_layout",
        help="Side by side: graphs in one row. Top / bottom: stacked, sharing one time axis along the "
             "bottom, so each graph is as wide as the screen. Grid 2×2: two rows of two.") or WS_LAYOUTS[0]
    raw_scale = c[2].segmented_control(
        "Raw y-axis", ["Full 0–3.3 V", "Fit to data"], default="Full 0–3.3 V", key="ws_rawscale",
        help="For the raw graphs. Full 0–3.3 V shows the whole range of the pyPhotometry input, so you see "
             "where 465 and 405 sit and how close they come to the limits. Fit to data zooms in on the "
             "traces.") or "Full 0–3.3 V"
    axis = c[3].segmented_control(
        "Time axis", ["Elapsed", "Clock time"] if has_clock else ["Elapsed"], default="Elapsed",
        key="ws_axis2", help="Clock time lines recordings up by time of day; elapsed by time since each "
                             "recording started.") or "Elapsed"
    import signal_check as _sc
    _dur = max(float(pd.to_numeric(r["df"]["time_sec"], errors="coerce").max()
                     - pd.to_numeric(r["df"]["time_sec"], errors="coerce").min()) for r in results)
    _on, _w, _why = _sc.recommend_smoothing(_dur)
    smooth_min = c[4].number_input("Running-mean window (min)", 0.05, 240.0, float(round(_w / 60.0, 2)), 0.5,
                                   key=f"ws_smooth_{_w:g}",
                                   help="Used by the 'running mean' graph type. Recommended for these "
                                        "recordings: " + _why + " " + _sc.SMOOTHING_HELP)

    o = st.columns([1.1, 1.3, 2.6])
    link = o[0].checkbox("Zoom and pan together", value=True, key="ws_link",
                         help="Zooming or dragging one graph moves the others to the same time.")
    match_y = o[1].checkbox("Same y-scale for the same graph type", value=True, key="ws_matchy")

    if axis == "Clock time":
        ref = min(starts.values())
        offs = {i: (starts[i] - ref).total_seconds() for i in starts}
    else:
        ref, offs = None, {i: 0.0 for i in starts}
    t_lo = min(offs[i] + float(pd.to_numeric(r["df"]["time_sec"], errors="coerce").min())
               for i, r in enumerate(results))
    t_hi = max(offs[i] + float(pd.to_numeric(r["df"]["time_sec"], errors="coerce").max())
               for i, r in enumerate(results))
    win = None
    if t_hi > t_lo:
        if axis == "Clock time":
            lo_dt = (ref + pd.Timedelta(seconds=t_lo)).floor("s").to_pydatetime()
            hi_dt = (ref + pd.Timedelta(seconds=t_hi)).ceil("s").to_pydatetime()
            if hi_dt > lo_dt:
                w = o[2].slider("Time window (clock)", min_value=lo_dt, max_value=hi_dt, value=(lo_dt, hi_dt),
                                format="MM-DD HH:mm", key="ws_win_clock")
                win = ((pd.Timestamp(w[0]) - ref).total_seconds(), (pd.Timestamp(w[1]) - ref).total_seconds())
        else:
            top = float(np.ceil(t_hi / 36.0) / 100)
            w = o[2].slider("Time window (elapsed hours)", 0.0, top, (0.0, top), 0.01, key="ws_win_el")
            win = (w[0] * 3600.0, w[1] * 3600.0)

    picks = st.columns(n, gap="small") if n <= 4 else st.columns(4)
    prepared, choices = {}, []
    for p in range(n):
        with picks[p]:
            with st.container(border=True):
                ci = st.columns([1.4, 1])
                rec = ci[0].selectbox(f"Graph {p + 1}", range(len(names)),
                                      index=p % len(names) if len(names) > 1 else 0,
                                      format_func=lambda i: names[i], key=f"ws_rec_{p}")
                if rec not in prepared:
                    prepared[rec] = prepare_df(results[rec]["df"])
                df = prepared[rec]
                kinds = list(panel_types(df, roi))
                if f"{roi}_sig_raw" in df.columns and f"{roi}_uv_raw" in df.columns:
                    kinds.insert(0, RAW_BOTH)
                if not kinds:
                    st.warning(f"No photometry columns for ROI '{roi}'.")
                    continue
                default = ("dF/F (%)" if p % 2 == 0 else "z-score (dF/F)") if len(names) == 1 else \
                    ("dF/F (%)" if "dF/F (%)" in kinds else kinds[0])
                kind = ci[1].selectbox("Graph", kinds, index=kinds.index(default) if default in kinds else 0,
                                       key=f"ws_kind_{p}")
        if kind == RAW_BOTH:
            t, y, unit, _ = _panel_series(df, roi, "465 raw", 0.0)
            _, y2, _, _ = _panel_series(df, roi, "405 raw", 0.0)
            series = [("465 raw", y, colors.get("sig_raw", "#0072B2")),
                      ("405 raw", y2, colors.get("uv_raw", "#009E73"))]
        else:
            t, y, unit, _ = _panel_series(df, roi, kind, smooth_min * 60.0)
            series = [(kind, y, colors.get("dff" if "dF/F" in kind else "z_smooth" if "z" in kind
                                           else "sig_raw", "#0072B2"))]
        t = t + offs[rec]
        if win is not None:
            keep = (t >= win[0]) & (t <= win[1])
            t = t[keep]
            series = [(nm, yy[keep], col) for nm, yy, col in series]
        choices.append(dict(rec=rec, kind=kind, t=t, series=series, unit=unit))

    if not choices:
        return
    rows, cols, cells = _ws_grid(layout, len(choices))
    titles = [f"<b>{names[ch['rec']]}</b> · {ch['kind']}" for ch in choices]
    stacked = layout == "Top / bottom"
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles,
                        shared_xaxes="all" if link else False,
                        horizontal_spacing=0.06 if cols > 1 else 0.02,
                        vertical_spacing=(0.045 if link else 0.09) if stacked else 0.12)

    def _ylabel(ch):
        if ch["kind"] == RAW_BOTH:
            return "Raw (V)"
        return ch["kind"] + (f" ({ch['unit']})" if ch["unit"] and ch["unit"] not in ch["kind"] else "")

    yr = {}
    for ch in choices:
        for _, yy, _ in ch["series"]:
            if yy.size and np.isfinite(yy).any():
                lo, hi = float(np.nanmin(yy)), float(np.nanmax(yy))
                a, b = yr.get(ch["kind"], (lo, hi))
                yr[ch["kind"]] = (min(a, lo), max(b, hi))

    legend_done = set()
    for p, (ch, (r, cc)) in enumerate(zip(choices, cells)):
        for nm, yy, col in ch["series"]:
            two = len(ch["series"]) > 1
            fig.add_trace(go.Scattergl(
                x=ch["t"], y=yy, mode="lines", line=dict(color=col, width=1.1),
                name=f"Graph {p + 1} · {names[ch['rec']]} · {nm}", legendgroup=nm, showlegend=False,
                hovertemplate=f"{nm}: %{{y:.4g}}<extra>{p + 1}</extra>"), row=r, col=cc)
            if two and nm not in legend_done:
                legend_done.add(nm)
                fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=nm, legendgroup=nm,
                                         line=dict(color=col, width=2), hoverinfo="skip"), row=r, col=cc)
        fig.update_yaxes(title_text=_ylabel(ch), showgrid=True, gridcolor="#e5e7eb", zeroline=False,
                         row=r, col=cc)
        if ch["kind"] == RAW_BOTH and raw_scale.startswith("Full"):
            fig.update_yaxes(range=list(RAW_FULL_SCALE), dtick=0.5, row=r, col=cc)
        elif match_y and ch["kind"] in yr:
            lo, hi = yr[ch["kind"]]
            pad = 0.05 * (hi - lo if hi > lo else 1.0)
            fig.update_yaxes(range=[lo - pad, hi + pad], row=r, col=cc)

    import events as evx
    for ch, (r, cc) in zip(choices, cells):
        if not ch["t"].size:
            continue
        lo_, hi_ = float(np.nanmin(ch["t"])), float(np.nanmax(ch["t"]))
        for e in evx.for_recording(names[ch["rec"]], starts[ch["rec"]]):
            x, xe = e["start_sec"] + offs[ch["rec"]], e["end_sec"]
            xe = xe + offs[ch["rec"]] if xe is not None else None
            if x > hi_ or (xe if xe is not None else x) < lo_:
                continue
            col = e["color"]
            if xe is not None and xe > x:
                fig.add_vrect(x0=max(x, lo_), x1=min(xe, hi_), fillcolor=col, opacity=0.14, line_width=0,
                              layer="below", row=r, col=cc)
            if x >= lo_:
                fig.add_vline(x=x, line=dict(color=col, width=1.4, dash="dot"), row=r, col=cc)
            fig.add_annotation(x=max(x, lo_), y=1.0, yref="y domain", xanchor="left", yanchor="top",
                               text=f"<b>{e['name']}</b>", showarrow=False, font=dict(color=col, size=10),
                               bgcolor="rgba(255,255,255,0.8)", row=r, col=cc)

    xs = [ch["t"] for ch in choices if ch["t"].size]
    if not xs:
        st.warning("No data in this time window.")
        return
    # Fit the time axis to the recordings actually shown (the window slider spans every loaded recording).
    x0 = min(float(np.nanmin(x)) for x in xs)
    x1 = max(float(np.nanmax(x)) for x in xs)
    if win:
        x0, x1 = max(x0, win[0]), min(x1, win[1])
    vals, labels = time_ticks(x0, x1, ref)
    x_title = "Clock time" if ref is not None else "Elapsed (h:m:s)"
    for p, (r, cc) in enumerate(cells):
        bottom = r == rows or (r == rows - 1 and p + cols >= len(cells))
        show_lbl = bottom or not (link and (stacked or rows > 1))
        fig.update_xaxes(tickvals=vals, ticktext=labels, showgrid=True, gridcolor="#e5e7eb",
                         showticklabels=show_lbl, title_text=x_title if show_lbl else None, row=r, col=cc)
        if link:
            fig.update_xaxes(range=[x0, x1], row=r, col=cc)
    for a in fig.layout.annotations:
        a.update(font=dict(size=13))
    per = int(height * (0.72 if stacked else 1.0))
    fig_h = per * rows + (60 if rows == 1 else 40)
    fig.update_layout(height=fig_h + (24 if legend_done else 0),
                      margin=dict(l=60, r=15, t=56 + (24 if legend_done else 0), b=50),
                      template="plotly_white", hovermode="x unified", dragmode="zoom", showlegend=bool(legend_done),
                      legend=dict(orientation="h", x=0, xanchor="left", y=1, yanchor="top", yref="container"))
    chart_block(fig, key=f"ws_fig_{layout}_{len(choices)}", max_points=max_points,
                clock_start=ref, peaks=True, peak_default_on=False, config=config)
