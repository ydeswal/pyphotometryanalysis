import streamlit as st
from pathlib import Path
import tempfile
import subprocess
import sys
import zipfile

LIB = Path(__file__).resolve().parent / "lib"
if str(LIB) in sys.path:
    sys.path.remove(str(LIB))
sys.path.insert(0, str(LIB))
_PP_MODULES = ("photometry_core", "lickometer", "theme", "graph_tools", "fed3", "interpret", "signal_check", "plexon",
               "intake", "baseline", "fed_view", "group_analysis", "longitudinal", "group_view", "baseline_view",
               "graph_help", "recording_tools", "ask_claude", "ana", "session_io", "crop", "updater", "fluctuation", "fluct_view",
               "timeparse")
for _n in _PP_MODULES:
    _m = sys.modules.get(_n)
    _f = getattr(_m, "__file__", None) if _m is not None else None
    if _m is not None and (not _f or Path(_f).resolve().parent != LIB):
        del sys.modules[_n]

_PP_PRELOADED = {n for n in _PP_MODULES if n in sys.modules}
import session_io
import crop
import updater
session_io.install()
import io
import json
import re

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import photometry_core as pc
import lickometer as lk

LICKOMETER_REQUIRED = "2.0"


def _lickometer_status():
    """Returns (ok, message). Message is None when the module is current."""
    have = getattr(lk, "__version__", None)
    missing = [n for n in ("load_licks_csv", "plot_licks", "plot_licks_with_signal")
               if not hasattr(lk, n)]
    if have is None or missing:
        return False, (
            "**`lickometer.py` on the server is out of date.**\n\n"
            "`app.py` has been updated but `lickometer.py` has not, so the "
            "lick-reading functions it calls "
            f"({', '.join('`' + m + '`' for m in missing) or '`load_licks_csv`'}) "
            "do not exist yet.\n\n"
            "Upload the new **`lickometer.py`** to the repository alongside "
            "`app.py` and let the app redeploy. Both files change together. "
            "If you committed it already, check that no old `lickometer.pyc` or "
            "`__pycache__/` folder was committed on top of it."
        )
    if tuple(int(x) for x in str(have).split(".")[:2]) < \
            tuple(int(x) for x in LICKOMETER_REQUIRED.split(".")[:2]):
        return False, (
            f"**`lickometer.py` is version {have}, but this `app.py` needs "
            f"{LICKOMETER_REQUIRED} or newer.** Upload the matching "
            "`lickometer.py` and let the app redeploy."
        )
    return True, None
import theme as th
import graph_tools as gt
import timeparse as tp
import fed3
import fed_view
import ask_claude
import group_view
import signal_check as sc
import plexon
import intake
import baseline_view
import linear_maze
import maze_view
from version import APP_VERSION
import graph_help
import recording_tools


def _reload_changed_modules():
    """Keep this app's own modules in step with the files on disk."""
    import importlib
    import os
    order = ("timeparse", "photometry_core", "lickometer", "theme", "graph_tools", "fed3", "interpret", "signal_check", "plexon",
             "intake", "baseline", "fed_view", "group_analysis", "longitudinal", "group_view", "baseline_view", "graph_help",
             "recording_tools", "ask_claude", "session_io", "crop", "updater", "fluctuation", "fluct_view",
             "linear_maze", "maze_view", "maze_analysis", "version")
    stamps = sys.__dict__.setdefault("_pp_module_mtimes", {})
    changed = False
    for name in order:
        mod = sys.modules.get(name)
        f = getattr(mod, "__file__", None) if mod is not None else None
        if not f:
            continue
        try:
            mt = os.path.getmtime(f)
        except OSError:
            continue
        stale = (name in stamps and stamps[name] != mt) or (name not in stamps and name in _PP_PRELOADED)
        if changed or stale:
            try:
                importlib.reload(mod)
                changed = True
            except Exception:
                continue
        stamps[name] = mt


_reload_changed_modules()
session_io.install()


st.set_page_config(
    page_title="Photometry Analysis",
    layout="wide",
    initial_sidebar_state="collapsed",
)

th.inject_theme()

th.page_header(
    "Fiber Photometry Analysis",
    "pyPhotometry .ppd / .csv  \u00b7  motion correction, dF/F, z-score, feeding and licking on one clock",
    mark="FP",
)


LOWPASS_HZ = pc.DEFAULTS["lowpass_hz"]
FILTER_ORDER = pc.DEFAULTS["filter_order"]
REGRESSION_WINDOW_SEC = 60.0
BASELINE_PERCENTILE = pc.DEFAULTS["f0_percentile"]
EXPORT_HZ_DEFAULT = 1.0

PLOTLY_CONFIG = {
    "scrollZoom": False,
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

DEFAULT_GRAPH_COLORS = dict(th.TRACE_COLORS)


def graph_color(name):
    """Return user-selected graph color, or a sensible default."""
    return st.session_state.get(f"color_{name}", DEFAULT_GRAPH_COLORS.get(name, "#111111"))


def seconds_to_hms(seconds):
    seconds = int(round(float(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_hms_to_seconds(value, default_seconds=0.0, label="time"):
    """Parse HH:MM:SS, MM:SS, or SS into seconds."""
    if value is None:
        return float(default_seconds), None
    raw = str(value).strip()
    if raw == "":
        return float(default_seconds), None

    try:
        parts = raw.split(":")
        if len(parts) == 3:
            h, m, s = parts
            total = int(h) * 3600 + int(m) * 60 + float(s)
        elif len(parts) == 2:
            m, s = parts
            total = int(m) * 60 + float(s)
        elif len(parts) == 1:
            total = float(parts[0])
        else:
            raise ValueError
        if total < 0:
            raise ValueError
        return float(total), None
    except Exception:
        return float(default_seconds), f"Invalid {label}: '{raw}'. Use HH:MM:SS, MM:SS, or seconds."


def seconds_to_hours_for_json(seconds):
    return float(seconds) / 3600.0


def time_label_from_seconds(seconds):
    return seconds_to_hms(seconds)


def time_axis_unit(span_sec):
    """Pick seconds, minutes or hours so a 3-minute file is not drawn on an hour axis."""
    if span_sec <= 3 * 60:
        return "seconds", 1.0
    if span_sec <= 3 * 3600:
        return "minutes", 60.0
    return "hours", 3600.0


def make_time_ticks(min_sec, max_sec, n=None):
    """Clean tick positions (in seconds, the internal x unit) and labels in the"""
    min_sec = float(min_sec) if np.isfinite(min_sec) else 0.0
    max_sec = float(max_sec) if np.isfinite(max_sec) else min_sec + 1.0
    if max_sec <= min_sec:
        max_sec = min_sec + 1.0
    unit, scale = time_axis_unit(max_sec - min_sec)
    span_u = (max_sec - min_sec) / scale
    raw_step = span_u / 8.0
    mag = 10 ** np.floor(np.log10(raw_step)) if raw_step > 0 else 1.0
    nice = [1, 2, 2.5, 5, 10]
    if unit == "hours":
        nice = [1, 2, 3, 4, 6, 12, 24]
        mag = 1.0 if raw_step >= 1 else mag
    step_u = next((m * mag for m in nice if m * mag >= raw_step), nice[-1] * mag)
    start_u = np.floor(min_sec / scale / step_u) * step_u
    ticks_u = np.arange(start_u, max_sec / scale + step_u * 0.5, step_u)
    ticks = (ticks_u * scale).tolist()
    labels = [f"{v:g}" for v in np.round(ticks_u, 6)]
    return ticks, labels


def apply_hms_xaxis(fig, df, rows=None):
    """Time axis following the sidebar's "Time labels" choice: clock time and/or time into the"""
    if "time_sec" not in df.columns or df.empty:
        return fig
    min_sec = float(np.nanmin(df["time_sec"]))
    max_sec = float(np.nanmax(df["time_sec"]))
    cs = gt.clock_start_of(df)
    if cs is not None and gt.TIME_LABELS != "Recording time":
        tickvals, ticktext = gt.axis_ticks(min_sec, max_sec, cs)
        title = gt.axis_title_for(cs)
        tickvals = list(tickvals) if tickvals is not None else []
    else:
        tickvals, ticktext = make_time_ticks(min_sec, max_sec)
        unit, _ = time_axis_unit(max_sec - min_sec)
        title = f"Time into recording ({unit})"

    if rows is None:
        fig.update_xaxes(title_text=title, tickmode="array", tickvals=tickvals,
                         ticktext=ticktext, tickangle=0, automargin=True)
    else:
        bottom_row = max(rows)
        for row in rows:
            show_labels = row == bottom_row
            fig.update_xaxes(
                title_text=title if show_labels else "",
                tickmode="array", tickvals=tickvals, ticktext=ticktext,
                showticklabels=show_labels, tickangle=0, automargin=True,
                row=row, col=1,
            )
    return fig


def get_start_end_seconds(item):
    """Read visual annotation intervals, supporting old *_hr keys and new *_sec keys."""
    if "start_sec" in item:
        start = float(item.get("start_sec", 0.0))
    else:
        start = float(item.get("start_hr", 0.0)) * 3600.0

    if "end_sec" in item and item.get("end_sec") is not None:
        end = float(item.get("end_sec"))
    elif item.get("end_hr") is not None:
        end = float(item.get("end_hr")) * 3600.0
    else:
        end = None
    return start, end


def safe_name(name):
    return (
        str(name).replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace("(", "")
        .replace(")", "")
    )


def find_time_column(df):
    candidates = ["time_sec", "elapsed_seconds", "time_seconds", "time_s", "Time(s)", "Time", "time"]
    for c in candidates:
        if c in df.columns:
            return c
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric:
        raise ValueError("Could not find a numeric time column in this CSV.")
    return numeric[0]


def standardize_time(df):
    df = df.copy()
    time_col = find_time_column(df)
    if time_col != "time_sec":
        df["time_sec"] = pd.to_numeric(df[time_col], errors="coerce")
    else:
        df["time_sec"] = pd.to_numeric(df["time_sec"], errors="coerce")

    df = df.dropna(subset=["time_sec"]).sort_values("time_sec").reset_index(drop=True)

    time_col_lower = str(time_col).lower()
    time_values = df["time_sec"].to_numpy(dtype=float)
    diffs = np.diff(time_values)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    median_step = float(np.nanmedian(diffs)) if diffs.size else np.nan

    looks_like_ms_name = any(token in time_col_lower for token in ["time_ms", "ms", "msec", "millisecond"])
    looks_like_ms_values = (
        np.isfinite(median_step)
        and median_step > 1.0
        and float(np.nanmax(time_values)) > 1_000_000
    )

    if looks_like_ms_name or looks_like_ms_values:
        df["time_sec"] = df["time_sec"] / 1000.0

    df["elapsed_hours"] = df["time_sec"] / 3600.0
    df["elapsed_hhmmss"] = [seconds_to_hms(x) for x in df["time_sec"]]
    return df


def lowpass(values, fs):
    nyquist = fs / 2.0
    if LOWPASS_HZ >= nyquist:
        return values.copy()
    sos = butter(FILTER_ORDER, LOWPASS_HZ, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, values)


def estimate_fs(time_sec):
    diffs = np.diff(time_sec)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        return EXPORT_HZ_DEFAULT
    return float(1.0 / np.median(diffs))


def rolling_filtered_to_raw_fit(uv_raw, sig_raw, uv_filt, sig_filt, fs):
    window = max(int(round(REGRESSION_WINDOW_SEC * fs)), 5)
    minp = max(3, window // 5)

    x = pd.Series(uv_filt)
    y = pd.Series(sig_filt)
    xy = pd.Series(uv_filt * sig_filt)
    x2 = pd.Series(uv_filt * uv_filt)

    mx = x.rolling(window, center=True, min_periods=minp).mean()
    my = y.rolling(window, center=True, min_periods=minp).mean()
    mxy = xy.rolling(window, center=True, min_periods=minp).mean()
    mx2 = x2.rolling(window, center=True, min_periods=minp).mean()

    cov = mxy - mx * my
    var = mx2 - mx * mx

    slope = (cov / var.replace(0, np.nan)).bfill().ffill().to_numpy()
    intercept = (my - slope * mx).bfill().ffill().to_numpy()

    if np.isnan(slope).any() or np.isnan(intercept).any():
        good = np.isfinite(uv_filt) & np.isfinite(sig_filt)
        global_slope, global_intercept = np.polyfit(uv_filt[good], sig_filt[good], 1)
        slope = np.where(np.isfinite(slope), slope, global_slope)
        intercept = np.where(np.isfinite(intercept), intercept, global_intercept)

    uv_fit = slope * uv_raw + intercept
    delta_f = sig_raw - uv_fit
    return uv_fit, delta_f


def find_raw_channel_columns(df, roi):
    columns = list(df.columns)
    pairs = [
        (f"{roi}_uv_raw", f"{roi}_sig_raw"),
        (f"{roi}_iso", f"{roi}_sig"),
        (f"{roi}_405", f"{roi}_465"),
        ("BLA_uv_raw", "BLA_sig_raw"),
        ("BLA_iso", "BLA_sig"),
        ("405_dark_subtracted_volts", "465_dark_subtracted_volts"),
        ("isosbestic_405_dark_subtracted_volts", "signal_465_dark_subtracted_volts"),
        ("405", "465"),
    ]
    for uv_col, sig_col in pairs:
        if uv_col in columns and sig_col in columns:
            return uv_col, sig_col

    uv_like = [c for c in columns if ("405" in c.lower() or "iso" in c.lower() or "uv" in c.lower())]
    sig_like = [c for c in columns if ("465" in c.lower() or "sig" in c.lower() or "gcamp" in c.lower())]
    numeric_cols = set(df.select_dtypes(include=[np.number]).columns)
    uv_like = [c for c in uv_like if c in numeric_cols]
    sig_like = [c for c in sig_like if c in numeric_cols]
    if uv_like and sig_like:
        return uv_like[0], sig_like[0]
    return None, None


def dff_percent_column(df, roi):
    """Name of the dF/F0 column in PERCENT."""
    pc_col = f"{roi}_dFF_percent"
    if pc_col not in df.columns and f"{roi}_dFF" in df.columns:
        df[pc_col] = 100.0 * pd.to_numeric(df[f"{roi}_dFF"], errors="coerce")
    return pc_col


def filtered_signal_column(df, roi):
    """The 465 trace the 405 was actually fitted to (filtered), falling back to raw."""
    for c in (f"{roi}_sig_filt", f"{roi}_sig_filt_10Hz_lowpass", f"{roi}_sig_raw"):
        if c in df.columns:
            return c
    return None


ROI_FALLBACK = "ROI"


def detect_roi(df, wanted):
    """The ROI prefix a processed table really uses ('BLA_dFF' -> 'BLA'); `wanted` if present."""
    cols = list(getattr(df, "columns", []))
    if any(str(c).startswith(f"{wanted}_") for c in cols):
        return wanted
    for suffix in ("_sig_raw", "_dFF", "_z_dFF", "_uv_raw"):
        hit = next((str(c)[: -len(suffix)] for c in cols if str(c).endswith(suffix)
                    and not str(c).endswith("_z" + suffix)), None)
        if hit:
            return hit
    return wanted


def processed_columns_exist(df, roi):
    candidates = [f"{roi}_deltaF", f"{roi}_dFF", f"{roi}_z_dFF", f"{roi}_dff", f"{roi}_z_dff"]
    return any(c in df.columns for c in candidates)


def normalize_processed_column_names(df, roi):
    df = df.copy()
    if f"{roi}_dFF" not in df.columns and f"{roi}_dff" in df.columns:
        df[f"{roi}_dFF"] = df[f"{roi}_dff"]
    if f"{roi}_z_dFF" not in df.columns and f"{roi}_z_dff" in df.columns:
        df[f"{roi}_z_dFF"] = df[f"{roi}_z_dff"]
    if f"{roi}_dFF" in df.columns and f"{roi}_z_dFF" not in df.columns:
        y = pd.to_numeric(df[f"{roi}_dFF"], errors="coerce")
        sd = y.std(ddof=1)
        df[f"{roi}_z_dFF"] = (y - y.mean()) / sd if sd and np.isfinite(sd) else np.nan
    dff_percent_column(df, roi)
    return df


def process_raw_csv_dataframe(df, roi, settings=None):
    """Process a raw two-channel CSV through the shared, validated pipeline."""
    df = standardize_time(df)
    uv_col, sig_col = find_raw_channel_columns(df, roi)
    if uv_col is None or sig_col is None:
        raise ValueError(
            "Could not identify raw 405/isosbestic and 465/signal columns. "
            "Use columns like time_sec,BLA_iso,BLA_sig or time_sec,BLA_uv_raw,BLA_sig_raw."
        )

    uv_raw = pd.to_numeric(df[uv_col], errors="coerce").to_numpy(dtype=float)
    sig_raw = pd.to_numeric(df[sig_col], errors="coerce").to_numpy(dtype=float)

    good = np.asarray(np.isfinite(df["time_sec"]) & np.isfinite(uv_raw) & np.isfinite(sig_raw))
    df = df.loc[good].reset_index(drop=True)
    uv_raw, sig_raw = uv_raw[good], sig_raw[good]

    fs = estimate_fs(df["time_sec"].to_numpy())
    res = pc.process_photometry(sig_raw, uv_raw, fs, settings=settings)

    out = pd.DataFrame({
        "time_sec": df["time_sec"].to_numpy(),
        "elapsed_hours": df["time_sec"].to_numpy() / 3600.0,
        f"{roi}_uv_raw": uv_raw,
        f"{roi}_sig_raw": sig_raw,
        f"{roi}_uv_filt": res["ctl_filt"],
        f"{roi}_sig_filt": res["sig_filt"],
        f"{roi}_uv_fit": res["ctl_fit"],
        f"{roi}_deltaF": res["deltaF"],
        f"{roi}_F0_trace": res["F0_trace"],
        f"{roi}_dFF": res["dFF"],
        f"{roi}_dFF_percent": 100.0 * res["dFF"],
        f"{roi}_z_dFF": res["z_dFF"],
        f"{roi}_z_dFF_30min_mean": pc.rolling_mean_by_time(
            df["time_sec"].to_numpy(), res["z_dFF"], res["settings"]["long_term_smooth_sec"]),
    })
    out["elapsed_hhmmss"] = [seconds_to_hms(x) for x in out["time_sec"]]

    cfg = res["settings"]
    finfo = res["fit_info"]
    settings_out = {
        "input_type": "csv_raw",
        "uv_column_used": uv_col,
        "sig_column_used": sig_col,
        "sampling_rate_hz": fs,
        "duration_sec": res["duration_sec"],
        "pipeline": res["pipeline_used"],
        "median_kernel_samples": cfg["median_kernel_samples"],
        "median_filter_sec": cfg["median_filter_sec"],
        "lowpass_hz": cfg["lowpass_hz"],
        "filter_order": cfg["filter_order"],
        "fit_method": cfg["fit_method"],
        "negative_slope_policy": cfg["negative_slope_policy"],
        "fit_slope_used": res["slope"],
        "fit_intercept_used": res["intercept"],
        "fit_slope_unconstrained": finfo["raw_slope"],
        "fit_slope_clamped": finfo["slope_clamped"],
        "control_used": finfo.get("control_used"),
        "control_agreement_r": finfo.get("control_agreement_r"),
        "baseline_method": finfo.get("baseline_method"),
        "signal_background": cfg.get("signal_background", 0.0),
        "control_background": cfg.get("control_background", 0.0),
        "fit_R2": finfo["r2"],
        "pearson_r_405_vs_465": finfo["pearson_r_405_465"],
        "f0_method": cfg["f0_method"],
        "f0_lowpass_hz": cfg["f0_lowpass_hz"],
        "F0_median_volts": res["F0"],
        "zscore_mode": cfg["zscore_mode"],
        "warnings": res["warnings"],
        "notes": res["notes"],
    }
    return out, settings_out


def load_processed_csv_dataframe(df, roi):
    df = standardize_time(df)
    df = normalize_processed_column_names(df, roi)
    if "elapsed_hours" not in df.columns:
        df["elapsed_hours"] = df["time_sec"] / 3600.0
    return df, {"input_type": "csv_processed", "note": "CSV already contained processed columns; no reprocessing was done."}


def filter_visual_window(df, start_sec, end_sec):
    if start_sec is None or end_sec is None:
        return df
    return df[(df["time_sec"] >= start_sec) & (df["time_sec"] <= end_sec)].copy()


def shift_events_for_crop(events, offset):
    """Move event annotations onto the re-zeroed timeline."""
    if not offset:
        return events
    shifted = []
    for e in events or []:
        e2 = dict(e)
        for key in ("start_sec", "end_sec"):
            if e2.get(key) is not None:
                e2[key] = float(e2[key]) - float(offset)
        shifted.append(e2)
    return shifted


def finite_limits(values, pad_fraction=0.06):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if lo == hi:
        pad = abs(lo) * 0.05 if lo != 0 else 1.0
        return lo - pad, hi + pad
    pad = (hi - lo) * pad_fraction
    return lo - pad, hi + pad


def get_auto_limits(results, roi):
    def collect(col):
        vals = []
        for r in results:
            df = r["df"]
            if col in df.columns:
                vals.append(df[col].to_numpy())
        return np.concatenate(vals) if vals else np.array([])

    return {
        "raw": finite_limits(np.concatenate([collect(f"{roi}_uv_raw"), collect(f"{roi}_sig_raw")])),
        "fit": finite_limits(np.concatenate([
            collect(f"{roi}_sig_filt") if any(f"{roi}_sig_filt" in r["df"] for r in results)
            else collect(f"{roi}_sig_raw"),
            collect(f"{roi}_uv_fit")])),
        "deltaF": finite_limits(collect(f"{roi}_deltaF")),
        "dFF": finite_limits(collect(f"{roi}_dFF_percent")),
        "z_dFF": finite_limits(collect(f"{roi}_z_dFF")),
    }


def parse_limit_text(text_value, default):
    if text_value is None or str(text_value).strip() == "":
        return default
    try:
        parts = [float(x.strip()) for x in str(text_value).split(",")]
        if len(parts) != 2 or parts[0] >= parts[1]:
            return default
        return (parts[0], parts[1])
    except Exception:
        return default


def apply_y_range(fig, row, limit):
    if limit is not None:
        fig.update_yaxes(range=[limit[0], limit[1]], row=row, col=1)


def signal_columns(df, roi):
    """Columns that should be hidden when visual-only time periods are removed."""
    candidates = [
        f"{roi}_uv_raw",
        f"{roi}_sig_raw",
        f"{roi}_uv_fit",
        f"{roi}_deltaF",
        f"{roi}_dFF",
        f"{roi}_dFF_percent",
        f"{roi}_sig_filt",
        f"{roi}_z_dFF",
        f"{roi}_dff",
        f"{roi}_z_dff",
    ]
    return [c for c in candidates if c in df.columns]


def apply_visual_exclusions(df, roi, exclusions, mode="blank"):
    """Hide selected time periods visually only."""
    if not exclusions:
        return df

    df2 = df.copy()
    mask_all = np.zeros(len(df2), dtype=bool)
    for ex in exclusions:
        start, end = get_start_end_seconds(ex)
        if end is None or end <= start:
            continue
        mask_all |= (df2["time_sec"].to_numpy() >= start) & (df2["time_sec"].to_numpy() <= end)

    if not mask_all.any():
        return df2

    if mode == "remove_rows":
        return df2.loc[~mask_all].copy()

    for c in signal_columns(df2, roi):
        df2.loc[mask_all, c] = np.nan
    return df2


def hex_to_rgba(hex_color, alpha):
    """Convert #RRGGBB to rgba(r,g,b,a)."""
    if not isinstance(hex_color, str) or not hex_color.startswith("#") or len(hex_color) != 7:
        hex_color = "#808080"
    r = int(hex_color[1:3], 16)
    g = int(hex_color[3:5], 16)
    b = int(hex_color[5:7], 16)
    return f"rgba({r},{g},{b},{float(alpha):.3f})"


def add_visual_exclusion_shapes(fig, exclusions, rows, show=True):
    """Light gray marks for visually hidden/cut regions."""
    if not show:
        return fig
    for ex in exclusions:
        start, end = get_start_end_seconds(ex)
        if end is None or end <= start:
            continue
        for row in rows:
            fig.add_vrect(
                x0=start, x1=end,
                fillcolor="rgba(180,180,180,0.13)",
                line_width=0,
                row=row, col=1,
            )
            fig.add_vline(
                x=start, line_width=1, line_dash="dash",
                line_color="rgba(180,180,180,0.40)",
                row=row, col=1,
            )
            fig.add_vline(
                x=end, line_width=1, line_dash="dash",
                line_color="rgba(180,180,180,0.40)",
                row=row, col=1,
            )
    return fig


def add_events_to_fig(fig, events, rows, show_labels=True, x_span=None):
    """Add event lines, optional duration shading, and non-colliding labels."""
    if not events:
        return fig

    if x_span is None:
        xs = []
        for tr in fig.data:
            if getattr(tr, "x", None) is not None and len(tr.x):
                try:
                    xs.append((float(np.nanmin(tr.x)), float(np.nanmax(tr.x))))
                except Exception:
                    pass
        x_span = (max(b for _, b in xs) - min(a for a, _ in xs)) if xs else 0.0
    min_sep = (x_span * 0.13) if x_span else 0.0

    LEVELS = [0.97, 0.87, 0.77]
    last_x_at_level = [-np.inf] * len(LEVELS)
    label_row = rows[0] if rows else 1

    ordered = sorted(
        [e for e in events if get_start_end_seconds(e)[0] is not None],
        key=lambda e: float(get_start_end_seconds(e)[0]),
    )

    for ev in ordered:
        name = str(ev.get("name", "Event")).strip() or "Event"
        start_s, end_s = get_start_end_seconds(ev)
        color = ev.get("color", "#ff4b4b")
        alpha = float(ev.get("alpha", 0.65))
        shade_alpha = float(ev.get("shade_alpha", max(0.05, alpha * 0.35)))

        if start_s is None or not np.isfinite(start_s):
            continue
        start_s = float(start_s)
        has_duration = end_s is not None and np.isfinite(end_s) and float(end_s) > start_s
        line_color = hex_to_rgba(color, alpha)

        for row in rows:
            if has_duration:
                fig.add_vrect(
                    x0=start_s, x1=float(end_s), fillcolor=color, opacity=shade_alpha,
                    line_width=0, row=row, col=1,
                )
                fig.add_vline(
                    x=float(end_s), line_width=1.4, line_dash="dot",
                    line_color=line_color, row=row, col=1,
                )
            fig.add_vline(
                x=start_s, line_width=1.4, line_dash="dot",
                line_color=line_color, row=row, col=1,
            )

        if not show_labels:
            continue

        level = len(LEVELS) - 1
        for i in range(len(LEVELS)):
            if start_s - last_x_at_level[i] >= min_sep:
                level = i
                break
        last_x_at_level[level] = start_s

        label = f"<b>{name}</b><br>{seconds_to_hms(start_s)}"
        if has_duration:
            label += f"\u2013{seconds_to_hms(float(end_s))}"

        fig.add_annotation(
            x=start_s, y=LEVELS[level],
            yref="y domain", row=label_row, col=1,
            text=label, showarrow=False,
            font=dict(size=9.5, color=color),
            align="center", xanchor="left", xshift=3,
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor=color, borderwidth=1, borderpad=2,
            name="pp_event",
        )
    return fig


def make_processed_figure(df, roi, limits=None, events=None, exclusions=None, show_exclusions=True, show_event_labels=True, height=760):
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.055,
                        subplot_titles=("Delta-F", "dFF (%) - main normalized trace", "z-scored dFF"))
    x = df["time_sec"]
    if f"{roi}_deltaF" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_deltaF"], mode="lines", name="Delta-F", line=dict(color=graph_color("deltaF"))), row=1, col=1)
    if f"{roi}_dFF" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[dff_percent_column(df, roi)], mode="lines", name="dF/F0 (%)", line=dict(color=graph_color("dff"))), row=2, col=1)
    if f"{roi}_z_dFF" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_z_dFF"], mode="lines", name="z-dFF", line=dict(color=graph_color("raw_z"))), row=3, col=1)
    fig.update_yaxes(title_text="Delta-F", row=1, col=1)
    fig.update_yaxes(title_text="dFF (%)", row=2, col=1)
    fig.update_yaxes(title_text="z-dFF", row=3, col=1)
    apply_hms_xaxis(fig, df, rows=[1, 2, 3])
    if limits:
        apply_y_range(fig, 1, limits.get("deltaF"))
        apply_y_range(fig, 2, limits.get("dFF"))
        apply_y_range(fig, 3, limits.get("z_dFF"))
    add_visual_exclusion_shapes(fig, exclusions or [], rows=[1, 2, 3], show=show_exclusions)
    add_events_to_fig(fig, events or [], rows=[1, 2, 3], show_labels=show_event_labels)
    return finish_fig(fig, height=height)


def make_dual_delta_dff_figure(df, roi, limits=None, events=None, exclusions=None, show_exclusions=True, show_event_labels=True, height=560):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = df["time_sec"]
    if f"{roi}_deltaF" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_deltaF"], mode="lines", name="Delta-F", line=dict(color=graph_color("deltaF"))), secondary_y=False)
    if f"{roi}_dFF" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[dff_percent_column(df, roi)], mode="lines", name="dF/F0 (%)", line=dict(color=graph_color("dff"))), secondary_y=True)
    apply_hms_xaxis(fig, df)
    fig.update_yaxes(title_text="Delta-F", secondary_y=False)
    fig.update_yaxes(title_text="dFF (%)", secondary_y=True)
    if limits:
        if limits.get("deltaF") is not None:
            fig.update_yaxes(range=list(limits["deltaF"]), secondary_y=False)
        if limits.get("dFF") is not None:
            fig.update_yaxes(range=list(limits["dFF"]), secondary_y=True)
    if show_exclusions:
        for ex in exclusions or []:
            start, end = get_start_end_seconds(ex)
            if end is not None and end > start:
                fig.add_vrect(x0=start, x1=end, fillcolor="rgba(180,180,180,0.13)", line_width=0)
    for ev in events or []:
        start, end = get_start_end_seconds(ev)
        if start is None:
            continue
        color = ev.get("color", "#ff4b4b")
        alpha = float(ev.get("alpha", 0.65))
        shade_alpha = float(ev.get("shade_alpha", max(0.05, alpha * 0.35)))
        line_color = hex_to_rgba(color, alpha)
        fig.add_vline(x=float(start), line_width=1.4, line_dash="dot", line_color=line_color)
        if end is not None and np.isfinite(end) and float(end) > float(start):
            fig.add_vrect(x0=float(start), x1=float(end), fillcolor=color, opacity=shade_alpha, line_width=0)
            fig.add_vline(x=float(end), line_width=1.4, line_dash="dot", line_color=line_color)
        if show_event_labels:
            fig.add_annotation(
                x=float(start), y=1.04, xref="x", yref="paper",
                text=f"<b>{ev.get('name','Event')}</b><br>{seconds_to_hms(float(start))}", showarrow=False,
                font=dict(size=10, color=color), bgcolor="rgba(255,255,255,0.60)",
                bordercolor=color, borderwidth=1, borderpad=2,
            )
    return finish_fig(fig, height=height)


def make_zip_from_results(results, roi):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for result in results:
            name = safe_name(result["name"])
            df = result["df"]
            settings = result.get("settings", {})
            z.writestr(f"{name}/processed_output.csv", gt.csv_bytes(df))
            z.writestr(f"{name}/analysis_settings.json", json.dumps(settings, indent=2))
            z.writestr(
                f"{name}/README.txt",
                "Visual crop/zoom settings from the webpage are not applied to processed_output.csv.\n"
                "The CSV remains the full processed data for the upload.\n\n"
                f"Main dF/F0 column: {roi}_dFF (ratio; {roi}_dFF_percent is x100)\n"
                f"Delta-F column: {roi}_deltaF\n"
                f"z-dFF column: {roi}_z_dFF\n",
            )
    buffer.seek(0)
    return buffer.read()


def _preview_12h(df):
    """Copy of a data preview with clock_time shown in 12-hour form (the CSV keeps ISO time)."""
    if df is None or "clock_time" not in df.columns:
        return df
    out = df.copy()
    out["clock_time"] = gt.iso_to_12h(out["clock_time"].astype(str).str.slice(0, 23).to_numpy(), with_date="ymd")
    return out


def apply_hms_hover(fig, df):
    """Make hover show Time as HH:MM:SS instead of raw seconds."""
    if df is None or "elapsed_hhmmss" not in df.columns:
        return fig
    hms = df["elapsed_hhmmss"].astype(str).to_numpy()
    clock = None
    if "clock_time" in df.columns:
        clock = gt.iso_to_12h(df["clock_time"].astype(str).str.slice(0, 23).to_numpy())
    n = len(hms)
    for trace in fig.data:
        try:
            if hasattr(trace, "x") and trace.x is not None and len(trace.x) == n:
                label = trace.name if trace.name else "value"
                if clock is not None:
                    trace.customdata = np.column_stack([hms, clock])
                    trace.hovertemplate = (f"Time: %{{customdata[0]}} (clock %{{customdata[1]}})"
                                           f"<br>{label}: %{{y:.6g}}<extra></extra>")
                else:
                    trace.customdata = hms
                    trace.hovertemplate = f"Time: %{{customdata}}<br>{label}: %{{y:.6g}}<extra></extra>"
        except Exception:
            pass
    return fig


def finish_fig(fig, height, show_legend=True, df=None):
    if df is not None:
        apply_hms_hover(fig, df)
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#111827", size=13),
        height=height,
        margin=dict(l=70, r=35, t=95, b=70),
        hovermode="x unified",
        dragmode="pan",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#cbd5e1",
            borderwidth=1,
            font=dict(color="#111827", size=12),
            itemwidth=40,
        ),
        showlegend=show_legend,
    )

    for ann in fig.layout.annotations:
        if getattr(ann, "name", None) == "pp_event":
            continue
        ann.font.size = 13
        ann.font.color = "#111827"
        ann.yshift = 6
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#e5e7eb",
        zeroline=False,
        linecolor="#9ca3af",
        tickfont=dict(color="#111827", size=11),
        title_font=dict(color="#111827", size=12),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#e5e7eb",
        zeroline=False,
        linecolor="#9ca3af",
        tickfont=dict(color="#111827", size=11),
        title_font=dict(color="#111827", size=12),
        automargin=True,
    )
    return fig


def make_overview_figure(df, roi, limits=None, events=None, exclusions=None, show_exclusions=True, show_event_labels=True, height=850):
    """Overview without any dFF duplicate. The single dFF graph lives in the Main dFF tab."""
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.095,
        subplot_titles=(
            "Raw 465 and 405 together",
            "Correction check: filtered 465 and fitted 405 (a·405 + b)",
            "Delta-F = 465 - fitted 405 (volts)",
        ),
    )
    x = df["time_sec"]
    if f"{roi}_sig_raw" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_sig_raw"], mode="lines", name="Sig Raw / 465", line=dict(color=graph_color("sig_raw"))), row=1, col=1)
    fcol = filtered_signal_column(df, roi)
    if fcol is not None:
        fig.add_trace(go.Scatter(x=x, y=df[fcol], mode="lines", name="465 (filtered, fitted target)", showlegend=False, line=dict(color=graph_color("sig_raw"))), row=2, col=1)
    if f"{roi}_uv_raw" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_uv_raw"], mode="lines", name="UV Raw / 405", line=dict(color=graph_color("uv_raw"))), row=1, col=1)
    if f"{roi}_uv_fit" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_uv_fit"], mode="lines", name="UV Fit / fitted 405", line=dict(color=graph_color("uv_fit"))), row=2, col=1)
    if f"{roi}_deltaF" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_deltaF"], mode="lines", name="Delta-F", line=dict(color=graph_color("deltaF"))), row=3, col=1)

    fig.update_yaxes(title_text="Raw", row=1, col=1)
    fig.update_yaxes(title_text="Fit", row=2, col=1)
    fig.update_yaxes(title_text="Delta-F (V)", row=3, col=1)
    fig.update_yaxes(title_text="Raw (V)", row=1, col=1)
    fig.update_yaxes(title_text="Fit (V)", row=2, col=1)
    apply_hms_xaxis(fig, df, rows=[1, 2, 3])

    if limits:
        apply_y_range(fig, 1, limits.get("raw"))
        apply_y_range(fig, 2, limits.get("fit"))
        apply_y_range(fig, 3, limits.get("deltaF"))

    add_visual_exclusion_shapes(fig, exclusions or [], rows=[1, 2, 3], show=show_exclusions)
    add_events_to_fig(fig, events or [], rows=[1, 2, 3], show_labels=show_event_labels)
    return finish_fig(fig, height=height, df=df)


def make_raw_independent_figure(df, roi, limits=None, events=None, exclusions=None, show_exclusions=True, show_event_labels=True, height=650):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        subplot_titles=("465 nm calcium-dependent signal", "405 nm isosbestic/control signal"),
    )
    x = df["time_sec"]
    if f"{roi}_sig_raw" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_sig_raw"], mode="lines", name="465 raw", line=dict(color=graph_color("sig_raw"))), row=1, col=1)
    if f"{roi}_uv_raw" in df.columns:
        fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_uv_raw"], mode="lines", name="405 raw", line=dict(color=graph_color("uv_raw"))), row=2, col=1)
    fig.update_yaxes(title_text="465 raw", row=1, col=1)
    fig.update_yaxes(title_text="405 raw", row=2, col=1)
    apply_hms_xaxis(fig, df, rows=[1, 2])
    if limits:
        apply_y_range(fig, 1, limits.get("raw"))
        apply_y_range(fig, 2, limits.get("raw"))
    add_visual_exclusion_shapes(fig, exclusions or [], rows=[1, 2], show=show_exclusions)
    add_events_to_fig(fig, events or [], rows=[1, 2], show_labels=show_event_labels)
    return finish_fig(fig, height=height, df=df)


def make_main_dff_figure(df, roi, limits=None, events=None, exclusions=None, show_exclusions=True, show_event_labels=True, height=620,
                         smooth_sec=None):
    """The only dFF graph in the app. smooth_sec: add a centred sliding mean of that width."""
    fig = make_subplots(rows=1, cols=1, subplot_titles=("dF/F (motion- and bleaching-corrected)",))
    x = df["time_sec"]
    if f"{roi}_dFF" in df.columns:
        y = df[dff_percent_column(df, roi)]
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name="dF/F0 (%)", line=dict(color=graph_color("dff")),
                                 opacity=0.55 if smooth_sec else 1.0, meta={"sm": 1.0}), row=1, col=1)
        if smooth_sec:
            sm = sliding_window_mean_by_time(x.to_numpy(float), pd.to_numeric(y, errors="coerce").to_numpy(float),
                                             window_sec=float(smooth_sec), centered=True)
            fig.add_trace(go.Scatter(x=x, y=sm, mode="lines", name=f"Sliding mean ({seconds_to_hms(smooth_sec)})",
                                     line=dict(color=graph_color("z_smooth"), width=2.4)), row=1, col=1)
    fig.update_yaxes(title_text="dF/F0 (%)", row=1, col=1)
    apply_hms_xaxis(fig, df, rows=[1])
    if limits:
        apply_y_range(fig, 1, limits.get("dFF"))
    add_visual_exclusion_shapes(fig, exclusions or [], rows=[1], show=show_exclusions)
    add_events_to_fig(fig, events or [], rows=[1], show_labels=show_event_labels)
    return finish_fig(fig, height=height, df=df)


def get_zscore_values(df, roi, source="z-dFF column"):
    """Return a z-score trace for the long-term z-score visualization."""
    if source == "z-dFF column" and f"{roi}_z_dFF" in df.columns:
        z = pd.to_numeric(df[f"{roi}_z_dFF"], errors="coerce").to_numpy(dtype=float)
        label = "z-dFF"
    elif source == "Re-z-score dFF" and f"{roi}_dFF" in df.columns:
        y = pd.to_numeric(df[f"{roi}_dFF"], errors="coerce").to_numpy(dtype=float)
        sd = np.nanstd(y, ddof=1)
        z = (y - np.nanmean(y)) / sd if sd and np.isfinite(sd) else np.full_like(y, np.nan)
        label = "z-score of dFF"
    elif source == "Re-z-score Delta-F" and f"{roi}_deltaF" in df.columns:
        y = pd.to_numeric(df[f"{roi}_deltaF"], errors="coerce").to_numpy(dtype=float)
        sd = np.nanstd(y, ddof=1)
        z = (y - np.nanmean(y)) / sd if sd and np.isfinite(sd) else np.full_like(y, np.nan)
        label = "z-score of Delta-F"
    elif f"{roi}_z_dFF" in df.columns:
        z = pd.to_numeric(df[f"{roi}_z_dFF"], errors="coerce").to_numpy(dtype=float)
        label = "z-dFF"
    elif f"{roi}_dFF" in df.columns:
        y = pd.to_numeric(df[f"{roi}_dFF"], errors="coerce").to_numpy(dtype=float)
        sd = np.nanstd(y, ddof=1)
        z = (y - np.nanmean(y)) / sd if sd and np.isfinite(sd) else np.full_like(y, np.nan)
        label = "z-score of dFF"
    else:
        raise ValueError("Could not find z-dFF, dFF, or Delta-F columns for the z-score graph.")
    return z, label


def sliding_window_mean_by_time(time_sec, values, window_sec=1800.0, centered=True):
    """Time-aware sliding mean."""
    time_sec = np.asarray(time_sec, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(time_sec) == 0:
        return values

    window_sec = max(float(window_sec), 1.0)
    order = np.argsort(time_sec)
    sorted_time = time_sec[order]
    sorted_values = values[order]

    s = pd.Series(
        sorted_values,
        index=pd.to_timedelta(sorted_time, unit="s"),
    )

    smooth = (
        s.rolling(
            window=pd.Timedelta(seconds=window_sec),
            center=bool(centered),
            min_periods=1,
        )
        .mean()
        .to_numpy()
    )

    out = np.empty_like(smooth, dtype=float)
    out[order] = smooth
    return out


def get_zscore_and_smooth(df, roi, source="z-dFF column", window_sec=1800.0, centered=True):
    """Return raw z-score and sliding-window mean z-score traces."""
    z, source_label = get_zscore_values(df, roi, source=source)
    smooth = sliding_window_mean_by_time(
        df["time_sec"].to_numpy(dtype=float),
        z,
        window_sec=window_sec,
        centered=centered,
    )
    return z, smooth, source_label


def add_repeating_dark_shading(fig, df, dark_start_sec=43200.0, dark_duration_sec=43200.0, cycle_sec=86400.0, rows=(1,)):
    """Optional gray shading for repeated dark-cycle epochs."""
    if df is None or df.empty or "time_sec" not in df.columns:
        return fig

    x_min = float(np.nanmin(df["time_sec"]))
    x_max = float(np.nanmax(df["time_sec"]))
    dark_start_sec = float(dark_start_sec)
    dark_duration_sec = max(float(dark_duration_sec), 1.0)
    cycle_sec = max(float(cycle_sec), dark_duration_sec + 1.0)

    first_start = dark_start_sec - np.ceil((dark_start_sec - x_min) / cycle_sec) * cycle_sec
    epoch_start = first_start

    while epoch_start <= x_max + cycle_sec:
        epoch_end = epoch_start + dark_duration_sec
        shade_start = max(epoch_start, x_min)
        shade_end = min(epoch_end, x_max)
        if shade_end > shade_start:
            for row in rows:
                fig.add_vrect(
                    x0=shade_start,
                    x1=shade_end,
                    fillcolor="rgba(120,120,120,0.16)",
                    line_width=0,
                    row=row,
                    col=1,
                )
        epoch_start += cycle_sec
    return fig


def make_zscore_sliding_mean_figure(
    df,
    roi,
    limits=None,
    events=None,
    exclusions=None,
    show_exclusions=True,
    show_event_labels=True,
    height=650,
    window_sec=1800.0,
    centered=True,
    source="z-dFF column",
    show_raw=True,
    show_smooth=True,
    show_dark_shading=False,
    dark_start_sec=43200.0,
    dark_duration_sec=43200.0,
    cycle_sec=86400.0,
):
    """Long-term z-score graph:"""
    z, smooth, source_label = get_zscore_and_smooth(
        df, roi, source=source, window_sec=window_sec, centered=centered
    )

    window_label = seconds_to_hms(window_sec)
    subtitle = f"Z-score with sliding mean window = {window_label}"

    fig = make_subplots(rows=1, cols=1, subplot_titles=(subtitle,))
    x = df["time_sec"]

    if show_dark_shading:
        add_repeating_dark_shading(
            fig,
            df,
            dark_start_sec=dark_start_sec,
            dark_duration_sec=dark_duration_sec,
            cycle_sec=cycle_sec,
            rows=(1,),
        )

    if show_raw:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=z,
                mode="lines",
                name=f"Raw {source_label}",
                line=dict(color=graph_color("raw_z"), width=0.8),
                opacity=0.85,
            ),
            row=1,
            col=1,
        )

    if show_smooth:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=smooth,
                mode="lines",
                name=f"Sliding mean ({window_label})",
                line=dict(color=graph_color("z_smooth"), width=2.4),
            ),
            row=1,
            col=1,
        )

    fig.update_yaxes(title_text="Z score", row=1, col=1)
    apply_hms_xaxis(fig, df, rows=[1])

    if limits:
        apply_y_range(fig, 1, limits.get("z_dFF"))

    add_visual_exclusion_shapes(fig, exclusions or [], rows=[1], show=show_exclusions)
    add_events_to_fig(fig, events or [], rows=[1], show_labels=show_event_labels)

    return finish_fig(fig, height=height, df=df)


def summarize_zscore_ranges(df, z, smooth, periods, analysis_trace="Sliding mean"):
    """Calculate z-score summary statistics for multiple time windows."""
    rows = []
    time_sec = df["time_sec"].to_numpy(dtype=float)

    for idx, period in enumerate(periods, start=1):
        start = float(period["start_sec"])
        end = float(period["end_sec"])
        if end <= start:
            continue

        mask = (time_sec >= start) & (time_sec <= end)
        if not mask.any():
            rows.append({
                "Range": period.get("name", f"Range {idx}"),
                "Start": seconds_to_hms(start),
                "End": seconds_to_hms(end),
                "N samples": 0,
                "Trace used": analysis_trace,
                "Average z-score": np.nan,
                "Min z-score": np.nan,
                "Max z-score": np.nan,
                "Z-score range": np.nan,
            })
            continue

        values = z[mask] if analysis_trace == "Raw z-score" else smooth[mask]
        finite = values[np.isfinite(values)]

        if finite.size == 0:
            mean_val = min_val = max_val = range_val = np.nan
        else:
            mean_val = float(np.nanmean(finite))
            min_val = float(np.nanmin(finite))
            max_val = float(np.nanmax(finite))
            range_val = max_val - min_val

        rows.append({
            "Range": period.get("name", f"Range {idx}"),
            "Start": seconds_to_hms(start),
            "End": seconds_to_hms(end),
            "N samples": int(finite.size),
            "Trace used": analysis_trace,
            "Average z-score": mean_val,
            "Min z-score": min_val,
            "Max z-score": max_val,
            "Z-score range": range_val,
        })

    return pd.DataFrame(rows)


def add_zscore_range_shapes_and_stats(
    fig,
    df,
    z,
    smooth,
    periods,
    analysis_trace="Sliding mean",
    show_average_line=True,
    show_annotations=True,
):
    """Add range shading, boundary lines, and average z-score line segments."""
    if not periods:
        return fig, pd.DataFrame()

    stats_df = summarize_zscore_ranges(df, z, smooth, periods, analysis_trace=analysis_trace)

    for idx, period in enumerate(periods, start=1):
        start = float(period["start_sec"])
        end = float(period["end_sec"])
        if end <= start:
            continue

        color = period.get("color", graph_color("range_average"))
        shade_alpha = float(period.get("shade_alpha", 0.18))
        line_alpha = float(period.get("line_alpha", 0.75))
        line_color = hex_to_rgba(color, line_alpha)

        fig.add_vrect(x0=start, x1=end, fillcolor=color, opacity=shade_alpha, line_width=0, row=1, col=1)
        fig.add_vline(x=start, line_width=1.3, line_dash="dash", line_color=line_color, row=1, col=1)
        fig.add_vline(x=end, line_width=1.3, line_dash="dash", line_color=line_color, row=1, col=1)

        if idx - 1 < len(stats_df):
            row = stats_df.iloc[idx - 1]
            avg = row["Average z-score"]
            min_z = row["Min z-score"]
            max_z = row["Max z-score"]
            z_range = row["Z-score range"]

            if np.isfinite(avg) and show_average_line:
                fig.add_trace(
                    go.Scatter(
                        x=[start, end],
                        y=[avg, avg],
                        mode="lines",
                        name=f"{period.get('name', f'Range {idx}')} average z",
                        line=dict(color=color, width=3, dash="solid"),
                        hovertemplate=(
                            f"{period.get('name', f'Range {idx}')}<br>"
                            f"Average z-score: {avg:.4g}<br>"
                            f"Start: {seconds_to_hms(start)}<br>"
                            f"End: {seconds_to_hms(end)}<extra></extra>"
                        ),
                    ),
                    row=1,
                    col=1,
                )

            if show_annotations and np.isfinite(avg):
                label = (
                    f"<b>{period.get('name', f'Range {idx}')}</b><br>"
                    f"Avg z = {avg:.3g}<br>"
                    f"Min = {min_z:.3g}, Max = {max_z:.3g}<br>"
                    f"Range = {z_range:.3g}"
                )
                fig.add_annotation(
                    x=(start + end) / 2,
                    y=avg,
                    xref="x",
                    yref="y",
                    text=label,
                    showarrow=True,
                    arrowhead=2,
                    ax=0,
                    ay=-45,
                    font=dict(size=11, color="#111827"),
                    bgcolor="rgba(255,255,255,0.88)",
                    bordercolor=color,
                    borderwidth=1,
                    borderpad=4,
                )

    return fig, stats_df


def make_zscore_range_analysis_figure(
    df,
    roi,
    limits=None,
    events=None,
    exclusions=None,
    show_exclusions=True,
    show_event_labels=True,
    height=700,
    window_sec=1800.0,
    centered=True,
    source="z-dFF column",
    show_raw=True,
    show_smooth=True,
    show_dark_shading=False,
    dark_start_sec=43200.0,
    dark_duration_sec=43200.0,
    cycle_sec=86400.0,
    range_periods=None,
    range_trace="Sliding mean",
    show_average_line=True,
    show_range_annotations=True,
):
    """Z-score graph with user-defined time windows."""
    z, smooth, source_label = get_zscore_and_smooth(
        df, roi, source=source, window_sec=window_sec, centered=centered
    )

    window_label = seconds_to_hms(window_sec)
    subtitle = f"Z-score range analysis; sliding mean window = {window_label}"

    fig = make_subplots(rows=1, cols=1, subplot_titles=(subtitle,))
    x = df["time_sec"]

    if show_dark_shading:
        add_repeating_dark_shading(
            fig,
            df,
            dark_start_sec=dark_start_sec,
            dark_duration_sec=dark_duration_sec,
            cycle_sec=cycle_sec,
            rows=(1,),
        )

    if show_raw:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=z,
                mode="lines",
                name=f"Raw {source_label}",
                line=dict(color=graph_color("raw_z"), width=0.8),
                opacity=0.65,
            ),
            row=1,
            col=1,
        )

    if show_smooth:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=smooth,
                mode="lines",
                name=f"Sliding mean ({window_label})",
                line=dict(color=graph_color("z_smooth"), width=2.4),
            ),
            row=1,
            col=1,
        )

    fig, stats_df = add_zscore_range_shapes_and_stats(
        fig,
        df,
        z,
        smooth,
        range_periods or [],
        analysis_trace=range_trace,
        show_average_line=show_average_line,
        show_annotations=show_range_annotations,
    )

    fig.update_yaxes(title_text="Z score", row=1, col=1)
    apply_hms_xaxis(fig, df, rows=[1])

    if limits:
        apply_y_range(fig, 1, limits.get("z_dFF"))

    add_visual_exclusion_shapes(fig, exclusions or [], rows=[1], show=show_exclusions)
    add_events_to_fig(fig, events or [], rows=[1], show_labels=show_event_labels)

    return finish_fig(fig, height=height, df=df), stats_df


def resolve_event_clock(ev, clock_start, recording_name=None):
    """An event entered as clock time ('8:25 PM', 'day 2, 4pm') -> the same event in this recording's seconds
    (or None). The text is read on the recording as loaded, so day numbers do not move when it is cropped."""
    if not ev.get("clock_start_text"):
        return ev
    st_ = tp.seconds(ev["clock_start_text"], clock_start, name=recording_name)
    if st_ is None:
        return None
    out = dict(ev, start_sec=float(st_), start_hhmmss=seconds_to_hms(max(st_, 0)))
    if ev.get("clock_end_text"):
        en = tp.seconds(ev["clock_end_text"], clock_start, after=st_ + 0.001, name=recording_name)
        out["end_sec"] = float(en) if en is not None and en > st_ else None
        out["end_hhmmss"] = seconds_to_hms(en) if out["end_sec"] is not None else None
    return out


def _short_rec(name):
    """Recording name without the pyPhotometry date-time stamp at the end."""
    return re.sub(r"[-_ ]?\d{4}-\d{2}-\d{2}[-_ ]?\d{6}$", "", str(name)) or str(name)


def show_reads_as(where, text, targets, clock=True, after_text=None, max_lines=4):
    """Under a time box: which day and time the app understood, for each targeted recording."""
    text = str(text or "").strip()
    if not text:
        return
    recs = [r for r in st.session_state.get("results", [])
            if not targets or "All recordings" in targets or str(r["name"]) in targets]
    if not recs:
        return
    groups, worst = {}, "ok"
    for r in recs:
        nm = str(r["name"])
        cs, dur = tp.SPANS.get(nm, (gt.clock_start_of(r["df"], r.get("settings")), None))
        if clock:
            after = 0.0
            if after_text:
                a = tp.resolve_for(nm, after_text, cs, dur)
                after = (a.sec + 0.001) if a.sec is not None else 0.0
            w = tp.resolve_for(nm, text, cs, dur, after=after)
            if w.sec is None:
                where.markdown(f'<div class="pp-note warn">Not understood: {w.error or text}. Try <b>4pm</b> or '
                               f'<b>day 2, 4pm</b>.</div>', unsafe_allow_html=True)
                return
            sec, note, outside = w.sec, w.note, w.outside
        else:
            v, err = parse_hms_to_seconds(text, 0.0)
            if err or cs is None:
                return
            sec, note, outside = v, "", dur is not None and v > dur + 1
        if note.lower().startswith(("this is before the recording", "this is after the recording")):
            note = ""
        desc = tp.describe(sec, cs, anchor=cs, duration=dur)
        groups.setdefault((desc, note, bool(outside)), []).append((nm, cs))
        if outside or note:
            worst = "warn"

    def _who(members):
        if len(members) == 1:
            return _short_rec(members[0][0])
        days = {pd.Timestamp(c).normalize() for _, c in members if c is not None}
        if len(days) == 1:
            d = next(iter(days))
            return f"{len(members)} recordings that started {d:%a %b} {d.day}"
        return f"{len(members)} recordings"

    items = list(groups.items())
    out = []
    for (desc, note, outside), members in items[:max_lines]:
        desc = re.sub(r"^(Day \d+)", r"<b>\1</b>", desc)
        line = desc if len(items) == 1 and len(recs) == 1 else f"{_who(members)}: {desc}"
        if len(items) == 1 and not outside and not note:
            line = "✓ " + line
        if note:
            line += f"<br><span style='opacity:.8'>{note[0].upper() + note[1:]}</span>"
        out.append(line)
    if len(items) > max_lines:
        out.append(f"… and {len(items) - max_lines} more")
    body = "".join(f"<div style='margin-top:{4 if k else 0}px'>{ln}</div>" for k, ln in enumerate(out))
    where.markdown(f'<div class="pp-note {worst}" style="font-size:0.86rem">{body}</div>', unsafe_allow_html=True)


def filter_events_for_context(events, recording_name, graph_kind, clock_start=None):
    """Filter event annotations so events can be applied only to selected recordings"""
    filtered = []
    for ev in events or []:
        target_recordings = ev.get("target_recordings", ["All recordings"])
        target_graphs = ev.get("target_graphs", ["All graphs"])
        recording_ok = (not target_recordings or "All recordings" in target_recordings or recording_name in target_recordings)
        graph_ok = (not target_graphs or "All graphs" in target_graphs or graph_kind in target_graphs)
        if recording_ok and graph_ok:
            ev = resolve_event_clock(ev, clock_start, recording_name)
            if ev is not None:
                filtered.append(ev)
    return filtered


def render_zscore_display_controls(base_key, duration_sec=None, clock_start=None):
    """Z-score controls shown inside the z-score graph tab/focus window. The sliding"""
    st.markdown("#### Z-score display settings")
    rec_on, rec_w, rec_why = sc.recommend_smoothing(duration_sec or 0)
    _gw = gt._parse_window(gt.SM_WINDOW)
    if _gw and _gw > 0:
        rec_w = _gw
    if gt.SM_MODE != "Automatic":
        rec_on = gt.SM_MODE == "On"
    c1, c2, c3 = st.columns([1.2, 1.0, 1.0])
    with c1:
        z_source = st.selectbox(
            "Trace source",
            ["z-dFF column", "Re-z-score dFF", "Re-z-score Delta-F"],
            index=0,
            key=f"{base_key}_z_source",
            help="Use the existing z-dFF column if available, or calculate a fresh z-score from dFF/Delta-F for display.",
        )
    with c2:
        z_window_hms = st.text_input(
            "Sliding mean window",
            value=seconds_to_hms(rec_w),
            key=f"{base_key}_z_window_hms",
            help="Use HH:MM:SS, for example 00:00:10, 00:10:00 or 00:30:00. " + sc.SMOOTHING_HELP,
        )
    with c3:
        z_centered_mean = st.checkbox(
            "Centered window",
            value=not gt.SM_TRAILING,
            key=f"{base_key}_z_centered_mean",
            help="Centered smoothing avoids shifting peaks left/right. Turn off for a trailing running mean.",
        )
    z_window_sec, z_window_err = parse_hms_to_seconds(z_window_hms, rec_w, "sliding mean window")
    if z_window_err:
        st.error(z_window_err)
    st.caption("Recommended for this recording: " + rec_why)
    c4, c5, c6 = st.columns(3)
    with c4:
        z_show_raw = st.checkbox("Show raw z-score trace", value=bool(gt.SM_SHOW_SIGNAL), key=f"{base_key}_z_show_raw")
    with c5:
        z_show_smooth = st.toggle("Sliding mean", value=rec_on, key=f"{base_key}_z_show_smooth",
                                  help=sc.SMOOTHING_HELP)
    with c6:
        z_show_dark = st.checkbox("Show dark-cycle shading",
                                  value=bool(clock_start is not None and (duration_sec or 0) >= 2 * 3600),
                                  key=f"{base_key}_z_show_dark",
                                  help="Default cycle: lights off 10:00 AM to 10:00 PM (change it below).")
    with st.expander("Dark-cycle shading settings", expanded=False):
        if clock_start is not None:
            d1, d2 = st.columns(2)
            off_t = d1.text_input("Lights off (dark starts)", gt.fmt_tod(gt.LIGHTS_OFF_H), key=f"{base_key}_z_dark_off_t",
                                  help="Clock time, e.g. 10:00 AM, 7:00 pm or 19:00. Default: reversed cycle, "
                                       "lights off 10 AM to 10 PM.")
            on_t = d2.text_input("Lights on (dark ends)", gt.fmt_tod(gt.LIGHTS_ON_H), key=f"{base_key}_z_dark_on_t",
                                 help="Clock time, e.g. 10:00 PM")
            off_h, on_h = gt.parse_tod(off_t), gt.parse_tod(on_t)
            if off_h is None or on_h is None or off_h == on_h:
                st.error("Lights on/off not understood (use e.g. 10:00 AM and 10:00 PM); using lights off "
                         "10:00 AM to 10:00 PM.")
                off_h, on_h = 10.0, 22.0
            cs_ = pd.Timestamp(clock_start)
            tod0 = (cs_ - cs_.normalize()).total_seconds()
            z_dark_start_sec = (off_h * 3600.0 - tod0) % 86400.0
            z_dark_duration_sec = ((on_h - off_h) % 24) * 3600.0
            z_cycle_sec = 86400.0
            st.caption(f"Dark from {gt.fmt_tod(off_h)} to {gt.fmt_tod(on_h)} "
                       f"({z_dark_duration_sec / 3600:g} h), every day.")
        else:
            st.caption("This recording has no clock time, so give the dark phase as time into the recording.")
            d1, d2, d3 = st.columns(3)
            with d1:
                z_dark_start_hms = st.text_input("Dark phase start", value="12:00:00", key=f"{base_key}_z_dark_start_hms")
            with d2:
                z_dark_duration_hms = st.text_input("Dark phase duration", value="12:00:00", key=f"{base_key}_z_dark_duration_hms")
            with d3:
                z_cycle_hms = st.text_input("Cycle length", value="24:00:00", key=f"{base_key}_z_cycle_hms")
            z_dark_start_sec, z_dark_start_err = parse_hms_to_seconds(z_dark_start_hms, 12 * 3600, "dark phase start")
            z_dark_duration_sec, z_dark_duration_err = parse_hms_to_seconds(z_dark_duration_hms, 12 * 3600, "dark phase duration")
            z_cycle_sec, z_cycle_err = parse_hms_to_seconds(z_cycle_hms, 24 * 3600, "cycle length")
            for err in [z_dark_start_err, z_dark_duration_err, z_cycle_err]:
                if err:
                    st.error(err)
    return {
        "source": z_source,
        "window_sec": z_window_sec,
        "centered": z_centered_mean,
        "show_raw": z_show_raw,
        "show_smooth": z_show_smooth,
        "show_dark": z_show_dark,
        "dark_start_sec": z_dark_start_sec,
        "dark_duration_sec": z_dark_duration_sec,
        "cycle_sec": z_cycle_sec,
    }


def render_zscore_range_controls(base_key):
    """Z-score range controls shown inside the range-analysis tab/focus window."""
    st.markdown("#### Z-score range settings")
    c1, c2, c3 = st.columns(3)
    with c1:
        z_range_trace = st.selectbox("Trace to summarize", ["Sliding mean", "Raw z-score"], index=0, key=f"{base_key}_z_range_trace")
    with c2:
        z_show_average_line = st.checkbox("Show average z-score line", value=True, key=f"{base_key}_z_show_average_line")
    with c3:
        z_show_range_annotations = st.checkbox("Show average/range labels", value=True, key=f"{base_key}_z_show_range_annotations")
    z_show_stats_table = st.checkbox("Show statistics table below graph", value=True, key=f"{base_key}_z_show_stats_table")
    if st.button("Clear z-score ranges", width="stretch", key=f"{base_key}_clear_z_ranges"):
        st.session_state[f"{base_key}_num_z_ranges"] = 0
    num_z_ranges = st.number_input("Number of z-score ranges", min_value=0, max_value=30, step=1, key=f"{base_key}_num_z_ranges")
    z_range_periods = []
    for i in range(int(num_z_ranges)):
        with st.container():
            st.markdown(f"**Z-score range {i + 1}**")
            c1, c2, c3 = st.columns([1.2, 1, 1])
            with c1:
                range_name = st.text_input("Range name", value=f"Range {i + 1}", key=f"{base_key}_z_range_name_{i}")
            with c2:
                range_start_hms = st.text_input("Start time", value="00:00:00", key=f"{base_key}_z_range_start_hms_{i}")
            with c3:
                range_end_hms = st.text_input("End time", value="00:30:00", key=f"{base_key}_z_range_end_hms_{i}")
            range_start_sec, range_start_err = parse_hms_to_seconds(range_start_hms, 0.0, f"z-score range {i + 1} start")
            range_end_sec, range_end_err = parse_hms_to_seconds(range_end_hms, 30 * 60, f"z-score range {i + 1} end")
            if range_start_err:
                st.error(range_start_err)
            if range_end_err:
                st.error(range_end_err)
            if range_end_sec <= range_start_sec:
                st.warning("End time must be after start time for this z-score range.")
            with st.container():
                st.markdown("Range color")
                c4, c5, c6 = st.columns(3)
                with c4:
                    range_color = st.color_picker("Range color", value="#f59e0b", key=f"{base_key}_z_range_color_{i}")
                with c5:
                    range_shade_alpha = st.slider("Shade transparency", 0.02, 0.80, 0.18, 0.02, key=f"{base_key}_z_range_shade_alpha_{i}")
                with c6:
                    range_line_alpha = st.slider("Boundary transparency", 0.05, 1.0, 0.75, 0.05, key=f"{base_key}_z_range_line_alpha_{i}")
            if range_end_sec > range_start_sec:
                z_range_periods.append({
                    "name": range_name,
                    "start_sec": float(range_start_sec),
                    "end_sec": float(range_end_sec),
                    "start_hhmmss": seconds_to_hms(range_start_sec),
                    "end_hhmmss": seconds_to_hms(range_end_sec),
                    "color": range_color,
                    "shade_alpha": float(range_shade_alpha),
                    "line_alpha": float(range_line_alpha),
                })
    return {
        "range_trace": z_range_trace,
        "show_average_line": z_show_average_line,
        "show_range_annotations": z_show_range_annotations,
        "show_stats_table": z_show_stats_table,
        "range_periods": z_range_periods,
    }


def render_diagnostics(settings):
    """Fit quality, F0 and every warning the pipeline raised, above the graphs."""
    if not settings or "fit_slope_used" not in settings:
        return
    start_local = settings.get("start_clock_local")
    c = st.columns(5)
    c[0].metric("Pipeline", {"douglass2025": "Douglass 2025", "robust2025": "Robust"}.get(
        settings.get("pipeline"), "pyPhotometry"))
    slope_txt = f"{settings['fit_slope_used']:.3g}"
    if settings.get("fit_slope_clamped"):
        slope_txt += f" (raw {settings['fit_slope_unconstrained']:.3g})"
    _ctl_nm = settings.get("plexon_control_nm") or "405"
    _unit = "" if settings.get("input_type") == "plexon_csv" else " V"
    if settings.get("control_used") is False:
        slope_txt = "not used"
    c[1].metric(f"{_ctl_nm}→465 slope a", slope_txt,
                help="'not used': the control moved against the signal (or was switched off), so it was not "
                     "subtracted; see Processing notes." if settings.get("control_used") is False else None)
    r2 = settings.get("fit_R2")
    c[2].metric("Fit R²", "n/a" if r2 is None or not np.isfinite(r2) or settings.get("control_used") is False
                else ("< 0" if r2 < 0 else f"{r2:.3f}"),
                help="How much of the 465 trace the fitted control explains. With the robust fit it can be "
                     "below 0: the fit follows the artefacts shared by both channels and deliberately ignores "
                     "large real responses, so over the whole trace it can do worse than a flat line. That is "
                     "expected in recordings with a big response and is not a fault.")
    c[3].metric("F0 (median)", f"{settings.get('F0_median_volts', float('nan')):.4g}{_unit}",
                help="Camera counts for Plexon files" if not _unit else None)
    dur = settings.get("duration_sec")
    c[4].metric("Duration", seconds_to_hms(dur) if dur else "n/a")
    if start_local:
        try:
            start0 = pd.Timestamp(start_local)
            cropped = bool(settings.get("cropped"))
            offset = float(settings.get("crop_start_sec_original_timeline") or 0.0) if cropped else 0.0
            end_sec = float(dur or 0.0)
            if cropped and settings.get("crop_end_sec_original_timeline") is not None:
                end_sec = min(end_sec, float(settings["crop_end_sec_original_timeline"]))
            st_ts = start0 + pd.Timedelta(seconds=offset)
            end_ts = start0 + pd.Timedelta(seconds=end_sec)
            st.caption(
                f"**{st_ts:%a %Y-%m-%d} {gt.fmt12(st_ts, 0, date=False)}** → "
                f"**{end_ts:%a %Y-%m-%d} {gt.fmt12(end_ts, 0, date=False)}** "
                f"local time{' (cropped window)' if offset else ''}")
        except Exception:
            pass
    for w in settings.get("warnings") or []:
        if str(w).startswith(("The recording stopped at", "The data end at", "No data from")):
            st.warning(w, icon="⏸️")


def _note_items(settings):
    """Warnings and processing notes of one recording, plus clock facts that used to sit under the times."""
    s = settings or {}
    items = [("warning", w) for w in (s.get("warnings") or [])]
    if s.get("start_clock_local"):
        src = ("PC clock (per-sample timestamps, " +
               ("sample-clock time axis" if s.get("time_axis", "sample") == "sample" else "PC-timestamp time axis")
               + ")" if s.get("pc_timestamps") else "header start time + sample clock")
        gaps = (s.get("clock_check") or {}).get("gaps") or []
        items.append(("warning" if gaps else "note",
                      f"Clock source: {src}. " + (f"{len(gaps)} gap(s) with lost samples." if gaps else
                                                  "No lost samples." if s.get("pc_timestamps") else "")
                      + " Hover any trace for its clock time; the CSV has a `clock_time` column."))
    items += [("note", n_) for n_ in (s.get("notes") or [])]
    return items


def render_shared_notes(results):
    """Every warning and processing note once, grouped across recordings, behind one click."""
    import re as _re
    groups = {}
    num = r"[-+−]?\d[\d.,:]*"
    for r in results:
        for kind, text in _note_items(r.get("settings")):
            key = (kind, _re.sub(num, "#", str(text)))
            g = groups.setdefault(key, {"texts": [], "recs": []})
            g["texts"].append(str(text))
            g["recs"].append(str(r["name"]))
    if not groups:
        return

    def merged(texts):
        """One text; numbers that differ between recordings become '…' (each recording's own values are in its"""
        parts = [_re.split(f"({num})", t) for t in texts]
        out = []
        for i, piece in enumerate(parts[0]):
            if i % 2 == 1 and any(len(p_) <= i or p_[i] != piece for p_ in parts[1:]):
                out.append("…")
            else:
                out.append(piece)
        return "".join(out)
    n_warn = sum(1 for (k, _) in groups if k == "warning")
    label = f"Processing notes ({n_warn} warning{'s' if n_warn != 1 else ''})" if n_warn else "Processing notes"
    with st.expander(label, expanded=False):
        n = len(results)
        for (kind, _), g in sorted(groups.items(), key=lambda kv: kv[0][0] != "warning"):
            who = (f"all {n} recordings" if len(g["recs"]) == n and n > 1 else ", ".join(g["recs"]))
            th.note(merged(g["texts"]) + f"<br><span style='opacity:.75'>Applies to: {who}</span>",
                    kind="warn" if kind == "warning" else "")


METHODS_DOC = LIB / "methods.md"

PIPELINE_LABELS = ["Douglass et al. 2025 (paper, default)", "Robust isosbestic",
                   "pyPhotometry / Akam & Walton (bleaching-corrected)"]
PIPELINE_CODES = {"douglass2025": PIPELINE_LABELS[0], "robust2025": PIPELINE_LABELS[1],
                  "pyphotometry": PIPELINE_LABELS[2]}
PIPELINE_NAMES = {"douglass2025": "Douglass et al. 2025", "robust2025": "Robust isosbestic",
                  "pyphotometry": "pyPhotometry (bleaching-corrected)"}


SENSOR_LABELS = ["GCaMP (405 nm is close to isosbestic)", "GRAB / dLight sensor (405 nm is NOT isosbestic)",
                 "Other / not sure"]
SENSOR_CODES = {"gcamp": SENSOR_LABELS[0], "grab": SENSOR_LABELS[1], "other": SENSOR_LABELS[2]}


def _settings_widgets_from_results(results):
    """Widget values that reproduce how these results were processed (for analyses opened from a file)."""
    s = next((r.get("settings") or {} for r in results
              if (r.get("settings") or {}).get("pipeline") in PIPELINE_CODES), None)
    if not s:
        return {}
    out = {"proc_pipeline": PIPELINE_CODES[s["pipeline"]]}
    fw = s.get("fit_window_sec")
    out["proc_fit_a"], out["proc_fit_b"] = (float(fw[0]) / 60.0, float(fw[1]) / 60.0) if fw else (0.0, 0.0)
    if s.get("sensor") in SENSOR_CODES:
        out["proc_sensor"] = SENSOR_CODES[s["sensor"]]
    if s.get("fit_method") in ("ols", "irls"):
        out["proc_fit"] = "IRLS robust fit (Huber)" if s["fit_method"] == "irls" else "OLS linear best fit (paper)"
    if s.get("negative_slope_policy") in ("zero", "allow"):
        out["proc_slope_guard"] = s["negative_slope_policy"] == "zero"
    for k, w, f in (("median_kernel_samples", "proc_med_k", int), ("lowpass_hz", "proc_lp", float),
                    ("f0_lowpass_hz", "proc_f0", float), ("signal_background", "proc_bg", float)):
        if isinstance(s.get(k), (int, float)) and not isinstance(s.get(k), bool):
            out[w] = f(s[k])
    if isinstance(s.get("long_term_smooth_sec"), (int, float)):
        out["proc_smooth"] = float(s["long_term_smooth_sec"]) / 60.0
    return out


def _control_subtracted(settings):
    s = settings or {}
    if s.get("control_used") is not None:
        return bool(s["control_used"])
    slope = s.get("fit_slope_used")
    return isinstance(slope, (int, float)) and np.isfinite(slope) and slope != 0


def _snapshot_signals(results, roi):
    snap = {}
    for r in results:
        df = r.get("df")
        col = f"{roi}_dFF"
        if df is None or col not in df.columns:
            continue
        snap[r["name"]] = (df["time_sec"].to_numpy(float)[::5], df[col].to_numpy(float)[::5],
                           (r.get("settings") or {}).get("pipeline"), _control_subtracted(r.get("settings")))
    return snap


def _change_report(prev, results, roi):
    """How much the signals moved after a change of processing settings, in words."""
    rs, dz, n, ctl_old, ctl_new, pipes_old, pipes_new = [], [], 0, 0, 0, set(), set()
    for r in results:
        old = prev.get(r["name"])
        df = r.get("df")
        if old is None or df is None or f"{roi}_dFF" not in df.columns:
            continue
        t_old, d_old, p_old, c_old = old
        t_new, d_new = df["time_sec"].to_numpy(float)[::5], df[f"{roi}_dFF"].to_numpy(float)[::5]
        m = min(len(t_old), len(t_new))
        if m < 50 or np.nanmax(np.abs(t_old[:m] - t_new[:m])) > 1.0:
            continue
        a, b = d_old[:m], d_new[:m]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 50 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
            continue
        za, zb = (a[ok] - a[ok].mean()) / a[ok].std(), (b[ok] - b[ok].mean()) / b[ok].std()
        rs.append(float(np.corrcoef(za, zb)[0, 1]))
        dz.append(float(np.mean(np.abs(za - zb))))
        n += 1
        ctl_old += bool(c_old)
        ctl_new += _control_subtracted(r.get("settings"))
        pipes_old.add(PIPELINE_NAMES.get(p_old, str(p_old)))
        pipes_new.add(PIPELINE_NAMES.get((r.get("settings") or {}).get("pipeline"), "?"))
    if not n:
        return None
    txt = (f"Updated {n} recording(s): now <b>{', '.join(sorted(pipes_new))}</b> (before: {', '.join(sorted(pipes_old))}). "
           f"The new dF/F follows the old one with r = {np.median(rs):.3f} (median); after z-scoring, points moved by "
           f"{np.median(dz):.2f} SD on average (largest recording: {max(dz):.2f} SD).")
    if np.median(dz) < 0.15:
        txt += (" That is a small change, which is expected: the methods differ mainly in how the 405 control is "
                f"used, and the 405 control was subtracted in {ctl_new} of {n} recording(s) now "
                f"({ctl_old} before); where it is not subtracted (its fit was negative or it moved against the "
                "signal), both methods start from the same 465 signal. Slow trends (bleaching) are "
                "where they differ most; z-scored and event-aligned graphs remove most of that.")
    return txt


def reprocess_saved_results(results, roi, settings):
    """Re-run processing on the saved signals of recordings whose original files are not loaded."""
    out, done, failed = [], 0, []
    for r in results:
        df = r.get("df")
        sc, uc = f"{roi}_sig_raw", f"{roi}_uv_raw"
        if df is None or sc not in df.columns or uc not in df.columns:
            out.append(r)
            if df is not None:
                failed.append(r["name"])
            continue
        try:
            rr = pc.reprocess_saved(df["time_sec"].to_numpy(float), df[sc].to_numpy(float), df[uc].to_numpy(float),
                                    settings, old_dff=df[f"{roi}_dFF"].to_numpy(float) if f"{roi}_dFF" in df else None,
                                    old_z=df[f"{roi}_z_dFF"].to_numpy(float) if f"{roi}_z_dFF" in df else None)
        except Exception:
            out.append(r)
            failed.append(r["name"])
            continue
        new = df.copy()
        cols = {"uv_filt_10Hz_lowpass": "ctl_filt", "uv_filt": "ctl_filt", "sig_filt_10Hz_lowpass": "sig_filt",
                "sig_filt": "sig_filt", "uv_fit": "ctl_fit", "deltaF": "deltaF", "F0_0p001Hz": "F0_trace",
                "F0_trace": "F0_trace", "dFF": "dFF", "DF_F0": "dFF", "z_dFF": "z_dFF",
                "dFF_30min_mean": "dFF_30min_mean", "z_dFF_30min_mean": "z_dFF_30min_mean"}
        for suffix, k in cols.items():
            if f"{roi}_{suffix}" in new.columns or suffix in ("dFF", "z_dFF", "deltaF"):
                new[f"{roi}_{suffix}"] = rr[k]
        new[f"{roi}_dFF_percent"] = 100.0 * rr["dFF"]
        for side, raw in (("uv", uc), ("sig", sc)):
            if f"{roi}_{side}_median_filtered" in new.columns:
                new[f"{roi}_{side}_median_filtered"] = new[raw]
        res = rr["res"]
        fi, cfg = res["fit_info"], res["settings"]
        st_new = dict(r.get("settings") or {})
        keep_w = [w for w in (st_new.get("warnings") or [])
                  if not any(k in str(w).lower() for k in pc.PROCESS_WORDS)]
        st_new.update({k: cfg.get(k) for k in ("median_kernel_samples", "lowpass_hz", "fit_method",
                                                 "negative_slope_policy", "f0_lowpass_hz", "long_term_smooth_sec",
                                                 "signal_background", "control_background") if k in cfg})
        st_new.update({"pipeline": res["pipeline_used"], "fit_slope_used": res["slope"],
                       "fit_intercept_used": res["intercept"], "fit_slope_unconstrained": fi.get("raw_slope"),
                       "fit_slope_clamped": fi.get("slope_clamped"), "control_used": fi.get("control_used"),
                       "control_agreement_r": fi.get("control_agreement_r"),
                       "baseline_method": fi.get("baseline_method"), "fit_R2": fi.get("r2"),
                       "pearson_r_405_vs_465": fi.get("pearson_r_405_465"), "F0_median_volts": res.get("F0"),
                       "warnings": keep_w + list(res.get("warnings") or []),
                       "reprocessed_from": (f"the saved {rr['fs']:.3g}-samples/s signals (original file not loaded); "
                                            "no median filter, z-scores scaled like the full-rate originals")})
        nr = dict(r)
        nr["df"], nr["settings"] = new, st_new
        out.append(nr)
        done += 1
    return out, done, failed




def render_methods_doc(key):
    if METHODS_DOC.exists():
        st.markdown(METHODS_DOC.read_text(encoding="utf-8"))
    else:
        st.info("lib/methods.md was not found.")


if "results" not in st.session_state:
    st.session_state["results"] = []
if "num_exclusions" not in st.session_state:
    st.session_state["num_exclusions"] = 0
if "num_events" not in st.session_state:
    st.session_state["num_events"] = 0

GRAPH_TARGET_OPTIONS = [
    "All graphs",
    "Overview",
    "Raw channels",
    "Main dFF",
    "Z-score sliding mean",
    "Z-score range analysis",
    "Feeding (FED3)",
]


def _register_spans(recs):
    """Remember each loaded recording's clock start and length (before any crop) for typed clock times."""
    tp.SPANS.clear()
    tp.ANCHORS.clear()
    for _r in recs or []:
        try:
            _cs = gt.clock_start_of(_r["df"], _r.get("settings"))
            _t = pd.to_numeric(_r["df"]["time_sec"], errors="coerce")
            tp.SPANS[str(_r["name"])] = (_cs, float(_t.max()) if len(_t) else 0.0)
        except Exception:
            continue


_register_spans(st.session_state.get("results", []))

recording_target_options = ["All recordings"] + [
    str(r.get("name", f"Recording {i+1}"))
    for i, r in enumerate(st.session_state.get("results", []))
]

def _open_analysis(source, label):
    try:
        with st.spinner(f"Opening {label}..."):
            loaded = session_io.load(source)
            session_io.apply(st.session_state, loaded)
            st.session_state["_pp_restore_widgets"].update(
                _settings_widgets_from_results(loaded["results"] + loaded["derived"]))
            for _k in ("_proc_sig_run", "_proc_note", "_fl_cache"):
                st.session_state.pop(_k, None)
            st.session_state["_res_gen"] = st.session_state.get("_res_gen", 0) + 1
        st.session_state["_pp_open_msg"] = (f"Opened **{loaded['name'] or label}** (saved {loaded['saved_at']}): "
                                            f"{len(loaded['results']) + len(loaded['derived'])} recording(s).")
    except Exception as e:
        st.session_state["_pp_open_msg"] = f":red[Could not open {label}: {e}]"
    st.rerun()


_qp_open = st.query_params.get("open")
if _qp_open:
    st.query_params.clear()
    _qp_path = Path(str(_qp_open))
    if _qp_path.suffix.lower() == session_io.EXT and _qp_path.is_file():
        _open_analysis(str(_qp_path), _qp_path.name)


def _save_open_panel():
    res_now = st.session_state.get("results", [])
    with st.expander("💾 Save or open an analysis", expanded=bool(st.session_state.get("_pp_open_msg"))):
        msg = st.session_state.pop("_pp_open_msg", None)
        if msg:
            st.markdown(msg)
        if res_now:
            first = str(res_now[0].get("name", "analysis")).split("-20")[0]
            nm = st.text_input("Name", f"{first} {pd.Timestamp.now():%Y-%m-%d}", key="pp_save_name")
            staged_now = {k: v for k, v in st.session_state.get("staged", {}).items() if Path(v).exists()}
            fed_now = {k: v for k, v in st.session_state.get("fed_staged", {}).items() if Path(v).exists()}
            _orig_mb = sum(Path(v).stat().st_size for v in staged_now.values()) / 1e6
            inc = st.checkbox(f"Include the original recordings (+{_orig_mb:.0f} MB)" if staged_now else
                              "Include the original recordings", value=False, key="pp_save_inputs",
                              disabled=not staged_now,
                              help="Not needed to reopen the analysis. Without them, changing the processing "
                                   "method later re-processes the saved 1-second signals, which gives nearly the "
                                   "same result; include them to re-run from the full-rate recordings.")

            if not inc and staged_now:
                _fed_in_staged = {str(x) for x in intake.classify([Path(v) for v in staged_now.values()])["fed"]}
                for _k, _v in staged_now.items():
                    if str(Path(_v)) in _fed_in_staged:
                        fed_now.setdefault(_k, _v)

            def _write(target):
                session_io.save(target, name=nm, results=res_now,
                                derived=st.session_state.get("derived_results", []),
                                state=session_io.snapshot_state(st.session_state), inputs=staged_now,
                                fed_files=fed_now, include_inputs=inc, app_version=APP_VERSION)

            desk = session_io.desktop()
            if desk is not None:
                if st.button("Save to Desktop", type="primary", width="stretch", key="pp_save_desk"):
                    try:
                        with st.spinner("Saving..."):
                            out = session_io.unique_path(desk, nm)
                            _write(out)
                        st.success(f"Saved **{out.name}** on your Desktop ({out.stat().st_size / 1e6:.1f} MB). "
                                   "Double-click it, or open it here, to come back to this analysis.")
                    except Exception as e:
                        st.error(f"Could not save: {e}")

            def _bytes():
                buf = io.BytesIO()
                _write(buf)
                return buf.getvalue()

            gt.download_button("Download the analysis file", data=_bytes,
                               file_name=f"{session_io.safe_filename(nm)}{session_io.EXT}",
                               mime="application/zip", width="stretch", key="pp_save_dl")
            st.caption("Saves the recordings, results, groups, baselines, events and graph settings in one "
                       f"`{session_io.EXT}` file.")
        else:
            st.caption("Run an analysis to save it here.")
        st.divider()
        found = session_io.find_saved()
        if found:
            labels = [f"{p.stem}  ·  {p.parent.name}  ·  {pd.Timestamp(p.stat().st_mtime, unit='s'):%d %b %H:%M}"
                      for p in found]
            pick = st.selectbox("Saved analyses on this computer", range(len(found)), format_func=lambda i: labels[i],
                                key="pp_open_pick")
            if st.button("Open this analysis", width="stretch", key="pp_open_btn"):
                _open_analysis(str(found[pick]), found[pick].name)
        up = st.file_uploader(f"Or open a {session_io.EXT} file", type=[session_io.EXT.strip(".")],
                              key=f"pp_open_up_{st.session_state.get('pp_open_gen', 0)}")
        if up is not None:
            st.session_state["pp_open_gen"] = st.session_state.get("pp_open_gen", 0) + 1
            _open_analysis(up, up.name)


with st.sidebar:
    updater.panel()
    _save_open_panel()
    with st.expander("Inputs", expanded=True):
        st.session_state.setdefault("upload_gen", 0)
        st.session_state.setdefault("staged", {})
        _new_files = st.file_uploader(
            "Upload files or one ZIP",
            type=["ppd", "csv", "zip", "json", "xlsx", "xlsm"],
            accept_multiple_files=True,
            key=f"uploader_{st.session_state['upload_gen']}",
            help="pyPhotometry .ppd files (or CSV recordings with their .json), Plexon CSV exports with their "
                 "event CSVs, FED3 controller files, linear maze event times (the lab workbook or "
                 "linear_maze_events.csv), or ONE ZIP holding any of these (a zipped FED3_data folder "
                 "inside it is fine). Everything is sorted automatically: FED3 files go to the feeding data, "
                 "snapshots are used only when the finished recording is missing.",
        )
        if _new_files:
            if "stage_dir" not in st.session_state or not Path(st.session_state["stage_dir"]).exists():
                st.session_state["stage_dir"] = tempfile.mkdtemp(prefix="pyphot_")
            _had_zip = False
            for _f in _new_files:
                _dst = Path(st.session_state["stage_dir"]) / safe_name(_f.name)
                with open(_dst, "wb") as _fh:
                    _fh.write(_f.getbuffer())
                if _dst.suffix.lower() == ".zip":
                    _had_zip = True
                    _unz = Path(st.session_state["stage_dir"]) / "unzipped"
                    _unz.mkdir(exist_ok=True)
                    for _x in intake.expand([_dst], _unz):
                        _rel = _x.relative_to(_unz).as_posix() if _unz in _x.parents else _x.name
                        st.session_state["staged"][_rel] = str(_x)
                    try:
                        _dst.unlink()
                    except OSError:
                        pass
                else:
                    st.session_state["staged"][_f.name] = str(_dst)
            del _new_files, _f
            st.session_state["upload_gen"] += 1
            if _had_zip or st.session_state.get("auto_run_on", True):
                st.session_state["auto_run"] = True
            st.rerun()
        _staged = {k: v for k, v in st.session_state["staged"].items() if Path(v).exists()}
        st.session_state["staged"] = _staged
        INTAKE = intake.classify([Path(v) for v in _staged.values()])
        if _staged:
            _shown = INTAKE["photometry"] + INTAKE["csv"]
            st.caption("Ready for analysis:")
            for _path in _shown[:12]:
                st.caption(f"• `{_path.name}` ({_path.stat().st_size / 1e6:.1f} MB)")
            if len(_shown) > 12:
                st.caption(f"… and {len(_shown) - 12} more.")
            if INTAKE["fed"]:
                st.caption(f"FED3 files: {len(INTAKE['fed'])} (added to *FED3 feeding data* automatically).")
            if INTAKE["maze"]:
                st.caption(f"Linear maze event files: {len(INTAKE['maze'])} (used in *Display → Linear maze analysis*).")
            if INTAKE["skipped"]:
                with st.popover(f"{len(INTAKE['skipped'])} file(s) not used", width="stretch"):
                    for _n, _why in INTAKE["skipped"]:
                        st.markdown(f"- `{_n}`: {_why}")
            if st.button("Remove these files", key="clear_staged"):
                for _path in _staged.values():
                    try:
                        Path(_path).unlink()
                    except OSError:
                        pass
                st.session_state["staged"] = {}
                st.session_state.pop("fed_data", None)
                st.rerun()
        st.toggle("Run automatically when files are added", value=True, key="auto_run_on",
                  help="Starts the analysis as soon as files (or a ZIP) are uploaded. Turn off to change "
                       "settings first and then press Run.")
        uploaded_files = INTAKE["photometry"] + INTAKE["csv"]
        PYPHOT_CSV = {p for p in INTAKE["photometry"] if p.suffix.lower() == ".csv"}
        AUTO_FED_FILES = [str(p) for p in INTAKE["fed"]]
        MAZE_FILES = [str(p) for p in INTAKE["maze"]]

        PLEXON_OPTS = None
        _csv_kind = {p: plexon.sniff(p) for p in uploaded_files
                     if p.suffix.lower() == ".csv" and p not in PYPHOT_CSV}
        _plx = [p for p, k in _csv_kind.items() if k == "photometry"]
        _evf = [p for p, k in _csv_kind.items() if k == "events"]
        if _plx or _evf:
            _ans = st.radio("These look like Plexon files. Are they?", ["Yes", "No"], index=0, horizontal=True,
                            key="plexon_answer",
                            help="Plexon Multi-Wavelength Photometry System CSV exports (columns Frame, timestamp, "
                                 "RawF_465_F1, RawF_410_F1 …) and their event lists (Event, Start Time, End Time).")
            st.caption(f"Detected: {len(_plx)} Plexon photometry file(s), {len(_evf)} event file(s)"
                       + (f", {len(_csv_kind) - len(_plx) - len(_evf)} other CSV file(s)"
                          if len(_csv_kind) - len(_plx) - len(_evf) else "") + ".")
            if _ans == "Yes":
                if _plx:
                    _ch = plexon.channels(plexon._cols(plexon.header_of(_plx[0], 1)[0]))
                    _fib = list(_ch) or ["F1"]
                    _c = st.columns(3)
                    _fibre = _c[0].selectbox("Fibre", _fib, key="plx_fibre")
                    _waves = _ch.get(_fibre, ["465", "410"])
                    _sd, _cd = plexon.default_pair(_waves)
                    _sig_nm = _c[1].selectbox("Signal nm", _waves, index=_waves.index(_sd), key="plx_sig")
                    _ctl_nm = _c[2].selectbox("Control nm", _waves, index=_waves.index(_cd), key="plx_ctl")
                    _bg_on = st.checkbox("Subtract the camera dark level", True, key="plx_bg",
                                         help="Plexon cameras read about 15 with no fluorescence at all (the "
                                              "level of an unused, flat channel). Left in, it makes every dF/F "
                                              "several times too small. The level is read from each file; if "
                                              "no flat unused channel exists, nothing is subtracted.")
                    PLEXON_OPTS = {"fibre": _fibre, "signal": _sig_nm, "control": _ctl_nm, "background": _bg_on}
                elif not _evf:
                    st.warning("None of the CSV files looks like a Plexon export (no RawF_<nm>_F<k> columns).")
        _rec_stems = [p.stem for p in uploaded_files if p not in _evf]
        _match = plexon.match_events([p.name for p in _evf], _rec_stems)
        file_events = {}
        for _p in _evf:
            _r = _match.get(_p.name)
            if _r:
                try:
                    file_events.setdefault(_r, []).extend(plexon.read_events(_p))
                except Exception as _e:
                    st.warning(f"Could not read events from {_p.name}: {_e}")
        _unmatched = [p.name for p in _evf if not _match.get(p.name)]
        if _unmatched:
            st.warning("Event files with no recording of the same name: " + ", ".join(_unmatched))
        if MAZE_FILES:
            try:
                _mz_ev, _ = maze_view.events_for([{"name": n, "df": pd.DataFrame({"time_sec": [np.inf]})}
                                                  for n in _rec_stems], MAZE_FILES)
                st.session_state["maze_conditions"] = {
                    _n: _c for _n, _c in zip(_mz_ev["recording"], _mz_ev["condition"]) if _c}
                st.session_state["maze_mice"] = {_n: _m for _n, _m in zip(_mz_ev["recording"], _mz_ev["mouse"]) if _m}
                for _r, _evs in maze_view.as_file_events(_mz_ev).items():
                    file_events.setdefault(_r, []).extend(_evs)
            except Exception as _e:
                st.warning(f"Could not read the linear maze event file: {_e}")
        st.session_state["file_events"] = file_events
        EVENT_FILES = set(_evf)

        roi_typed = st.text_input("ROI name (optional)", value="", placeholder="e.g. ARC or BLA",
                                  help="Only a label for the brain region, used in column and file names. "
                                       "Leave empty if you do not need one.").strip()
        roi_name = roi_typed or ROI_FALLBACK
        scale_mode = st.selectbox("Auto y-axis scaling", ["full", "robust", "none"], index=0)
        save_full = st.checkbox("Save full 20 Hz processed CSV for PPD runs", value=False)

    with st.expander("FED3 feeding data", expanded=False):
        st.caption("The zipped FED3_data folder from the FED3 controller, or its "
                   "*_data.csv / *_pc_events.csv / session_info.json files. Animals are "
                   "matched to recordings by their ID (m10, m11 ...).")
        st.session_state.setdefault("fed_gen", 0)
        st.session_state.setdefault("fed_staged", {})
        _fed_new = st.file_uploader("FED3 files", type=["zip", "csv", "json"],
                                    accept_multiple_files=True,
                                    key=f"fed_uploader_{st.session_state['fed_gen']}")
        if _fed_new:
            if "fed_dir" not in st.session_state or not Path(st.session_state["fed_dir"]).exists():
                st.session_state["fed_dir"] = tempfile.mkdtemp(prefix="pyphot_fed_")
            _inbox = Path(st.session_state["fed_dir"]) / "inbox"
            _inbox.mkdir(exist_ok=True)
            for _f in _fed_new:
                _dst = _inbox / safe_name(_f.name)
                with open(_dst, "wb") as _fh:
                    _fh.write(_f.getbuffer())
                st.session_state["fed_staged"][_f.name] = str(_dst)
            st.session_state.pop("fed_data", None)
            st.session_state["fed_gen"] += 1
            st.rerun()
        _fed_files = {k: v for k, v in st.session_state["fed_staged"].items() if Path(v).exists()}
        for _p in AUTO_FED_FILES:
            _fed_files.setdefault(f"{Path(_p).parent.name}/{Path(_p).name}", _p)
        if _fed_files:
            _sig = tuple(sorted(_fed_files.values()))
            if st.session_state.get("fed_sig") != _sig:
                st.session_state.pop("fed_data", None)
            if "fed_data" not in st.session_state:
                if "fed_dir" not in st.session_state or not Path(st.session_state["fed_dir"]).exists():
                    st.session_state["fed_dir"] = tempfile.mkdtemp(prefix="pyphot_fed_")
                _work = Path(st.session_state["fed_dir"]) / f"read_{abs(hash(_sig)) % 10**8}"
                st.session_state["fed_data"] = fed3.load_fed(list(_fed_files.values()), _work)
                st.session_state["fed_sig"] = _sig
            _fd = st.session_state["fed_data"]
            _names = list(_fed_files)
            st.caption(f"{len(_fed_files)} file(s): " + ", ".join(f"`{k}`" for k in _names[:6])
                       + (f" and {len(_names) - 6} more" if len(_names) > 6 else "")
                       + f" → {', '.join(_fd.animals) or 'no animals found'}")
            if st.button("Remove FED3 files", key="fed_clear"):
                st.session_state["fed_staged"] = {}
                st.session_state.pop("fed_data", None)
                st.session_state.pop("fed_sig", None)
                if AUTO_FED_FILES:
                    st.caption("FED3 files that came with the main upload stay until those are removed.")
                st.rerun()
    FED_DATA = st.session_state.get("fed_data")

    with st.expander("Processing method (formulas)", expanded=False):
        st.caption(
            "Defaults reproduce Douglass et al. 2025 Cell Metabolism (STAR Methods). For a recording with a lasting "
            "change part-way through (fast then refeed, pup removal), choose the Robust pipeline and set the "
            "control-fit reference period below. "
            "See the **Methods & math** tab for every formula. Changing anything here updates the "
            "loaded recordings straight away."
        )
        pipeline_label = st.selectbox(
            "Pipeline",
            PIPELINE_LABELS,
            index=0, key="proc_pipeline",
            help=("Douglass et al. 2025 (default): dF/F0 = (465 - fitted 405) / F0, F0 = 0.001 Hz low-pass of "
                  "465. "
                  "Robust: the control is fitted to the signal with a robust (Tukey bisquare) fit and "
                  "dF/F = (signal - fitted control) / fitted control (Lerner 2015; Keevers & "
                  "Jean-Richard-dit-Bressel 2025; Simpson et al. 2024). If the control moves against the "
                  "signal it is not a valid control, so it is not subtracted and only bleaching is removed. "
                  "pyPhotometry: double-exponential bleaching fit removed first, then the same "
                  "405 regression, dF/F = corrected / bleaching curve."),
        )
        control_use_label = st.selectbox(
            "Use the control channel (robust pipeline)",
            ["Automatic (recommended)", "Always", "Never"], index=0, key="proc_control_use",
            help=("Automatic: the control is subtracted only when it behaves like a control (positive "
                  "fit, and its fast changes do not run opposite to the signal's). 'Never' analyses the "
                  "signal alone, e.g. for sensors with no usable isosbestic wavelength."),
        )
        _fw = st.columns(2)
        fit_a = _fw[0].number_input(
            "Control fit: reference period from (min)", 0.0, 100000.0, 0.0, 5.0, key="proc_fit_a",
            help=("For recordings with a lasting change part-way through (fast then refeed, pup removal, an "
                  "injection): fit the control to the signal only on the period BEFORE the change, and apply that "
                  "fit to the whole recording. Fitted over the whole recording, a lasting change that coincides "
                  "with bleaching is partly removed as if it were bleaching (a true 30 % step reads as 15 to "
                  "20 %). Leave both at 0 to fit the whole recording. Works with the Robust and Douglass "
                  "pipelines; use Robust for lasting changes, because the Douglass F0 follows the signal and "
                  "rescales a lasting change."))
        fit_b = _fw[1].number_input("to (min)", 0.0, 100000.0, 0.0, 5.0, key="proc_fit_b",
                                    help="End of the reference period, in minutes from the start of the recording.")
        sensor_label = st.selectbox(
            "Sensor", SENSOR_LABELS, index=0, key="proc_sensor",
            help=("405 nm is close to the isosbestic point of GCaMP, so it works as a control. For GRAB and dLight "
                  "sensors the isosbestic point is elsewhere (about 440 nm for several GRAB sensors), so the 405 "
                  "channel carries part of the signal and subtracting it distorts the result. The sensor is saved "
                  "with the analysis, and a warning is shown when the control is used with such a sensor."))
        bg_volts = st.number_input(
            "Background to subtract (pyPhotometry, V)", 0.0, 10.0, 0.0, 0.001, format="%.4f", key="proc_bg",
            help=("Light that is not fluorescence, e.g. the detector reading with the LEDs on and the "
                  "patch cord in the dark. pyPhotometry's pulsed modes already subtract ambient light, so "
                  "leave 0 unless you measured one. Plexon camera files are handled separately."),
        )
        fit_label = st.selectbox(
            "405 → 465 fit",
            ["OLS linear best fit (paper)", "IRLS robust fit (Huber)"],
            index=0, key="proc_fit",
            help="The paper uses an ordinary least-squares 'linear best fit'.",
        )
        slope_guard = st.checkbox(
            "Reject negative 405 slopes (recommended)", value=True, key="proc_slope_guard",
            help=("Motion moves 405 and 465 the same way, so a real artefact fit has a "
                  "positive slope. A negative slope means the fit is eating real signal; "
                  "when this is on, the slope is set to 0 and a warning is shown."),
        )
        med_k = st.number_input(
            "Median filter kernel (samples, 0 = off)", 0, 101, int(pc.DEFAULTS["median_kernel_samples"]), 2,
            key="proc_med_k",
            help="Paper: 'median-filtered' (size not stated). pyPhotometry convention: 5 samples.",
        )
        lp_hz = st.number_input("Low-pass cutoff (Hz)", 0.1, 100.0, float(pc.DEFAULTS["lowpass_hz"]), 0.5, key="proc_lp",
                                help="Paper: 10 Hz. At 20 Hz sampling this is the Nyquist limit, i.e. no-op.")
        f0_hz = st.number_input("F0 low-pass cutoff (Hz)", 0.0001, 0.1, float(pc.DEFAULTS["f0_lowpass_hz"]),
                                0.0005, format="%.4f", key="proc_f0", help="Paper: 0.001 Hz (period ≈ 16.7 min).")
        smooth_min = st.number_input("Long-term running average (min)", 1.0, 240.0, 30.0, 1.0, key="proc_smooth",
                                     help="Paper: 30-minute running average.")
        export_choice = st.selectbox(
            "Graph/CSV time resolution for .ppd",
            ["auto", "20", "10", "5", "1"], index=0, key="proc_export",
            help="auto = full rate for short files, 1 Hz for multi-day files.",
        )
        clock_label = st.selectbox(
            "Time axis for PC-timestamped .ppd files",
            ["Automatic (recommended)",
             "Sample clock, anchored to PC start time",
             "Per-sample PC timestamps"],
            index=0, key="proc_clock",
            help=("Automatic: files from the new acquisition build (16 Nov 2026 on) stamp every "
                  "sample with the Windows system clock, the same clock as FED3 PC_Timestamp, so the "
                  "time axis follows those stamps. Older files stamped samples with the performance "
                  "counter, which drifted 2.4 s/day from the wall clock, so for them the sample clock "
                  "(anchored to the PC time of the first sample) is used. Lost samples are detected "
                  "either way. Files without PC timestamps use the sample clock and the header start time."),
        )
    PROC_SETTINGS = {
        "clock_source": ("pc" if clock_label.startswith("Per-sample") else
                         "sample" if clock_label.startswith("Sample") else "auto"),
        "pipeline": ("pyphotometry" if pipeline_label.startswith("pyPhotometry") else
                     "robust2025" if pipeline_label.startswith("Robust") else "douglass2025"),
        "control_use": {"Automatic (recommended)": "auto", "Always": "always", "Never": "never"}[control_use_label],
        "fit_window_sec": (float(fit_a) * 60.0, float(fit_b) * 60.0) if fit_b > fit_a else None,
        "sensor": {v: k for k, v in SENSOR_CODES.items()}[sensor_label],
        "signal_background": float(bg_volts),
        "control_background": float(bg_volts),
        "fit_method": "irls" if fit_label.startswith("IRLS") else "ols",
        "negative_slope_policy": "zero" if slope_guard else "allow",
        "median_kernel_samples": int(med_k),
        "median_filter_sec": 0.0,
        "lowpass_hz": float(lp_hz),
        "f0_lowpass_hz": float(f0_hz),
        "long_term_smooth_sec": float(smooth_min) * 60.0,
    }

    with st.expander("Graph display", expanded=False):
        graph_size = st.selectbox("Graph size", ["Normal", "Large", "Maximized"], index=0)
        detail_label = st.selectbox(
            "Graph detail", list(gt.DETAIL_OPTIONS), index=list(gt.DETAIL_OPTIONS).index(gt.DEFAULT_DETAIL),
            help=("Long recordings are thinned before they are drawn: each short stretch keeps "
                  "its first, last, highest and lowest point, so every peak and trough you "
                  "can see is still there. Only the drawing is thinned; calculations, peak "
                  "values and downloads use every sample. More points = slower pages."),
        )
        MAX_POINTS = gt.DETAIL_OPTIONS[detail_label]
        focus_mode = st.checkbox("Maximize one graph only", value=False)
        focus_graph = st.selectbox(
            "Graph to maximize",
            ["Overview", "Raw channels", "Main dFF", "Z-score sliding mean", "Z-score range analysis"],
            index=0,
            disabled=not focus_mode,
        )
        gt.TIME_LABELS = st.selectbox(
            "Time labels on graphs", gt.TIME_LABEL_OPTIONS, index=0, key="time_labels",
            help="Clock + recording time: each tick shows the clock time and, below it in grey, the time into "
                 "the recording. Applies to every time axis (one recording, Feeding, Group analysis). Files "
                 "without a clock (Plexon) always show recording time.")
        _lc = st.columns(2)
        _off_txt = _lc[0].text_input("Lights off", "10:00 AM", key="lights_off_global",
                                     help="Start of the dark phase (default reversed cycle: 10 AM).")
        _on_txt = _lc[1].text_input("Lights on", "10:00 PM", key="lights_on_global",
                                    help="End of the dark phase (default 10 PM).")
        _off_h, _on_h = gt.parse_tod(_off_txt), gt.parse_tod(_on_txt)
        if _off_h is None or _on_h is None or _off_h == _on_h:
            st.error("Lights on/off not understood; using lights off 10 AM, on 10 PM.")
            _off_h, _on_h = 10.0, 22.0
        gt.LIGHTS_OFF_H, gt.LIGHTS_ON_H = float(_off_h), float(_on_h)
        _smc = st.columns([1.1, 1])
        gt.SM_MODE = _smc[0].selectbox(
            "Sliding mean on dF/F and z graphs", gt.SM_CHOICES, index=0, key="sm_mode_global",
            help="Automatic: on for long recordings (≥ 1 h), off for short ones and event-aligned graphs. "
                 "Each graph also has its own switch and window, so you can change any single graph.")
        gt.SM_WINDOW = _smc[1].text_input("Window", "Automatic", key="sm_window_global",
                                          help="H:MM:SS (e.g. 0:00:10 or 0:30:00), or Automatic (about 1/50 of "
                                               "the time shown, at most 30 min).")
        gt.SM_TRAILING = st.radio("Sliding-mean window", gt.SM_ALIGN, index=0, key="sm_align_global",
                                  help="Centred: each point is the mean of the window around it (peaks stay at their "
                                       "true time). Past only: the mean of the window before it (never uses later "
                                       "data, but changes show up half a window later).") == gt.SM_ALIGN[1]
        gt.SM_SHOW_SIGNAL = st.checkbox("Show the signal under the sliding mean", value=True, key="sm_sig_global")
        show_event_labels = st.checkbox("Show event labels above graphs", value=True)
        show_hidden_region_shading = st.checkbox("Mark hidden regions with pale gray shading", value=True)
        st.caption("Mouse/trackpad scroll zoom is disabled. Use graph size/focus mode to view graphs larger.")

    with st.expander("Graph colors", expanded=False):
        st.caption("These colors apply across all graph tabs unless an event/range has its own color.")
        st.color_picker("465 raw / signal", value=DEFAULT_GRAPH_COLORS["sig_raw"], key="color_sig_raw")
        st.color_picker("405 raw / isosbestic", value=DEFAULT_GRAPH_COLORS["uv_raw"], key="color_uv_raw")
        st.color_picker("Fitted 405", value=DEFAULT_GRAPH_COLORS["uv_fit"], key="color_uv_fit")
        st.color_picker("Delta-F", value=DEFAULT_GRAPH_COLORS["deltaF"], key="color_deltaF")
        st.color_picker("dFF", value=DEFAULT_GRAPH_COLORS["dff"], key="color_dff")
        st.color_picker("Raw z-score", value=DEFAULT_GRAPH_COLORS["raw_z"], key="color_raw_z")
        st.color_picker("Sliding mean z-score", value=DEFAULT_GRAPH_COLORS["z_smooth"], key="color_z_smooth")
        st.color_picker("Default range average line", value=DEFAULT_GRAPH_COLORS["range_average"], key="color_range_average")

    with st.expander("✂️ Crop to a time window", expanded=bool(st.session_state.get("crop_on") or st.session_state.get(
            "_staged_before_crop") or st.session_state.get("_crop_files"))):
        CROP = crop.panel(st.session_state.get("results", []), session_io.desktop(),
                          clock_source=PROC_SETTINGS.get("clock_source", "auto"))
    use_window, start_sec, end_sec = False, None, None

    with st.expander("Lickometer", expanded=False):
        _sb_ok, _sb_msg = _lickometer_status()
        if not _sb_ok:
            st.warning("lickometer.py is out of date - see the Lickometer section.")
        lick_enabled = st.checkbox(
            "Enable lickometer analysis", value=False, key="lick_enabled",
            help="Opens a dedicated lickometer section below the photometry graphs.",
        )
        lick_source = "None"
        lick_file = None
        lick_digital_channel = "digital_1"
        lick_time_unit = "s"
        lick_cfg = dict(lk.LICK_DEFAULTS)
        if lick_enabled:
            lick_source = st.radio(
                "Lick data source",
                ["pyPhotometry digital input", "Upload lick CSV"],
                key="lick_source",
                help="Digital input shares the photometry clock, so no alignment is needed.",
            )
            if lick_source == "pyPhotometry digital input":
                lick_digital_channel = st.selectbox(
                    "Digital channel", ["digital_1", "digital_2"], key="lick_dig_ch"
                )
            else:
                lick_file = st.file_uploader(
                    "Lick CSV", type=["csv"], key="lick_csv",
                    help=(
                        "The layout is detected automatically: LIQ HD raw exports, "
                        "one timestamp per lick, a time column plus 0/1 state "
                        "columns, or per-bin lick counts. Multi-bottle files are "
                        "split per bottle."
                    ),
                )
                lick_time_unit = "auto"

            st.markdown("**Bout detection**")
            lick_cfg["min_inter_lick_sec"] = st.number_input(
                "Debounce / minimum inter-lick interval (s)",
                0.0, 1.0, float(lk.LICK_DEFAULTS["min_inter_lick_sec"]), 0.01,
                key="lick_debounce",
            )
            lick_cfg["inter_bout_sec"] = st.number_input(
                "Gap that separates bouts (s)",
                0.1, 60.0, float(lk.LICK_DEFAULTS["inter_bout_sec"]), 0.1,
                key="lick_ibi",
            )
            lick_cfg["min_licks_per_bout"] = int(st.number_input(
                "Minimum licks per bout", 1, 100,
                int(lk.LICK_DEFAULTS["min_licks_per_bout"]), 1, key="lick_minlicks",
            ))
            lick_cfg["rate_window_sec"] = st.number_input(
                "Lick-rate window (s)", 1.0, 3600.0,
                float(lk.LICK_DEFAULTS["rate_window_sec"]), 1.0, key="lick_ratewin",
            )

            st.markdown("**Peri-event photometry**")
            lick_cfg["pre_sec"] = st.number_input(
                "Seconds before bout onset", 1.0, 300.0,
                float(lk.LICK_DEFAULTS["pre_sec"]), 1.0, key="lick_pre",
            )
            lick_cfg["post_sec"] = st.number_input(
                "Seconds after bout onset", 1.0, 600.0,
                float(lk.LICK_DEFAULTS["post_sec"]), 1.0, key="lick_post",
            )
            lick_cfg["baseline_start_sec"] = st.number_input(
                "Baseline window start (s, relative to onset)",
                -300.0, 0.0, float(lk.LICK_DEFAULTS["baseline_start_sec"]), 0.5,
                key="lick_bl_start",
            )
            lick_cfg["baseline_end_sec"] = st.number_input(
                "Baseline window end (s, relative to onset)",
                -300.0, 0.0, float(lk.LICK_DEFAULTS["baseline_end_sec"]), 0.5,
                key="lick_bl_end",
            )
            lick_norm = st.selectbox(
                "Peri-event normalisation",
                ["baseline_z", "baseline_sub", "none"], key="lick_norm",
                help="baseline_z expresses each trial in SDs of its own pre-onset baseline.",
            )
        else:
            lick_norm = "baseline_z"

    with st.expander("Hide/remove time periods visually", expanded=False):
        th.explain("What is a hidden region?",
                   "A **hidden region** is a stretch of time you choose not to look at, for example while the "
                   "patch cable was being changed, the animal was picked up, or the signal was clipped.\n\n"
                   "* **Blank signal but keep true time axis**: the traces have a gap there, and the time axis "
                   "stays as recorded.\n"
                   "* **Remove rows from visual display**: those samples are left out of the graphs.\n\n"
                   "Either way it changes **only what the graphs show**. The motion correction, dF/F, z-scores "
                   "and the downloaded CSV still use every sample. To really cut the recording, use **Crop** "
                   "instead.", width="stretch")
        if st.button("Clear hidden time periods", width="stretch"):
            st.session_state["num_exclusions"] = 0
        exclusion_mode = st.radio(
            "How to hide selected regions",
            ["Blank signal but keep true time axis", "Remove rows from visual display"],
            index=0,
        )
        exclusion_mode_code = "blank" if exclusion_mode.startswith("Blank") else "remove_rows"
        num_exclusions = st.number_input(
            "Number of time periods to hide",
            min_value=0,
            max_value=20,
            step=1,
            key="num_exclusions",
        )
        visual_exclusions = []
        for i in range(int(num_exclusions)):
            with st.container():
                st.markdown(f"**Hidden region {i + 1} timing**")
                ex_start_hms = st.text_input(f"Hidden region {i + 1} start (HH:MM:SS)", value="00:00:00", key=f"ex_start_hms_{i}")
                ex_end_hms = st.text_input(f"Hidden region {i + 1} end (HH:MM:SS)", value="00:01:00", key=f"ex_end_hms_{i}")
                ex_start, ex_start_err = parse_hms_to_seconds(ex_start_hms, 0.0, f"hidden region {i + 1} start")
                ex_end, ex_end_err = parse_hms_to_seconds(ex_end_hms, 60.0, f"hidden region {i + 1} end")
                if ex_start_err:
                    st.error(ex_start_err)
                if ex_end_err:
                    st.error(ex_end_err)
                if ex_end > ex_start:
                    visual_exclusions.append({
                        "start_sec": ex_start,
                        "end_sec": ex_end,
                        "start_hhmmss": seconds_to_hms(ex_start),
                        "end_hhmmss": seconds_to_hms(ex_end),
                    })
                else:
                    st.warning("End time must be after start time for this hidden region.")

    with st.expander("Event lines / shaded epochs", expanded=False):
        if st.button("Clear event annotations", width="stretch"):
            st.session_state["num_events"] = 0
        num_events = st.number_input(
            "Number of events/epochs",
            min_value=0,
            max_value=50,
            step=1,
            key="num_events",
        )
        event_annotations = []
        for i in range(int(num_events)):
            with st.container():
                st.markdown(f"**Event / epoch {i + 1}: name and timing**")
                name = st.text_input("Event name", value=f"Event {i + 1}", key=f"ev_name_{i}")
                ev_clock = st.radio("Time given as", ["Recording time", "Clock time"], horizontal=True,
                                    key=f"ev_timekind_{i}",
                                    help="Recording time: HH:MM:SS since the recording started (it can be over "
                                         "24 h, e.g. 30:00:00). Clock time: the time of day, e.g. 4pm or 8:25:30 PM; "
                                         "add the day for a recording that runs over more than one day: "
                                         "day 2, 4pm (also day2,4pm, d2 4pm or 4pm day 2). Day 1 is the date the "
                                         "recording started. Each recording places it on its own timeline.")
                clock_start_text = clock_end_text = None
                start_hms = ""
                if ev_clock == "Clock time":
                    clock_start_text = st.text_input("Clock time (e.g. 4pm, or day 2, 4pm)", value="",
                                                     key=f"ev_clock_{i}", placeholder="day 2, 4pm")
                    start, start_time_err = 0.0, None
                else:
                    start_hms = st.text_input("Start time (HH:MM:SS)", value="00:00:00", key=f"ev_start_hms_{i}")
                    start, start_time_err = parse_hms_to_seconds(start_hms, 0.0, f"event {i + 1} start time")
                _reads_start = st.container()
                if start_time_err:
                    st.error(start_time_err)
                has_duration = st.checkbox("This event lasts for a duration", value=False, key=f"ev_duration_{i}")
                end = None
                end_hms = ""
                _reads_end = None
                if has_duration and ev_clock == "Clock time":
                    clock_end_text = st.text_input("End clock time", value="", key=f"ev_clock_end_{i}",
                                                   placeholder="day 2, 6pm")
                    _reads_end = st.container()
                elif has_duration:
                    end_hms = st.text_input("End time (HH:MM:SS)", value=seconds_to_hms(start + 60.0), key=f"ev_end_hms_{i}")
                    end, end_time_err = parse_hms_to_seconds(end_hms, start + 60.0, f"event {i + 1} end time")
                    if end_time_err:
                        st.error(end_time_err)
                    if end <= start:
                        st.warning("Event end time must be after start time to shade a duration.")
                        end = None

            with st.container():
                st.markdown(f"**Event / epoch {i + 1}: apply to**")
                _tk = f"ev_target_recordings_{i}"
                if _tk in st.session_state and not set(st.session_state[_tk] or []) <= set(recording_target_options):
                    st.session_state[_tk] = [v for v in st.session_state[_tk] if v in recording_target_options] \
                        or ["All recordings"]
                target_recordings = st.multiselect(
                    "Apply to recording(s)",
                    options=recording_target_options,
                    default=["All recordings"],
                    key=f"ev_target_recordings_{i}",
                    help="Use this if you uploaded multiple recordings and only want the event on one of them.",
                )
                target_graphs = st.multiselect(
                    "Apply to graph tab(s)",
                    options=GRAPH_TARGET_OPTIONS,
                    default=["All graphs"],
                    key=f"ev_target_graphs_{i}",
                    help="Use this if you only want the event line on selected graph tabs.",
                )
                if ev_clock == "Clock time":
                    show_reads_as(_reads_start, clock_start_text, target_recordings)
                    if clock_end_text:
                        show_reads_as(_reads_end, clock_end_text, target_recordings, after_text=clock_start_text)
                elif not start_time_err and start_hms.strip() not in ("", "00:00:00", "0"):
                    show_reads_as(_reads_start, start_hms, target_recordings, clock=False)

            with st.container():
                st.markdown(f"**Event / epoch {i + 1}: color and shading**")
                color = st.color_picker("Dotted line / shade color", value="#ff4b4b", key=f"ev_color_{i}")
                alpha = st.slider("Dotted line transparency", 0.05, 1.0, 0.65, 0.05, key=f"ev_alpha_{i}")
                shade_alpha = st.slider("Duration shade transparency", 0.02, 0.80, 0.18, 0.02, key=f"ev_shade_alpha_{i}")

            if ev_clock == "Clock time" and not (clock_start_text or "").strip():
                continue
            event_annotations.append({
                "clock_start_text": clock_start_text,
                "clock_end_text": clock_end_text,
                "name": name,
                "start_sec": float(start),
                "end_sec": float(end) if end is not None else None,
                "start_hhmmss": seconds_to_hms(start),
                "end_hhmmss": seconds_to_hms(end) if end is not None else None,
                "color": color,
                "alpha": float(alpha),
                "shade_alpha": float(shade_alpha),
                "target_recordings": target_recordings,
                "target_graphs": target_graphs,
            })

    if file_events:
        with st.expander("Events from event files", expanded=False):
            _show_fe = st.checkbox("Show them on the graphs", True, key="show_file_events")
            _labels = sorted({e["label"] for v in file_events.values() for e in v})
            th.explain("What is this?",
                       f"{sum(len(v) for v in file_events.values())} events ({', '.join(_labels)}) were read from "
                       f"{len(file_events)} event file(s) and placed on the recording with the same name. Events "
                       "with an end time are drawn as shaded periods. They also appear in Group analysis → Events, "
                       "and the AI can use them.")
        if _show_fe:
            _lab_i = {l: i for i, l in enumerate(sorted({e["label"] for v in file_events.values() for e in v}))}
            for _rec, _evs in file_events.items():
                for _e in _evs:
                    event_annotations.append({
                        "clock_start_text": None, "clock_end_text": None, "name": _e["label"],
                        "start_sec": float(_e["start"]),
                        "end_sec": float(_e["end"]) if _e["end"] and _e["end"] - _e["start"] >= 1.0 else None,
                        "start_hhmmss": seconds_to_hms(_e["start"]),
                        "end_hhmmss": seconds_to_hms(_e["end"]) if _e["end"] else None,
                        "color": plexon.colour_for(_e["label"], _lab_i[_e["label"]]),
                        "alpha": 0.9, "shade_alpha": 0.15,
                        "target_recordings": [_rec], "target_graphs": ["All graphs"],
                        "from_file": True,
                    })

    with st.expander("Manual y-scales", expanded=False):
        st.caption("Leave blank to use autoscale. Type as: min,max")
        manual_raw = st.text_input("Raw y-scale", value="")
        manual_fit = st.text_input("Fit-check y-scale", value="")
        manual_delta = st.text_input("Delta-F y-scale", value="")
        manual_dff = st.text_input("dFF (%) y-scale", value="")
        manual_z = st.text_input("z-dFF y-scale", value="")


if "results" not in st.session_state:
    st.session_state["results"] = []
if "num_exclusions" not in st.session_state:
    st.session_state["num_exclusions"] = 0
if "num_events" not in st.session_state:
    st.session_state["num_events"] = 0
if "num_z_ranges" not in st.session_state:
    st.session_state["num_z_ranges"] = 0

run_clicked = st.button("Run / refresh analysis", type="primary", width="stretch")
if st.session_state.pop("auto_run", False) and uploaded_files:
    run_clicked = True

_proc_sig = json.dumps({**PROC_SETTINGS, "export": export_choice}, sort_keys=True, default=str)
_res_loaded = st.session_state.get("results", [])
_proc_prev = None
if not _res_loaded:
    st.session_state.pop("_proc_sig_run", None)
elif "_proc_sig_run" not in st.session_state:
    st.session_state["_proc_sig_run"] = _proc_sig
elif st.session_state["_proc_sig_run"] != _proc_sig and not run_clicked:
    _proc_prev = _snapshot_signals(_res_loaded, roi_name)
    _have_files = {re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(p).stem)[:120] for p in uploaded_files} | \
        {Path(p).stem for p in uploaded_files}
    if uploaded_files and all(r["name"] in _have_files or r["name"] in
                              {d["name"] for d in st.session_state.get("derived_results", [])}
                              for r in _res_loaded):
        run_clicked = True
    else:
        with st.spinner("Re-processing the loaded recordings with the new settings..."):
            _new_res, _n_done, _n_fail = reprocess_saved_results(_res_loaded, roi_name, PROC_SETTINGS)
        _by_name = {r["name"]: r for r in _new_res}
        st.session_state["results"] = _new_res
        st.session_state["derived_results"] = [_by_name.get(d["name"], d)
                                               for d in st.session_state.get("derived_results", [])]
        st.session_state["_proc_sig_run"] = _proc_sig
        st.session_state["_res_gen"] = st.session_state.get("_res_gen", 0) + 1
        st.session_state.pop("_fl_cache", None)
        _rep = _change_report(_proc_prev, _new_res, roi_name) or ""
        _rep += (" The original recordings are not loaded, so the saved 1-second signals were re-processed "
                 "(very close to a full re-run; load the original files and press Run for an exact one).")
        if _n_fail:
            _rep += f" Could not re-process: {', '.join(_n_fail)} (no raw channels saved)."
        st.session_state["_proc_note"] = _rep

if run_clicked:
    if not uploaded_files:
        st.warning("Upload at least one .ppd or .csv file first.")
    else:
        all_results = []
        with st.spinner("Running analysis..."):
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                saved_files = []
                total_mb = 0.0
                for path in uploaded_files:
                    total_mb += path.stat().st_size / 1e6
                    saved_files.append(path)

                approx_hours = 0.0
                for p in saved_files:
                    try:
                        if p.suffix.lower() != ".ppd":
                            continue
                        with open(p, "rb") as fh:
                            hdr = pc.parse_header_bytes(fh.read(int.from_bytes(fh.read(2), "little")))
                        bps = float(hdr.get("bytes_per_sample") or 8)
                        approx_hours += p.stat().st_size / (bps * float(hdr.get("sampling_rate", 130)) * 3600)
                    except Exception:
                        approx_hours += p.stat().st_size / (8 * 130.0 * 3600)
                if total_mb > 250:
                    th.note(
                        f"These files total {total_mb:.0f} MB (roughly {approx_hours:.0f} h "
                        "of recording). Streamlit Community Cloud caps how much memory an "
                        "app may use, and a job this size may exceed it and restart the app. "
                        "If that happens, run the analysis locally instead: "
                        "<code>streamlit run app.py</code>, which has no such cap.",
                        kind="warn",
                    )
                elif total_mb > 120:
                    th.note(
                        f"These files total {total_mb:.0f} MB (roughly {approx_hours:.0f} h). "
                        "This should work, but it is close to the memory available on "
                        "Streamlit Community Cloud. Running locally is more reliable for "
                        "multi-day recordings.",
                        kind="warn",
                    )

                ppd_files = [p for p in saved_files if p.suffix.lower() == ".ppd" or p in PYPHOT_CSV]
                csv_files = [p for p in saved_files if p.suffix.lower() == ".csv" and p not in PYPHOT_CSV]

                if ppd_files:
                    ppd_out = tmp / "ppd_outputs"
                    command = [
                        sys.executable,
                        str(LIB / "ana.py"),
                        *[str(p) for p in ppd_files],
                        "--roi",
                        roi_name,
                        "--outdir",
                        str(ppd_out),
                        "--scale-mode",
                        scale_mode,
                    ]
                    if save_full:
                        command.append("--save-full")
                    command += [
                        "--settings-json", json.dumps(PROC_SETTINGS),
                        "--export-hz", export_choice,
                        "--no-static-plots",
                    ]
                    result = subprocess.run(command, capture_output=True, text=True)

                    if result.returncode != 0:
                        st.error("PPD analysis failed.")
                        st.code(result.stderr)
                    else:
                        st.success("PPD analysis complete.")
                        with st.expander("PPD run log"):
                            st.code(result.stdout)
                        processed_csvs = sorted(ppd_out.rglob("processed_jones_style_downsampled*.csv"))
                        if not processed_csvs:
                            processed_csvs = sorted(ppd_out.rglob("*.csv"))
                        for csv_path in processed_csvs:
                            try:
                                df = pd.read_csv(csv_path)
                                df = load_processed_csv_dataframe(df, roi_name)[0]
                                digital_events = {}
                                for ev_path in csv_path.parent.glob("event_times_digital_*.csv"):
                                    ch = ev_path.stem.replace("event_times_", "")
                                    try:
                                        digital_events[ch] = pd.read_csv(ev_path)["event_time_sec"].to_numpy(float)
                                    except Exception:
                                        pass
                                run_settings = {"input_type": "ppd"}
                                sj = csv_path.parent / "ANALYSIS_SETTINGS_NO_EVENTS_MATCHED_SCALES.json"
                                if sj.exists():
                                    try:
                                        run_settings = json.loads(sj.read_text())
                                    except Exception:
                                        pass
                                all_results.append({
                                    "name": csv_path.parent.name if csv_path.parent.name else csv_path.stem,
                                    "df": df,
                                    "settings": run_settings,
                                    "digital_events": digital_events,
                                })
                            except Exception as e:
                                st.warning(f"Could not load PPD output CSV {csv_path.name}: {e}")

                for csv_path in csv_files:
                    if csv_path in EVENT_FILES:
                        continue
                    try:
                        df_in = pd.read_csv(csv_path)
                        _roi = roi_name if roi_typed else detect_roi(df_in, roi_name)
                        if PLEXON_OPTS and plexon.looks_like_photometry(df_in.columns):
                            _two, _pinfo = plexon.to_two_channel(df_in, _roi, PLEXON_OPTS["fibre"],
                                                                 PLEXON_OPTS["signal"], PLEXON_OPTS["control"])
                            _ps = dict(PROC_SETTINGS)
                            _dark = _pinfo.get("plexon_dark_level") if PLEXON_OPTS.get("background") else None
                            _ps["signal_background"] = _ps["control_background"] = float(_dark or 0.0)
                            df_out, settings = process_raw_csv_dataframe(_two, _roi, settings=_ps)
                            for _k in [c for c in _two.columns if c.startswith("plexon_R_")]:
                                df_out[_k] = _two[_k].to_numpy()[: len(df_out)]
                            settings.update(_pinfo)
                            settings["notes"] = plexon.notes_for(_pinfo) + list(settings.get("notes") or [])
                            all_results.append({"name": csv_path.stem, "df": df_out, "settings": settings})
                            continue
                        if processed_columns_exist(df_in, _roi):
                            df_out, settings = load_processed_csv_dataframe(df_in, _roi)
                        else:
                            df_out, settings = process_raw_csv_dataframe(df_in, _roi, settings=PROC_SETTINGS)
                        all_results.append({"name": csv_path.stem, "df": df_out, "settings": settings})
                    except Exception as e:
                        st.error(f"CSV analysis failed for {csv_path.name}")
                        st.code(str(e))
        _new = {r["name"] for r in all_results}
        if all_results:
            if _proc_prev is None and st.session_state.get("_proc_sig_run") not in (None, _proc_sig):
                _proc_prev = _snapshot_signals(st.session_state.get("results", []), roi_name)
            st.session_state["results"] = all_results + [d for d in st.session_state.get("derived_results", [])
                                                         if d["name"] not in _new]
            st.session_state["_proc_sig_run"] = _proc_sig
            st.session_state["_res_gen"] = st.session_state.get("_res_gen", 0) + 1
            st.session_state.pop("_fl_cache", None)
            st.session_state.pop("_proc_note", None)
            if _proc_prev:
                st.session_state["_proc_note"] = _change_report(_proc_prev, all_results, roi_name)
            st.rerun()

if st.session_state.get("_proc_note") and st.session_state.get("results"):
    _pn = st.columns([12, 1])
    with _pn[0]:
        th.note("<b>Processing settings changed.</b> " + st.session_state["_proc_note"], kind="ok")
    if _pn[1].button("✕", key="proc_note_hide", help="Hide this message"):
        st.session_state.pop("_proc_note", None)
        st.rerun()


results = st.session_state.get("results", [])
if results:
    roi_name = detect_roi(results[0]["df"], roi_name)
_register_spans(results)

crop_offset_applied = 0.0
CROP_NOTE = ""
if results and CROP.get("on"):
    _wins, _werr = crop.windows(results, CROP["start"], CROP["end"], CROP["kind"])
    if _wins:
        _n_before = len(results)
        _fed_lo, _fed_hi = crop.clock_span(results, _wins)
        results = crop.apply(results, _wins, roi_name, CROP["rezero"], CROP["recompute"])
        for _r in results:
            _sp = tp.SPANS.get(str(_r["name"]))
            _cs = gt.clock_start_of(_r["df"], _r.get("settings"))
            if _sp and _sp[0] is not None and _cs is not None:
                tp.ANCHORS[tp._ms(_cs)] = pd.Timestamp(_sp[0])
        FED_DATA = crop.filter_fed(FED_DATA, _fed_lo, _fed_hi)
        _starts = {round(w[0], 3) for w in _wins.values()}
        if CROP["rezero"] and len(_starts) == 1:
            crop_offset_applied = float(next(iter(_starts)))
            event_annotations = shift_events_for_crop(event_annotations, crop_offset_applied)
        CROP_NOTE = (f"✂️ Cropped to {CROP['start'] or 'the start'} → {CROP['end'] or 'the end'}"
                     + (" (clock restarted at 0)" if CROP["rezero"] else "") + ". Undo it in the sidebar.")
        if not results:
            st.error("The crop window removed all data from every recording. Check that it lies inside the "
                     "recordings.")
        elif len(results) < _n_before:
            st.warning(f"{_n_before - len(results)} recording(s) had no data inside the crop window.")

FED_RAW = FED_DATA
FED_LINKS, FED_ALIAS = {}, {}
if FED_DATA is not None and not FED_DATA.events.empty and results:
    # which FED IDs belong to each recording's mouse; a mouse logged under two IDs is read as one
    FED_LINKS, _fed_auto, FED_ALIAS = fed_view.links_for(results, FED_DATA)
    FED_DATA = fed3.merge_ids(FED_DATA, FED_ALIAS)
st.session_state["_fed_mouse_of"] = {str(results[i]["name"]): FED_ALIAS.get(v[0], v[0])
                                     for i, v in FED_LINKS.items() if v}


def _clock_offset_sec(lick_start, rec_settings):
    """Seconds from a photometry recording's first sample to a lick file's t = 0,"""
    rec_start = (rec_settings or {}).get("start_clock_local")
    if lick_start is None or not rec_start:
        return None
    try:
        ls = pd.Timestamp(lick_start)
        rs = pd.Timestamp(rec_start)
    except (ValueError, TypeError):
        return None
    if rs.tzinfo is not None:
        rs = rs.tz_localize(None)
    if ls.tzinfo is not None:
        off = rec_settings.get("utc_offset_s")
        if off is not None:
            import datetime as _dt
            ls = ls.tz_convert(_dt.timezone(_dt.timedelta(seconds=float(off))))
        ls = ls.tz_localize(None)
    return float((ls - rs).total_seconds())


def standalone_lick_section(file_obj, cfg):
    """Lick analysis with no photometry loaded."""
    st.divider()
    st.markdown("## Lickometer")
    ok, msg = _lickometer_status()
    if not ok:
        st.error(msg)
        return
    try:
        load = lk.load_licks_csv(file_obj,
                                 min_inter_lick_sec=cfg["min_inter_lick_sec"])
    except Exception as e:
        st.error(f"Could not read the lick CSV: {e}")
        return

    st.caption(
        f"Detected **{load.fmt}** · time from `{load.time_column}` · "
        f"{load.n_licks:,} licks across {len(load.sources)} bottle(s) · "
        f"{load.duration_sec/3600:.2f} h"
        + (f" · started {load.start_clock}" if load.start_clock is not None else "")
    )
    for w in load.warnings:
        th.note(w, kind="warn")
    if load.notes:
        with st.expander("How this file was read"):
            for n_ in load.notes:
                st.write("- " + n_)

    names = list(load.sources)
    picked = st.multiselect("Bottles", names, default=names,
                            key="solo_lick_bottles") if len(names) > 1 else names
    if not picked:
        st.info("Select at least one bottle.")
        return

    sources = {n_: load.sources[n_] for n_ in picked}
    pooled = np.sort(np.concatenate(list(sources.values())))

    gt.chart_block(
        lk.plot_licks(sources, duration_sec=load.duration_sec,
                      rate_window_sec=cfg["rate_window_sec"],
                      title="Licks over the whole recording"),
        key="solo_lick_overview", max_points=MAX_POINTS, config=PLOTLY_CONFIG,
        x_unit_sec=3600.0 if load.duration_sec / 3600.0 > 2 else 1.0,
    )

    rows = []
    for n_, t_ in sources.items():
        b_ = lk.detect_bouts(t_, cfg["inter_bout_sec"], cfg["min_licks_per_bout"])
        srow = lk.bout_summary_table(b_, t_, load.duration_sec).iloc[0].to_dict()
        srow = {"Bottle": n_, **srow}
        rows.append(srow)
    st.markdown("**Per bottle**")
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    bouts = lk.detect_bouts(pooled, cfg["inter_bout_sec"],
                            cfg["min_licks_per_bout"])
    with st.expander(f"Bouts ({len(bouts)})"):
        st.dataframe(bouts, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download bouts CSV", gt.csv_bytes(bouts),
            file_name="lick_bouts.csv", mime="text/csv", key="solo_dl_bouts")
    with c2:
        lt = pd.DataFrame({
            "bottle": np.concatenate([[n_] * len(t_) for n_, t_ in sources.items()]),
            "lick_time_sec": np.concatenate(list(sources.values())),
        }).sort_values("lick_time_sec")
        st.download_button(
            "Download lick times CSV", gt.csv_bytes(lt),
            file_name="lick_times.csv", mime="text/csv", key="solo_dl_times")


def _ask_claude_panel(results, display_mode="(no recordings)"):
    """The Ask Claude panel, given what is loaded and what is on screen."""
    ss = st.session_state
    fed_map = {i: (FED_ALIAS.get(v[0], v[0]) if v else "(none)") for i, v in FED_LINKS.items()}
    view = {"display mode": display_mode}
    if display_mode == "Feeding (FED3)" or not results:
        view.update({"FED view": ss.get("fed_view"), "FED animal": ss.get("fed_animal"),
                     "signal shown": ss.get("fed_kind"), "time axis": ss.get("fed_time_axis"),
                     "meal definition": (f"gap <= {ss.get('fed_mealgap', 60)} s, "
                                         f">= {ss.get('fed_mealmin', 2)} pellets"),
                     "align to": ss.get("fed_align_to")})
    if use_window:
        view["visual crop window (recording time)"] = f"{seconds_to_hms(start_sec)} to {seconds_to_hms(end_sec)}"
    for k, v in ss.items():
        if isinstance(k, str) and k.endswith("_pts") and isinstance(v, list) and len(v) == 2:
            view[f"ruler points on graph '{k[:-4]}' (recording time)"] = " to ".join(
                gt.fmt_hms(float(x), 1) for x in v)
    focus = []
    an = ss.get("fed_animal")
    if display_mode == "Feeding (FED3)" and an:
        focus.append(f"FED {an}")
        for i, r in enumerate(results):
            if str(fed_map.get(i) or "").lower() == str(an).lower():
                focus.append(str(r["name"]))
    elif results and display_mode == "One recording at a time" and len(results) == 1:
        focus.append(str(results[0]["name"]))
    view["focus_default"] = focus
    if display_mode == "Group analysis":
        view.update({"group view": ss.get("grp_view"), "aligned by": ss.get("grp_align"),
                     "signal": ss.get("grp_kind"), "normalisation": ss.get("grp_norm"),
                     "group statistic": ss.get("grp_stat"), "meal definition": ss.get("grp_meal")})
        view["focus_default"] = [str(r["name"]) for r in results]
    events = {str(r["name"]): list((ss.get("grp_events") or {}).get(str(r["name"]), [])) for r in results}
    for r in results:
        cs_ = gt.clock_start_of(r["df"], r.get("settings"))
        for ev in event_annotations:
            tr = ev.get("target_recordings") or ["All recordings"]
            if "All recordings" not in tr and str(r["name"]) not in tr:
                continue
            ev2 = resolve_event_clock(ev, cs_, str(r["name"]))
            if ev2 is not None and (str(r["name"]), ev2["start_sec"]) not in {
                    (str(r["name"]), a) for a, _ in events[str(r["name"])]}:
                events[str(r["name"])].append((float(ev2["start_sec"]), str(ev2.get("name"))))
    if display_mode == "Group analysis" and ss.get("grp_view") == "Event response & signal check" \
            and ss.get("sc_last"):
        view["signal check on screen"] = {k: ss["sc_last"][k] for k in ("event", "signal", "baseline", "response")}
    view["looking at"] = ", ".join(view.pop("focus_default", [])) or None
    ask_claude.render_panel(results, FED_DATA, roi_name, view=view, fed_map=fed_map,
                            sessions=ss.get("fed_sessions"), pellet_mg=ss.get("fed_mg"),
                            groups=ss.get("grp_groups"), events=events)


if not results:
    st.info("Upload a `.ppd` or `.csv` file, then click **Run / refresh analysis**.")
    if FED_DATA is not None and not FED_DATA.events.empty:
        _ask_claude_panel([])
        st.markdown("### Feeding (FED3), without photometry")
        fed_view.render([], FED_DATA, roi_name, lambda d: d, max_points=MAX_POINTS,
                        height_mult=1.0, config=PLOTLY_CONFIG)
    if (st.session_state.get("lick_enabled")
            and lick_source == "Upload lick CSV" and lick_file is not None):
        standalone_lick_section(lick_file, lick_cfg)
else:
    auto = get_auto_limits(results, roi_name)
    manual_limits = {
        "raw": parse_limit_text(manual_raw, auto.get("raw")),
        "fit": parse_limit_text(manual_fit, auto.get("fit")),
        "deltaF": parse_limit_text(manual_delta, auto.get("deltaF")),
        "dFF": parse_limit_text(manual_dff, auto.get("dFF")),
        "z_dFF": parse_limit_text(manual_z, auto.get("z_dFF")),
    }

    height_mult = {"Normal": 1.0, "Large": 1.35, "Maximized": 1.85}[graph_size]
    overview_h = int(850 * height_mult)
    raw_h = int(650 * height_mult)
    processed_h = int(760 * height_mult)
    z_h = int(650 * height_mult)
    z_range_h = int(720 * height_mult)
    dual_h = int(560 * height_mult)

    st.success(f"Loaded {len(results)} recording(s)." + (f"  \n{CROP_NOTE}" if CROP_NOTE else ""))
    c1, c2, c3, c4 = st.columns(4)
    max_duration = max(float(r["df"]["time_sec"].max()) for r in results)
    c1.metric("Recordings loaded", len(results))
    c2.metric("Max duration", seconds_to_hms(max_duration))
    c3.metric("ROI", roi_typed or "—", help="The brain-region label typed in the sidebar (optional).")
    c4.metric("Hidden regions", len(visual_exclusions),
              help="Hidden regions are stretches of time you choose to hide in the graphs (sidebar → Hidden "
                   "regions), for example when the cable was being changed or the animal was handled. They are "
                   "blanked (or cut out) only on screen; the analysis and the downloaded CSV keep every sample.")

    if st.session_state.get("ui_level") not in th.LEVELS:
        st.session_state["ui_level"] = st.session_state.get("_ui_last", th.LEVELS[0])
    with st.container(key="lvl"):
        st.segmented_control(
            "Analysis level", th.LEVELS, key="ui_level", width="stretch", label_visibility="collapsed",
            help="Simple: raw signals, dF/F and z-score with the sliding mean, feeding graphs and group means. "
                 "Advanced: everything, including custom baselines, lights on/off, rhythms and fluctuations, "
                 "actograms, meal statistics, signal checks, combining or cutting recordings and Ask Claude.")
    if st.session_state.get("ui_level") in th.LEVELS:
        st.session_state["_ui_last"] = st.session_state["ui_level"]
    th.note("<b>Simple</b>: raw signals, dF/F, z-score and sliding mean, feeding and group graphs. Switch to "
            "<b>Advanced</b> for every other analysis." if th.is_simple() else
            "<b>Advanced</b>: every analysis. <b>Simple</b> keeps only the basic graphs.")
    with st.expander("Current y-axis limits and crop"):
        st.json({
            "auto_limits": {k: list(v) if v else None for k, v in auto.items()},
            "active_limits_after_manual_override": {k: list(v) if v else None for k, v in manual_limits.items()},
            "crop": CROP_NOTE or "none (full recordings)",
        })

    th.explain("About the graphs",
               "Scroll-wheel zoom is turned off so the page scrolls normally. Use **Graph display → Graph size** "
               "or **Maximize one graph only** for a larger view.\n\nThe crop window (sidebar) applies to every graph and "
               "table. Hidden regions and event "
               "lines change only what is drawn on this page, not the downloaded processed CSV.")

    display_mode = th.level_radio(
        "Display", ["One recording at a time", "Side-by-side graphs", "Feeding (FED3)", "Group analysis",
                    "Linear maze analysis", "Combine or cut recordings"],
        ["One recording at a time", "Side-by-side graphs", "Feeding (FED3)", "Group analysis", "Linear maze analysis"],
        "display_mode",
        horizontal=True,
        help=("Side-by-side: 2-4 graphs of your choice, from any recordings, side by side, top / bottom or "
              "in a 2×2 grid. They zoom together, and raw 465 + 405 can be shown on the full 0–3.3 V scale."),
    )

    def _prepare_view(_df):
        _v = filter_visual_window(_df, start_sec, end_sec) if use_window else _df
        return apply_visual_exclusions(_v, roi_name, visual_exclusions, mode=exclusion_mode_code)

    _claude_slot = st.container()

    if display_mode == "Side-by-side graphs":
        gt.render_workspace(
            results, roi_name, _prepare_view,
            colors={k: graph_color(k) for k in ("dff", "z_smooth", "sig_raw", "uv_raw")},
            max_points=MAX_POINTS, height=int(430 * height_mult), config=PLOTLY_CONFIG,
        )

    if display_mode == "Feeding (FED3)":
        fed_view.render(results, FED_DATA, roi_name, _prepare_view, max_points=MAX_POINTS,
                        height_mult=height_mult, config=PLOTLY_CONFIG, fed_raw=FED_RAW,
                        events=lambda _n, _cs: filter_events_for_context(event_annotations, _n, "Feeding (FED3)",
                                                                         _cs))

    if display_mode == "Combine or cut recordings":
        recording_tools.render(results, roi_name)

    if display_mode == "Linear maze analysis":
        _derived = {d["name"] for d in st.session_state.get("derived_results", [])}
        maze_view.render([r for r in st.session_state.get("results", []) if r["name"] not in _derived],
                         roi_name, MAZE_FILES, config=PLOTLY_CONFIG, height_mult=height_mult)

    if display_mode == "Group analysis":
        group_view.render(results, FED_DATA, roi_name, _prepare_view, max_points=MAX_POINTS,
                          height_mult=height_mult, config=PLOTLY_CONFIG)

    if display_mode == "One recording at a time" and results:
        render_shared_notes(results)

    st.session_state["_bl_all_keys"] = [f"bl{i}_{safe_name(r['name'])}" for i, r in enumerate(results, start=1)]
    for idx, result in enumerate(results if display_mode == "One recording at a time" else [], start=1):
        full_df = result["df"]
        view_df = filter_visual_window(full_df, start_sec, end_sec) if use_window else full_df
        view_df = apply_visual_exclusions(view_df, roi_name, visual_exclusions, mode=exclusion_mode_code)
        if view_df.empty:
            st.warning(f"{result['name']}: visual window has no data.")
            continue

        st.markdown(f"## Recording {idx}: `{result['name']}`")
        render_diagnostics(result.get("settings", {}))

        rec_clock = gt.clock_start_of(view_df, result.get("settings"))
        _t_full = pd.to_numeric(full_df["time_sec"], errors="coerce")
        _dur = float(_t_full.max() - _t_full.min())

        _bkey = f"bl{idx}_{safe_name(result['name'])}"
        _base_df = apply_visual_exclusions(full_df, roi_name, visual_exclusions, mode=exclusion_mode_code)
        _view_key = f"view_{idx}_{safe_name(result['name'])}"
        if st.session_state.get(_view_key) == "Custom baseline":
            st.session_state[_view_key] = "Normalisation"
        if not focus_mode:
            view = th.level_radio(
                "View", ["Overview", "Normalisation", "Lights on/off", "Raw channels", "Main dFF",
                         "Z-score sliding mean", "Z-score range analysis", "Data preview", "Settings", "Methods & math"],
                ["Overview", "Normalisation", "Raw channels", "Main dFF", "Z-score sliding mean", "Data preview",
                 "Methods & math"],
                _view_key, horizontal=True, label_visibility="collapsed",
            )
        if st.session_state.get(_view_key) == "Normalisation":
            bl_cfg = baseline_view.controls(_bkey, _base_df, roi_name, rec_clock)
        else:
            bl_cfg = baseline_view.current_cfg(_bkey, _base_df, rec_clock)
        rec_limits = manual_limits
        if bl_cfg["on"]:
            _bl_stats = baseline_view.stats_for(_base_df, roi_name, bl_cfg)
            if _bl_stats is None or not _bl_stats.get("ok"):
                st.warning("The chosen baseline has no data (it must lie inside the recording); the whole-recording "
                           "normalisation is shown instead.")
                bl_cfg["on"] = False
            elif not _bl_stats["sd"] > 0:
                st.warning("The signal is flat during the chosen baseline (SD 0); choose another stretch.")
                bl_cfg["on"] = False
            else:
                view_df = baseline_view.apply(view_df, roi_name, bl_cfg, _bl_stats)
                rec_limits = dict(manual_limits)
                if not str(manual_z).strip() and f"{roi_name}_z_dFF" in view_df:
                    rec_limits["z_dFF"] = finite_limits(view_df[f"{roi_name}_z_dFF"])
                if not str(manual_dff).strip() and f"{roi_name}_dFF_percent" in view_df:
                    rec_limits["dFF"] = finite_limits(view_df[f"{roi_name}_dFF_percent"])
                if st.session_state.get(_view_key) != "Normalisation":
                    a_, b_ = bl_cfg["base"]
                    st.caption(f"z and dF/F below are normalised to **your period** "
                               f"({gt.fmt_hms(a_, 0)} → {gt.fmt_hms(b_, 0)}, blue band). Change or undo it in "
                               "**Normalisation**.")

        def show(fig, kind):
            if bl_cfg.get("on"):
                baseline_view.shade(fig, bl_cfg)
            gt.chart_block(
                fig, key=f"rec{idx}_{safe_name(result['name'])}_{safe_name(kind)}",
                max_points=MAX_POINTS, clock_start=rec_clock, config=PLOTLY_CONFIG,
                peaks=kind in ("Main dFF", "Z-score sliding mean", "Z-score range analysis"),
                peak_default_on=False,
            )
            _help = {"Overview": "overview", "Raw channels": "raw_channels", "Main dFF": "main_dff",
                     "Z-score sliding mean": "z_sliding", "Z-score range analysis": "z_range"}.get(kind)
            if _help:
                graph_help.show(_help)

        def render_chart(kind):
            events_for_this_graph = filter_events_for_context(
                event_annotations,
                str(result["name"]),
                kind,
                rec_clock,
            )
            if kind == "Overview":
                fig = make_overview_figure(
                    view_df, roi_name, rec_limits,
                    events=events_for_this_graph,
                    exclusions=visual_exclusions,
                    show_exclusions=show_hidden_region_shading,
                    show_event_labels=show_event_labels,
                    height=overview_h,
                )
            elif kind == "Raw channels":
                fig = make_raw_independent_figure(
                    view_df, roi_name, rec_limits,
                    events=events_for_this_graph,
                    exclusions=visual_exclusions,
                    show_exclusions=show_hidden_region_shading,
                    show_event_labels=show_event_labels,
                    height=raw_h,
                )
            elif kind == "Z-score sliding mean":
                zcfg = render_zscore_display_controls(f"{safe_name(result['name'])}_{idx}_zslide", _dur, rec_clock)
                fig = make_zscore_sliding_mean_figure(
                    view_df,
                    roi_name,
                    rec_limits,
                    events=events_for_this_graph,
                    exclusions=visual_exclusions,
                    show_exclusions=show_hidden_region_shading,
                    show_event_labels=show_event_labels,
                    height=z_h,
                    window_sec=zcfg["window_sec"],
                    centered=zcfg["centered"],
                    source=zcfg["source"],
                    show_raw=zcfg["show_raw"],
                    show_smooth=zcfg["show_smooth"],
                    show_dark_shading=zcfg["show_dark"],
                    dark_start_sec=zcfg["dark_start_sec"],
                    dark_duration_sec=zcfg["dark_duration_sec"],
                    cycle_sec=zcfg["cycle_sec"],
                )
            elif kind == "Z-score range analysis":
                zcfg = render_zscore_display_controls(f"{safe_name(result['name'])}_{idx}_zrange", _dur, rec_clock)
                zrange_cfg = render_zscore_range_controls(f"{safe_name(result['name'])}_{idx}")
                fig, z_stats_df = make_zscore_range_analysis_figure(
                    view_df,
                    roi_name,
                    rec_limits,
                    events=events_for_this_graph,
                    exclusions=visual_exclusions,
                    show_exclusions=show_hidden_region_shading,
                    show_event_labels=show_event_labels,
                    height=z_range_h,
                    window_sec=zcfg["window_sec"],
                    centered=zcfg["centered"],
                    source=zcfg["source"],
                    show_raw=zcfg["show_raw"],
                    show_smooth=zcfg["show_smooth"],
                    show_dark_shading=zcfg["show_dark"],
                    dark_start_sec=zcfg["dark_start_sec"],
                    dark_duration_sec=zcfg["dark_duration_sec"],
                    cycle_sec=zcfg["cycle_sec"],
                    range_periods=zrange_cfg["range_periods"],
                    range_trace=zrange_cfg["range_trace"],
                    show_average_line=zrange_cfg["show_average_line"],
                    show_range_annotations=zrange_cfg["show_range_annotations"],
                )
                show(fig, kind)
                if zrange_cfg["show_stats_table"] and z_stats_df is not None and not z_stats_df.empty:
                    st.dataframe(
                        z_stats_df.style.format({
                            "Average z-score": "{:.4f}",
                            "Min z-score": "{:.4f}",
                            "Max z-score": "{:.4f}",
                            "Z-score range": "{:.4f}",
                        }),
                        width="stretch",
                        height=min(420, 105 + 35 * len(z_stats_df)),
                    )
                    st.download_button(
                        label="Download z-score range statistics as CSV",
                        data=gt.csv_bytes(z_stats_df),
                        file_name=f"{safe_name(result['name'])}_zscore_range_statistics.csv",
                        mime="text/csv",
                    )
                return
            else:
                fig = make_main_dff_figure(
                    view_df, roi_name, rec_limits,
                    events=events_for_this_graph,
                    exclusions=visual_exclusions,
                    show_exclusions=show_hidden_region_shading,
                    show_event_labels=show_event_labels,
                    height=processed_h,
                )
            show(fig, kind)

        if focus_mode:
            st.markdown(f"### Maximized view: {focus_graph}")
            render_chart(focus_graph)
            with st.expander("Data preview and downloads"):
                th.explain("About this preview", "Preview of the displayed data window. The downloadable CSV remains the full processed data.")
                st.dataframe(_preview_12h(view_df.head(500)), width="stretch", height=360)
                gt.download_button(
                    label=f"Download full processed CSV for {result['name']}",
                    data=lambda _d=full_df: gt.csv_bytes(_d),
                    file_name=f"{safe_name(result['name'])}_processed_output.csv",
                    mime="text/csv",
                )
            continue

        if view == "Normalisation":
            baseline_view.explorer(_base_df, roi_name, bl_cfg, _bkey, rec_clock, height=int(460 * height_mult))
            graph_help.show("custom_baseline")
            if bl_cfg.get("base") is not None:
                st.markdown("##### Response against your baseline")
                baseline_view.response_panel(_base_df, roi_name, bl_cfg, _bkey, rec_clock)
        elif view == "Lights on/off":
            baseline_view.lights_panel(_base_df, roi_name, _bkey, rec_clock, height=int(460 * height_mult))
        elif view == "Data preview":
            th.explain("About this preview", "Preview of the displayed data window. The downloadable CSV remains the full processed data.")
            st.dataframe(_preview_12h(view_df.head(500)), width="stretch", height=360)
            gt.download_button(
                label=f"Download full processed CSV for {result['name']}",
                data=lambda _d=full_df: gt.csv_bytes(_d),
                file_name=f"{safe_name(result['name'])}_processed_output.csv",
                mime="text/csv",
            )
        elif view == "Settings":
            st.json(result.get("settings", {}))
        elif view == "Methods & math":
            render_methods_doc(f"methods_{idx}")
        else:
            render_chart(view)

    if st.session_state.get("lick_enabled"):
        st.divider()
        st.markdown("## Lickometer")

        _lk_ok, _lk_msg = _lickometer_status()
        if not _lk_ok:
            st.error(_lk_msg)

        lick_times_by_rec = {}
        lick_provenance = {}

        if lick_source == "Upload lick CSV" and lick_file is not None and _lk_ok:
            try:
                load = lk.load_licks_csv(
                    lick_file, min_inter_lick_sec=lick_cfg["min_inter_lick_sec"]
                )

                st.caption(
                    f"Detected **{load.fmt}** · time from `{load.time_column}` · "
                    f"{load.n_licks:,} licks across {len(load.sources)} "
                    f"bottle(s) · {load.duration_sec/3600:.2f} h"
                )
                for w in load.warnings:
                    th.note(w, kind="warn")
                if load.notes:
                    with st.expander("How this file was read"):
                        for n_ in load.notes:
                            st.write("- " + n_)

                with st.expander("Override the automatic reading"):
                    raw_df = pd.read_csv(lick_file) if not hasattr(lick_file, "seek") \
                        else (lick_file.seek(0), pd.read_csv(lick_file))[1]
                    cols = ["(auto)"] + list(raw_df.columns)
                    oc1, oc2 = st.columns(2)
                    with oc1:
                        force_t = st.selectbox("Time column", cols, key="lick_force_t")
                    with oc2:
                        force_ch = st.selectbox("Bottle / channel column", cols,
                                                key="lick_force_ch")
                    if force_t != "(auto)" or force_ch != "(auto)":
                        load = lk.load_licks_csv(
                            raw_df,
                            time_column=None if force_t == "(auto)" else force_t,
                            channel_column=None if force_ch == "(auto)" else force_ch,
                            min_inter_lick_sec=lick_cfg["min_inter_lick_sec"],
                        )
                        st.caption(f"Re-read: {load.n_licks:,} licks, "
                                   f"{load.duration_sec/3600:.2f} h")

                names = list(load.sources)
                if len(names) > 1:
                    picked = st.multiselect(
                        "Bottles to analyse", names, default=names,
                        key="lick_bottles",
                        help="Pooled together for bout detection and alignment.",
                    )
                else:
                    picked = names

                times = (np.sort(np.concatenate(
                    [load.sources[n_] for n_ in picked])) if picked
                    else np.array([], dtype=float))

                gt.chart_block(
                    lk.plot_licks(
                        {n_: load.sources[n_] for n_ in picked},
                        duration_sec=load.duration_sec,
                        rate_window_sec=lick_cfg["rate_window_sec"],
                        title="Licks over the whole recording",
                    ),
                    key="lick_csv_overview", max_points=MAX_POINTS, config=PLOTLY_CONFIG,
                    x_unit_sec=3600.0 if load.duration_sec / 3600.0 > 2 else 1.0,
                )

                if crop_offset_applied:
                    times = times - crop_offset_applied
                    st.caption(
                        f"Lick times shifted by -{seconds_to_hms(crop_offset_applied)} "
                        "to match the cropped photometry timeline."
                    )
                for r in results:
                    shift = _clock_offset_sec(load.start_clock, r.get("settings", {}))
                    t_r = times
                    if shift is not None and abs(shift) < 7 * 86400:
                        t_r = times + shift
                        st.caption(
                            f"**{r['name']}**: lick file starts "
                            f"{'+' if shift >= 0 else '-'}{seconds_to_hms(abs(shift))} "
                            f"relative to the photometry start "
                            f"({gt.fmt12(pd.Timestamp(r['settings']['start_clock_local']), 0)}); "
                            "lick times were shifted onto the photometry clock.")
                        dur_r = float(r["df"]["time_sec"].max())
                        inside = np.mean((t_r >= 0) & (t_r <= dur_r)) if t_r.size else 1.0
                        if inside < 0.5:
                            th.note(
                                f"Only {100 * inside:.0f}% of licks fall inside recording "
                                f"<b>{r['name']}</b> after clock alignment. Check that the "
                                "lick file and the recording are from the same session and "
                                "that both PCs' clocks were set correctly.", kind="warn")
                    elif shift is not None:
                        th.note(f"The lick file and <b>{r['name']}</b> start "
                                f"{abs(shift) / 86400:.1f} days apart, so they were not "
                                "aligned by clock.", kind="warn")
                    lick_times_by_rec[r["name"]] = t_r
                    lick_provenance[r["name"]] = (
                        f"{load.fmt}, time from '{load.time_column}'"
                        + (", aligned by clock" if t_r is not times else ""))
            except Exception as e:
                st.error(f"Could not read the lick CSV: {e}")

        elif lick_source == "pyPhotometry digital input":
            for r in results:
                d = r["df"]
                times = None
                provenance = ""

                ev = (r.get("digital_events") or {}).get(lick_digital_channel)
                if ev is not None and len(ev):
                    times = np.asarray(ev, dtype=float)
                    provenance = "full-rate digital timestamps"

                elif f"{lick_digital_channel}_pulse_count" in d.columns:
                    t_arr = d["time_sec"].to_numpy(dtype=float)
                    counts = pd.to_numeric(
                        d[f"{lick_digital_channel}_pulse_count"], errors="coerce"
                    ).fillna(0).to_numpy(int)
                    dt = float(np.median(np.diff(t_arr))) if t_arr.size > 1 else 1.0
                    rebuilt = []
                    for t0, c in zip(t_arr, counts):
                        if c > 0:
                            rebuilt.append(t0 + (np.arange(c) + 0.5) * (dt / c))
                    times = np.concatenate(rebuilt) if rebuilt else np.array([])
                    provenance = "reconstructed from per-bin pulse counts (approximate timing)"

                elif lick_digital_channel in d.columns:
                    t_arr = d["time_sec"].to_numpy(dtype=float)
                    dig = pd.to_numeric(d[lick_digital_channel], errors="coerce").fillna(0).to_numpy()
                    rising = np.flatnonzero(np.diff((dig > 0).astype(np.int8)) == 1) + 1
                    times = t_arr[rising]
                    provenance = "rising edges of a downsampled binary column"

                if times is None:
                    continue
                if lick_cfg["min_inter_lick_sec"] > 0 and times.size:
                    keep = [times[0]]
                    for tv in times[1:]:
                        if tv - keep[-1] >= lick_cfg["min_inter_lick_sec"]:
                            keep.append(tv)
                    times = np.asarray(keep)
                lick_times_by_rec[r["name"]] = times
                lick_provenance[r["name"]] = provenance

            if not lick_times_by_rec:
                th.note(
                    f"No <b>{lick_digital_channel}</b> column found in the loaded data. "
                    "Re-run the analysis so the digital inputs are exported, or switch "
                    "to <b>Upload lick CSV</b>.",
                    kind="warn",
                )

        for r in results:
            times = np.asarray(lick_times_by_rec.get(r["name"], []), dtype=float)
            d = r["df"]
            st.markdown(f"### `{r['name']}`")

            if times.size == 0:
                st.info("No licks available for this recording.")
                continue

            duration = float(d["time_sec"].max() - d["time_sec"].min())
            bouts = lk.detect_bouts(
                times,
                inter_bout_sec=lick_cfg["inter_bout_sec"],
                min_licks_per_bout=lick_cfg["min_licks_per_bout"],
            )
            summary = lk.bout_summary_table(bouts, times, duration)

            prov = lick_provenance.get(r["name"], "")
            if "approximate" in prov:
                th.note(
                    f"Lick times {prov}. Counts and bout structure are reliable; "
                    "individual inter-lick intervals are not. Re-run the .ppd analysis "
                    "to get exact timestamps.",
                    kind="warn",
                )
            elif "rising edges of a downsampled" in prov:
                th.note(
                    "Lick times came from a downsampled binary column, so licks within "
                    "one bin were merged and counts will be underestimated.",
                    kind="warn",
                )

            mcols = st.columns(len(summary.columns))
            for col, name in zip(mcols, summary.columns):
                col.metric(name, summary.iloc[0][name])

            ltabs = st.tabs(["Licking over time", "Peri-bout photometry", "Bout table"])

            with ltabs[0]:
                grid = d["time_sec"].to_numpy(dtype=float)
                rate = lk.lick_rate_trace(times, grid, window_sec=lick_cfg["rate_window_sec"])
                dff_col = f"{roi_name}_z_dFF" if f"{roi_name}_z_dFF" in d.columns else f"{roi_name}_dFF"

                fig = make_subplots(
                    rows=3, cols=1, shared_xaxes=True,
                    row_heights=[0.44, 0.28, 0.28], vertical_spacing=0.05,
                    subplot_titles=(
                        f"{roi_name} {'z-dF/F' if dff_col.endswith('z_dFF') else 'dF/F'}",
                        f"Lick rate ({lick_cfg['rate_window_sec']:g} s window)",
                        "Lick raster",
                    ),
                )
                if dff_col in d.columns:
                    fig.add_trace(go.Scatter(
                        x=grid, y=pd.to_numeric(d[dff_col], errors="coerce"),
                        mode="lines", name=dff_col,
                        line=dict(width=1.1, color=th.TRACE_COLORS["dff"]),
                    ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=grid, y=rate, mode="lines", name="Lick rate (Hz)",
                    line=dict(width=1.2, color=th.TRACE_COLORS["lick_rate"]),
                    fill="tozeroy", fillcolor="rgba(8,145,178,0.15)",
                ), row=2, col=1)
                _shown = times[::int(np.ceil(times.size / 40000))] if times.size > 40000 else times
                fig.add_trace(go.Scatter(
                    x=_shown, y=np.ones_like(_shown), mode="markers", name="Licks",
                    marker=dict(symbol="line-ns-open", size=9, line=dict(width=1),
                                color=th.TRACE_COLORS["lick"]),
                ), row=3, col=1)

                if len(bouts) and dff_col in d.columns:
                    _yy = pd.to_numeric(d[dff_col], errors="coerce").to_numpy(float)
                    _lo, _hi = (np.nanmin(_yy), np.nanmax(_yy)) if np.isfinite(_yy).any() else (0.0, 1.0)
                    _on = bouts["onset_sec"].to_numpy(float)
                    _off = bouts["offset_sec"].to_numpy(float)
                    _bx = np.column_stack([_on, _on, _off, _off, np.full_like(_on, np.nan)]).ravel()
                    _by = np.tile([_lo, _hi, _hi, _lo, np.nan], _on.size)
                    fig.add_trace(go.Scatter(
                        x=_bx, y=_by, fill="toself", fillcolor="rgba(245,158,11,0.16)",
                        line=dict(width=0), mode="lines", hoverinfo="skip",
                        name=f"bouts ({len(bouts)})", showlegend=False,
                    ), row=1, col=1)

                fig.update_yaxes(title_text="Hz", row=2, col=1)
                fig.update_yaxes(showticklabels=False, range=[0.5, 1.5], row=3, col=1)
                th.style_figure(fig, height=int(720 * height_mult))
                apply_hms_xaxis(fig, d, rows=[1, 2, 3])
                gt.chart_block(fig, key=f"lick_{safe_name(r['name'])}_time", max_points=MAX_POINTS,
                               clock_start=gt.clock_start_of(d, r.get("settings")),
                               config=PLOTLY_CONFIG, peaks=True)
                st.caption("Shaded bands mark detected licking bouts.")

            with ltabs[1]:
                dff_col = f"{roi_name}_dFF" if f"{roi_name}_dFF" in d.columns else None
                if dff_col is None or bouts.empty:
                    st.info("Need dF/F and at least one detected bout.")
                else:
                    mat, taxis, kept = lk.peri_event_matrix(
                        d["time_sec"].to_numpy(dtype=float),
                        pd.to_numeric(d[dff_col], errors="coerce").to_numpy(float),
                        bouts.onset_sec.to_numpy(float),
                        pre_sec=lick_cfg["pre_sec"], post_sec=lick_cfg["post_sec"],
                        baseline_start_sec=lick_cfg["baseline_start_sec"],
                        baseline_end_sec=lick_cfg["baseline_end_sec"],
                        normalise=lick_norm,
                    )
                    if mat.size == 0:
                        st.warning(
                            "No bout had a complete window inside the recording. "
                            "Shorten the pre/post window."
                        )
                    else:
                        dropped = len(bouts) - len(kept)
                        if dropped:
                            st.caption(
                                f"{dropped} bout(s) excluded: window extended past the "
                                "recording edge. Partial windows are never zero-padded."
                            )
                        unit = ("SD of baseline" if lick_norm == "baseline_z"
                                else "dF/F" if lick_norm != "none" else "dF/F (raw)")
                        mean = np.nanmean(mat, axis=0)
                        sem = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(mat.shape[0]) \
                            if mat.shape[0] > 1 else np.zeros_like(mean)

                        pf = make_subplots(
                            rows=2, cols=1, shared_xaxes=True,
                            row_heights=[0.45, 0.55], vertical_spacing=0.07,
                            subplot_titles=(
                                f"Mean \u00b1 SEM across {mat.shape[0]} bouts",
                                "Per-bout heatmap",
                            ),
                        )
                        pf.add_trace(go.Scatter(
                            x=np.concatenate([taxis, taxis[::-1]]),
                            y=np.concatenate([mean + sem, (mean - sem)[::-1]]),
                            fill="toself", fillcolor="rgba(213,94,0,0.20)",
                            line=dict(width=0), hoverinfo="skip", showlegend=False,
                        ), row=1, col=1)
                        pf.add_trace(go.Scatter(
                            x=taxis, y=mean, mode="lines", name="Mean",
                            line=dict(width=2, color=th.TRACE_COLORS["dff"]),
                        ), row=1, col=1)
                        _hx, _hz = gt.heatmap_arrays(taxis, mat)
                        pf.add_trace(go.Heatmap(
                            z=_hz, x=_hx, y=list(range(1, mat.shape[0] + 1)),
                            colorscale="RdBu_r", zmid=0,
                            colorbar=dict(title=unit, len=0.5, y=0.22),
                        ), row=2, col=1)
                        for rr in (1, 2):
                            pf.add_vline(x=0, line=dict(color="#111827", width=1.4,
                                                        dash="dash"), row=rr, col=1)
                        pf.update_xaxes(title_text="Time from bout onset (s)", row=2, col=1)
                        pf.update_yaxes(title_text=unit, row=1, col=1)
                        pf.update_yaxes(title_text="Bout", row=2, col=1)
                        th.style_figure(pf, height=int(660 * height_mult))
                        gt.chart_block(pf, key=f"lick_{safe_name(r['name'])}_peri",
                                       max_points=MAX_POINTS, config=PLOTLY_CONFIG)

                        bl = (taxis >= lick_cfg["baseline_start_sec"]) & (taxis <= lick_cfg["baseline_end_sec"])
                        pk = (taxis >= 0) & (taxis <= min(10.0, lick_cfg["post_sec"]))
                        s1, s2, s3 = st.columns(3)
                        s1.metric("Bouts analysed", mat.shape[0])
                        s2.metric("Mean baseline", f"{np.nanmean(mat[:, bl]):.3f}")
                        s3.metric("Mean 0-10 s post-onset", f"{np.nanmean(mat[:, pk]):.3f}")

                        out_df = pd.DataFrame(mat.T, columns=[f"bout_{i+1}" for i in range(mat.shape[0])])
                        out_df.insert(0, "time_from_onset_sec", taxis)
                        st.download_button(
                            "Download peri-bout matrix (CSV)",
                            gt.csv_bytes(out_df),
                            file_name=f"{safe_name(r['name'])}_peri_bout.csv",
                            mime="text/csv",
                        )

            with ltabs[2]:
                show = bouts.copy()
                for c in ("onset_sec", "offset_sec"):
                    show[c.replace("_sec", "_hms")] = [seconds_to_hms(v) for v in show[c]]
                st.dataframe(show.round(3), width="stretch", height=340)
                st.download_button(
                    "Download bout table (CSV)",
                    gt.csv_bytes(show),
                    file_name=f"{safe_name(r['name'])}_lick_bouts.csv",
                    mime="text/csv",
                )
                st.download_button(
                    "Download lick times (CSV)",
                    pd.DataFrame({"lick_time_sec": times}).to_csv(index=False).encode("utf-8"),
                    file_name=f"{safe_name(r['name'])}_lick_times.csv",
                    mime="text/csv",
                )

    st.divider()
    gt.download_button(
        label="Download all full processed outputs as ZIP",
        data=lambda: make_zip_from_results(results, roi_name),
        file_name="photometry_analysis_outputs.zip",
        mime="application/zip",
        width="stretch",
    )

    if not th.is_simple():
        with _claude_slot:
            _ask_claude_panel(results, display_mode)


th.footer()
