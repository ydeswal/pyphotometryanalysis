from __future__ import annotations

from pathlib import Path
import argparse
import json
import re
import shutil
import sys
import zipfile
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, medfilt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import photometry_core as pc


DEFAULT_PPD_PATHS = [
]
DEFAULT_ROI_NAME = "BLA"

COLUMN_MAP = {
    "465_on": 0,
    "465_dark": 1,
    "405_on": 2,
    "405_dark": 3,
}

LOWPASS_HZ = 10.0
FILTER_ORDER = 2
REGRESSION_WINDOW_SEC = 60.0
BASELINE_PERCENTILE = 10.0

MEDIAN_FILTER_SEC = 0.0
MEDIAN_KERNEL_SAMPLES = 5
FIT_METHOD = "ols"
PIPELINE = "douglass2025"
NEGATIVE_SLOPE_POLICY = "zero"

ANALYSIS_HZ = 20.0
F0_LOWPASS_HZ = 0.001
LONG_TERM_SMOOTH_SEC = 30 * 60

EXPORT_HZ = 1.0
MAX_EXPORT_ROWS = 150_000
STACKED_CHUNK_SEC = 600.0

AXIS_PADDING_FRACTION = 0.05

ROBUST_LOW_PERCENTILE = 0.5
ROBUST_HIGH_PERCENTILE = 99.5


def seconds_to_hms(seconds: float) -> str:
    seconds = int(round(float(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def safe_stem(path: Path) -> str:
    """Make a filesystem-safe output folder name."""
    stem = path.stem
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)
    return stem[:120] if len(stem) > 120 else stem


def find_ppd_file(path: Path) -> Path:
    if path.exists():
        return path
    ppds = sorted(Path.cwd().glob("*.ppd"))
    if len(ppds) == 1:
        print(f"Using the only .ppd file found in this folder: {ppds[0]}")
        return ppds[0]
    raise FileNotFoundError(
        f"Could not find: {path}\n"
        "Either edit DEFAULT_PPD_PATHS in the script or run:\n"
        "    python ana_same_scales.py /path/to/file1.ppd /path/to/file2.ppd"
    )


def read_ppd(ppd_path: Path):
    """Read a .ppd file via photometry_core."""
    if Path(ppd_path).suffix.lower() == ".csv":
        data = pc.read_pyphotometry_csv(ppd_path, clock_source=USER_SETTINGS.get("clock_source", "auto"))
    else:
        data = pc.read_ppd(ppd_path, clock_source=USER_SETTINGS.get("clock_source", "auto"))
    return data["header"], data["sampling_rate"], data


def extract_channels(data):
    """Return (uv_raw, sig_raw) = (405 isosbestic, 465 signal), dark-subtracted."""
    return data.pop("analog_2"), data.pop("analog_1")


def _odd_kernel_samples(window_sec: float, fs: float, minimum: int = 3) -> int:
    """Return an odd integer sample window for median filtering."""
    k = int(round(float(window_sec) * float(fs)))
    k = max(k, minimum)
    if k % 2 == 0:
        k += 1
    return k


def median_filter_trace(values: np.ndarray, fs: float):
    """Median-filter the trace."""
    if MEDIAN_FILTER_SEC <= 0:
        return values.copy()
    kernel = _odd_kernel_samples(MEDIAN_FILTER_SEC, fs)
    return medfilt(values, kernel_size=kernel)


def lowpass(values: np.ndarray, fs: float, cutoff_hz: float | None = None, order: int | None = None):
    """Zero-phase Butterworth low-pass filter."""
    if cutoff_hz is None:
        cutoff_hz = LOWPASS_HZ
    if order is None:
        order = FILTER_ORDER

    nyquist = fs / 2
    if cutoff_hz <= 0:
        return values.copy()
    safe_cutoff = min(float(cutoff_hz), nyquist * 0.99)
    if safe_cutoff <= 0:
        return values.copy()

    sos = butter(order, safe_cutoff, btype="lowpass", fs=fs, output="sos")
    try:
        return sosfiltfilt(sos, values)
    except ValueError:
        warnings.warn(
            f"Could not apply {cutoff_hz:g} Hz low-pass filter, likely because the recording is too short. "
            "Returning the unfiltered trace for this step."
        )
        return values.copy()


def global_linear_405_fit_to_465(uv_signal, sig_signal):
    """Lowell/Douglass motion correction:"""
    good = np.isfinite(uv_signal) & np.isfinite(sig_signal)
    if good.sum() < 3:
        raise ValueError("Not enough finite samples for 405-to-465 linear fit.")

    slope, intercept = np.polyfit(uv_signal[good], sig_signal[good], 1)
    uv_fit = slope * uv_signal + intercept
    delta_f = sig_signal - uv_fit
    return uv_fit, delta_f, slope, intercept


def rolling_mean_trace(values: np.ndarray, fs: float, window_sec: float, center: bool = True):
    """Running average used for long-term traces such as the 30 min mean in Figure 1N/2A."""
    window = max(int(round(float(window_sec) * float(fs))), 1)
    return (
        pd.Series(values)
        .rolling(window=window, center=center, min_periods=max(1, window // 5))
        .mean()
        .bfill()
        .ffill()
        .to_numpy()
    )


def zscore(values: np.ndarray):
    """Session z-score."""
    mean = np.nanmean(values)
    sd = np.nanstd(values, ddof=1)
    if not np.isfinite(sd) or sd == 0:
        return np.full_like(values, np.nan, dtype=float)
    return (values - mean) / sd


USER_SETTINGS = {}
REQUESTED_EXPORT_HZ = "auto"
MAKE_STATIC_PLOTS = True


def current_settings():
    settings = {
        "pipeline": PIPELINE,
        "median_filter_sec": MEDIAN_FILTER_SEC,
        "median_kernel_samples": MEDIAN_KERNEL_SAMPLES,
        "lowpass_hz": LOWPASS_HZ,
        "filter_order": FILTER_ORDER,
        "fit_method": FIT_METHOD,
        "negative_slope_policy": NEGATIVE_SLOPE_POLICY,
        "f0_method": "lowpass",
        "f0_lowpass_hz": F0_LOWPASS_HZ,
        "dff_units": "ratio",
        "zscore_mode": "session",
        "long_term_smooth_sec": LONG_TERM_SMOOTH_SEC,
    }
    settings.update({k: v for k, v in USER_SETTINGS.items() if v is not None})
    return settings


def process_photometry(uv_raw, sig_raw, fs, consume_inputs=False):
    """Douglass et al. (2025) processing, delegated to photometry_core."""
    settings = current_settings()
    if consume_inputs:
        payload = [sig_raw, uv_raw]
        del sig_raw, uv_raw
        res = pc.process_photometry(payload.pop(0), payload.pop(0), fs,
                                    settings=settings, analysis_hz=ANALYSIS_HZ,
                                    consume=True)
    else:
        res = pc.process_photometry(sig_raw, uv_raw, fs, settings=settings,
                                    analysis_hz=ANALYSIS_HZ, consume=False)

    dff, z_dff = res["dFF"], res["z_dFF"]
    t = np.arange(len(dff), dtype=float) / res["fs"]
    win = float(settings.get("long_term_smooth_sec", LONG_TERM_SMOOTH_SEC))
    return {
        "uv_med": res["ctl_med"],
        "sig_med": res["sig_med"],
        "uv_filt": res["ctl_filt"],
        "sig_filt": res["sig_filt"],
        "uv_fit": res["ctl_fit"],
        "deltaF": res["deltaF"],
        "F0_trace": res["F0_trace"],
        "F0": res["F0"],
        "dFF": dff,
        "dFF_percent": 100.0 * dff,
        "z_dFF": z_dff,
        "fs": res["fs"],
        "decimation_factor": res["decimation_factor"],
        "dFF_30min_mean": pc.rolling_mean_by_time(t, dff, win, centered=True),
        "z_dFF_30min_mean": pc.rolling_mean_by_time(t, z_dff, win, centered=True),
        "slope": res["slope"],
        "intercept": res["intercept"],
        "fit_info": res["fit_info"],
        "pipeline_used": res["pipeline_used"],
        "warnings": res["warnings"],
        "notes": res["notes"],
        "settings": res["settings"],
    }


def choose_export_hz(duration_sec, fs_analysis, requested="auto"):
    """Rate of the graph/CSV export. "auto" keeps full resolution for short"""
    if requested not in (None, "auto"):
        return min(float(requested), fs_analysis)
    for hz in (fs_analysis, 10.0, 5.0, 2.0, 1.0):
        if hz <= fs_analysis and duration_sec * hz <= MAX_EXPORT_ROWS:
            return float(hz)
    return 1.0


def make_dataframe(time_sec, uv_raw, sig_raw, processed, roi):
    df = pd.DataFrame({
        "time_sec": time_sec,
        "elapsed_hours": time_sec / 3600,
        f"{roi}_uv_raw": uv_raw,
        f"{roi}_sig_raw": sig_raw,

        f"{roi}_uv_median_filtered": processed["uv_med"],
        f"{roi}_sig_median_filtered": processed["sig_med"],
        f"{roi}_uv_filt_10Hz_lowpass": processed["uv_filt"],
        f"{roi}_sig_filt_10Hz_lowpass": processed["sig_filt"],

        f"{roi}_uv_fit": processed["uv_fit"],
        f"{roi}_deltaF": processed["deltaF"],
        f"{roi}_F0_0p001Hz": processed["F0_trace"],

        f"{roi}_dFF": processed["dFF"],
        f"{roi}_DF_F0": processed["dFF"],

        f"{roi}_dFF_percent": processed["dFF_percent"],

        f"{roi}_z_dFF": processed["z_dFF"],
        f"{roi}_dFF_30min_mean": processed["dFF_30min_mean"],
        f"{roi}_z_dFF_30min_mean": processed["z_dFF_30min_mean"],
    })
    df["elapsed_hhmmss"] = [seconds_to_hms(x) for x in df["time_sec"]]
    return df


def downsample(df, fs, export_hz):
    if export_hz >= fs:
        return df.copy()
    bin_size = max(int(round(fs / export_hz)), 1)
    tmp = df.copy()
    tmp["export_bin"] = np.arange(len(tmp)) // bin_size
    numeric_cols = [c for c in tmp.select_dtypes(include=[np.number]).columns
                    if not c.startswith("digital_")]
    digital_cols = [c for c in tmp.columns if c.startswith("digital_")]

    out = tmp.groupby("export_bin", as_index=False)[numeric_cols].mean()

    for c in digital_cols:
        edges = (tmp[c].astype(int).diff() == 1).astype(int)
        out[f"{c}_pulse_count"] = edges.groupby(tmp["export_bin"]).sum().to_numpy()
        out[c] = (out[f"{c}_pulse_count"] > 0).astype(int)
    out["elapsed_hhmmss"] = [seconds_to_hms(x) for x in out["time_sec"]]
    return out.drop(columns=["export_bin"], errors="ignore")


def _finite_values(values):
    arr = np.asarray(values, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def padded_limits(values, mode="full", pad_fraction=AXIS_PADDING_FRACTION):
    """Return padded y-limits from a list/array of values."""
    arr = _finite_values(values)
    if arr.size == 0:
        return [0.0, 1.0]

    if mode == "robust":
        lo = float(np.nanpercentile(arr, ROBUST_LOW_PERCENTILE))
        hi = float(np.nanpercentile(arr, ROBUST_HIGH_PERCENTILE))
    else:
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))

    if not np.isfinite(lo) or not np.isfinite(hi):
        return [0.0, 1.0]
    if lo == hi:
        pad = abs(lo) * 0.05 if lo != 0 else 1.0
        return [lo - pad, hi + pad]

    span = hi - lo
    pad = span * pad_fraction
    return [lo - pad, hi + pad]


def compute_axis_limits(recordings, roi: str, scale_mode: str):
    """Calculate one common axis scale dictionary across all recordings."""
    if scale_mode == "none":
        return None

    dfs = [r["df_plot"] for r in recordings]
    max_hours = max(float(df["elapsed_hours"].max()) for df in dfs)
    max_seconds = max(float(df["time_sec"].max()) for df in dfs)

    def concat(cols):
        pieces = []
        for df in dfs:
            for c in cols:
                if c in df.columns:
                    pieces.append(df[c].to_numpy())
        return np.concatenate(pieces) if pieces else np.array([])

    uv_raw = f"{roi}_uv_raw"
    sig_raw = f"{roi}_sig_raw"
    uv_fit = f"{roi}_uv_fit"
    deltaF = f"{roi}_deltaF"
    dFF = f"{roi}_dFF"
    z_dFF = f"{roi}_z_dFF"

    limits = {
        "scale_mode": scale_mode,
        "x_seconds": [0.0, max_seconds],
        "x_hours": [0.0, max_hours],
        "x_chunk_seconds": [0.0, STACKED_CHUNK_SEC],
        "raw_both": padded_limits(concat([uv_raw, sig_raw]), mode=scale_mode),
        "uv_raw": padded_limits(concat([uv_raw]), mode=scale_mode),
        "sig_raw": padded_limits(concat([sig_raw]), mode=scale_mode),
        "fit_check": padded_limits(concat([sig_raw, uv_fit]), mode=scale_mode),
        "deltaF": padded_limits(concat([deltaF]), mode=scale_mode),
        "dFF": padded_limits(concat([dFF]), mode=scale_mode),
        "z_dFF": padded_limits(concat([z_dFF]), mode=scale_mode),
    }

    delta_range = limits["deltaF"][1] - limits["deltaF"][0]
    limits["stacked_step"] = float(delta_range * 1.05 if delta_range > 0 else 1.0)
    return limits


def set_ylim(ax, limits, key):
    if limits is not None and key in limits:
        ax.set_ylim(limits[key])


def set_xlim_hours(ax, limits):
    if limits is not None:
        ax.set_xlim(limits["x_hours"])


def set_xlim_seconds(ax, limits):
    if limits is not None:
        ax.set_xlim(limits["x_seconds"])


def savefig(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_A(df, outdir, roi, limits):
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(df["time_sec"], df[f"{roi}_uv_raw"], linewidth=0.7, label="UV Raw / 405 isosbestic")
    ax.plot(df["time_sec"], df[f"{roi}_sig_raw"], linewidth=0.7, label="Sig Raw / 465 calcium")
    ax.set_title(f"Plot A: Raw traces - {roi}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Signal (volts / a.u.)")
    set_xlim_seconds(ax, limits)
    set_ylim(ax, limits, "raw_both")
    ax.legend(loc="best")
    return savefig(fig, outdir / f"plot_A_raw_traces_{roi}.png")


def plot_B(df, outdir, roi, limits):
    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
    axes[0].plot(df["elapsed_hours"], df[f"{roi}_uv_raw"], linewidth=0.7)
    axes[0].set_title("405 nm / UV isosbestic raw")
    axes[0].set_ylabel("405 raw")
    set_ylim(axes[0], limits, "uv_raw")

    axes[1].plot(df["elapsed_hours"], df[f"{roi}_sig_raw"], linewidth=0.7)
    axes[1].set_title("465 nm / signal raw")
    axes[1].set_ylabel("465 raw")
    axes[1].set_xlabel("Time (hours)")
    set_ylim(axes[1], limits, "sig_raw")
    set_xlim_hours(axes[1], limits)

    fig.suptitle(f"Plot B: Continuous raw channels - {roi}")
    return savefig(fig, outdir / f"plot_B_continuous_{roi}.png")


def plot_C(df, outdir, roi, limits):
    fig, ax = plt.subplots(figsize=(16, 9))
    chunk_id = np.floor(df["time_sec"] / STACKED_CHUNK_SEC).astype(int)
    step = limits.get("stacked_step", 1.0) if limits is not None else None
    if step is None:
        y_all = df[f"{roi}_deltaF"].to_numpy()
        robust_range = np.nanpercentile(y_all, 95) - np.nanpercentile(y_all, 5)
        step = robust_range * 1.25 if robust_range > 0 else 1.0

    for i, cid in enumerate(sorted(chunk_id.unique())):
        chunk = df[chunk_id == cid]
        x = chunk["time_sec"] - chunk["time_sec"].iloc[0]
        y = chunk[f"{roi}_deltaF"] + i * step
        ax.plot(x, y, linewidth=0.7)
    ax.set_title(f"Plot C: Stacked Delta-F chunks - {roi}")
    ax.set_xlabel(f"Time within chunk (s); chunk length = {STACKED_CHUNK_SEC:g} s")
    ax.set_ylabel("Stacked Delta-F chunks, vertically offset")
    ax.set_yticks([])
    if limits is not None:
        ax.set_xlim(limits["x_chunk_seconds"])
    return savefig(fig, outdir / f"plot_C_stacked_{roi}.png")


def plot_D(df, outdir, roi, limits):
    fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
    axes[0].plot(df["elapsed_hours"], df[f"{roi}_sig_raw"], linewidth=0.7, label="Sig Raw / 465")
    axes[0].plot(df["elapsed_hours"], df[f"{roi}_uv_raw"], linewidth=0.7, label="UV Raw / 405")
    axes[0].set_ylabel("Raw signal")
    axes[0].set_title("Raw channels")
    set_ylim(axes[0], limits, "raw_both")
    axes[0].legend(loc="best")

    axes[1].plot(df["elapsed_hours"], df[f"{roi}_sig_raw"], linewidth=0.7, label="Sig Raw / 465")
    axes[1].plot(df["elapsed_hours"], df[f"{roi}_uv_fit"], linewidth=0.7, linestyle="--", label="UV Fit")
    axes[1].set_ylabel("Model fit")
    axes[1].set_title("Fitted 405 artifact estimate")
    set_ylim(axes[1], limits, "fit_check")
    axes[1].legend(loc="best")

    axes[2].plot(df["elapsed_hours"], df[f"{roi}_deltaF"], linewidth=0.7, label="Delta-F corrected")
    axes[2].set_ylabel("Delta-F")
    axes[2].set_xlabel("Time (hours)")
    axes[2].set_title("Corrected signal")
    set_ylim(axes[2], limits, "deltaF")
    set_xlim_hours(axes[2], limits)
    axes[2].legend(loc="best")

    fig.suptitle(f"Plot D: Correction impact - {roi}")
    return savefig(fig, outdir / f"plot_D_correction_impact_{roi}.png")


def plot_E(df, outdir, roi, limits):
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.plot(df["elapsed_hours"], df[f"{roi}_sig_raw"], linewidth=0.8, label="Sig Raw / 465 calcium")
    ax.plot(df["elapsed_hours"], df[f"{roi}_uv_raw"], linewidth=0.8, label="UV Raw / 405 isosbestic")
    ax.set_title(f"Plot E: 465 and 405 raw channels on the same graph - {roi}")
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Signal (volts / a.u.)")
    set_xlim_hours(ax, limits)
    set_ylim(ax, limits, "raw_both")
    ax.legend(loc="best")
    return savefig(fig, outdir / f"plot_E_both_signals_same_graph_{roi}.png")


def plot_F(df, outdir, roi, limits):
    fig, axes = plt.subplots(2, 1, figsize=(16, 7), sharex=True)
    axes[0].plot(df["elapsed_hours"], df[f"{roi}_sig_raw"], linewidth=0.8)
    axes[0].set_title("465 nm calcium-dependent signal")
    axes[0].set_ylabel("465 raw")
    set_ylim(axes[0], limits, "sig_raw")

    axes[1].plot(df["elapsed_hours"], df[f"{roi}_uv_raw"], linewidth=0.8)
    axes[1].set_title("405 nm isosbestic/control signal")
    axes[1].set_ylabel("405 raw")
    axes[1].set_xlabel("Time (hours)")
    set_ylim(axes[1], limits, "uv_raw")
    set_xlim_hours(axes[1], limits)

    fig.suptitle(f"Plot F: Raw signals independently - {roi}")
    return savefig(fig, outdir / f"plot_F_signals_independent_{roi}.png")


def plot_G(df, outdir, roi, limits):
    fig, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True)
    axes[0].plot(df["elapsed_hours"], df[f"{roi}_deltaF"], linewidth=0.8)
    axes[0].set_title("Delta-F corrected signal")
    axes[0].set_ylabel("Delta-F")
    set_ylim(axes[0], limits, "deltaF")

    axes[1].plot(df["elapsed_hours"], df[f"{roi}_dFF"], linewidth=0.8)
    axes[1].set_title("Main DF/F0 plot")
    axes[1].set_ylabel("DF/F0")
    set_ylim(axes[1], limits, "dFF")

    axes[2].plot(df["elapsed_hours"], df[f"{roi}_z_dFF"], linewidth=0.8)
    axes[2].set_title("z-scored DF/F0")
    axes[2].set_ylabel("z-DF/F0")
    axes[2].set_xlabel("Time (hours)")
    set_ylim(axes[2], limits, "z_dFF")
    set_xlim_hours(axes[2], limits)

    fig.suptitle(f"Plot G: Lowell-style processed outputs - {roi}")
    return savefig(fig, outdir / f"plot_G_lowell_deltaF_DF_F0_z_{roi}.png")


def plot_H(df, outdir, roi, limits):
    fig, ax1 = plt.subplots(figsize=(16, 6))
    ax2 = ax1.twinx()
    l1, = ax1.plot(df["elapsed_hours"], df[f"{roi}_deltaF"], linewidth=0.8, label="Delta-F")
    l2, = ax2.plot(df["elapsed_hours"], df[f"{roi}_dFF"], linewidth=0.8, label="DF/F0")
    ax1.set_title(f"Plot H: Delta-F and dFF on the same graph - {roi}")
    ax1.set_xlabel("Time (hours)")
    ax1.set_ylabel("Delta-F")
    ax2.set_ylabel("DF/F0")
    set_ylim(ax1, limits, "deltaF")
    set_ylim(ax2, limits, "dFF")
    set_xlim_hours(ax1, limits)
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="best")
    return savefig(fig, outdir / f"plot_H_deltaF_and_dFF_same_graph_{roi}.png")


def make_interactive(df, outdir, roi, limits):
    fig = make_subplots(
        rows=5, cols=1, shared_xaxes=False, vertical_spacing=0.04,
        subplot_titles=(
            "Raw 465 and 405 together",
            "Correction check: 465 signal and fitted 405",
            "Delta-F corrected signal",
            "DF/F0",
            "z-scored dFF",
        ),
    )
    x = df["elapsed_hours"]
    fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_sig_raw"], mode="lines", name="Sig Raw / 465"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_uv_raw"], mode="lines", name="UV Raw / 405"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_sig_raw"], mode="lines", name="Sig Raw / 465"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_uv_fit"], mode="lines", name="UV Fit / fitted 405"), row=2, col=1)
    fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_deltaF"], mode="lines", name="Delta-F"), row=3, col=1)
    fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_dFF"], mode="lines", name="DF/F0"), row=4, col=1)
    fig.add_trace(go.Scatter(x=x, y=df[f"{roi}_z_dFF"], mode="lines", name="z-DF/F0"), row=5, col=1)

    fig.update_yaxes(title_text="Raw signal", row=1, col=1)
    fig.update_yaxes(title_text="Fit check", row=2, col=1)
    fig.update_yaxes(title_text="Delta-F", row=3, col=1)
    fig.update_yaxes(title_text="DF/F0", row=4, col=1)
    fig.update_yaxes(title_text="z-DF/F0", row=5, col=1)

    if limits is not None:
        fig.update_yaxes(range=limits["raw_both"], row=1, col=1)
        fig.update_yaxes(range=limits["fit_check"], row=2, col=1)
        fig.update_yaxes(range=limits["deltaF"], row=3, col=1)
        fig.update_yaxes(range=limits["dFF"], row=4, col=1)
        fig.update_yaxes(range=limits["z_dFF"], row=5, col=1)

    for row in range(1, 6):
        fig.update_xaxes(title_text="Time (hours)", matches=None, row=row, col=1)
        if limits is not None:
            fig.update_xaxes(range=limits["x_hours"], row=row, col=1)

    fig.update_layout(
        title=f"Interactive Lowell-style photometry outputs - {roi} - matched scales - no event data used",
        height=1100, width=1500, hovermode="x unified",
        legend=dict(x=1.02, y=1.0), margin=dict(l=80, r=260, t=90, b=60),
    )
    path = outdir / f"interactive_lowell_style_no_events_{roi}.html"
    fig.write_html(path, include_plotlyjs="cdn")
    return path


def write_readme(outdir, roi, ppd_path, header, fs, processed, limits, scale_mode):
    path = outdir / "README_NO_EVENTS_MATCHED_SCALES.md"
    path.write_text(f"""# Lowell-style no-event pyPhotometry analysis with matched axes

## Input file

`{ppd_path.name}`

No feeding/event timestamp data was required or used.

## Matched scale behavior

This script was run with:

```text
scale_mode = {scale_mode}
```

Every recording processed in the same command uses the same x-axis and y-axis ranges for the matching plots.
That means Plot G from recording 1 can be visually compared to Plot G from recording 2 without the axes changing.

Matched y-axis groups:

- raw_both: Plot A, Plot E, interactive raw row, and Plot D raw panel
- uv_raw: 405-only raw panels in Plot B and Plot F
- sig_raw: 465-only raw panels in Plot B and Plot F
- fit_check: correction check / fitted 405 panel
- deltaF: Plot D bottom, Plot G top, Plot H left axis
- dFF: Plot G middle, Plot H right axis
- z_dFF: Plot G bottom

## How to analyze two recordings with identical scales

```bash
python ana_same_scales.py recording1.ppd recording2.ppd --roi BLA --scale-mode full
```

If one recording has a very large movement artifact spike and the useful signal looks compressed, use robust scaling:

```bash
python ana_same_scales.py recording1.ppd recording2.ppd --roi BLA --scale-mode robust
```

## Channel extraction

Assumed pyPhotometry 2EX_1EM_pulsed layout:

```text
{roi}_sig_raw = 465_on - 465_dark
{roi}_uv_raw  = 405_on - 405_dark
```

## Processing formulas

Median + low-pass filter:

```text
{roi}_sig_median_filtered = median-filtered {roi}_sig_raw
{roi}_uv_median_filtered  = median-filtered {roi}_uv_raw
{roi}_sig_filt_10Hz_lowpass = 10 Hz low-pass filtered {roi}_sig_median_filtered
{roi}_uv_filt_10Hz_lowpass  = 10 Hz low-pass filtered {roi}_uv_median_filtered
```

Motion correction:

```text
{roi}_uv_fit = slope × {roi}_uv_filt_10Hz_lowpass + intercept
{roi}_deltaF = {roi}_sig_filt_10Hz_lowpass - {roi}_uv_fit
```

This uses one global linear best fit to the 405 nm signal, matching the Lowell/Douglass paper method.

F0:

```text
F0(t) = 0.001 Hz low-pass filtered {roi}_sig_filt_10Hz_lowpass across the whole session
F0 median = {processed['F0']}
```

dFF:

```text
{roi}_dFF = {roi}_deltaF / F0(t)
```

z-dFF:

```text
{roi}_z_dFF = ({roi}_dFF - mean({roi}_dFF)) / SD({roi}_dFF)
```

## Main dFF graph

Use:

```text
plot_G_lowell_deltaF_DF_F0_z_{roi}.png
```

The middle panel is the main Lowell-style DF/F0 trace. The column is still named `{roi}_dFF` for app compatibility, but it is a ratio, not percent.

## Axis limits used

```json
{json.dumps(limits, indent=2)}
```

## Analysis settings

```json
{json.dumps({
    'sampling_rate_hz': fs,
    'photometry_lowpass_hz': LOWPASS_HZ,
    'filter_order': FILTER_ORDER,
    'median_filter_sec': MEDIAN_FILTER_SEC,
    'long_term_smooth_sec': LONG_TERM_SMOOTH_SEC,
    'motion_correction': 'global_linear_best_fit_405_to_465',
    'baseline_method': 'lowpass_filtered_465_signal_whole_session',
    'baseline_lowpass_hz': F0_LOWPASS_HZ,
    'F0': processed['F0'],
    'event_data_used': False,
}, indent=2)}
```
""")
    return path


def process_one_recording(ppd_path: Path, roi: str, save_full: bool):
    """Process one recording without ever materialising a full-rate DataFrame."""
    header, fs, data = read_ppd(ppd_path)
    clock = data["clock"]
    uv_raw, sig_raw = extract_channels(data)
    n_acquired = len(sig_raw)
    clipping = {k: data[k] for k in ("analog_1_clipping_fraction", "analog_2_clipping_fraction") if k in data}
    fs_analysis_expected = fs
    if ANALYSIS_HZ and fs > ANALYSIS_HZ:
        fs_analysis_expected = fs / max(1, int(np.floor(fs / max(ANALYSIS_HZ, 2.5 * LOWPASS_HZ))))
    export_hz = choose_export_hz(clock["duration_sec"], fs_analysis_expected, REQUESTED_EXPORT_HZ)

    step_full = max(int(round(fs / export_hz)), 1)
    cut_full = (n_acquired // step_full) * step_full

    def _bin_full(arr):
        return np.asarray(arr)[:cut_full].reshape(-1, step_full).mean(axis=1, dtype=np.float64)

    uv_raw_export = _bin_full(uv_raw)
    sig_raw_export = _bin_full(sig_raw)

    processed = process_photometry(uv_raw, sig_raw, fs, consume_inputs=not save_full)
    if not save_full:
        uv_raw = sig_raw = None
    fs_analysis = processed["fs"]
    decim = processed["decimation_factor"]

    digital_events = {}
    for ch in ("digital_1", "digital_2"):
        if ch in data:
            digital_events[ch] = pc.digital_pulse_times(data[ch], fs, clock=clock)
            data[ch] = None

    n_analysis = len(processed["dFF"])
    # each analysis sample is the mean of `decim` raw samples, so its time is the middle of that block
    time_analysis = pc.samples_to_seconds(clock, np.arange(n_analysis, dtype=np.float64) * decim + (decim - 1) / 2.0)

    data_layout_note = data.get("layout_note", "")
    data.clear()

    df_full = None
    if save_full:
        if decim > 1:
            k = decim
            m = (len(sig_raw) // k) * k
            sig_col = np.asarray(sig_raw[:m], dtype=np.float64).reshape(-1, k).mean(axis=1)
            uv_col = np.asarray(uv_raw[:m], dtype=np.float64).reshape(-1, k).mean(axis=1)
        else:
            sig_col, uv_col = sig_raw, uv_raw
        n_min = min(n_analysis, len(sig_col))
        df_full = make_dataframe(
            time_analysis[:n_min], uv_col[:n_min], sig_col[:n_min],
            {k2: (v[:n_min] if isinstance(v, np.ndarray) else v)
             for k2, v in processed.items()},
            roi,
        )
        for ch, arr in digital_events.items():
            col = np.zeros(n_min, dtype=int)
            idx = np.searchsorted(time_analysis[:n_min], np.asarray(arr), side="right") - 1
            idx = idx[(idx >= 0) & (idx < n_min)]
            col[idx] = 1
            df_full[ch] = col
        for name, values in reversed(list(
                pc.clock_columns(clock, df_full["time_sec"].to_numpy()).items())):
            df_full.insert(2, name, values)

    step = max(int(round(fs_analysis / export_hz)), 1)
    cut = (n_analysis // step) * step

    def _bin(arr):
        a = np.asarray(arr, dtype=np.float64)[:cut]
        return a.reshape(-1, step).mean(axis=1)

    time_plot = _bin(time_analysis)
    n_rows = min(len(time_plot), len(uv_raw_export), len(sig_raw_export))
    time_plot = time_plot[:n_rows]

    def _b(arr):
        return _bin(arr)[:n_rows]

    df_plot = pd.DataFrame({
        "time_sec": time_plot,
        "elapsed_hours": time_plot / 3600.0,
        f"{roi}_uv_raw": uv_raw_export[:n_rows],
        f"{roi}_sig_raw": sig_raw_export[:n_rows],
        f"{roi}_uv_filt_10Hz_lowpass": _b(processed["uv_filt"]),
        f"{roi}_sig_filt_10Hz_lowpass": _b(processed["sig_filt"]),
        f"{roi}_sig_filt": _b(processed["sig_filt"]),
        f"{roi}_uv_filt": _b(processed["uv_filt"]),
        f"{roi}_uv_fit": _b(processed["uv_fit"]),
        f"{roi}_deltaF": _b(processed["deltaF"]),
        f"{roi}_F0_0p001Hz": _b(processed["F0_trace"]),
        f"{roi}_dFF": _b(processed["dFF"]),
        f"{roi}_DF_F0": _b(processed["dFF"]),
        f"{roi}_dFF_percent": _b(processed["dFF_percent"]),
        f"{roi}_z_dFF": _b(processed["z_dFF"]),
        f"{roi}_dFF_30min_mean": _b(processed["dFF_30min_mean"]),
        f"{roi}_z_dFF_30min_mean": _b(processed["z_dFF_30min_mean"]),
    })

    for ch, arr in digital_events.items():
        edges = np.asarray(arr, dtype=float)
        counts, _ = np.histogram(
            edges,
            bins=np.append(time_plot - 0.5 / export_hz,
                           time_plot[-1] + 0.5 / export_hz),
        ) if len(time_plot) > 1 else (np.zeros(len(time_plot), int), None)
        df_plot[f"{ch}_pulse_count"] = counts.astype(int)
        df_plot[ch] = (counts > 0).astype(int)

    df_plot["elapsed_hhmmss"] = [seconds_to_hms(x) for x in df_plot["time_sec"]]
    for name, values in reversed(list(pc.clock_columns(clock, time_plot).items())):
        df_plot.insert(2, name, values)

    return {
        "ppd_path": ppd_path,
        "header": header,
        "fs": fs,
        "fs_analysis": fs_analysis,
        "decimation_factor": decim,
        "n_acquired_samples": n_acquired,
        "processed": processed,
        "df_full": df_full,
        "df_plot": df_plot,
        "digital_events": digital_events,
        "export_hz": export_hz,
        "clipping": clipping,
        "clock": clock,
        "layout_note": data_layout_note,
    }


def save_one_recording_outputs(recording, outdir: Path, roi: str, limits, scale_mode: str, save_full: bool):
    outdir.mkdir(parents=True, exist_ok=True)
    df_plot = recording["df_plot"]
    df_full = recording["df_full"]
    ppd_path = recording["ppd_path"]
    header = recording["header"]
    fs = recording["fs"]
    processed = recording["processed"]

    df_plot.to_csv(outdir / f"processed_jones_style_downsampled_{recording['export_hz']:g}Hz.csv", index=False)
    if save_full and df_full is not None:
        df_full.to_csv(outdir / f"processed_full_{recording['fs_analysis']:g}Hz.csv", index=False)

    cfg = processed["settings"]
    finfo = processed["fit_info"]
    clock = recording.get("clock") or {}
    warn_list = list(clock.get("warnings", [])) + list(processed["warnings"])
    for k, frac in (recording.get("clipping") or {}).items():
        if frac > 0:
            warn_list.append(f"{k.replace('_clipping_fraction', '')}: {100 * frac:.2f}% of samples "
                             "were at the ADC ceiling (clipping). Lower the LED current.")
    settings = {
        "input_type": "ppd",
        "input_file": str(ppd_path),
        "subject_ID": header.get("subject_ID", ""),
        "acquisition_mode": header.get("mode", ""),
        "pyphotometry_version": header.get("version", ""),
        "sampling_rate_hz": fs,
        "analysis_rate_hz": recording.get("fs_analysis", fs),
        "export_rate_hz": recording.get("export_hz"),
        "decimation_factor_after_lowpass": recording.get("decimation_factor", 1),
        "duration_sec": clock.get("duration_sec", recording["n_acquired_samples"] / fs),
        "n_samples": recording["n_acquired_samples"],
        "file_layout": recording.get("layout_note", ""),
        "pc_timestamps": bool(clock.get("has_pc_timestamps")),
        "time_axis": clock.get("source", "sample"),
        "start_clock_local": clock.get("start_local"),
        "start_clock_unix": clock.get("start_unix"),
        "utc_offset_s": clock.get("utc_offset_s"),
        "clock_check": {k: clock.get(k) for k in (
            "pc_drift_ppm", "pc_drift_sec", "pc_jitter_ms", "gaps", "end_time_check",
            "segments")},
        "pipeline": processed["pipeline_used"],
        "reference": ("Douglass et al. 2025 Cell Metab 37:708 (STAR Methods)"
                      if processed["pipeline_used"] == "douglass2025"
                      else "Keevers & Jean-Richard-dit-Bressel 2025 Neurophotonics; Simpson et al. 2024 "
                           "Neuron; Lerner et al. 2015 Cell" if processed["pipeline_used"] == "robust2025"
                      else "Akam & Walton 2019 Sci Rep 9:3521, pyPhotometry preprocess_data"),
        "control_used": finfo.get("control_used"),
        "control_agreement_r": finfo.get("control_agreement_r"),
        "baseline_method": finfo.get("baseline_method"),
        "signal_background": cfg.get("signal_background", 0.0),
        "control_background": cfg.get("control_background", 0.0),
        "median_kernel_samples": cfg["median_kernel_samples"],
        "median_filter_sec": cfg["median_filter_sec"],
        "lowpass_hz": cfg["lowpass_hz"],
        "filter_order": cfg["filter_order"],
        "fit_method": cfg["fit_method"],
        "negative_slope_policy": cfg["negative_slope_policy"],
        "fit_slope_used": processed["slope"],
        "fit_intercept_used": processed["intercept"],
        "fit_slope_unconstrained": finfo["raw_slope"],
        "fit_slope_clamped": finfo["slope_clamped"],
        "fit_R2": finfo["r2"],
        "pearson_r_405_vs_465": finfo["pearson_r_405_465"],
        "f0_method": cfg["f0_method"],
        "f0_lowpass_hz": cfg["f0_lowpass_hz"],
        "F0_median_volts": processed["F0"],
        "zscore_mode": cfg["zscore_mode"],
        "long_term_smooth_sec": cfg["long_term_smooth_sec"],
        "clipping_fraction": recording.get("clipping", {}),
        "formulas": {
            "dark_subtraction": "465 = 465_LED_on - 465_LED_off ; 405 = 405_LED_on - 405_LED_off",
            "fitted_405": "fitted405(t) = a*405_filt(t) + b, (a,b) = least squares of 465_filt on 405_filt",
            "deltaF": "dF(t) = 465_filt(t) - fitted405(t)",
            "F0": "F0(t) = 0.001 Hz zero-phase low-pass of 465_filt",
            "dFF": "dF/F0(t) = dF(t) / F0(t)   (ratio; x100 for %)",
            "z": "z(t) = (dF/F0(t) - mean) / SD over the session",
        },
        "warnings": warn_list,
        "notes": ([recording["layout_note"]] if recording.get("layout_note") else [])
                 + list(clock.get("notes", [])) + list(processed["notes"]),
        "event_data_used": False,
        "scale_mode": scale_mode,
    }
    (outdir / "ANALYSIS_SETTINGS_NO_EVENTS_MATCHED_SCALES.json").write_text(json.dumps(settings, indent=2))

    for ch, times in (recording.get("digital_events") or {}).items():
        if len(times):
            pd.DataFrame({"event_time_sec": times}).to_csv(
                outdir / f"event_times_{ch}.csv", index=False
            )
    (outdir / "PPD_HEADER.json").write_text(json.dumps(header, indent=2))

    if not MAKE_STATIC_PLOTS:
        return [outdir]

    paths = [
        plot_A(df_plot, outdir, roi, limits),
        plot_B(df_plot, outdir, roi, limits),
        plot_C(df_plot, outdir, roi, limits),
        plot_D(df_plot, outdir, roi, limits),
        plot_E(df_plot, outdir, roi, limits),
        plot_F(df_plot, outdir, roi, limits),
        plot_G(df_plot, outdir, roi, limits),
        plot_H(df_plot, outdir, roi, limits),
        make_interactive(df_plot, outdir, roi, limits),
        write_readme(outdir, roi, ppd_path, header, fs, processed, limits, scale_mode),
    ]

    try:
        script_copy = outdir / "ana_same_scales.py"
        script_copy.write_text(Path(__file__).read_text())
        paths.append(script_copy)
    except Exception:
        pass

    return paths


def parse_args():
    parser = argparse.ArgumentParser(
        description="Lowell-style .ppd analysis with no events and matched axes across recordings."
    )
    parser.add_argument(
        "ppd",
        nargs="*",
        default=None,
        help="One or more .ppd files. If omitted, DEFAULT_PPD_PATHS is used.",
    )
    parser.add_argument("--roi", default=DEFAULT_ROI_NAME, help="ROI name for columns/plots")
    parser.add_argument(
        "--outdir",
        default=None,
        help="Parent output folder. Default: jones_style_matched_scales_output",
    )
    parser.add_argument(
        "--scale-mode",
        choices=["full", "robust", "none"],
        default="full",
        help=(
            "full = shared min/max limits across all recordings; "
            "robust = shared 0.5-99.5 percentile limits; "
            "none = old auto-scaling behavior."
        ),
    )
    parser.add_argument("--save-full", action="store_true", help="Also save full 20 Hz processed CSV; can be large")
    parser.add_argument("--settings-json", default=None,
                        help="JSON string or file with photometry_core settings overrides")
    parser.add_argument("--export-hz", default="auto",
                        help="'auto' (default) or a number of Hz for the graph CSV")
    parser.add_argument("--no-static-plots", action="store_true",
                        help="Skip the matplotlib PNGs and HTML (the web app does not use them)")
    return parser.parse_args()


def skip_reason(error):
    """Why a recording could not be analysed, in one plain line."""
    text = " ".join(str(error).split())
    if isinstance(error, ValueError) and "Not enough finite samples" in text:
        return "it holds too few samples to analyse (the recording was stopped as soon as it started, or is empty)"
    if isinstance(error, (json.JSONDecodeError, UnicodeDecodeError, KeyError)):
        return f"its header could not be read ({type(error).__name__}: {text}); the file is damaged or incomplete"
    return f"{type(error).__name__}: {text}"


def main():
    args = parse_args()
    global REQUESTED_EXPORT_HZ, MAKE_STATIC_PLOTS
    REQUESTED_EXPORT_HZ = args.export_hz
    MAKE_STATIC_PLOTS = not args.no_static_plots
    if args.settings_json:
        raw = args.settings_json
        if not raw.lstrip().startswith("{"):
            raw = Path(raw).read_text()
        USER_SETTINGS.update(json.loads(raw))

    if args.ppd:
        ppd_paths = [find_ppd_file(Path(p)) for p in args.ppd]
    else:
        ppd_paths = [find_ppd_file(p) for p in DEFAULT_PPD_PATHS]

    roi = args.roi
    parent_outdir = Path(args.outdir) if args.outdir else Path("jones_style_matched_scales_output")
    parent_outdir.mkdir(parents=True, exist_ok=True)

    print("Processing recordings first so shared axis limits can be calculated...")
    recordings = []
    for p in ppd_paths:
        try:
            recordings.append(process_one_recording(p, roi, save_full=args.save_full))
        except Exception as e:   # one unreadable file must not stop the others
            print(f"SKIPPED: {Path(p).name}: {skip_reason(e)}")
    if not recordings:
        sys.exit("None of the recordings could be analysed.")
    ppd_paths = [rec["ppd_path"] for rec in recordings]

    limits = compute_axis_limits(recordings, roi, args.scale_mode)
    if limits is not None:
        (parent_outdir / "GLOBAL_AXIS_LIMITS_USED_FOR_ALL_RECORDINGS.json").write_text(json.dumps(limits, indent=2))

    output_folders = []
    for rec in recordings:
        rec_outdir = parent_outdir / safe_stem(rec["ppd_path"])
        save_one_recording_outputs(rec, rec_outdir, roi, limits, args.scale_mode, save_full=args.save_full)
        output_folders.append(rec_outdir)

    try:
        shutil.copy2(Path(__file__), parent_outdir / "ana_same_scales.py")
    except Exception:
        pass

    zip_path = parent_outdir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in parent_outdir.rglob("*"):
            if p.is_file():
                z.write(p, arcname=str(p.relative_to(parent_outdir)))

    print("Done.")
    print(f"Input files: {len(ppd_paths)}")
    print(f"Scale mode: {args.scale_mode}")
    print(f"Parent output folder: {parent_outdir.resolve()}")
    print(f"ZIP file: {zip_path.resolve()}")
    if limits is not None:
        print("Global axis limits saved to GLOBAL_AXIS_LIMITS_USED_FOR_ALL_RECORDINGS.json")
    for rec in recordings:
        p = rec["processed"]
        ck = rec.get("clock") or {}
        print(f"[{rec['ppd_path'].name}] pipeline={p['pipeline_used']} slope={p['slope']:.4g} "
              f"(unconstrained {p['fit_info']['raw_slope']:.4g}) R2={p['fit_info']['r2']:.3f} "
              f"F0={p['F0']:.4g} V export={rec['export_hz']:g} Hz "
              f"duration={seconds_to_hms(ck.get('duration_sec', 0))} "
              f"start={ck.get('start_local')} time_axis={ck.get('source')}")
        if rec.get("layout_note"):
            print("  file:", rec["layout_note"])
        for w in ck.get("warnings", []):
            print("  WARNING:", w)
        for w in ck.get("notes", []):
            print("  clock:", w)
        for w in p["warnings"]:
            print("  WARNING:", w)
        for w in p["notes"]:
            print("  note:", w)
    for folder in output_folders:
        print(f"Output folder: {folder.resolve()}")
        if not MAKE_STATIC_PLOTS:
            continue
        print(f"  Main DF/F0 plot: {folder / f'plot_G_lowell_deltaF_DF_F0_z_{roi}.png'}")
        print(f"  Interactive HTML: {folder / f'interactive_lowell_style_no_events_{roi}.html'}")


if __name__ == "__main__":
    main()
