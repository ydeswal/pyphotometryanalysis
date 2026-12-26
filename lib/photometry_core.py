from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter as _nd_median_filter

_FILTER_BLOCK = 2_000_000

__all__ = [
    "read_ppd",
    "ppd_time_axis",
    "samples_to_seconds",
    "clock_columns",
    "digital_pulse_times",
    "decimate_after_lowpass",
    "median_filter_trace",
    "lowpass",
    "fit_control_to_signal",
    "compute_f0",
    "zscore",
    "rolling_mean_by_time",
    "crop_and_rezero",
    "process_photometry",
    "DEFAULTS",
]


DEFAULTS = {
    "pipeline": "douglass2025",
    "fit_window_sec": None,
    "sensor": "gcamp",
    "signal_background": 0.0,
    "control_background": 0.0,
    "bisquare_tuning": 1.4,
    "control_reject_r": -0.10,
    "control_use": "auto",
    "max_slope_vs_ratio": 3.0,
    "fast_correction_r": 0.30,
    "median_kernel_samples": 5,
    "median_filter_sec": 0.0,
    "lowpass_hz": 10.0,
    "filter_order": 2,
    "fit_method": "ols",
    "irls_tuning": 1.345,
    "negative_slope_policy": "zero",
    "f0_method": "lowpass",
    "f0_lowpass_hz": 0.001,
    "f0_percentile": 10.0,
    "f0_window_sec": 1800.0,
    "dff_units": "ratio",
    "zscore_mode": "session",
    "long_term_smooth_sec": 1800.0,
    "keep_intermediates": False,
}


def _header_int(header: dict, *keys, default=None):
    """pyPhotometry has used different header key names across versions."""
    for k in keys:
        if k in header and header[k] is not None:
            return int(header[k])
    if default is not None:
        return int(default)
    raise KeyError(f"None of {keys} found in .ppd header. Header keys: {list(header)}")


def _parse_version(version_string) -> tuple:
    try:
        parts = str(version_string).strip().split(".")
        return tuple(int("".join(ch for ch in p if ch.isdigit()) or 0) for p in parts[:3])
    except Exception:
        return (0, 0, 0)


def parse_header_bytes(raw) -> dict:
    """JSON header of a .ppd file. The custom acquisition build (2026-11-16) pads the"""
    text = raw.decode("utf-8", errors="replace").strip(" \x00\r\n\t")
    return json.loads(text)


def recording_info_notes(header, n_samples_read, fs):
    """Plain-language notes and warnings about what the acquisition program wrote"""
    notes, warns = [], []
    win = header.get("snapshot_window") if isinstance(header.get("snapshot_window"), dict) else None
    if header.get("snapshot_mode") == "range" and win and win.get("start_s") is not None:
        notes.append(
            "This file is a SNAPSHOT of part of a recording"
            + (f" ({header.get('snapshot_of')})" if header.get("snapshot_of") else "")
            + f": it starts {float(win['start_s']):,.0f} s into it"
            + (f" and ends at {float(win['end_s']):,.0f} s" if win.get("end_s") is not None else "")
            + ". Times on the graphs count from the start of this file.")
    elif header.get("snapshot") or header.get("snapshot_of") or header.get("snapshot_mode"):
        when = _parse_local(header.get("snapshot_time"))
        notes.append(
            "This file is a SNAPSHOT: a copy taken while the recording was still running"
            + (f" (at {_clock12(when, ms=False, date=True)})" if when is not None else "")
            + (f", of {header.get('snapshot_of')}" if header.get("snapshot_of") else "")
            + ". It holds the data up to that moment; the finished recording has more.")
    sk, co = int(header.get("skipped_chunks") or 0), int(header.get("corrupt_chunks") or 0)
    if sk or co:
        warns.append(f"The acquisition program dropped {sk} incomplete and {co} corrupt data chunk(s) "
                     "during the recording (USB trouble). The samples in them are missing; the time "
                     "axis includes the gaps where the PC timestamps show them.")
    n_hdr = header.get("n_samples")
    if n_hdr is not None and n_samples_read is not None:
        n_hdr = int(n_hdr)
        if n_samples_read < n_hdr:
            warns.append(f"The header says {n_hdr:,} samples were recorded but the file holds only "
                         f"{n_samples_read:,} ({(n_hdr - n_samples_read) / fs:.1f} s missing at the end): the "
                         "file was probably copied before it was completely written.")
        elif n_samples_read > n_hdr + max(2, fs):
            notes.append(f"The file holds {n_samples_read - n_hdr:,} more samples than the header's count "
                         f"({n_hdr:,}); the header was written before the last data was flushed. All "
                         "samples in the file were used.")
    on_us, duty = header.get("LED_on_time_us"), header.get("LED_duty_percent")
    if on_us is not None:
        notes.append(f"LED pulse: {float(on_us) / 1000:.2f} ms on"
                     + (f", {float(duty):.1f} % duty per LED" if duty is not None else "")
                     + (f"; build {header.get('build')}" if header.get("build") else "") + ".")
    return notes, warns


FRAGMENT_GAP_SEC = 60.0
FRAGMENT_MAX_SEC = 600.0


def _fmt_local(unix, utc_offset):
    if unix is None or not np.isfinite(unix):
        return "?"
    ts = pd.Timestamp(float(unix), unit="s") + pd.Timedelta(seconds=float(utc_offset or 0))
    return _clock12(ts, ms=False, date=True)


def clean_samples(frames, pc_t, fs, utc_offset=None):
    """Which samples to keep. Drops empty (all-zero) samples that the acquisition program writes for
    lost data, samples with impossible PC timestamps, and short pieces cut off from the main recording
    by a long break (e.g. data written while stopping a recording that had frozen hours earlier).
    -> (keep mask or None if every sample is kept, notes, warnings, info)"""
    n = len(frames)
    notes, warns = [], []
    info = {"n_read": int(n), "n_empty": 0, "n_bad_time": 0, "dropped": [], "breaks": []}
    if n == 0:
        return None, notes, warns, info
    empty = ~np.any(np.asarray(frames) != 0, axis=1)
    info["n_empty"] = int(empty.sum())
    valid = ~empty
    if pc_t is not None:
        t = np.asarray(pc_t, dtype=np.float64)
        bad_t = ~np.isfinite(t) | (t < _UNIX_LO) | (t > _UNIX_HI)
        info["n_bad_time"] = int((bad_t & valid).sum())
        valid &= ~bad_t
    if not valid.any():
        return None, notes, ["Every sample in this file is empty; nothing could be read."], info
    keep = valid.copy()
    if pc_t is not None:
        idx = np.flatnonzero(valid)
        tv = t[idx]
        d = np.diff(tv)
        cut = np.flatnonzero((d > FRAGMENT_GAP_SEC) | (d < -1.0)) + 1
        bounds = np.r_[0, cut, idx.size]
        segs = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            segs.append({"a": int(a), "b": int(b), "n": int(b - a), "t0": float(tv[a]), "t1": float(tv[b - 1])})
        if len(segs) > 1:
            main = max(range(len(segs)), key=lambda k: segs[k]["n"])
            main_len = segs[main]["n"] / fs
            for k, sg in enumerate(segs):
                if k == main:
                    continue
                if sg["n"] / fs < min(FRAGMENT_MAX_SEC, 0.25 * main_len):
                    keep[idx[sg["a"]:sg["b"]]] = False
                    info["dropped"].append({"start_unix": sg["t0"], "end_unix": sg["t1"], "n": sg["n"]})
            kept = [sg for sg in segs if keep[idx[sg["a"]]]]
            for s1, s2 in zip(kept, kept[1:]):
                if s2["t0"] - s1["t1"] > FRAGMENT_GAP_SEC:
                    info["breaks"].append({"after_unix": s1["t1"], "resume_unix": s2["t0"],
                                           "gap_sec": s2["t0"] - s1["t1"]})
    if info["n_empty"] and pc_t is None:
        last_real = int(np.flatnonzero(valid)[-1])
        keep = np.zeros(n, bool)
        keep[:last_real + 1] = True
        keep &= valid
    if keep.all():
        return None, notes, warns, info
    kept_idx = np.flatnonzero(keep)
    info["lost_after_end"] = bool(kept_idx.size and info["n_empty"]
                                  and np.flatnonzero(empty).min() > kept_idx[-1])
    if pc_t is not None and kept_idx.size:
        end_unix = float(t[kept_idx[-1]])
        info["data_end_unix"] = end_unix
        if info["dropped"]:
            d0 = min(g["start_unix"] for g in info["dropped"])
            d1 = max(g["end_unix"] for g in info["dropped"])
            gap_h = (d0 - end_unix) / 3600
            if gap_h > 0:
                warns.append(
                    f"The recording stopped at {_fmt_local(end_unix, utc_offset)}: no data came in for "
                    f"{gap_h:.1f} h (the acquisition PC most likely went to sleep or the program froze). "
                    f"The {max(1, round((d1 - d0) / 60))} min written when it was stopped ({_fmt_local(d0, utc_offset)} "
                    f"to {_fmt_local(d1, utc_offset)}) are left out"
                    + (f", together with {info['n_empty']:,} empty samples" if info["n_empty"] else "")
                    + ". The analysis uses the recording up to the stop.")
            else:
                warns.append(f"{sum(g['n'] for g in info['dropped']):,} samples in short pieces cut off from the "
                             "main recording (PC clock jumps around them) were left out.")
    if info["n_empty"] and not info["dropped"]:
        warns.append(f"{info['n_empty']:,} empty samples (all zeros; data the acquisition program lost) were left "
                     "out" + (". The time axis shows the gap they leave." if pc_t is not None else "."))
    if info["n_bad_time"]:
        warns.append(f"{info['n_bad_time']:,} samples with impossible PC timestamps (corrupt data) were left out.")
    for br in info["breaks"]:
        warns.append(f"No data from {_fmt_local(br['after_unix'], utc_offset)} to "
                     f"{_fmt_local(br['resume_unix'], utc_offset)} ({br['gap_sec'] / 60:.1f} min). The graphs leave "
                     "this stretch empty.")
    return keep, notes, warns, info


def read_ppd(ppd_path, dtype=np.float32, keep_components=False,
             with_time=False, clock_source="auto") -> dict:
    """Read a pyPhotometry .ppd file into named signals."""
    ppd_path = Path(ppd_path)
    dtype = np.dtype(dtype)
    with open(ppd_path, "rb") as f:
        header_size = int.from_bytes(f.read(2), "little")
        header = parse_header_bytes(f.read(header_size))
    data_bytes = ppd_path.stat().st_size - 2 - header_size
    buf = (np.memmap(ppd_path, dtype=np.uint8, mode="r", offset=2 + header_size)
           if data_bytes > 0 else np.zeros(0, np.uint8))

    fs = float(header["sampling_rate"])
    mode = str(header.get("mode", "")).strip()
    version = _parse_version(header.get("version", "0.0.0"))
    read_warnings = []

    n_analog = _header_int(
        header, "n_analog_channels", "n_analog_signals", default=2
    )

    vpd_raw = header.get("volts_per_division", [1.0])
    if np.isscalar(vpd_raw):
        vpd = [float(vpd_raw)] * n_analog
    else:
        vpd = [float(v) for v in vpd_raw]
    while len(vpd) < n_analog:
        vpd.append(vpd[-1])


    is_pulsed = "pulsed" in mode.lower()
    new_format = version >= (1, 1)
    words_per_frame = 2 * n_analog if (is_pulsed and new_format) else n_analog

    pc_layout = _pc_layout(header, buf, words_per_frame, fs)
    pc_t = None
    if pc_layout is not None:
        bps, wps, how = pc_layout
        if wps != words_per_frame:
            read_warnings.append(
                f"The header says {wps} words per sample but mode '{mode}' / version "
                f"{header.get('version')} implies {words_per_frame}. Using {wps}.")
            words_per_frame = wps
        n_samples_file = len(buf) // bps
        if len(buf) % bps:
            read_warnings.append(
                f"The file ends with {len(buf) % bps} bytes of an incomplete sample "
                "(acquisition was probably interrupted mid-write). They were dropped; "
                "every complete sample was recovered.")
        rec = np.frombuffer(buf, dtype=np.dtype({
            "names": ["w", "t"], "formats": [("<u2", (wps,)), "<f8"],
            "offsets": [0, 2 * wps], "itemsize": bps}), count=n_samples_file)
        frames = rec["w"]
        pc_t = rec["t"]
        keep, c_notes, c_warns, clean_info = clean_samples(
            frames, pc_t, fs, (header.get("pc_clock") or {}).get("utc_offset_s"))
        if keep is not None:
            frames = np.ascontiguousarray(frames[keep])
            pc_t = np.ascontiguousarray(pc_t[keep])
        layout_note = (f"PC-timestamped samples: {bps} bytes each = {wps} data "
                       f"words + an 8-byte PC timestamp ({how}).")
    else:
        if len(buf) % 2:
            buf = buf[:-1]
        raw = np.frombuffer(buf, dtype="<u2")
        n_samples_file = raw.size // words_per_frame
        if raw.size % words_per_frame:
            read_warnings.append(
                f"The data block holds {raw.size} words, not a whole number of "
                f"{words_per_frame}-word frames; the incomplete last frame was dropped "
                "(acquisition was probably interrupted mid-write).")
        frames = raw[: n_samples_file * words_per_frame].reshape(-1, words_per_frame)
        layout_note = f"{words_per_frame} data words per sample, no PC timestamps."
        keep, c_notes, c_warns, clean_info = clean_samples(frames, None, fs)
        if keep is not None:
            frames = np.ascontiguousarray(frames[keep])

    out = {
        "header": header,
        "sampling_rate": fs,
        "mode": mode,
        "version": header.get("version", ""),
        "subject_ID": header.get("subject_ID", ""),
        "n_analog_channels": n_analog,
        "volts_per_division": vpd,
        "layout_note": layout_note,
    }

    def _analog(col):
        return (frames[:, col] >> 1).astype(dtype)

    def _digital(col):
        return (frames[:, col] & 1).astype(np.uint8)

    adc_max = float(header.get("ADC_max_value", 32768))
    if words_per_frame == 2 * n_analog:
        out["frame_layout"] = "pulsed_v1.1_led_on_off"
        for ch in range(n_analog):
            on = _analog(2 * ch)
            off = _analog(2 * ch + 1)
            on *= vpd[ch]
            off *= vpd[ch]
            clip_thr = 0.98 * adc_max * vpd[ch]
            out[f"analog_{ch + 1}_clipping_fraction"] = float(
                np.mean(np.maximum(on, off) > clip_thr)) if on.size else 0.0
            if keep_components:
                out[f"analog_{ch + 1}_raw_LED_on"] = on.copy()
                out[f"analog_{ch + 1}_raw_baseline"] = off.copy()
            on -= off
            out[f"analog_{ch + 1}"] = on
            out[f"digital_{ch + 1}"] = _digital(2 * ch)
            del off
    elif words_per_frame == n_analog:
        out["frame_layout"] = "one_word_per_channel"
        for ch in range(n_analog):
            sig = _analog(ch)
            sig *= vpd[ch]
            out[f"analog_{ch + 1}"] = sig
            out[f"digital_{ch + 1}"] = _digital(ch)
    else:
        raise ValueError(
            f"{ppd_path.name}: {words_per_frame} words per sample does not match "
            f"{n_analog} analog channels in either known layout.")

    n_samples = len(out["analog_1"])
    clock = build_clock_model(header, fs, n_samples, pc_t, clock_source=clock_source)
    if keep_components and pc_t is not None:
        out["pc_time_unix"] = np.array(pc_t, dtype=np.float64)
    del frames, pc_t
    if pc_layout is not None:
        del rec
    else:
        del raw
    del buf

    info_notes, info_warns = recording_info_notes(header, n_samples_file, fs)
    if clean_info.get("dropped") or clean_info.get("lost_after_end"):
        info_warns = [w for w in info_warns if not w.startswith("The acquisition program dropped")]
        end_hdr = header.get("end_time")
        clock["warnings"] = [w for w in clock["warnings"] if not w.startswith(("The header end_time", "The data end at"))]
        if end_hdr:
            c_notes.append(f"The header end_time ({_clock12(_parse_local(end_hdr), ms=False, date=True)}) is when "
                           "the recording was stopped, after the data had already ended.")
    clock["warnings"] = c_warns + read_warnings + info_warns + clock["warnings"]
    clock["notes"] = c_notes + info_notes + clock["notes"]
    clock["cleaning"] = clean_info
    out["clock"] = clock
    out["n_samples"] = n_samples
    out["duration_sec"] = clock["duration_sec"]
    if with_time:
        out["time_sec"] = ppd_time_axis(clock, n_samples)
    return out


def is_pyphotometry_csv(columns):
    """A pyPhotometry CSV recording: columns Analog1, Analog2, (Digital1, Digital2,"""
    cols = [str(c).strip().lower() for c in columns]
    return "analog1" in cols and "analog2" in cols


def read_pyphotometry_csv(csv_path, dtype=np.float32, clock_source="auto", json_path=None) -> dict:
    """Read a pyPhotometry recording saved as CSV (data file type 'csv'): the data in"""
    csv_path = Path(csv_path)
    json_path = Path(json_path) if json_path else csv_path.with_suffix(".json")
    header = {}
    if json_path.exists():
        header = parse_header_bytes(json_path.read_bytes())
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    low = {c.lower(): c for c in df.columns}
    if not is_pyphotometry_csv(df.columns):
        raise ValueError(f"{csv_path.name}: not a pyPhotometry CSV (no Analog1 / Analog2 columns).")
    analog = sorted((c for c in df.columns if c.lower().startswith("analog")), key=lambda c: int(c[6:] or 0))
    digital = sorted((c for c in df.columns if c.lower().startswith("digital")), key=lambda c: int(c[7:] or 0))
    pc_t = None
    tcol = low.get("pc_timestamp") or low.get("pc_time")
    if tcol is not None:
        pc_t = pd.to_numeric(df[tcol], errors="coerce").to_numpy(np.float64)
    warns_extra = []
    fs = header.get("sampling_rate")
    if fs is None:
        if pc_t is not None and np.isfinite(pc_t).sum() > 10:
            fs = float(1.0 / np.nanmedian(np.diff(pc_t)))
            fs = float(round(fs)) if abs(fs - round(fs)) < 0.05 * fs else fs
            warns_extra.append(f"No header (.json) was found for {csv_path.name}; the sampling rate "
                               f"({fs:g} Hz) was worked out from the PC timestamps.")
        else:
            raise ValueError(f"{csv_path.name}: the header file {json_path.name} is missing, so the "
                             "sampling rate is unknown. Upload the .json together with the .csv.")
    fs = float(fs)
    n_an = len(analog)
    vpd_raw = header.get("volts_per_division", [None] * n_an)
    vpd = [vpd_raw] * n_an if np.isscalar(vpd_raw) or vpd_raw is None else list(vpd_raw)
    while len(vpd) < n_an:
        vpd.append(vpd[-1] if vpd else None)
    out = {"header": header, "sampling_rate": fs, "mode": str(header.get("mode", "")),
           "version": header.get("version", ""), "subject_ID": header.get("subject_ID", ""),
           "n_analog_channels": n_an, "volts_per_division": vpd, "frame_layout": "pyphotometry_csv",
           "layout_note": f"pyPhotometry CSV recording ({', '.join(df.columns)})"
                          + (f" with header {json_path.name}" if header else ", no header file") + "."}
    for i, c in enumerate(analog):
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)
        fin = v[np.isfinite(v)]
        counts = fin.size and np.all(np.abs(fin - np.round(fin)) < 1e-9) and np.nanmax(np.abs(fin)) > 20
        if counts and vpd[i]:
            v = v * float(vpd[i])
        out[f"analog_{i + 1}"] = v.astype(dtype)
        out[f"analog_{i + 1}_clipping_fraction"] = 0.0
    for i, c in enumerate(digital):
        out[f"digital_{i + 1}"] = (pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy() > 0).astype(np.uint8)
    n = len(df)
    clock = build_clock_model(header, fs, n, pc_t, clock_source=clock_source)
    info_notes, info_warns = recording_info_notes(header, n, fs)
    clock["warnings"] = warns_extra + info_warns + clock["warnings"]
    clock["notes"] = info_notes + clock["notes"]
    out["clock"] = clock
    out["n_samples"] = n
    out["duration_sec"] = clock["duration_sec"]
    return out


_UNIX_LO, _UNIX_HI = 946_684_800.0, 4_102_444_800.0


def _ts_view(buf, wps, bps, count):
    return np.frombuffer(buf, dtype=np.dtype({
        "names": ["t"], "formats": ["<f8"], "offsets": [2 * wps],
        "itemsize": bps}), count=count)["t"]


def _plausible_timestamps(t, fs):
    """Do these look like per-sample Unix timestamps at roughly 1/fs spacing?"""
    t = np.asarray(t, dtype=float)
    if t.size < 3 or not np.all(np.isfinite(t)):
        return False
    if t.min() < _UNIX_LO or t.max() > _UNIX_HI:
        return False
    d = np.diff(t)
    if np.mean(d >= -1e-3) < 0.99:
        return False
    med = float(np.median(d))
    return 0.5 / fs < med < 2.0 / fs


def _pc_layout(header, buf, words_per_frame, fs):
    """Work out whether every sample is followed by an 8-byte PC timestamp."""
    wps_h = header.get("words_per_sample")
    bps_h = header.get("bytes_per_sample")
    declared = bool(header.get("pc_timestamps")) or (
        bps_h is not None and int(bps_h) != 2 * int(wps_h or words_per_frame))
    if declared:
        wps = int(wps_h or words_per_frame)
        bps = int(bps_h or 2 * wps + 8)
        if bps - 2 * wps != 8:
            raise ValueError(
                f"Header declares {bps} bytes per sample for {wps} data words; only "
                "an 8-byte (float64) PC timestamp per sample is supported.")
        fmt = str((header.get("pc_clock") or {}).get("format", "float64"))
        if "float64" not in fmt and "f8" not in fmt:
            raise ValueError(f"Unsupported PC timestamp format '{fmt}'.")
        n = len(buf) // bps
        if n >= 3 and not _plausible_timestamps(_ts_view(buf, wps, bps, min(n, 2000)), fs):
            warnings.warn("Header declares PC timestamps but the first ones do not "
                          "look like Unix seconds at the sampling rate.")
        return bps, wps, "declared in the header"

    for wps in dict.fromkeys((words_per_frame, 4, 2)):
        bps = 2 * wps + 8
        n = len(buf) // bps
        if n < 3:
            continue
        if _plausible_timestamps(_ts_view(buf, wps, bps, min(n, 2000)), fs):
            return bps, wps, "detected from the data; the header does not declare it"
    return None


def _parse_local(text):
    """Header times are local wall-clock ISO strings, possibly with an offset."""
    if not text:
        return None
    try:
        ts = pd.Timestamp(str(text))
    except (ValueError, TypeError):
        return None
    return ts.tz_localize(None) if ts.tzinfo is not None else ts


def _block_levels(t_pc, fs, block):
    """Per block of samples: (centre index, 5th-percentile of PC time minus the"""
    n = t_pc.size
    t_ref = float(t_pc[0]) if np.isfinite(t_pc[0]) else float(np.nanmin(t_pc[:1000]))
    centres, levels = [], []
    for s in range(0, n, block):
        e = min(n, s + block)
        off = np.asarray(t_pc[s:e], dtype=np.float64) - t_ref - np.arange(s, e) / fs
        off = off[np.isfinite(off)]
        if off.size < max(5, (e - s) // 4):
            continue
        centres.append((s + e - 1) / 2.0)
        levels.append(float(np.percentile(off, 5)))
    return t_ref, np.asarray(centres), np.asarray(levels)


def _find_steps(centres, levels, thr):
    """Persistent jumps in the block levels: (block index, size in seconds)."""
    steps, j, nb = [], 0, levels.size
    d = np.diff(levels)
    while j < nb - 1:
        if abs(d[j]) > thr:
            before = float(np.median(levels[max(0, j - 2): j + 1]))
            after = float(np.median(levels[j + 1: min(nb, j + 4)]))
            if abs(after - before) > thr:
                steps.append((j, after - before))
                j += 3
                continue
        j += 1
    return steps


def _refine_step(t_pc, t_ref, fs, lo, hi, before, step):
    """Sample index where a step of `step` seconds happens inside [lo, hi)."""
    k = np.arange(lo, hi)
    off = np.asarray(t_pc[lo:hi], dtype=np.float64) - t_ref - k / fs
    off = np.where(np.isfinite(off), off, np.nan)
    half = before + step / 2.0
    if step > 0:
        rev_min = np.fmin.accumulate(off[::-1])[::-1]
        idx = np.flatnonzero(rev_min > half)
    else:
        idx = np.flatnonzero(off < half)
    return int(lo + (idx[0] if idx.size else (hi - lo) // 2))


def pc_stamps_are_system_clock(header):
    """True when the acquisition program stamped samples with the Windows system clock"""
    src = str((header.get("pc_clock") or {}).get("source", "")).lower()
    return src in ("system_clock", "system", "wall_clock", "time.time")


def build_clock_model(header, fs, n_samples, pc_t=None, clock_source="auto"):
    """Map sample index -> elapsed seconds and wall-clock time, and check it."""
    notes, warns = [], []
    pc_info = header.get("pc_clock") or {}
    utc_offset = pc_info.get("utc_offset_s")
    system_clock = pc_stamps_are_system_clock(header)
    if clock_source not in ("sample", "pc"):
        clock_source = "pc" if system_clock else "sample"
    csum = header.get("clock_summary") or {}
    hdr_steps = [st_ for st_ in (csum.get("clock_steps") or []) if isinstance(st_, dict)]
    no_drops = ("skipped_chunks" in header and not int(header.get("skipped_chunks") or 0)
                and not int(header.get("corrupt_chunks") or 0))
    clock = {
        "source": "header", "has_pc_timestamps": pc_t is not None, "system_clock": system_clock,
        "clock_steps": [],
        "start_unix": None, "start_local": None, "utc_offset_s": utc_offset,
        "segments": [{"i0": 0, "i1": int(n_samples), "t0": 0.0, "dt": 1.0 / fs}],
        "duration_sec": n_samples / fs, "gaps": [], "pc_drift_ppm": None,
        "pc_drift_sec": None, "pc_jitter_ms": None, "end_time_check": None,
        "notes": notes, "warnings": warns,
    }
    start_hdr = _parse_local(header.get("date_time"))

    if pc_t is None and header.get("first_sample_unix") is not None:
        clock.update(source="sample", start_unix=float(header["first_sample_unix"]),
                     start_local=header.get("first_sample_local"),
                     utc_offset_s=header.get("utc_offset_s", utc_offset),
                     pc_drift_ppm=header.get("pc_clock_drift_ppm"))
        segs, total = [], 0.0
        gaps = sorted(header.get("lost_sample_gaps") or [], key=lambda g: g["at_sample"])
        bounds = [0] + [int(g["at_sample"]) for g in gaps] + [int(n_samples)]
        for s in range(len(bounds) - 1):
            if s > 0:
                total += float(gaps[s - 1]["gap_sec"])
            segs.append({"i0": bounds[s], "i1": bounds[s + 1],
                         "t0": bounds[s] / fs + total, "dt": 1.0 / fs})
        clock["segments"] = segs
        clock["gaps"] = gaps
        clock["duration_sec"] = segs[-1]["t0"] + (segs[-1]["i1"] - segs[-1]["i0"]) / fs
        notes.append(
            f"Converted from a PC-timestamped file ({header.get('converted_from_pc_timestamped_ppd')}). "
            f"First sample at {str(clock['start_local'])[:23].replace('T', ' ')} on the PC clock"
            + (f"; {len(gaps)} lost-sample gap(s) restored from the header." if gaps else "."))
        _end_time_check(clock, header, start_hdr, fs, n_samples)
        return clock

    if pc_t is None or n_samples < 10:
        if start_hdr is not None:
            clock["start_local"] = start_hdr.isoformat()
            notes.append(
                f"No per-sample PC timestamps. Clock times are the header start time "
                f"({_clock12(start_hdr, ms=False, date=True)}) plus elapsed time on the sample clock.")
        _end_time_check(clock, header, start_hdr, fs, n_samples)
        return clock

    finite = np.isfinite(pc_t)
    if finite.mean() < 0.99 or not _plausible_timestamps(pc_t[:2000][finite[:2000]], fs):
        warns.append("The per-sample PC timestamps are missing or implausible; they "
                     "were ignored and the sample clock was used.")
        clock["has_pc_timestamps"] = False
        if start_hdr is not None:
            clock["start_local"] = start_hdr.isoformat()
        return clock

    block = max(int(round(30.0 * fs)), 50)
    t_ref, centres, levels = _block_levels(pc_t, fs, block)
    thr = max(0.2, 3.0 / fs)
    steps = _find_steps(centres, levels, thr)

    bounds, gaps, ignored, csteps = [0], [], [], []
    for j, size in steps:
        lo = int(max(0, centres[j] - block))
        hi = int(min(n_samples, centres[min(j + 1, centres.size - 1)] + block))
        before = float(np.median(levels[max(0, j - 2): j + 1]))
        i_step = _refine_step(pc_t, t_ref, fs, lo, hi, before, size)
        listed = any(abs(int(h.get("sample", -10**12)) - i_step) <= 2 * block
                     and abs(float(h.get("step_s", 0.0)) - size) < max(0.25, 0.2 * abs(size))
                     for h in hdr_steps)
        if size > 0 and system_clock and (listed or no_drops):
            csteps.append({"at_sample": i_step, "step_sec": float(size), "listed_in_header": bool(listed)})
            bounds.append(i_step)
        elif size > 0:
            bounds.append(i_step)
            gaps.append({"at_sample": i_step, "gap_sec": float(size)})
        else:
            ignored.append((i_step, float(size)))
    bounds.append(int(n_samples))
    clock["clock_steps"] = csteps
    step_at = {c["at_sample"] for c in csteps}

    seg_fits = []
    for s in range(len(bounds) - 1):
        i0, i1 = bounds[s], bounds[s + 1]
        sel = (centres >= i0) & (centres < i1)
        if sel.sum() >= 2:
            b, a = np.polyfit(centres[sel], levels[sel], 1)
        elif sel.sum() == 1:
            a, b = float(levels[sel][0]), 0.0
        else:
            k = np.arange(i0, min(i1, i0 + block))
            o = np.asarray(pc_t[i0:i0 + k.size], float) - t_ref - k / fs
            a, b = float(np.nanpercentile(o, 5)), 0.0
        seg_fits.append((i0, i1, float(a), float(b)))

    start_unix = t_ref + seg_fits[0][2]
    clock["start_unix"] = float(start_unix)
    tz = None
    if utc_offset is not None:
        import datetime as _dt
        tz = _dt.timezone(_dt.timedelta(seconds=float(utc_offset)))
        clock["start_local"] = pd.Timestamp(start_unix, unit="s", tz="UTC") \
            .tz_convert(tz).tz_localize(None).isoformat()
    elif start_hdr is not None:
        off = round((start_hdr - pd.Timestamp(start_unix, unit="s")).total_seconds() / 900) * 900
        clock["utc_offset_s"] = utc_offset = int(off)
        clock["start_local"] = (pd.Timestamp(start_unix, unit="s")
                                + pd.Timedelta(seconds=off)).isoformat()

    longest = max(seg_fits, key=lambda f: f[1] - f[0])
    clock["pc_drift_ppm"] = float(longest[3] * fs * 1e6)
    span = n_samples / fs
    clock["pc_drift_sec"] = float(longest[3] * fs * span)
    sl = slice(0, min(n_samples, 20 * block))
    k = np.arange(sl.stop)
    resid = (np.asarray(pc_t[sl], float) - t_ref - k / fs
             - (seg_fits[0][2] + seg_fits[0][3] * k))
    clock["pc_jitter_ms"] = float(np.nanstd(resid) * 1e3)

    source = clock_source if clock_source in ("sample", "pc") else "sample"
    if source == "pc" and ignored:
        warns.append("The PC clock jumped backwards during the recording, so the "
                     "PC-timestamp time axis would run backwards; the sample clock "
                     "was used instead.")
        source = "sample"
    segs, gap_total = [], 0.0
    gap_of = {g["at_sample"]: g["gap_sec"] for g in gaps}
    for s, (i0, i1, a, b) in enumerate(seg_fits):
        if source == "pc":
            t0 = (i0 / fs + a + b * i0) - seg_fits[0][2]
            dt = 1.0 / fs + b
        else:
            if s > 0 and i0 not in step_at:
                gap_total += gap_of.get(i0, 0.0)
            t0 = i0 / fs + gap_total
            dt = 1.0 / fs
        segs.append({"i0": int(i0), "i1": int(i1), "t0": float(t0), "dt": float(dt)})
    clock["segments"] = segs
    clock["source"] = source
    last = segs[-1]
    clock["duration_sec"] = float(last["t0"] + (last["i1"] - last["i0"]) * last["dt"])
    seg_by_i0 = {sg["i0"]: sg for sg in segs}
    for g in gaps:
        sg = seg_by_i0.get(g["at_sample"])
        g["at_elapsed_sec"] = (sg["t0"] - g["gap_sec"]) if sg else g["at_sample"] / fs
    clock["gaps"] = gaps

    start_txt = (_clock12(clock["start_local"], date=True)
                 if clock["start_local"] else f"Unix {start_unix:.3f}")
    off_txt = (f" (UTC{int(utc_offset) // 3600:+03d}:{abs(int(utc_offset)) % 3600 // 60:02d})"
               if utc_offset is not None else "")
    notes.append(
        f"First sample taken at {start_txt}{off_txt} on the PC clock. "
        f"PC timestamp jitter {clock['pc_jitter_ms']:.1f} ms (USB delivery).")
    notes.append(
        f"PC timestamps vs the board's sample clock: {clock['pc_drift_ppm']:+.1f} ppm, "
        f"i.e. {clock['pc_drift_sec']:+.2f} s over the {span / 3600:.2f} h recording.")
    if system_clock:
        notes.append(
            "The timestamps come from the Windows system clock, the same clock the FED3 controller "
            "writes into PC_Timestamp, so FED events line up with them directly.")
    notes.append(
        "Time axis: " + ("board sample clock, anchored to the PC clock at the first "
                         "sample." if source == "sample" else
                         "per-sample PC timestamps (jitter-free fit), i.e. the PC system clock."))
    for c in csteps:
        notes.append(f"The Windows clock was adjusted by {c['step_sec']:+.2f} s near sample "
                     f"{c['at_sample']:,} (time sync"
                     + (", also listed in the header" if c["listed_in_header"] else "") + "). No samples "
                     "were lost there" + (", and the time axis follows the adjusted clock, as FED3 "
                                          "PC_Timestamp does." if source == "pc" else "."))
    if not gaps and not ignored:
        notes.append("No lost samples: the PC timestamps run continuously from the "
                     "first sample to the last.")
    for g in gaps:
        warns.append(
            f"The PC timestamps jump forward by {g['gap_sec']:.2f} s at elapsed "
            f"{g['at_elapsed_sec'] / 3600:.3f} h (sample {g['at_sample']:,}) while the "
            "sample counter does not, so samples were lost there (or the PC clock was "
            "moved forward). The time axis includes the gap; filtering still treats "
            "the data on either side as continuous.")
    for i_step, size in ignored:
        notes.append(f"The PC clock was set back by {-size:.2f} s near sample {i_step:,}. "
                     "That cannot be lost samples and does not affect the time axis.")
    if abs(clock["pc_drift_ppm"]) > 200:
        warns.append(f"The PC timestamps and the sample clock disagree by "
                     f"{clock['pc_drift_ppm']:.0f} ppm, far more than two crystals "
                     "should. Check the sampling rate in the header.")

    _end_time_check(clock, header, start_hdr, fs, n_samples)
    return clock


def _clock12(ts, ms=True, date=False):
    """Wall-clock time for messages, 12-hour with AM/PM: '3:57:31.571 PM'."""
    ts = pd.Timestamp(ts)
    out = f"{ts.hour % 12 or 12}:{ts.minute:02d}:{ts.second:02d}"
    if ms:
        out += f".{ts.microsecond // 1000:03d}"
    out += " AM" if ts.hour < 12 else " PM"
    return (ts.strftime("%Y-%m-%d ") + out) if date else out


def _end_time_check(clock, header, start_hdr, fs, n_samples):
    """Compare the header's end_time (wall clock at stop) with both predictions."""
    end_hdr = _parse_local(header.get("end_time"))
    start = _parse_local(clock.get("start_local")) or start_hdr
    if end_hdr is None or start is None:
        return
    if (start_hdr is not None and abs((end_hdr - start_hdr).total_seconds()) < 2.0
            and n_samples / fs > 30):
        clock["end_time_check"] = {"end_time": end_hdr.isoformat(), "not_written": True}
        clock["notes"].append(
            "The header's end_time equals its start time: it was never updated, because the file was "
            "copied while recording or the program closed without stopping. Nothing is wrong with the "
            "data; the end of the recording comes from the samples"
            + (" and their PC timestamps." if clock.get("has_pc_timestamps") else "."))
        return
    segs = clock["segments"]
    last_elapsed = segs[-1]["t0"] + (segs[-1]["i1"] - 1 - segs[-1]["i0"]) * segs[-1]["dt"]
    pred = start + pd.Timedelta(seconds=last_elapsed)
    lag = (end_hdr - pred).total_seconds()
    chk = {"end_time": end_hdr.isoformat(), "predicted_last_sample": pred.isoformat(),
           "end_minus_last_sample_sec": float(lag)}
    if clock.get("pc_drift_sec") is not None and clock["source"] == "sample":
        pc_pred = pred + pd.Timedelta(seconds=clock["pc_drift_sec"])
        chk["pc_stamp_last_sample"] = pc_pred.isoformat()
        chk["end_minus_pc_last_sample_sec"] = float((end_hdr - pc_pred).total_seconds())
    clock["end_time_check"] = chk
    if lag > 120 and clock.get("has_pc_timestamps"):
        clock["warnings"].append(
            f"The data end at {_clock12(pred, ms=False, date=True)}, but the recording was only stopped at "
            f"{_clock12(end_hdr, ms=False, date=True)}: no data came in for the last {lag / 3600:.1f} h (the "
            "acquisition PC most likely went to sleep or the program froze). The analysis uses the data up to "
            f"{_clock12(pred, ms=False)}.")
        return
    if -0.5 <= lag <= 10:
        clock["notes"].append(
            f"Cross-check: the header end_time ({_clock12(end_hdr)}) "
            f"falls {lag:.2f} s after the last sample on this time axis, as it should.")
        if chk.get("end_minus_pc_last_sample_sec", 0) < -0.5:
            clock["notes"].append(
                f"The raw PC stamps would put the last sample "
                f"{-chk['end_minus_pc_last_sample_sec']:.2f} s AFTER end_time, which is "
                "impossible, so they drifted from the wall clock; that is why the time "
                "axis follows the sample clock.")
    else:
        msg = (f"The header end_time ({_clock12(end_hdr)}) is "
               f"{lag:+.2f} s from the last sample on this time axis "
               f"({_clock12(pred)}); it should be slightly after it.")
        if clock["source"] == "pc":
            msg += (" The per-sample PC timestamps have drifted from the wall clock. For "
                    "aligning with other devices that log the PC wall clock (FED3 "
                    "PC_Timestamp, LIQ HD pc_clock), use the sample-clock time axis.")
        else:
            msg += " Check the time axis before aligning to other devices."
        clock["warnings"].append(msg)


def samples_to_seconds(clock, idx):
    """Elapsed seconds for (possibly fractional) sample indices."""
    idx = np.asarray(idx, dtype=np.float64)
    segs = clock["segments"]
    if len(segs) == 1:
        s = segs[0]
        return s["t0"] + (idx - s["i0"]) * s["dt"]
    starts = np.array([s["i0"] for s in segs], dtype=np.float64)
    which = np.clip(np.searchsorted(starts, idx, side="right") - 1, 0, len(segs) - 1)
    t0 = np.array([s["t0"] for s in segs])[which]
    i0 = starts[which]
    dt = np.array([s["dt"] for s in segs])[which]
    return t0 + (idx - i0) * dt


def ppd_time_axis(clock, n_samples, step=1):
    """Elapsed seconds of samples 0, step, 2*step, ... (float64)."""
    n_out = int(n_samples)
    return samples_to_seconds(clock, np.arange(n_out, dtype=np.float64) * step)


def clock_columns(clock, time_sec):
    """Wall-clock columns for an elapsed-time vector:"""
    time_sec = np.asarray(time_sec, dtype=np.float64)
    cols = {}
    if clock.get("start_unix") is not None:
        cols["clock_unix"] = clock["start_unix"] + time_sec
    if clock.get("start_local"):
        start = pd.Timestamp(clock["start_local"])
        ts = start + pd.to_timedelta(time_sec, unit="s")
        cols["clock_time"] = ts.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3]
    return cols


def digital_pulse_times(digital: np.ndarray, fs: float, clock=None) -> np.ndarray:
    """Rising-edge times (seconds) of a digital channel. Used for lickometer TTL."""
    d = np.asarray(digital).astype(np.int8)
    if d.size < 2:
        return np.array([], dtype=float)
    rising = np.flatnonzero(np.diff(d) == 1) + 1
    if clock is not None:
        return samples_to_seconds(clock, rising)
    return rising.astype(float) / float(fs)


def median_filter_trace(values: np.ndarray, fs: float, window_sec: float = 0.0,
                        kernel_samples: int = 0) -> np.ndarray:
    """Median filter with edge reflection."""
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.floating):
        values = values.astype(np.float32)
    if window_sec is not None and window_sec > 0:
        k = int(round(float(window_sec) * float(fs)))
    else:
        k = int(kernel_samples or 0)
    if k < 3:
        return values.copy()
    if k % 2 == 0:
        k += 1
    if k >= values.size:
        return np.full_like(values, float(np.nanmedian(values)))
    return _nd_median_filter(values, size=k, mode="reflect")


def _block_mean(values, step):
    """Average non-overlapping blocks of `step` samples (an anti-alias filter)."""
    values = np.asarray(values)
    n = (values.size // step) * step
    head = values[:n].astype(np.float64).reshape(-1, step).mean(axis=1)
    centres = np.arange(head.size, dtype=float) * step + (step - 1) / 2.0
    if n < values.size:
        head = np.append(head, float(np.mean(values[n:])))
        centres = np.append(centres, n + (values.size - n - 1) / 2.0)
    return head, centres


def lowpass(values, fs, cutoff_hz, order=2):
    """Zero-phase Butterworth low-pass (forward + backward pass, as scipy filtfilt)."""
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.floating):
        values = values.astype(np.float32)
    in_dtype = values.dtype
    fs = float(fs)
    if cutoff_hz is None or cutoff_hz <= 0 or values.size < 12:
        return values.copy()

    nyquist = fs / 2.0
    if float(cutoff_hz) >= 0.99 * nyquist:
        return values.copy()
    cutoff = float(cutoff_hz)
    wn = cutoff / nyquist

    if wn < 1e-3:
        target_fs = max(cutoff * 20.0, 1e-6)
        step = max(int(np.floor(fs / target_fs)), 1)
        step = min(step, max(1, values.size // 64))
        if step > 1:
            small, centres = _block_mean(values, step)
            filt_small = lowpass(small, fs / step, cutoff, order=order)
            return np.interp(np.arange(values.size, dtype=float), centres,
                             filt_small).astype(in_dtype, copy=False)

    sos = butter(order, cutoff, btype="lowpass", fs=fs, output="sos")
    pad = int(np.ceil(3.0 * fs / cutoff))
    pad = max(pad, 3 * (2 * order) + 1)

    if values.size > _FILTER_BLOCK:
        margin = min(max(pad, int(round(20.0 * fs / cutoff))), values.size // 2)
        padded = np.pad(values, margin, mode="symmetric")
        out = np.empty_like(values)
        for start in range(0, values.size, _FILTER_BLOCK):
            stop = min(start + _FILTER_BLOCK, values.size)
            seg = sosfiltfilt(sos, padded[start: stop + 2 * margin].astype(np.float64),
                              padtype=None)
            out[start:stop] = seg[margin: margin + (stop - start)].astype(in_dtype, copy=False)
            del seg
        return out

    pad = min(pad, 5_000_000)
    padded = np.pad(values.astype(np.float64), pad, mode="symmetric")
    filt = sosfiltfilt(sos, padded, padtype=None)
    return filt[pad: pad + values.size].astype(in_dtype, copy=False)


def _ols_fit(x, y):
    A = np.column_stack([x, np.ones_like(x)])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(beta[0]), float(beta[1])


def _irls_fit(x, y, tuning=1.345, max_iter=50, tol=1e-8):
    """Huber iteratively-reweighted least squares."""
    A = np.column_stack([x, np.ones_like(x)])
    slope, intercept = _ols_fit(x, y)
    beta = np.array([slope, intercept], dtype=float)

    for _ in range(max_iter):
        resid = y - A @ beta
        mad = np.median(np.abs(resid - np.median(resid)))
        scale = 1.4826 * mad
        if not np.isfinite(scale) or scale <= 0:
            break
        u = resid / (tuning * scale)
        w = np.where(np.abs(u) <= 1.0, 1.0, 1.0 / np.maximum(np.abs(u), 1e-12))
        sw = np.sqrt(w)
        beta_new, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new

    return float(beta[0]), float(beta[1])


def _bisquare_fit(x, y, tuning=1.4, max_iter=100, tol=1e-9):
    """IRLS with Tukey's bisquare weights, w = (1 - u^2)^2 for |u| < 1 and 0 beyond,"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size > 200_000:
        step = int(np.ceil(x.size / 100_000))
        x, _ = _block_mean(x, step)
        y, _ = _block_mean(y, step)
        x, y = x[:min(x.size, y.size)], y[:min(x.size, y.size)]
    A = np.column_stack([x, np.ones_like(x)])

    def refine(beta):
        beta = np.asarray(beta, dtype=float)
        for _ in range(max_iter):
            resid = y - A @ beta
            scale = 1.4826 * np.median(np.abs(resid - np.median(resid)))
            if not np.isfinite(scale) or scale <= 0:
                break
            u = resid / (tuning * scale)
            w = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
            if (w > 0).sum() < 10:
                break
            sw = np.sqrt(w)
            beta_new, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
            done = np.max(np.abs(beta_new - beta)) < tol * max(1.0, np.max(np.abs(beta)))
            beta = beta_new
            if done:
                break
        resid = y - A @ beta
        return beta, float(np.median(np.abs(resid - np.median(resid))))

    starts = [_irls_fit(x, y)]
    n = x.size
    if n >= 400:
        for q in range(4):
            sl = slice(q * n // 4, (q + 1) * n // 4)
            if np.ptp(x[sl]) > 0:
                starts.append(_ols_fit(x[sl], y[sl]))
    best, best_mad = None, np.inf
    for st in starts:
        if not np.all(np.isfinite(st)):
            continue
        beta, mad = refine(st)
        if np.all(np.isfinite(beta)) and mad < best_mad * (1 - 1e-9):
            best, best_mad = beta, mad
    if best is None:
        best = np.asarray(starts[0], dtype=float)
    return float(best[0]), float(best[1])


def control_agreement(control, signal, fs, trend_sec=60.0):
    """Do the control's faster changes go WITH the signal's (movement, fibre, blood: a valid"""
    step = max(int(round(fs)), 1)
    a, _ = _block_mean(np.asarray(signal, dtype=float), step)
    b, _ = _block_mean(np.asarray(control, dtype=float), step)
    n = min(a.size, b.size)
    if n < 30:
        return float("nan"), int(n)
    a, b = a[:n], b[:n]
    win = int(max(5, min(round(trend_sec), n // 3))) | 1
    ha = a - pd.Series(a).rolling(win, center=True, min_periods=1).median().to_numpy()
    hb = b - pd.Series(b).rolling(win, center=True, min_periods=1).median().to_numpy()
    if np.nanstd(ha) == 0 or np.nanstd(hb) == 0:
        return float("nan"), int(n)
    return float(np.corrcoef(ha, hb)[0, 1]), int(n)


def fast_component(values, fs, trend_sec=60.0):
    """values minus their slow trend (running median over `trend_sec` of 1-s block means,"""
    v = np.asarray(values, dtype=float)
    step = max(int(round(fs)), 1)
    small, centres = _block_mean(v, step)
    if small.size < 30:
        return v - np.nanmedian(v)
    win = int(max(5, min(round(trend_sec), small.size // 3))) | 1
    trend = pd.Series(small).rolling(win, center=True, min_periods=1).median().to_numpy()
    return v - np.interp(np.arange(v.size), centres, trend)


def bleaching_baseline(signal, control, fs, tuning=1.4):
    """Baseline of the signal channel when the control cannot be subtracted (it carries an"""
    from scipy.optimize import curve_fit
    sig = np.asarray(signal, dtype=float)
    ctl = np.asarray(control, dtype=float)
    med = float(np.nanmedian(sig))
    flat = np.full(sig.size, med)
    step = max(int(round(fs)), 1)
    small, centres = _block_mean(ctl, step)
    t = centres / fs
    T = float(ctl.size) / fs
    if small.size < 30:
        return flat, "median of the signal (recording too short to model bleaching)"
    lo, hi = float(np.min(small)), float(np.max(small))
    span = max(hi - lo, 1e-12)
    try:
        bounds = ([0, 0, 0, 1.0, 10.0], [hi, 20 * span, 20 * span, max(T, 5.0), 50 * T + 100])
        p0 = [lo, span * 0.3, span * 0.7, max(T / 20, 2.0), max(T / 2, 20.0)]
        p0 = [min(max(p, b0 + 1e-12), b1 - 1e-12) for p, b0, b1 in zip(p0, *bounds)]
        params, _ = curve_fit(_double_exponential, t, small, p0=p0, bounds=bounds, maxfev=20000,
                              loss="soft_l1",
                              f_scale=max(1.4826 * np.median(np.abs(small - np.median(small))) * 0.2, 1e-9))
        b_ctl = _double_exponential(np.arange(ctl.size) / fs, *params)
    except Exception:
        return flat, "median of the signal (the control's bleaching curve could not be fitted)"
    if not np.all(np.isfinite(b_ctl)) or b_ctl.min() <= 0:
        return flat, "median of the signal (the control's bleaching curve was not usable)"
    with np.errstate(divide="ignore", invalid="ignore"):
        a_ = float(np.nanmedian(sig / b_ctl))
    if not np.isfinite(a_) or a_ <= 0:
        return flat, "median of the signal (the bleaching curve could not be scaled)"
    return a_ * b_ctl, "control's bleaching curve, scaled to the signal"


def fit_control_to_signal(control, signal, method="ols", tuning=1.345,
                          negative_slope_policy="zero", fit_mask=None):
    """Scale the 405 control onto the 465 signal. With `fit_mask`, the line is fitted on those samples only (a
    reference period) and then applied to the whole recording."""
    control = np.asarray(control, dtype=float)
    signal = np.asarray(signal, dtype=float)
    good = np.isfinite(control) & np.isfinite(signal)
    if fit_mask is not None:
        good &= np.asarray(fit_mask, bool)
    if good.sum() < 3:
        raise ValueError("Not enough finite samples to fit 405 onto 465.")

    x, y = control[good], signal[good]
    if method == "irls":
        slope, intercept = _irls_fit(x, y, tuning=tuning)
    elif method == "bisquare":
        slope, intercept = _bisquare_fit(x, y, tuning=tuning)
    else:
        slope, intercept = _ols_fit(x, y)

    raw_slope, raw_intercept = slope, intercept
    clamped = False
    if slope < 0 and negative_slope_policy == "zero":
        slope, intercept = 0.0, float(np.mean(y))
        clamped = True

    fitted = slope * control + intercept
    resid = y - (slope * x + intercept)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else float("nan")
    r_xy = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    info = {"raw_slope": float(raw_slope), "raw_intercept": float(raw_intercept),
            "slope_clamped": clamped, "r2": r2, "pearson_r_405_465": r_xy}
    return fitted, float(slope), float(intercept), info


def compute_f0(signal, fs, method="lowpass", lowpass_hz=0.001,
               percentile=10.0, window_sec=1800.0):
    """Estimate baseline fluorescence F0 from the SIGNAL channel."""
    signal = np.asarray(signal)
    if not np.issubdtype(signal.dtype, np.floating):
        signal = signal.astype(np.float32)

    if method == "lowpass":
        f0 = lowpass(signal, fs, lowpass_hz)
    elif method == "rolling_percentile":
        win = max(int(round(float(window_sec) * float(fs))), 3)
        f0 = (
            pd.Series(signal)
            .rolling(win, center=True, min_periods=max(3, win // 10))
            .quantile(percentile / 100.0)
            .bfill().ffill().to_numpy()
        )
    elif method == "percentile":
        f0 = np.full_like(signal, float(np.nanpercentile(signal, percentile)))
    elif method == "median":
        f0 = np.full_like(signal, float(np.nanmedian(signal)))
    else:
        raise ValueError(f"Unknown F0 method: {method}")

    scale = np.nanmedian(np.abs(f0))
    eps = scale * 1e-9 if np.isfinite(scale) and scale > 0 else 1e-12
    return np.where(np.isfinite(f0) & (np.abs(f0) > eps), f0, np.nan)


def zscore(values, baseline_mask=None, robust=False):
    """z = (x - centre) / spread"""
    values = np.asarray(values, dtype=float)
    ref = values if baseline_mask is None else values[np.asarray(baseline_mask, dtype=bool)]
    ref = ref[np.isfinite(ref)]
    if ref.size < 2:
        return np.full_like(values, np.nan)

    if robust:
        centre = float(np.median(ref))
        spread = 1.4826 * float(np.median(np.abs(ref - centre)))
    else:
        centre = float(np.mean(ref))
        spread = float(np.std(ref, ddof=1))

    if not np.isfinite(spread) or spread <= 0:
        return np.full_like(values, np.nan)
    return (values - centre) / spread


def rolling_mean_by_time(time_sec, values, window_sec=1800.0, centered=True):
    """Time-aware rolling mean; correct even with irregular sampling or gaps."""
    time_sec = np.asarray(time_sec, dtype=float)
    values = np.asarray(values, dtype=float)
    if time_sec.size == 0:
        return values.copy()

    order = np.argsort(time_sec)
    s = pd.Series(values[order], index=pd.to_timedelta(time_sec[order], unit="s"))
    smooth = s.rolling(
        window=pd.Timedelta(seconds=max(float(window_sec), 1.0)),
        center=bool(centered),
        min_periods=1,
    ).mean().to_numpy()

    out = np.empty_like(smooth, dtype=float)
    out[order] = smooth
    return out


def crop_and_rezero(df, start_sec=None, end_sec=None, rezero=True,
                    time_col="time_sec"):
    """Keep [start_sec, end_sec] and optionally shift time so the crop start is t=0."""
    out = df.copy()
    if time_col not in out.columns:
        raise ValueError(f"Column '{time_col}' not found for cropping.")

    t = pd.to_numeric(out[time_col], errors="coerce")
    mask = np.ones(len(out), dtype=bool)
    if start_sec is not None:
        mask &= (t >= float(start_sec)).to_numpy()
    if end_sec is not None:
        mask &= (t <= float(end_sec)).to_numpy()

    out = out.loc[mask].reset_index(drop=True)
    if out.empty:
        return out, 0.0

    offset = float(start_sec) if (rezero and start_sec is not None) else 0.0
    if offset:
        if "original_time_sec" not in out.columns:
            out["original_time_sec"] = out[time_col].to_numpy(dtype=float)
        out[time_col] = out[time_col].to_numpy(dtype=float) - offset
        if "elapsed_hours" in out.columns:
            out["elapsed_hours"] = out[time_col] / 3600.0
    return out, offset


def decimate_after_lowpass(values, factor):
    """Reduce the sample rate by an integer factor by averaging within bins."""
    values = np.asarray(values)
    factor = int(max(1, factor))
    if factor == 1:
        return values
    n = (len(values) // factor) * factor
    if n == 0:
        return values
    return values[:n].reshape(-1, factor).mean(axis=1)


def _double_exponential(t, const, amp_fast, amp_slow, tau_fast, tau_slow):
    return const + amp_slow * np.exp(-t / tau_slow) + amp_fast * np.exp(-t / tau_fast)


def fit_double_exponential(values, fs):
    """pyPhotometry photobleaching model"""
    from scipy.optimize import curve_fit
    values = np.asarray(values, dtype=float)
    step = max(int(round(fs)), 1)
    small, centres = _block_mean(values, step)
    t_small = centres / fs
    max_sig = float(np.max(values))
    if not np.isfinite(max_sig) or max_sig <= 0 or small.size < 6:
        return None
    p0 = [max_sig / 2, max_sig / 4, max_sig / 4, 300, 3000]
    bounds = ([0, 0, 0, 60, 600], [max_sig, max_sig, max_sig, 600, 36000])
    try:
        params, _ = curve_fit(_double_exponential, t_small, small, p0=p0,
                              bounds=bounds, maxfev=10000)
    except Exception:
        return None
    return _double_exponential(np.arange(values.size) / fs, *params)


def process_photometry(signal_raw, control_raw, fs, settings=None,
                       baseline_mask=None, analysis_hz=None, consume=False):
    """Run the full pipeline on one recording."""
    cfg = dict(DEFAULTS)
    if settings:
        cfg.update({k: v for k, v in settings.items() if v is not None})

    signal_raw = np.asarray(signal_raw)
    control_raw = np.asarray(control_raw)
    keep = cfg.get("keep_intermediates", False)
    warnings_out = []
    notes_out = []
    fs_in = float(fs)

    def _prep(raw):
        med = median_filter_trace(raw, fs, cfg["median_filter_sec"],
                                  cfg.get("median_kernel_samples", 0))
        filt = lowpass(med, fs, cfg["lowpass_hz"], cfg["filter_order"])
        return (med, filt) if keep else (None, filt)

    sig_med, sig_filt = _prep(signal_raw)
    if consume:
        del signal_raw
        signal_raw = None
    ctl_med, ctl_filt = _prep(control_raw)
    if consume:
        del control_raw
        control_raw = None

    bg_s, bg_c = float(cfg.get("signal_background") or 0.0), float(cfg.get("control_background") or 0.0)
    if bg_s or bg_c:
        sig_filt = sig_filt - bg_s
        ctl_filt = ctl_filt - bg_c
        if keep:
            sig_med, ctl_med = sig_med - bg_s, ctl_med - bg_c
        notes_out.append(f"Background subtracted before the analysis: {bg_s:g} from the signal channel, "
                         f"{bg_c:g} from the control channel (light that is not fluorescence).")
        if np.nanmin(sig_filt) <= 0 or np.nanmin(ctl_filt) <= 0:
            warnings_out.append("After background subtraction a channel reaches zero or below, so the "
                                "background value is too high for this recording. dF/F is unreliable.")

    if cfg["lowpass_hz"] >= 0.99 * fs_in / 2.0:
        notes_out.append(
            f"The {cfg['lowpass_hz']:g} Hz low-pass is at or above the Nyquist frequency "
            f"({fs_in / 2:g} Hz) for {fs_in:g} Hz sampling, so it has nothing to remove "
            "and was skipped. This is expected at 20 Hz and matches the paper.")

    decim = 1
    if analysis_hz and analysis_hz > 0 and fs > analysis_hz:
        target = max(float(analysis_hz), 2.5 * cfg["lowpass_hz"])
        decim = int(max(1, np.floor(fs / target)))
        if decim > 1:
            sig_filt = decimate_after_lowpass(sig_filt, decim)
            ctl_filt = decimate_after_lowpass(ctl_filt, decim)
            fs = fs / decim

    duration = sig_filt.size / float(fs)
    pipeline = cfg.get("pipeline", "douglass2025")
    fit_mask = None
    fw = cfg.get("fit_window_sec")
    if fw and pipeline in ("robust2025", "douglass2025"):
        a_, b_ = float(fw[0]), float(fw[1])
        tt = np.arange(sig_filt.size) / float(fs)
        fit_mask = (tt >= a_) & (tt <= b_)
        if fit_mask.sum() < max(30, int(60 * fs)):
            warnings_out.append("The reference period for the control fit holds less than a minute of this "
                                "recording, so the whole recording was used instead.")
            fit_mask = None
        else:
            notes_out.append(
                f"The control was fitted to the signal on the reference period only ({a_ / 60:g} to {b_ / 60:g} "
                "min) and that fit was applied to the whole recording, so a lasting change after the reference "
                "period is measured against the pre-change relationship instead of being partly fitted away.")
    sig_exp = ctl_exp = None

    if pipeline == "pyphotometry":
        sig_exp = fit_double_exponential(sig_filt, fs)
        ctl_exp = fit_double_exponential(ctl_filt, fs)
        if sig_exp is None or ctl_exp is None:
            warnings_out.append(
                "Double-exponential bleaching fit did not converge; fell back to the "
                "Douglass 2025 pipeline for this recording.")
            pipeline = "douglass2025"

    control_used = True
    agree_r = float("nan")
    if pipeline == "robust2025":
        agree_r, _n_agree = control_agreement(ctl_filt, sig_filt, fs)
        ctl_fit, slope, intercept, finfo = fit_control_to_signal(
            ctl_filt, sig_filt, method="bisquare", tuning=cfg["bisquare_tuning"],
            negative_slope_policy="zero", fit_mask=fit_mask)
        finfo["control_agreement_r"] = agree_r
        mode = str(cfg.get("control_use", "auto")).lower()
        reject = finfo["slope_clamped"] or np.nanmin(ctl_fit) <= 0 or mode == "never" or (
            mode == "auto" and np.isfinite(agree_r) and agree_r < cfg["control_reject_r"])
        _pm = slice(None) if fit_mask is None else fit_mask
        prop = float(np.nanmedian(sig_filt[_pm] / ctl_filt[_pm])) if np.all(ctl_filt > 0) else np.nan
        steep = finfo["raw_slope"] / prop if np.isfinite(prop) and prop > 0 else np.nan
        finfo["slope_vs_ratio"] = float(steep) if np.isfinite(steep) else None
        proportional = (not reject) and mode != "always" and np.isfinite(steep) and steep > cfg["max_slope_vs_ratio"]
        if proportional:
            ctl_fit = prop * ctl_filt
            slope, intercept = prop, 0.0
            finfo["baseline_method"] = "control scaled in proportion (465 / control ratio)"
            warnings_out.append(
                f"The free fit of the control to the signal had a slope {steep:.1f} times steeper than the "
                "ratio of the two channels, which happens when a large, lasting change in the signal coincides "
                "with the control's slow bleaching and would be removed as if it were bleaching. The control "
                "was therefore scaled in proportion instead (dF/F follows the 465 / control ratio).")
        if reject:
            control_used = False
            sig_use, fast_note = sig_filt, ""
            finfo["fast_correction_slope"] = None
            if mode != "never" and np.isfinite(agree_r) and agree_r > cfg["fast_correction_r"]:
                cf = fast_component(ctl_filt, fs)
                sf = fast_component(sig_filt, fs)
                s_fast, _ = _bisquare_fit(cf, sf, cfg["bisquare_tuning"])
                if np.isfinite(s_fast) and s_fast > 0:
                    sig_use = sig_filt - s_fast * cf
                    finfo["fast_correction_slope"] = float(s_fast)
                    fast_note = (" Its fast changes do go with the signal's (r = "
                                 f"{agree_r:.2f}), so those (movement, light-source noise; faster than about a "
                                 "minute) WERE removed; slower artefacts were not.")
            f0, how = bleaching_baseline(sig_use, ctl_filt, fs, cfg["bisquare_tuning"])
            delta_f = sig_use - f0
            why = ("it was switched off in the settings" if mode == "never" else
                   f"the fitted slope was negative ({finfo['raw_slope']:.3g})" if finfo["slope_clamped"] else
                   f"its fast changes run opposite to the signal's (r = {agree_r:.2f})"
                   if np.isfinite(agree_r) and agree_r < cfg["control_reject_r"] else
                   "the fitted control was not positive")
            warnings_out.append(
                f"The control channel was NOT used for this recording because {why}. A control that moves "
                "against the signal carries an inverted copy of the indicator's own response (the control "
                "wavelength is not exactly the indicator's isosbestic point), and subtracting it would add "
                f"signal instead of removing artefact. dF/F = (signal - baseline) / baseline, with the {how} "
                "as baseline." + (fast_note or " Movement artefacts are therefore NOT removed: check the raw "
                                  "control trace around the events you analyse."))
            slope, intercept = 0.0, float(np.nanmean(sig_filt))
            finfo["slope_clamped"] = False
            finfo["control_used"] = False
            finfo["baseline_method"] = how
            ctl_fit = f0
        else:
            finfo["control_used"] = True
            delta_f = sig_filt - ctl_fit
            f0 = ctl_fit
    elif pipeline == "pyphotometry":
        sig_bc = sig_filt - sig_exp
        ctl_bc = ctl_filt - ctl_exp
        motion, slope, intercept, finfo = fit_control_to_signal(
            ctl_bc, sig_bc, method=cfg["fit_method"], tuning=cfg["irls_tuning"],
            negative_slope_policy=cfg["negative_slope_policy"])
        delta_f = sig_bc - motion
        f0 = sig_exp
        ctl_fit = sig_exp + motion
    else:
        ctl_fit, slope, intercept, finfo = fit_control_to_signal(
            ctl_filt, sig_filt, method=cfg["fit_method"], tuning=cfg["irls_tuning"],
            negative_slope_policy=cfg["negative_slope_policy"], fit_mask=fit_mask)
        delta_f = sig_filt - ctl_fit
        f0 = compute_f0(
            sig_filt, fs,
            method=cfg["f0_method"],
            lowpass_hz=cfg["f0_lowpass_hz"],
            percentile=cfg["f0_percentile"],
            window_sec=cfg["f0_window_sec"],
        )
        if cfg["f0_method"] == "lowpass" and duration < 1.0 / cfg["f0_lowpass_hz"]:
            warnings_out.append(
                f"Recording is {duration / 60:.1f} min long, shorter than one period of the "
                f"{cfg['f0_lowpass_hz']:g} Hz F0 filter ({1 / cfg['f0_lowpass_hz'] / 60:.1f} min). "
                "F0 is therefore essentially the session mean of the 465 signal. The paper's "
                "F0 was designed for multi-hour to multi-day recordings.")

    sensor = str(cfg.get("sensor") or "gcamp").lower()
    if sensor != "gcamp" and control_used and pipeline != "pyphotometry" or (
            sensor != "gcamp" and pipeline == "pyphotometry"):
        warnings_out.append(
            ("The sensor is set to a GRAB / dLight type. " if sensor == "grab" else
             "The sensor is not set to GCaMP. ") +
            "405 nm is not the isosbestic point of these sensors (about 440 nm for several GRAB sensors), so the "
            "405 channel changes with the signal itself and subtracting it can shrink, enlarge or invert a real "
            "response. Consider 'Use the control channel: Never' (bleaching is then still removed), and check the "
            "raw 405 trace around your events.")
    if pipeline == "robust2025" and control_used and fit_mask is None:
        sv = finfo.get("slope_vs_ratio")
        if sv is not None and not finfo.get("baseline_method") and (sv > 1.6 or sv < 0.6):
            notes_out.append(
                f"The control-to-signal fit is {sv:.2f} times the plain ratio of the two channels. That happens "
                "when the channels bleach at different rates, but also when a lasting change in the signal "
                "(fast / refeed, pup removal, an injection) coincides with bleaching, and then part of that change "
                "is removed as if it were bleaching. If this recording has such a change, set 'Control fit: "
                "reference period' (Processing method) to the time before it.")
    if finfo["slope_clamped"]:
        warnings_out.append(
            f"The 405-to-465 fit gave a NEGATIVE slope ({finfo['raw_slope']:.3g}), so it was set "
            "to 0 and only a constant was subtracted (no motion correction). Movement and "
            "bleaching move both channels the same way, so they give a positive slope. A "
            "negative one usually means 465 has a large real calcium change: 405 nm sits a few "
            "nm below GCaMP's isosbestic point, so when calcium falls 405 rises slightly (and "
            "the reverse). Common in strong recordings, e.g. AgRP neurons falling when food "
            "appears. Still check the raw 405 for movement by eye.")
    elif control_used and np.isfinite(finfo["r2"]) and finfo["r2"] < 0.05:
        warnings_out.append(
            f"405 explains only {100 * finfo['r2']:.1f}% of the 465 variance, so motion "
            "correction removed very little. This does not show that the animal moved little: "
            "check the raw 405 trace around the events you analyse.")

    dff = delta_f / f0
    if cfg["dff_units"] == "percent":
        dff = dff * 100.0

    z = zscore(
        dff,
        baseline_mask=baseline_mask if cfg["zscore_mode"] == "baseline" else None,
        robust=(cfg["zscore_mode"] == "robust"),
    )

    return {
        "fs": fs, "decimation_factor": decim,
        "sig_med": sig_med, "ctl_med": ctl_med,
        "sig_filt": sig_filt, "ctl_filt": ctl_filt,
        "ctl_fit": ctl_fit, "deltaF": delta_f,
        "F0_trace": f0, "F0": float(np.nanmedian(f0)),
        "dFF": dff, "z_dFF": z,
        "slope": slope, "intercept": intercept,
        "fit_info": finfo,
        "pipeline_used": pipeline,
        "duration_sec": duration,
        "warnings": warnings_out,
        "notes": notes_out,
        "settings": cfg,
    }


PROCESS_WORDS = ("control", "405", "slope", "fit", "bleach", "background", "f0", "motion")


def reprocess_saved(time_sec, sig_raw, ctl_raw, settings=None, old_dff=None, old_z=None):
    """Re-run the pipeline on the saved, already-averaged signals (e.g. 1 sample/s) of a recording whose
    original file is not loaded. The averaging has already removed sample-level spikes, so no median filter is
    used. z-scores are put on the same footing as the originals, which were scaled with the full-rate SD: the
    ratio of that SD to the SD of the saved dF/F (read from the old z vs old dF/F) is carried over."""
    t = np.asarray(time_sec, dtype=float)
    s = np.asarray(sig_raw, dtype=float)
    c = np.asarray(ctl_raw, dtype=float)
    good = np.isfinite(t) & np.isfinite(s) & np.isfinite(c)
    if good.sum() < 100:
        raise ValueError("Too few saved samples to re-process.")
    dt = np.diff(t[good])
    dt = dt[np.isfinite(dt) & (dt > 0)]
    fs = 1.0 / float(np.median(dt))
    cfg = dict(settings or {})
    cfg["median_kernel_samples"] = 0
    cfg["median_filter_sec"] = 0.0
    res = process_photometry(s[good], c[good], fs, settings=cfg)
    n = len(t)

    def full(a):
        out = np.full(n, np.nan)
        a = np.asarray(a, dtype=float)
        if a.size == int(good.sum()):
            out[good] = a
        return out

    dff = full(res["dFF"])
    z = full(res["z_dFF"])
    scale = 1.0
    if old_dff is not None and old_z is not None:
        od, oz = np.asarray(old_dff, float), np.asarray(old_z, float)
        ok = np.isfinite(od) & np.isfinite(oz)
        if ok.sum() > 100 and np.nanstd(od[ok]) > 0:
            a, b = np.polyfit(od[ok], oz[ok], 1)
            r = np.corrcoef(od[ok], oz[ok])[0, 1]
            if a > 0 and r > 0.9999:
                ratio = (1.0 / a) / np.nanstd(od[ok])
                if 1.0 <= ratio <= 100.0:
                    scale = ratio
    if scale != 1.0:
        m, sd = np.nanmean(dff), np.nanstd(dff)
        if sd > 0:
            z = (dff - m) / (sd * scale)
    win = float(res["settings"].get("long_term_smooth_sec", 1800.0))
    tt = np.where(np.isfinite(t), t, 0.0)
    return {
        "fs": fs, "sig_filt": full(res["sig_filt"]), "ctl_filt": full(res["ctl_filt"]),
        "ctl_fit": full(res["ctl_fit"]), "deltaF": full(res["deltaF"]), "F0_trace": full(res["F0_trace"]),
        "dFF": dff, "z_dFF": z,
        "dFF_30min_mean": rolling_mean_by_time(tt, dff, win, centered=True),
        "z_dFF_30min_mean": rolling_mean_by_time(tt, z, win, centered=True),
        "z_scale_ratio": scale, "res": res,
    }


def crop_ppd_file(src, dst, start_sec=None, end_sec=None, clock_source="auto"):
    """Write a new .ppd holding only [start_sec, end_sec] of `src` (seconds on the app's time axis).

    The samples are copied unchanged; the header gets the new start and end times, so the new file starts at
    00:00:00 and keeps the true clock time. Returns a dict describing the new file."""
    src, dst = Path(src), Path(dst)
    with open(src, "rb") as f:
        header_size = int.from_bytes(f.read(2), "little")
        header = parse_header_bytes(f.read(header_size))
    buf = np.fromfile(src, dtype=np.uint8, offset=2 + header_size)
    fs = float(header["sampling_rate"])
    mode = str(header.get("mode", "")).strip()
    n_analog = _header_int(header, "n_analog_channels", "n_analog_signals", default=2)
    words = 2 * n_analog if ("pulsed" in mode.lower() and _parse_version(header.get("version", "0.0.0")) >= (1, 1)) \
        else n_analog
    layout = _pc_layout(header, buf, words, fs)
    if layout is not None:
        bps, wps, _ = layout
        n_file = len(buf) // bps
        rec = np.frombuffer(buf[: n_file * bps], dtype=np.dtype({
            "names": ["w", "t"], "formats": [("<u2", (wps,)), "<f8"], "offsets": [0, 2 * wps], "itemsize": bps}))
        frames, pc_t = rec["w"], rec["t"]
    else:
        bps = 2 * words
        n_file = len(buf) // bps
        frames = np.frombuffer(buf[: n_file * bps], dtype="<u2").reshape(-1, words)
        pc_t = None
    keep, _, _, _ = clean_samples(frames, pc_t, fs, (header.get("pc_clock") or {}).get("utc_offset_s"))
    idx = np.flatnonzero(keep) if keep is not None else np.arange(n_file)
    clock = build_clock_model(header, fs, idx.size, None if pc_t is None else pc_t[idx], clock_source=clock_source)
    t = ppd_time_axis(clock, idx.size)
    sel = np.ones(idx.size, bool)
    if start_sec is not None:
        sel &= t >= float(start_sec)
    if end_sec is not None:
        sel &= t <= float(end_sec)
    if not sel.any():
        raise ValueError(f"{src.name}: no samples between the crop start and end.")
    raw_idx = idx[sel]
    t0, t1 = float(t[sel][0]), float(t[sel][-1])
    new = dict(header)
    start_local = _parse_local(clock.get("start_local"))
    if start_local is not None:
        new_start = start_local + pd.Timedelta(seconds=t0)
        new["date_time"] = new_start.isoformat(timespec="milliseconds")
        new["end_time"] = (start_local + pd.Timedelta(seconds=t1 + 1.0 / fs)).isoformat(timespec="milliseconds")
    else:
        new_start = None
    new["n_samples"] = int(raw_idx.size)
    new["duration_s"] = round(raw_idx.size / fs, 3)
    if pc_t is not None:
        cs = dict(new.get("clock_summary") or {})
        cs["first_sample_unix"] = float(pc_t[raw_idx[0]])
        cs["last_sample_unix"] = float(pc_t[raw_idx[-1]])
        new["clock_summary"] = cs
        pcc = dict(new.get("pc_clock") or {})
        if pcc:
            pcc["anchor_unix_s"] = float(pc_t[raw_idx[0]])
            off = pcc.get("utc_offset_s")
            if off is not None:
                pcc["anchor_local_time"] = (pd.Timestamp(float(pc_t[raw_idx[0]]) + float(off), unit="s")
                                            .isoformat())
            new["pc_clock"] = pcc
    new["cropped_from"] = {"file": src.name, "start_sec": round(t0, 4), "end_sec": round(t1, 4)}
    if isinstance(header.get("events"), list):
        new["events"] = _events_after_cut(header["events"], raw_idx, fs)
        new["n_events"] = len(new["events"])
    new.pop("events_copy_of", None)
    hb = json.dumps(new).encode("utf-8")
    if len(hb) >= 65536:
        raise ValueError("The header is too long to write.")
    body = buf[: n_file * bps].reshape(n_file, bps)[raw_idx]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        f.write(len(hb).to_bytes(2, "little"))
        f.write(hb)
        f.write(np.ascontiguousarray(body).tobytes())
    return {"path": dst, "start_sec": t0, "end_sec": t1, "n_samples": int(raw_idx.size), "new_start": new_start}


def _events_after_cut(events, raw_idx, fs):
    """The recorder's event labels for a file cut down to the samples `raw_idx`: sample numbers and seconds are
    counted from the new first sample, and events wholly outside the cut are dropped. A period that the cut
    goes through is kept (its start can then be negative, or its end lie past the end, as in a snapshot)."""
    first, last, n = int(raw_idx[0]), int(raw_idx[-1]), int(raw_idx.size)

    def moved(sample):
        sample = int(round(float(sample)))
        if sample < first:
            return sample - first
        if sample > last:
            return n - 1 + (sample - last)
        return int(np.searchsorted(raw_idx, sample))

    out = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev = dict(ev)
        try:
            start = moved(ev["sample"]) if ev.get("sample") is not None else \
                int(round(float(ev["start_s"]) * fs)) - first
            end = None
            if ev.get("end_sample") is not None:
                end = moved(ev["end_sample"])
            elif ev.get("end_s") is not None:
                end = int(round(float(ev["end_s"]) * fs)) - first
        except (KeyError, TypeError, ValueError):
            continue
        if start > n - 1 or (end if end is not None else start) < 0:
            continue
        if "sample" in ev:
            ev["sample"] = start
        ev["start_s"] = round(start / fs, 6)
        if end is not None:
            if "end_sample" in ev:
                ev["end_sample"] = end
            ev["end_s"] = round(end / fs, 6)
        out.append(ev)
    return out


def cropped_ppd_name(src, new_start):
    """'Group 3_P1-2026-11-28-120830.ppd' + new start -> 'Group 3_P1-2026-11-28-122830.ppd'."""
    stem = Path(src).stem
    m = re.match(r"^(.*?)-\d{4}-\d{2}-\d{2}-\d{6}$", stem)
    base = m.group(1) if m else stem + "_cropped"
    if new_start is None:
        return base + "_cropped.ppd"
    return f"{base}-{pd.Timestamp(new_start):%Y-%m-%d-%H%M%S}.ppd"
