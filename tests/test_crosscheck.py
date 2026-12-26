"""Checks added in the v2.6.1 cross-check of the whole app."""
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import events as evx  # noqa: E402
import photometry_core as pc  # noqa: E402

FS = 100
HDR = {"subject_ID": "m1", "date_time": "2026-11-30T10:00:00.000", "sampling_rate": FS,
       "mode": "2EX_2EM_continuous", "version": "1.0", "n_analog_signals": 2, "n_digital_signals": 2,
       "volts_per_division": [1e-4, 1e-4]}


def _ppd(path, n, **extra):
    """A small recording: two noisy channels, n samples at 100 Hz, no PC timestamps."""
    rng = np.random.default_rng(1)
    words = (np.stack([20000 + rng.integers(0, 400, n), 12000 + rng.integers(0, 400, n)], axis=1) << 1).astype("<u2")
    h = json.dumps({**HDR, **extra}).encode()
    path.write_bytes(struct.pack("<H", len(h)) + h + words.tobytes())
    return path


def _run(tmp_path, *files):
    return subprocess.run([sys.executable, str(ROOT / "lib" / "ana.py"), *map(str, files), "--roi", "G0",
                           "--outdir", str(tmp_path / "out"), "--no-static-plots"], capture_output=True, text=True)


def test_one_unreadable_recording_does_not_stop_the_others(tmp_path):
    good = _ppd(tmp_path / "good-2026-11-30-100000.ppd", 60 * FS)
    tiny = _ppd(tmp_path / "tiny-2026-11-30-110000.ppd", 2)
    r = _run(tmp_path, good, tiny)
    assert r.returncode == 0, r.stderr
    assert list((tmp_path / "out").rglob("good-*/processed_*.csv"))
    skipped = [ln for ln in r.stdout.splitlines() if ln.startswith("SKIPPED: ")]
    assert len(skipped) == 1 and "tiny-2026-11-30-110000.ppd" in skipped[0]
    assert "Traceback" not in skipped[0]


def test_only_unreadable_recordings_is_still_an_error(tmp_path):
    r = _run(tmp_path, _ppd(tmp_path / "tiny-2026-11-30-110000.ppd", 2))
    assert r.returncode != 0
    assert "SKIPPED: tiny-2026-11-30-110000.ppd" in r.stdout


EVENTS = [
    {"label": "Before", "kind": "event", "sample": 500, "start_s": 5.0, "unix": 1796000005.0},
    {"label": "Period", "kind": "event", "sample": 1500, "start_s": 15.0, "end_sample": 4500, "end_s": 45.0,
     "unix": 1796000015.0, "end_unix": 1796000045.0},
    {"label": "Inside", "kind": "event", "sample": 3000, "start_s": 30.0, "unix": 1796000030.0},
    {"label": "After", "kind": "event", "sample": 5500, "start_s": 55.0, "unix": 1796000055.0},
]


def test_cutting_a_recording_moves_its_event_labels(tmp_path):
    src = _ppd(tmp_path / "rec_events.ppd", 60 * FS, events=EVENTS, n_events=4, events_left_out=0,
               events_copy_of="rec.ppd")
    info = pc.crop_ppd_file(src, tmp_path / "cut.ppd", 20.0, 40.0)
    with open(info["path"], "rb") as fh:
        hdr = pc.parse_header_bytes(fh.read(int.from_bytes(fh.read(2), "little")))
    got = {e["label"]: e for e in hdr["events"]}
    assert set(got) == {"Period", "Inside"}          # events wholly outside the cut are gone
    assert hdr["n_events"] == 2
    assert abs(got["Inside"]["start_s"] - 10.0) < 1e-6 and got["Inside"]["sample"] == 1000
    assert abs(got["Period"]["start_s"] + 5.0) < 1e-6    # began 5 s before the cut: drawn from the cut's start
    assert abs(got["Period"]["end_s"] - 25.0) < 1e-6     # ends 5 s after the cut: drawn to the cut's end
    assert got["Inside"]["unix"] == 1796000030.0         # the real moment is unchanged
    assert "events_copy_of" not in hdr                   # a cut file is not a copy of the raw recording


def test_cutting_a_recording_without_labels_adds_none(tmp_path):
    src = _ppd(tmp_path / "old.ppd", 60 * FS)
    info = pc.crop_ppd_file(src, tmp_path / "cut.ppd", 20.0, 40.0)
    with open(info["path"], "rb") as fh:
        hdr = pc.parse_header_bytes(fh.read(int.from_bytes(fh.read(2), "little")))
    assert "events" not in hdr and "n_events" not in hdr


def test_event_times_follow_the_graphs_time_axis():
    """The graphs of a PC-timestamped recording run on the PC clock. The board's own clock drifts from it (and
    skips over lost data), so an event is placed by its clock time, not by its sample count."""
    hdr = {"sampling_rate": 130, "events": [
        {"label": "Late", "sample": 11232000, "start_s": 86400.0, "unix": 1796086403.5,
         "end_s": 86460.0, "end_unix": 1796086463.5},
        {"label": "No clock", "sample": 130, "start_s": 1.0}]}
    by_sample = {e["label"]: e for e in evx.header_events(hdr)}
    assert by_sample["Late"]["start_s"] == 86400.0
    on_axis = {e["label"]: e for e in evx.header_events(hdr, start_unix=1796000000.0)}
    assert abs(on_axis["Late"]["start_s"] - 86403.5) < 1e-6
    assert abs(on_axis["Late"]["end_s"] - 86463.5) < 1e-6
    assert on_axis["Late"]["start"] == "24:00:04"         # the table text is the rounded axis time
    assert on_axis["No clock"]["start_s"] == 1.0          # no clock time in the file: the sample count is used


def test_event_lands_on_its_sample_when_data_was_lost(tmp_path):
    """A PC-timestamped recording that lost 5 s of data at sample 2000: an event pressed at sample 3000 is at
    35 s on the graphs (which show the gap), although the recorder's own count says 30 s."""
    n, lost_at, lost = 60 * FS, 2000, 5.0
    t = 1796000000.0 + np.arange(n) / FS + np.where(np.arange(n) >= lost_at, lost, 0.0)
    rng = np.random.default_rng(2)
    rec = np.zeros(n, dtype=np.dtype({"names": ["w", "t"], "formats": [("<u2", (2,)), "<f8"],
                                      "offsets": [0, 4], "itemsize": 12}))
    rec["w"] = (np.stack([20000 + rng.integers(0, 400, n), 12000 + rng.integers(0, 400, n)], axis=1) << 1)
    rec["t"] = t
    ev = {"label": "Pressed", "kind": "event", "sample": 3000, "start_s": 30.0, "unix": float(t[3000])}
    h = json.dumps({**HDR, "pc_timestamps": True, "words_per_sample": 2, "bytes_per_sample": 12,
                    "skipped_chunks": 1, "corrupt_chunks": 0, "events": [ev],
                    "pc_clock": {"format": "unix_epoch_seconds_float64", "source": "system_clock",
                                 "utc_offset_s": 0}}).encode()
    path = tmp_path / "gap_events.ppd"
    path.write_bytes(struct.pack("<H", len(h)) + h + rec.tobytes())
    data = pc.read_ppd(path, with_time=True)
    clock = data["clock"]
    assert clock["source"] == "pc"
    on_graph = float(data["time_sec"][3000])
    assert abs(on_graph - 35.0) < 0.05
    got = evx.header_events(data["header"], start_unix=clock["start_unix"])[0]
    assert abs(got["start_s"] - on_graph) < 0.05
    assert evx._entry_key(got) == evx._entry_key(evx.header_events(data["header"])[0])   # no duplicate on re-upload


def test_same_animals_in_two_groups_get_a_paired_test():
    import pandas as pd
    import group_analysis as ga
    from scipy import stats as ss
    lac = [1.0, 3.0, 5.0, 7.0, 9.0]
    post = [1.6, 3.5, 5.7, 7.4, 9.8]          # every mouse goes up a little; the mice differ a lot
    d = pd.DataFrame({"group": ["lac"] * 5 + ["post"] * 5, "unit": list("abcde") * 2, "m": lac + post})
    _, tests = ga.compare_groups_values(d, "m")
    p = {t["test"].split(",")[0]: t["p"] for t in tests}
    assert p["Welch's t-test"] > 0.5            # as separate animals: nothing
    assert abs(p["paired t-test"] - ss.ttest_rel(post, lac).pvalue) < 1e-12 and p["paired t-test"] < 0.01
    d2 = d.assign(unit=list("abcde") + list("vwxyz"))   # different animals: no paired test offered
    assert not any("paired" in t["test"] for t in ga.compare_groups_values(d2, "m")[1])


def test_analysis_times_are_the_middle_of_each_averaged_block(tmp_path):
    """130 Hz recordings are averaged in blocks of 5 samples before the analysis; a step in the signal must be
    found at its true time, not 2 samples early."""
    fs, n, step_at = 130, 130 * 120, 130 * 60
    rng = np.random.default_rng(3)
    sig = 20000 + rng.integers(0, 60, n) + np.where(np.arange(n) >= step_at, 3000, 0)
    words = (np.stack([sig, 12000 + rng.integers(0, 60, n)], axis=1) << 1).astype("<u2")
    h = json.dumps({**HDR, "sampling_rate": fs}).encode()
    path = tmp_path / "step-2026-11-30-100000.ppd"
    path.write_bytes(struct.pack("<H", len(h)) + h + words.tobytes())
    r = subprocess.run([sys.executable, str(ROOT / "lib" / "ana.py"), str(path), "--roi", "G0", "--outdir",
                        str(tmp_path / "out"), "--no-static-plots", "--save-full", "--export-hz", "26"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    import pandas as pd
    df = pd.read_csv(next((tmp_path / "out").rglob("processed_*26Hz*.csv")))
    raw = df["G0_sig_raw"].to_numpy(float)
    lo, hi = np.median(raw[:1000]), np.median(raw[-1000:])
    i = int(np.argmax(raw > (lo + hi) / 2))
    frac = ((lo + hi) / 2 - raw[i - 1]) / (raw[i] - raw[i - 1])
    crossing = df["time_sec"][i - 1] + frac * (df["time_sec"][i] - df["time_sec"][i - 1])
    assert abs(crossing - (step_at - 0.5) / fs) < 0.004


def test_range_average_does_not_mix_in_time_outside_the_range():
    """z steps from 0 to 1 at 1 h. The average of the half hour before must be 0 and of the half hour after 1,
    whichever trace is drawn (the 30-min sliding mean ramps through the step)."""
    import ast
    import pandas as pd
    src = (ROOT / "app.py").read_text()
    fn = next(n for n in ast.parse(src).body if getattr(n, "name", "") == "summarize_zscore_ranges")
    ns = {"np": np, "pd": pd, "seconds_to_hms": lambda s: str(s)}
    exec(compile(ast.Module([fn], []), "app.py", "exec"), ns)
    t = np.arange(0, 7200.0)
    z = (t >= 3600).astype(float)
    smooth = pc.rolling_mean_by_time(t, z, 1800.0, centered=True)
    periods = [{"name": "before", "start_sec": 1800, "end_sec": 3599}, {"name": "after", "start_sec": 3600, "end_sec": 5400}]
    out = ns["summarize_zscore_ranges"](pd.DataFrame({"time_sec": t}), z, smooth, periods, "Sliding mean")
    assert list(out["Average z-score"].round(6)) == [0.0, 1.0]
    assert out["Max z-score"][0] > 0.4                      # min / max still describe the drawn sliding mean


def test_least_squares_fit_matches_scipy():
    from scipy import stats as ss
    rng = np.random.default_rng(4)
    u = rng.normal(1.0, 0.1, 5000)
    s_ = 2.5 * u + 0.3 + rng.normal(0, 0.05, 5000)
    fitted, a, b, info = pc.fit_control_to_signal(u, s_)
    ref = ss.linregress(u, s_)
    assert abs(a - ref.slope) < 1e-9 and abs(b - ref.intercept) < 1e-9
    assert abs(info["r2"] - ref.rvalue ** 2) < 1e-9
