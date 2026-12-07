"""Crop every loaded recording to one time window: hide the rest, restart the clock at 0, or write new .ppd files."""
from __future__ import annotations

import io
import re
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import graph_tools as gt
import photometry_core as pc

KINDS = ["Auto (AM/PM or a date = clock time)", "Time since the recording started", "Clock time"]
HOWS = ["Keep the original times (hide the rest)", "Restart the clock at 0 at the crop start"]
_CLOCKY = re.compile(r"(am|pm|a\.m\.|p\.m\.|\d{1,4}[/-]\d{1,2}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
                     re.I)


def _elapsed(text):
    s = str(text or "").strip().lower().replace(" ", "")
    if not s:
        return None
    try:
        if ":" in s:
            v = 0.0
            for part in s.split(":"):
                v = v * 60 + float(part)
            return v
        if re.fullmatch(r"([\d.]+[hms])+", s):
            return sum(float(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in re.findall(r"([\d.]+)([hms])", s))
        return float(s)
    except ValueError:
        return None


def _clock(text, clock_start, duration=None, after=0.0):
    if clock_start is None:
        return None
    s = str(text or "").strip()
    s = re.sub(r"(?i)\b([ap])\.m\.", r"\1m", s)
    has_date = bool(re.search(r"\d{1,4}[/-]\d{1,2}|[a-z]{3,}\s+\d", s, re.I))
    cs = pd.Timestamp(clock_start)
    try:
        ts = pd.Timestamp(s)
    except (ValueError, TypeError):
        try:
            ts = pd.Timestamp(f"{cs.year} {s}")
        except (ValueError, TypeError):
            return None
    if has_date and not re.search(r"\d{4}", s):
        ts = ts.replace(year=cs.year)
    if not has_date:
        tod = ts - ts.normalize()
        cands = [(cs.normalize() + pd.Timedelta(days=d) + tod - cs).total_seconds() for d in range(-1, 9)]
        inside = [c for c in cands if after - 1 <= c <= (duration or 0) + 1]
        return min(inside) if inside else cands[1]
    return (ts - cs).total_seconds()


def parse(text, clock_start, kind, duration=None, after=0.0):
    """Seconds since this recording started, or None. Raises ValueError for text it cannot read."""
    s = str(text or "").strip()
    if not s:
        return None
    use_clock = kind == KINDS[2] or (kind == KINDS[0] and _CLOCKY.search(s))
    if use_clock:
        if clock_start is None:
            raise ValueError("this recording has no clock time; type the time since it started instead")
        v = _clock(s, clock_start, duration, after)
    else:
        v = _elapsed(s)
    if v is None:
        raise ValueError(f"cannot read '{s}'. Use 0:30:00, 1h30m, 2:30 PM or 11/29 2:30 PM")
    return float(v)


def windows(results, start_text, end_text, kind):
    """{recording name: (start, end)} in seconds since that recording started (end None = to the end)."""
    out, errors = {}, []
    for r in results:
        cs = gt.clock_start_of(r["df"], r.get("settings"))
        t = pd.to_numeric(r["df"]["time_sec"], errors="coerce")
        dur = float(t.max()) if len(t) else 0.0
        try:
            a = parse(start_text, cs, kind, dur, 0.0)
            b = parse(end_text, cs, kind, dur, max(a or 0.0, 0.0))
        except ValueError as e:
            errors.append(f"{r['name']}: {e}")
            continue
        a = 0.0 if a is None else a
        while b is not None and b <= a and kind != KINDS[1] and _CLOCKY.search(str(end_text)) is not None \
                and b + 86400.0 - a <= 86400.0:
            b += 86400.0
        if b is not None and b <= a:
            errors.append(f"{r['name']}: the end is not after the start")
            continue
        out[str(r["name"])] = (a, b)
    return out, errors


def describe(results, wins):
    rows = []
    for r in results:
        w = wins.get(str(r["name"]))
        if w is None:
            continue
        a, b = w
        t = pd.to_numeric(r["df"]["time_sec"], errors="coerce")
        dur = float(t.max()) if len(t) else 0.0
        bb = dur if b is None else min(b, dur)
        cs = gt.clock_start_of(r["df"], r.get("settings"))
        multi = dur > 20 * 3600
        when = (f"{gt.fmt_clock(cs, a, date=multi, decimals=0)} → {gt.fmt_clock(cs, bb, date=multi, decimals=0)}, "
                if cs is not None else "")
        keep = max(0.0, bb - max(a, 0.0))
        if keep <= 0:
            rows.append(f"`{r['name']}`: {when}outside this recording, so it is left out")
            continue
        rows.append(f"`{r['name']}`: {when}{gt.fmt_hms(max(a, 0.0), 0)} → {gt.fmt_hms(bb, 0)} of the recording "
                    f"({gt.fmt_hms(keep, 0)} kept)")
    return rows


def apply(results, wins, roi, rezero, recompute):
    out = []
    for r in results:
        w = wins.get(str(r["name"]))
        if w is None:
            out.append(r)
            continue
        a, b = w
        df, offset = pc.crop_and_rezero(r["df"], a, b, rezero=rezero)
        if df.empty:
            continue
        if rezero and recompute and f"{roi}_dFF" in df.columns:
            df[f"{roi}_z_dFF"] = pc.zscore(pd.to_numeric(df[f"{roi}_dFF"], errors="coerce").to_numpy(float))
        if rezero and "elapsed_hhmmss" in df.columns:
            df["elapsed_hhmmss"] = [gt.fmt_hms(x, 0) for x in df["time_sec"]]
        new = dict(r, df=df)
        if r.get("digital_events"):
            hi = np.inf if b is None else b
            new["digital_events"] = {ch: t[(t >= a) & (t <= hi)] - offset for ch, t in r["digital_events"].items()}
        new["settings"] = dict(r.get("settings") or {})
        new["settings"].update({"cropped": bool(rezero), "crop_start_sec_original_timeline": a,
                                "crop_end_sec_original_timeline": b, "time_offset_subtracted_sec": offset,
                                "zscore_recomputed_on_crop": bool(rezero and recompute)})
        out.append(new)
    return out


def clock_span(results, wins):
    """Earliest and latest clock time kept, for cropping FED3 data the same way."""
    lo, hi = [], []
    for r in results:
        w = wins.get(str(r["name"]))
        cs = gt.clock_start_of(r["df"], r.get("settings"))
        if w is None or cs is None:
            continue
        t = pd.to_numeric(r["df"]["time_sec"], errors="coerce")
        b = float(t.max()) if w[1] is None else w[1]
        lo.append(pd.Timestamp(cs) + pd.Timedelta(seconds=w[0]))
        hi.append(pd.Timestamp(cs) + pd.Timedelta(seconds=b))
    return (min(lo), max(hi)) if lo else (None, None)


def filter_fed(fed, lo, hi):
    if fed is None or lo is None or getattr(fed, "events", pd.DataFrame()).empty:
        return fed
    e = fed.events
    t = pd.to_datetime(e["time"], errors="coerce")
    ev = e[(t >= lo) & (t <= hi)].reset_index(drop=True)
    cov = fed.coverage
    if not cov.empty and {"start", "stop"} <= set(cov.columns):
        cov = cov.copy()
        cov["start"] = pd.to_datetime(cov["start"], errors="coerce").clip(lower=lo, upper=hi)
        cov["stop"] = pd.to_datetime(cov["stop"], errors="coerce").clip(lower=lo, upper=hi)
        cov = cov[cov["stop"] > cov["start"]].reset_index(drop=True)
    return replace(fed, events=ev, coverage=cov)


def source_files(results, staged):
    """The original .ppd behind each recording, when it is loaded."""
    by_stem = {}
    for p in (staged or {}).values():
        p = Path(p)
        if p.suffix.lower() == ".ppd" and p.exists():
            by_stem[p.stem] = p
            by_stem[re.sub(r"[^A-Za-z0-9_.-]+", "_", p.stem)[:120]] = p
    return {str(r["name"]): by_stem.get(str(r["name"])) for r in results}


def make_files(results, wins, staged, clock_source="auto"):
    """Cropped .ppd files (or processed CSV when no .ppd is loaded). Returns (dir, [(name, path)], notes)."""
    out_dir = Path(tempfile.mkdtemp(prefix="pyphot_crop_"))
    made, notes = [], []
    src = source_files(results, staged)
    for r in results:
        w = wins.get(str(r["name"]))
        if w is None:
            continue
        a, b = w
        p = src.get(str(r["name"]))
        if p is not None:
            try:
                tmp = out_dir / "tmp.ppd"
                info = pc.crop_ppd_file(p, tmp, a, b, clock_source=clock_source)
                dst = out_dir / pc.cropped_ppd_name(p, info["new_start"])
                tmp.rename(dst)
                made.append((dst.name, dst))
                continue
            except Exception as e:
                notes.append(f"{r['name']}: could not cut the .ppd ({e}); saved the processed data as CSV instead.")
        else:
            notes.append(f"{r['name']}: the original .ppd is not loaded, so the processed data are saved as CSV.")
        df, _ = pc.crop_and_rezero(r["df"], a, b, rezero=True)
        if df.empty:
            notes.append(f"{r['name']}: nothing inside the window.")
            continue
        dst = out_dir / f"{r['name']}_cropped.csv"
        dst.write_bytes(gt.csv_bytes(df))
        made.append((dst.name, dst))
    return out_dir, made, notes


def zip_bytes(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, path in files:
            z.write(path, name)
    return buf.getvalue()


def _undo():
    st.session_state["crop_on"] = False


def panel(results, desktop=None, clock_source="auto"):
    """Sidebar controls. Returns the settings dict (on, start, end, kind, rezero, recompute)."""
    ss = st.session_state
    if ss.pop("_crop_off_pending", False):
        ss["crop_on"] = False
    on = st.toggle("Crop every graph to a time window", key="crop_on",
                   help="Everything outside the window disappears from every graph, table and statistic "
                        "(single recordings, side-by-side, feeding and group analysis).")
    c = st.columns(2)
    start = c[0].text_input("From", key="crop_from", placeholder="0:30:00 or 2:30 PM")
    end = c[1].text_input("To", key="crop_to", placeholder="blank = to the end")
    kind = st.radio("The times are", KINDS, key="crop_kind",
                    help="Time since start: 0:30:00, 90m, 1h30m or 5400 (seconds). Clock time: 2:30 PM, "
                         "14:30, 11/29 2:30 PM. Auto treats anything with AM/PM or a date as clock time, so "
                         "each recording is cut at the same moment of the day.")
    how = st.radio("After cropping", HOWS, key="crop_how",
                   help="Keep the original times: the kept part shows its usual times and the rest is gone. "
                        "Restart at 0: the crop start becomes 00:00:00 and downloads start there too.")
    rezero = how == HOWS[1]
    recompute = st.checkbox("Recompute the z-score on the kept part", value=True, key="crop_recompute",
                            disabled=not rezero,
                            help="On: z describes only the kept window. Off: keeps the whole-recording z.")
    cfg = {"on": on, "start": start, "end": end, "kind": kind, "rezero": rezero, "recompute": recompute}
    if not results:
        st.caption("Load recordings to crop them.")
        return cfg
    wins, errs = windows(results, start, end, kind)
    for e in errs:
        st.error(e)
    rows = describe(results, wins)
    if rows and (on or start or end):
        st.caption(("**Cropped:**  \n" if on else "**Would keep:**  \n") + "  \n".join(rows[:12]))
    b = st.columns(2)
    b[0].button("↩ Undo crop", key="crop_undo", on_click=_undo, disabled=not on, width="stretch")
    if b[1].button("Make new files", key="crop_make", disabled=not wins, width="stretch",
                   help="Writes new .ppd files holding only the window. They start at 00:00:00 and keep the "
                        "true clock time, so they open like any recording."):
        with st.spinner("Cutting the recordings..."):
            d, files, notes = make_files(results, wins, ss.get("staged"), clock_source)
        ss["_crop_files"] = {"dir": str(d), "files": [(n, str(p)) for n, p in files], "notes": notes}
    made = ss.get("_crop_files")
    if made and made.get("files"):
        files = [(n, Path(p)) for n, p in made["files"] if Path(p).exists()]
        for n in made.get("notes", []):
            st.caption(n)
        if files:
            st.caption("New files: " + ", ".join(f"`{n}`" for n, _ in files))
            st.download_button("Download the new files (ZIP)", zip_bytes(files), "cropped_recordings.zip",
                               "application/zip", key="crop_dl", width="stretch")
            if desktop is not None and st.button("Save them to the Desktop", key="crop_desk", width="stretch"):
                folder = Path(desktop) / "Cropped recordings"
                folder.mkdir(parents=True, exist_ok=True)
                for n, p in files:
                    (folder / n).write_bytes(Path(p).read_bytes())
                st.success(f"Saved {len(files)} file(s) to Desktop/{folder.name}.")
            ppds = [(n, p) for n, p in files if n.lower().endswith(".ppd")]
            if ppds and st.button("Analyse the new files instead", key="crop_use", width="stretch",
                                  help="Replaces the loaded recordings with the cut ones and re-runs the analysis, "
                                       "so every graph and download starts at 0. 'Go back to the original "
                                       "files' undoes it."):
                src = source_files(results, ss.get("staged"))
                old = {str(p) for p in src.values() if p is not None}
                ss["_staged_before_crop"] = dict(ss.get("staged") or {})
                staged = {k: v for k, v in (ss.get("staged") or {}).items() if str(Path(v)) not in old}
                for n, p in ppds:
                    staged[f"cropped/{n}"] = str(p)
                ss["staged"] = staged
                ss["_crop_off_pending"] = True
                ss["auto_run"] = True
                ss.pop("results", None)
                ss.pop("_crop_files", None)
                st.rerun()
    if ss.get("_staged_before_crop") and st.button("Go back to the original files", key="crop_back",
                                                    width="stretch"):
        ss["staged"] = ss.pop("_staged_before_crop")
        ss["auto_run"] = True
        ss.pop("results", None)
        st.rerun()
    return cfg
