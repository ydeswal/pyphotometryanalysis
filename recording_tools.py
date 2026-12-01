#!/usr/bin/env python3
"""
recording_tools.py
==================

Combine recordings (e.g. consecutive days) into one, or cut a stretch out of
one recording and treat it as a recording of its own. Works on PROCESSED
recordings: every part keeps the dF/F computed from its own session (its own
isosbestic fit and bleaching correction), which is the correct way to join
separate sessions; z is then recomputed over the combined (or cut) recording
unless you keep each part's own.

Combining
  "No offset"      each part sits at its real clock time; the time between
                   sessions stays as a gap (no line drawn across it), overlaps
                   are reported and the earlier part is kept.
  "Offset"         you choose which recording(s) to shift and by how much
                   (+/- H:MM:SS); a shifted part's clock times move with it,
                   and the shift is recorded in the settings.
Cutting
  from / to on the recording's time axis; the cut starts at time 0 and keeps
  its real clock times.

Pure functions (combine, cut) are tested in test_recording_tools.py; render()
is the Streamlit page.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import graph_tools as gt

ROLLING_SUFFIXES = ("_30min_mean",)


def _clock0(r):
    return gt.clock_start_of(r["df"], r.get("settings"))


def _roi_cols(df, roi):
    return [c for c in df.columns if c.startswith(f"{roi}_")]


def _finish(df, roi, start, z_mode, note_parts):
    """Time columns, z and rolling means for a combined / cut table."""
    t = df["time_sec"].to_numpy(float)
    df["elapsed_hours"] = t / 3600.0
    df["elapsed_hhmmss"] = [gt.fmt_hms(v, 0) for v in t]
    if start is not None:
        clk = pd.Timestamp(start) + pd.to_timedelta(t, unit="s")
        df["clock_time"] = pd.Series(clk.strftime("%Y-%m-%d %H:%M:%S.%f"), index=df.index).str.slice(0, 23)
    dcol = f"{roi}_dFF_percent" if f"{roi}_dFF_percent" in df.columns else None
    if z_mode == "combined" and dcol is not None:
        y = df[dcol].to_numpy(float)
        ok = np.isfinite(y)
        if ok.sum() > 2:
            df[f"{roi}_z_dFF"] = (y - np.mean(y[ok])) / np.std(y[ok], ddof=0)
    for c in [c for c in df.columns if c.endswith(ROLLING_SUFFIXES)]:
        base = c[: -len("_30min_mean")]
        if base in df.columns:
            s = pd.Series(df[base].to_numpy(float), index=pd.to_timedelta(t, unit="s"))
            df[c] = s.rolling("30min", center=True, min_periods=1).mean().to_numpy()
    return df


def combine(parts, roi, shifts=None, z_mode="combined", name="combined"):
    """
    parts   list of results {"name", "df", "settings"} (processed recordings, same ROI)
    shifts  {name: seconds} added to that part's clock position (0 / missing = no offset)
    z_mode  "combined": z over the combined dF/F (one recording); "keep": each part's own z

    Returns (result dict, report dict with gaps / overlaps / shifts).
    """
    shifts = shifts or {}
    if len(parts) < 2:
        raise ValueError("Choose at least two recordings to combine.")
    starts = [_clock0(p) for p in parts]
    have_clock = all(s is not None for s in starts)
    placed = []
    for p, s0 in zip(parts, starts):
        df = p["df"]
        t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
        sh = float(shifts.get(p["name"], 0.0) or 0.0)
        if have_clock:
            begin = pd.Timestamp(s0) + pd.Timedelta(seconds=sh)
        else:
            begin = None
        placed.append({"name": p["name"], "df": df, "t": t, "shift": sh, "begin": begin, "settings": p.get("settings")})
    if have_clock:
        placed.sort(key=lambda d: d["begin"])
        t0 = placed[0]["begin"]
        for d in placed:
            d["offset"] = (d["begin"] - t0).total_seconds()
    else:
        # no clock: one after the other, in the order given, plus the chosen shifts
        off = 0.0
        t0 = None
        for d in placed:
            d["offset"] = off + d["shift"]
            off = d["offset"] + (np.nanmax(d["t"]) if d["t"].size else 0.0) + 1.0
    cols = list(dict.fromkeys(c for d in placed for c in d["df"].columns))
    pieces, report = [], {"gaps": [], "overlaps": [], "shifts": {d["name"]: d["shift"] for d in placed},
                          "order": [d["name"] for d in placed], "used_clock": have_clock}
    last_end = -np.inf
    for k, d in enumerate(placed):
        df = d["df"].reindex(columns=cols).copy()
        x = d["t"] + d["offset"]
        keep = x > last_end
        if (~keep).any() and np.isfinite(last_end):
            report["overlaps"].append({"part": d["name"], "overlap_s": float(last_end - x[0]),
                                       "samples_dropped": int((~keep).sum())})
        df = df.loc[keep].copy()
        x = x[keep]
        if not len(df):
            continue
        if np.isfinite(last_end) and x[0] - last_end > 0:
            gap = float(x[0] - last_end)
            report["gaps"].append({"before": d["name"], "gap_s": gap})
            # one empty row so that no line is drawn across the gap
            blank = pd.DataFrame({c: [np.nan] for c in cols})
            blank["time_sec"] = last_end + min(gap / 2, 0.5)
            pieces.append(blank)
        df["time_sec"] = x
        df["source_recording"] = d["name"]
        pieces.append(df)
        last_end = float(x[-1])
    out = pd.concat(pieces, ignore_index=True)
    out = _finish(out, roi, t0, z_mode, report)
    if "clock_unix" in out.columns and have_clock:
        u0 = pd.to_numeric(placed[0]["df"]["clock_unix"], errors="coerce").dropna()
        if len(u0):
            out["clock_unix"] = float(u0.iloc[0]) - float(placed[0]["t"][0]) + out["time_sec"].to_numpy(float)
    first_settings = dict(placed[0]["settings"] or {})
    settings = {k: v for k, v in first_settings.items() if not str(k).startswith(("fit_", "control_agreement"))}
    settings.update({
        "combined_from": report["order"], "combined_shifts_s": report["shifts"], "combined_gaps": report["gaps"],
        "combined_overlaps": report["overlaps"], "z_score": "over the combined recording" if z_mode == "combined"
        else "each part's own", "cropped": False,
        "start_clock_local": str(t0) if t0 is not None else None,
        "notes": ([f"Combined from {len(placed)} recordings: " + ", ".join(report["order"]) + ". Each part's dF/F is "
                   "from its own session; "
                   + ("z was recomputed over the combined recording." if z_mode == "combined" else
                      "z is each part's own.")]
                  + ([f"Shifted: " + ", ".join(f"{n} by {gt.fmt_hms(s, 0)}" for n, s in report["shifts"].items() if s)]
                     if any(report["shifts"].values()) else [])
                  + [f"Gap before {g['before']}: {gt.fmt_hms(g['gap_s'], 0)} (left empty)." for g in report["gaps"]]
                  + [f"{o['part']} overlapped the previous part by {gt.fmt_hms(o['overlap_s'], 1)}; its first "
                     f"{o['samples_dropped']} samples were left out." for o in report["overlaps"]]),
    })
    return {"name": name, "df": out, "settings": settings, "derived": True}, report


def cut(part, roi, a, b, z_mode="cut", name=None):
    """A stretch [a, b] (seconds on the recording's axis) as a recording of its own, starting at 0.
    z_mode "cut": z recomputed within the cut (as for a new recording); "keep": the original z."""
    df = part["df"]
    t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
    a, b = sorted((float(a), float(b)))
    k = (t >= a) & (t <= b)
    if k.sum() < 3:
        raise ValueError("The stretch holds no data.")
    out = df.loc[k].copy()
    s0 = _clock0(part)
    new_start = (pd.Timestamp(s0) + pd.Timedelta(seconds=float(t[k][0]))) if s0 is not None else None
    out["time_sec"] = t[k] - t[k][0]
    out = _finish(out, roi, new_start, "combined" if z_mode == "cut" else "keep", None)
    if "clock_unix" in out.columns:
        u = pd.to_numeric(df["clock_unix"], errors="coerce").to_numpy(float)
        if np.isfinite(u[k][0]):
            out["clock_unix"] = u[k][0] + out["time_sec"].to_numpy(float)
    settings = dict(part.get("settings") or {})
    settings.update({"cut_from": part["name"], "cut_window_s": [float(t[k][0]), float(t[k][-1])],
                     "start_clock_local": str(new_start) if new_start is not None else None, "cropped": False,
                     "z_score": "recomputed within the cut" if z_mode == "cut" else "as in the full recording",
                     "notes": [f"Cut from {part['name']}: {gt.fmt_hms(t[k][0], 1)} to {gt.fmt_hms(t[k][-1], 1)} of "
                               "that recording; time 0 here is the start of the cut."
                               + (" z was recomputed within the cut." if z_mode == "cut" else "")]
                     + list(settings.get("notes") or [])})
    return {"name": name or f"{part['name']}_cut", "df": out.reset_index(drop=True), "settings": settings,
            "derived": True}


# =============================================================================
# STREAMLIT PAGE
# =============================================================================

def render(results, roi):
    import streamlit as st
    import theme as th
    from group_view import parse_clock_time, parse_recording_time

    st.markdown("### Combine or cut recordings")
    st.caption("New recordings made here appear in every view (one recording, Feeding, Group analysis) and can be "
               "downloaded as a processed CSV that the app reads back. They stay until you remove them.")
    names = [r["name"] for r in results]
    tab_c, tab_x = st.tabs(["Combine (e.g. consecutive days)", "Cut a stretch out"])

    with tab_c:
        chosen = st.multiselect("Recordings to join (at least two)", names, key="rt_comb")
        if len(chosen) >= 2:
            parts = [next(r for r in results if r["name"] == n) for n in chosen]
            starts = {p["name"]: _clock0(p) for p in parts}
            mode = st.radio("Offset", ["No offset: keep the real time stamps", "Offset: shift one or more recordings"],
                            key="rt_mode", horizontal=True,
                            help="No offset: every recording stays at its real clock time; the time between them "
                                 "is left empty. Offset: move the recordings you choose by the amount you type.")
            rows = []
            for p in parts:
                t = pd.to_numeric(p["df"]["time_sec"], errors="coerce")
                s0 = starts[p["name"]]
                rows.append({"recording": p["name"], "starts": gt.fmt12(s0, 0) if s0 is not None else "no clock",
                             "length": gt.fmt_hms(float(t.max() - t.min()), 0)})
            info = pd.DataFrame(rows)
            shifts = {}
            if mode.startswith("Offset"):
                st.caption("Which recording to shift, and by how much: + moves it later, − earlier (H:MM:SS, e.g. "
                           "-1:30:00). Leave 0 for the ones that stay put.")
                info["shift (H:MM:SS)"] = "0"
                ed = st.data_editor(info, key="rt_shift_ed", hide_index=True, width="stretch",
                                    disabled=["recording", "starts", "length"])
                bad = []
                for _, r in ed.iterrows():
                    v = parse_recording_time(str(r["shift (H:MM:SS)"]).strip() or "0")
                    if v is None:
                        bad.append(r["recording"])
                    else:
                        shifts[r["recording"]] = v
                if bad:
                    st.error("Shift not understood for: " + ", ".join(bad))
            else:
                st.dataframe(info, hide_index=True, width="stretch")
                if any(v is None for v in starts.values()):
                    st.warning("Some recordings have no clock time; they are joined one after the other in the order "
                               "chosen. Use 'Offset' to set the gaps between them.")
            zc = st.radio("z-score of the combined recording", ["Recompute over the combined recording",
                                                                  "Keep each part's own z"], key="rt_z",
                          horizontal=True)
            default_name = chosen[0] + f"_plus{len(chosen) - 1}"
            nm = st.text_input("Name of the new recording", default_name, key="rt_name",
                               help="Keep the animal ID in it so FED3 data pair with it automatically.")
            if st.button("Combine", type="primary", key="rt_go"):
                try:
                    res, rep = combine(parts, roi, shifts, "combined" if zc.startswith("Recompute") else "keep", nm)
                    _add(st, res)
                    st.success(f"Made '{nm}': " + "; ".join(res["settings"]["notes"]))
                except Exception as e:
                    st.error(str(e))

    with tab_x:
        src = st.selectbox("Recording", names, key="rt_cut_src")
        part = next(r for r in results if r["name"] == src)
        s0 = _clock0(part)
        t = pd.to_numeric(part["df"]["time_sec"], errors="coerce")
        st.caption(f"Runs {gt.fmt_hms(float(t.min()), 0)} → {gt.fmt_hms(float(t.max()), 0)}"
                   + (f" ({gt.fmt12(s0, 0)} → {gt.fmt12(s0 + pd.Timedelta(seconds=float(t.max())), 0)})"
                      if s0 is not None else "") + ". Type recording time (H:MM:SS) or clock time with AM/PM.")
        c = st.columns(3)
        a_txt = c[0].text_input("From", key="rt_cut_a", placeholder="2:00:00 or 3:00 PM")
        b_txt = c[1].text_input("To", key="rt_cut_b", placeholder="6:00:00 or 7:00 PM")
        zc = c[2].radio("z-score", ["Recompute within the cut", "Keep the original"], key="rt_cut_z")

        def _p(x):
            if not x:
                return None
            low = x.lower()
            if s0 is not None and ("am" in low or "pm" in low):
                return parse_clock_time(x, s0)
            return parse_recording_time(x)
        a, b = _p(a_txt), _p(b_txt)
        nm = st.text_input("Name of the new recording", f"{src}_cut", key="rt_cut_name")
        if st.button("Cut", type="primary", key="rt_cut_go", disabled=a is None or b is None):
            try:
                res = cut(part, roi, a, b, "cut" if zc.startswith("Recompute") else "keep", nm)
                _add(st, res)
                st.success(f"Made '{nm}' ({gt.fmt_hms(float(res['df']['time_sec'].max()), 0)} long).")
            except Exception as e:
                st.error(str(e))

    derived = st.session_state.get("derived_results", [])
    if derived:
        st.markdown("**Recordings made here**")
        for i, r in enumerate(derived):
            c = st.columns([3, 1.2, 1])
            c[0].markdown(f"`{r['name']}` · " + " ".join(r["settings"].get("notes", [])[:1]))
            c[1].download_button("Download CSV", r["df"].to_csv(index=False).encode(),
                                 f"{r['name']}_processed_output.csv", "text/csv", key=f"rt_dl_{i}")
            if c[2].button("Remove", key=f"rt_rm_{i}"):
                st.session_state["derived_results"] = [d for d in derived if d["name"] != r["name"]]
                st.session_state["results"] = [d for d in st.session_state.get("results", [])
                                               if d["name"] != r["name"]]
                st.rerun()
    th.explain("Why join processed recordings, not raw files?",
               "Each session has its own bleaching curve and its own fit of the 405 control to the 465 signal. "
               "Joining raw files and fitting once across the gap would force one fit onto two sessions, which bends "
               "the dF/F at the junction. Here each part keeps the dF/F of its own session and only then are they "
               "placed on one time axis; z is recomputed over the whole if you choose, so it is one normalisation "
               "across days.")


def _add(st, res):
    der = [d for d in st.session_state.get("derived_results", []) if d["name"] != res["name"]]
    st.session_state["derived_results"] = der + [res]
    st.session_state["results"] = [d for d in st.session_state.get("results", []) if d["name"] != res["name"]] + [res]


__all__ = ["combine", "cut", "render"]
