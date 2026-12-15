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
    """parts   list of results {"name", "df", "settings"} (processed recordings, same ROI)"""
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
        dt = float(np.median(np.diff(x))) if x.size > 2 else 1.0
        if np.isfinite(last_end) and x[0] - last_end > 1.5 * dt:
            gap = float(x[0] - last_end)
            report["gaps"].append({"before": d["name"], "gap_s": gap})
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
    """A stretch [a, b] (seconds on the recording's axis) as a recording of its own, starting at 0."""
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


PLACEMENTS = ["Keep the real times (gaps stay empty)", "Join end to end (gaps closed automatically)",
              "Set the shifts myself"]


def _span(p):
    t = pd.to_numeric(p["df"]["time_sec"], errors="coerce").to_numpy(float)
    t = t[np.isfinite(t)]
    dt = float(np.median(np.diff(t))) if t.size > 2 else 1.0
    return float(t.min()), float(t.max()), dt


def plan_shifts(parts, anchor=None):
    """Shifts (s) that put the recordings end to end in clock order, one sample apart; `anchor` keeps its times."""
    starts = [_clock0(p) for p in parts]
    if any(s is None for s in starts):
        return {p["name"]: 0.0 for p in parts}
    order = sorted(range(len(parts)), key=lambda i: pd.Timestamp(starts[i]))
    t0 = pd.Timestamp(starts[order[0]])
    shifts, prev_end = {}, None
    for i in order:
        lo, hi, dt = _span(parts[i])
        real = (pd.Timestamp(starts[i]) - t0).total_seconds()
        new = real if prev_end is None else prev_end + dt - lo
        shifts[parts[i]["name"]] = new - real
        prev_end = new + hi
    ref = shifts.get(anchor, 0.0) if anchor is not None else 0.0
    return {k: round(v - ref, 3) for k, v in shifts.items()}


def layout(parts, shifts):
    """Where each part sits before and after shifting, plus the gaps and overlaps between them."""
    starts = [_clock0(p) for p in parts]
    clock = all(s is not None for s in starts)
    rows, off = [], 0.0
    t0 = min(pd.Timestamp(s) for s in starts) if clock else None
    for p, s0 in zip(parts, starts):
        lo, hi, _ = _span(p)
        sh = float(shifts.get(p["name"], 0.0) or 0.0)
        if clock:
            real = (pd.Timestamp(s0) - t0).total_seconds()
            new = real + sh
        else:
            real, new = off, off + sh
            off = new + hi + 1.0
        rows.append({"name": p["name"], "a0": real + lo, "b0": real + hi, "a": new + lo, "b": new + hi, "shift": sh})
    rows.sort(key=lambda r: r["a"])
    base = rows[0]["a"]
    for r in rows:
        for k in ("a0", "b0", "a", "b"):
            r[k] -= base
    if t0 is not None:
        t0 = t0 + pd.Timedelta(seconds=base)
    joins = []
    for r1, r2 in zip(rows, rows[1:]):
        joins.append({"before": r2["name"], "gap": r2["a"] - r1["b"]})
    return rows, joins, t0


def preview_figure(parts, roi, shifts, height=460):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    rows, joins, t0 = layout(parts, shifts)
    pal = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#332288", "#882255"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.16,
                        row_heights=[min(0.6, 0.18 + 0.06 * len(parts)), 1 - min(0.6, 0.18 + 0.06 * len(parts))],
                        subplot_titles=("Where each recording goes", "Combined signal (preview, dF/F)"))
    names = [r["name"] for r in rows]
    for i, r in enumerate(rows):
        col = pal[i % len(pal)]
        if abs(r["shift"]) > 1e-6:
            fig.add_trace(go.Scatter(x=[r["a0"], r["b0"]], y=[r["name"]] * 2, mode="lines",
                                     line=dict(color="#cbd5e1", width=14), name="before shifting",
                                     showlegend=i == 0, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=[r["a"], r["b"]], y=[r["name"]] * 2, mode="lines", line=dict(color=col, width=14),
                                 name=r["name"], showlegend=False,
                                 hovertemplate=f"{r['name']}<br>shift {gt.fmt_hms(r['shift'], 0)}<extra></extra>"),
                      row=1, col=1)
    for r1, r2 in zip(rows, rows[1:]):
        if r2["a"] < r1["b"]:
            for rr in (1, 2):
                fig.add_vrect(x0=r2["a"], x1=r1["b"], fillcolor="rgba(220,38,38,0.25)", line_width=0, row=rr, col=1)
    for i, (p, r) in enumerate(zip(sorted(parts, key=lambda q: names.index(q["name"])), rows)):
        df = p["df"]
        col = f"{roi}_dFF_percent"
        if col in df.columns:
            y = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
        elif f"{roi}_dFF" in df.columns:
            y = 100.0 * pd.to_numeric(df[f"{roi}_dFF"], errors="coerce").to_numpy(float)
        else:
            continue
        t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
        idx = gt.minmax_indices(y, 1500)
        if idx is not None:
            t, y = t[idx], y[idx]
        fig.add_trace(go.Scattergl(x=t + (r["a"] - r["a0"]) + (r["a0"] - _span(p)[0]), y=y, mode="lines",
                                   line=dict(color=pal[i % len(pal)], width=1), showlegend=False,
                                   hovertemplate=r["name"] + ": %{y:.3g}<extra></extra>"), row=2, col=1)
    lo = min(r["a"] for r in rows)
    hi = max(r["b"] for r in rows)
    vals, labs = gt.axis_ticks(lo, hi, t0)
    fig.update_xaxes(tickvals=vals, ticktext=labs, row=2, col=1, title_text=gt.axis_title_for(t0))
    fig.update_xaxes(tickvals=vals, showticklabels=False, row=1, col=1)
    fig.update_yaxes(title_text="dF/F (%)", row=2, col=1)
    fig.update_yaxes(range=[len(rows) - 0.4, -0.6], row=1, col=1)
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=150, r=20, t=50, b=60),
                      legend=dict(orientation="h", yanchor="bottom", y=1.06, x=1, xanchor="right"),
                      font=dict(color="#111827"))
    return fig, rows, joins


def render(results, roi):
    import streamlit as st
    import theme as th
    import graph_help as gh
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
            clock = all(v is not None for v in starts.values())
            c = st.columns([2.6, 1.4])
            mode = c[0].radio("How to place them", PLACEMENTS, key="rt_place", horizontal=False,
                              help="Keep the real times: each recording stays at its real clock time; the time "
                                   "between them is left empty. Join end to end: the shifts are worked out for you "
                                   "so each recording starts right where the previous one ends. Set the shifts "
                                   "myself: start from those shifts and change any of them.")
            anchor = None
            if mode != PLACEMENTS[0] and clock:
                anchor = c[1].selectbox("Keep the clock times of", chosen, key="rt_anchor",
                                        help="This recording does not move; the others are shifted around it.")
            auto = plan_shifts(parts, anchor)
            shifts = {}
            if mode == PLACEMENTS[1]:
                shifts = auto
            elif mode == PLACEMENTS[2]:
                st.caption("+ moves a recording later, − earlier (H:MM:SS). Pre-filled with the end-to-end shifts.")
                sig = (tuple(chosen), anchor)
                if st.session_state.get("rt_shift_sig") != sig:
                    st.session_state["rt_shift_sig"] = sig
                    st.session_state.pop("rt_shift_ed", None)
                ed_in = pd.DataFrame({"recording": chosen,
                                      "shift (H:MM:SS)": [_signed_hms(auto.get(n, 0.0)) for n in chosen]})
                ed = st.data_editor(ed_in, key="rt_shift_ed", hide_index=True, width="stretch",
                                    disabled=["recording"])
                bad = []
                for _, r in ed.iterrows():
                    v = parse_recording_time(str(r["shift (H:MM:SS)"]).strip() or "0")
                    if v is None:
                        bad.append(r["recording"])
                    else:
                        shifts[r["recording"]] = v
                if bad:
                    st.error("Shift not understood for: " + ", ".join(bad))
            fig, rows, joins = preview_figure(parts, roi, shifts)
            st.plotly_chart(fig, width="stretch", key="rt_preview")
            gh.show("combine_preview")
            tab = pd.DataFrame([{"recording": r["name"],
                                 "starts": (gt.fmt12(starts[r["name"]] + pd.Timedelta(seconds=r["shift"]), 0)
                                            if starts[r["name"]] is not None else "no clock"),
                                 "length": gt.fmt_hms(r["b"] - r["a"], 0),
                                 "shift": _signed_hms(r["shift"])} for r in rows])
            st.dataframe(tab, hide_index=True, width="stretch")
            for j in joins:
                if j["gap"] < -1e-6:
                    st.warning(f"{j['before']} overlaps the recording before it by {gt.fmt_hms(-j['gap'], 1)}; those "
                               "samples of the later recording are left out. Choose *Join end to end* to avoid it.")
                elif j["gap"] > 1.0:
                    st.caption(f"Gap of {gt.fmt_hms(j['gap'], 0)} before {j['before']} (left empty; no line is drawn "
                               "across it).")
            if any(abs(v) > 1e-6 for v in shifts.values()):
                st.info("Shifted recordings get new clock times, so their FED pellets no longer line up with them. "
                        "Keep the real times when you need the food data matched.")
            if not clock:
                st.warning("Some recordings have no clock time; they are joined one after the other in the order "
                           "chosen, 1 s apart. Use *Set the shifts myself* to add gaps.")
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
                      if s0 is not None else "") + ". Type recording time (H:MM:SS) or clock time with AM/PM; add the day for a later day "
                     "(day 2, 4pm).")
        c = st.columns(3)
        a_txt = c[0].text_input("From", key="rt_cut_a", placeholder="2:00:00 or 3:00 PM")
        b_txt = c[1].text_input("To", key="rt_cut_b", placeholder="6:00:00 or day 2, 7pm")
        zc = c[2].radio("z-score", ["Recompute within the cut", "Keep the original"], key="rt_cut_z")

        import timeparse as tp

        def _p(x, after=0.0):
            if not x:
                return None
            if s0 is not None and tp.looks_like_clock(x):
                return parse_clock_time(x, s0, float(t.max()), name=src, after=after)
            return parse_recording_time(x)
        a = _p(a_txt)
        b = _p(b_txt, after=(a or 0.0) + 0.001)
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
            c[1].download_button("Download CSV", gt.csv_bytes(r["df"]),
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


def _signed_hms(v):
    v = float(v or 0.0)
    return ("-" if v < 0 else "") + gt.fmt_hms(abs(v), 2) if abs(v) >= 0.005 else "0"


def _add(st, res):
    der = [d for d in st.session_state.get("derived_results", []) if d["name"] != res["name"]]
    st.session_state["derived_results"] = der + [res]
    st.session_state["results"] = [d for d in st.session_state.get("results", []) if d["name"] != res["name"]] + [res]


__all__ = ["combine", "cut", "plan_shifts", "layout", "preview_figure", "render"]
