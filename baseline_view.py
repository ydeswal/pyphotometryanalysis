#!/usr/bin/env python3
"""
baseline_view.py
================

"Baseline explorer" for one recording.

You see the WHOLE recording. Drag across any stretch of it (or type it, or
use a preset such as "the 30 min before lights off") and that stretch becomes
the baseline. Switch instantly between

    Whole recording   z / dF/F as computed over the whole recording
    My baseline       z against the chosen stretch only; dF/F as % change from it
    Compare both      the two versions stacked, same time axis, same bands

and the other graphs of the recording follow the choice. Drag a second
stretch as the "response window" (e.g. take the dip before a peak as the
baseline and the peak as the response) and the panel below reports the peak
or dip against that baseline: % change, z, time to peak, tau (63 %), return.

The maths is in baseline.py; this file is only the interface.

    cfg = controls(key, df, roi, clock_start)   state + controls, returns cfg
    explorer(df, roi, cfg, key, clock_start, height)   the whole-recording graph (drag to select)
    stats_for(df, roi, cfg) / apply(df, roi, cfg, stats)   re-normalise a DataFrame
    shade(fig, cfg)                            baseline + response bands on any figure
    response_panel(df, roi, cfg, key, clock_start)   the numbers
    lights_panel(df, roi, key, clock_start)    responses to lights off / on
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import baseline as bl
import graph_tools as gt
import theme as th

BAND = "rgba(37, 99, 235, 0.13)"
EDGE = "#2563eb"
RESP = "rgba(245, 158, 11, 0.14)"
RESP_EDGE = "#d97706"
MODES = ["Whole recording", "My baseline", "Compare both"]
PRESETS = ["Drag on the graph or type the times", "The X min before a time", "The X min before lights off",
           "The X min before lights on", "The first X min of the recording"]


# -----------------------------------------------------------------------------
# helpers
# -----------------------------------------------------------------------------

def _parse_time(text, clock_start):
    """Recording time ('1:02:03', '62:03', '3723', '-0:10') or clock time with AM/PM or a date."""
    import group_view as gv
    txt = str(text or "").strip()
    if not txt:
        return None
    low = txt.lower()
    if clock_start is not None and ("am" in low or "pm" in low or txt.count("-") >= 2 or "/" in txt):
        return gv.parse_clock_time(txt, clock_start)
    return gv.parse_recording_time(txt)


def _fmt(sec, clock_start):
    s = gt.fmt_hms(sec, 1)
    if clock_start is not None:
        s += f" ({gt.fmt_clock(clock_start, sec, date=False, decimals=0)})"
    return s


def _signal(df, roi):
    """(t, dF/F %, whole-recording z) of a processed recording."""
    t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
    col = f"{roi}_dFF_percent"
    if col in df.columns:
        y = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    else:
        y = 100.0 * pd.to_numeric(df[f"{roi}_dFF"], errors="coerce").to_numpy(float)
    zc = f"{roi}_z_dFF"
    if zc in df.columns:
        z = pd.to_numeric(df[zc], errors="coerce").to_numpy(float)
    else:
        ok = np.isfinite(y)
        z = (y - np.nanmean(y[ok])) / np.nanstd(y[ok], ddof=1)
    return t, y, z


def _k(key, name):
    return f"{key}_bl_{name}"


NAMES = ("mode", "sig", "drag", "a", "b", "ra", "rb")
DEFAULTS = {"mode": MODES[0], "sig": "z-score", "drag": "Baseline", "a": "", "b": "", "ra": "", "rb": ""}


def _store(key):
    """The choices, kept outside the widgets: Streamlit forgets a widget's value when the widget is not
    drawn (another view is open), but the baseline must stay chosen everywhere."""
    return st.session_state.setdefault(_k(key, "store"), dict(DEFAULTS))


def _apply_pending(key):
    """Values set by a drag or a preset are written into the text boxes before they are drawn."""
    pend = st.session_state.pop(_k(key, "pending"), None)
    store = _store(key)
    if pend:
        for name, val in pend.items():
            st.session_state[_k(key, name)] = val
            store[name] = val
    for name in NAMES:                      # widgets that were not drawn last run: restore them
        if _k(key, name) not in st.session_state:
            st.session_state[_k(key, name)] = store.get(name, DEFAULTS[name])


def _save(key):
    store = _store(key)
    for name in NAMES:
        store[name] = st.session_state.get(_k(key, name), DEFAULTS[name])


def _window_vals(vals, a_name, b_name, clock_start):
    a = _parse_time(vals.get(a_name, ""), clock_start)
    b = _parse_time(vals.get(b_name, ""), clock_start)
    if a is None or b is None:
        return None
    a, b = (a, b) if a <= b else (b, a)
    return (a, b) if b - a > 0 else None


def _cfg(key, vals, t_min, t_max, clock_start):
    base = _window_vals(vals, "a", "b", clock_start)
    resp = _window_vals(vals, "ra", "rb", clock_start)
    if base is not None and resp is None:
        ln = base[1] - base[0]
        resp = (base[1], min(t_max, base[1] + max(ln, 60.0)))
    mode = vals.get("mode", MODES[0])
    return {"key": key, "mode": mode, "signal": vals.get("sig", "z-score"), "drag": vals.get("drag", "Baseline"),
            "base": base, "resp": resp, "t_min": t_min, "t_max": t_max,
            "on": bool(base is not None and mode != MODES[0])}


def current_cfg(key, df, clock_start=None):
    """The baseline choice for this recording without drawing the controls (for the other views)."""
    t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
    return _cfg(key, dict(_store(key)), float(np.nanmin(t)), float(np.nanmax(t)), clock_start)


# -----------------------------------------------------------------------------
# controls
# -----------------------------------------------------------------------------

def controls(key, df, roi, clock_start=None):
    """Mode switch, baseline / response windows, presets. Returns cfg."""
    _apply_pending(key)
    t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
    t_min, t_max = float(np.nanmin(t)), float(np.nanmax(t))
    with st.container(border=True):
        top = st.columns([2.6, 1.3, 1.6])
        mode = top[0].radio("Normalisation", MODES, horizontal=True, key=_k(key, "mode"),
                            help="Whole recording: z and dF/F as computed over the whole recording. "
                                 "My baseline: z against the stretch you chose (0 = its mean, 1 = its SD) and "
                                 "dF/F as % change from its level. Compare both: the two stacked. Switch back and "
                                 "forth at any time; the chosen baseline is kept.")
        sig = top[1].radio("Show", ["z-score", "dF/F"], horizontal=True, key=_k(key, "sig"))
        drag = top[2].radio("Dragging on the graph sets", ["Baseline", "Response window"], horizontal=True,
                            key=_k(key, "drag"),
                            help="Drag across the graph below. 'Response window' marks where to look for the peak "
                                 "or dip, e.g. the peak after a dip you took as the baseline.")
        row = st.columns([1, 1, 1, 1])
        row[0].text_input("Baseline from", key=_k(key, "a"), placeholder="drag, or 0:55:00 / 2:05 PM")
        row[1].text_input("Baseline to", key=_k(key, "b"), placeholder="drag, or 1:00:00 / 2:10 PM")
        row[2].text_input("Response from (optional)", key=_k(key, "ra"), placeholder="default: baseline end")
        row[3].text_input("Response to (optional)", key=_k(key, "rb"),
                          placeholder="default: + baseline length")
        with st.expander("Set the baseline with a preset (e.g. the minutes before lights off)", expanded=False):
            pc = st.columns([2.2, 0.9, 1.6, 0.9])
            preset = pc[0].selectbox("Baseline =", PRESETS, key=_k(key, "preset"))
            mins = pc[1].number_input("X (min)", 0.1, 24 * 60.0, 30.0, 1.0, key=_k(key, "pmin"))
            target = None
            if preset == PRESETS[1]:
                when = pc[2].text_input("Time", key=_k(key, "ptime"), placeholder="1:30:00 or 3:05 PM")
                target = _parse_time(when, clock_start) if when else None
            elif preset in (PRESETS[2], PRESETS[3]):
                hour = gt.LIGHTS_OFF_H if preset == PRESETS[2] else gt.LIGHTS_ON_H
                tr = bl.light_transitions(clock_start, t_min, t_max, hour)
                if clock_start is None:
                    pc[2].caption("This recording has no clock time.")
                elif not tr:
                    pc[2].caption(f"No {'lights off' if preset == PRESETS[2] else 'lights on'} "
                                  f"({gt.fmt_tod(hour)}) inside this recording.")
                else:
                    lab = [_fmt(x, clock_start) for x in tr]
                    pick = pc[2].selectbox("Which one", list(range(len(tr))), format_func=lambda i: lab[i],
                                           key=_k(key, "plight"))
                    target = tr[pick]
            elif preset == PRESETS[4]:
                target = t_min + mins * 60.0
            if pc[3].button("Use it", key=_k(key, "papply"), disabled=target is None or preset == PRESETS[0]):
                a = max(t_min, target - mins * 60.0)
                pend = {"a": gt.fmt_hms(a, 1), "b": gt.fmt_hms(target, 1)}
                if preset in (PRESETS[2], PRESETS[3]):
                    pend.update(ra=gt.fmt_hms(target, 1), rb=gt.fmt_hms(min(t_max, target + mins * 60.0), 1))
                pend["mode"] = "Compare both"
                st.session_state[_k(key, "pending")] = pend
                st.rerun()
            st.caption(f"Lights off {gt.fmt_tod(gt.LIGHTS_OFF_H)}, on {gt.fmt_tod(gt.LIGHTS_ON_H)} "
                       "(sidebar → Graph display). For every lights change at once, use the "
                       "**Lights on/off** view.")
        _save(key)
        cfg = _cfg(key, dict(_store(key)), t_min, t_max, clock_start)
        base, resp = cfg["base"], cfg["resp"]
        if (st.session_state.get(_k(key, "a")) or st.session_state.get(_k(key, "b"))) and base is None:
            st.caption(":red[Baseline times not understood: use H:MM:SS (recording time) or a clock time with "
                       "AM/PM.]")
        if base is None:
            st.caption("No baseline chosen yet: **drag across the graph below** over the stretch that should be "
                       "the baseline, type the times, or use a preset. The whole-recording normalisation is shown "
                       "until then.")
        else:
            msg = f"Baseline **{_fmt(base[0], clock_start)} → {_fmt(base[1], clock_start)}**"
            if resp is not None:
                msg += f" · response window {_fmt(resp[0], clock_start)} → {_fmt(resp[1], clock_start)}"
            if base[0] < t_min - 1 or base[1] > t_max + 1:
                msg += " · :orange[part of it lies outside the recording]"
            st.caption(msg)
    return cfg


# -----------------------------------------------------------------------------
# re-normalising
# -----------------------------------------------------------------------------

def stats_for(df, roi, cfg):
    """Baseline mean / SD of dF/F (%) and of the whole-recording z, or None."""
    if cfg.get("base") is None:
        return None
    t, y, _ = _signal(df, roi)
    a, b = cfg["base"]
    return bl.baseline_stats(t, y, b, b - a)


def apply(df, roi, cfg, stats):
    """Copy of df with {roi}_z_dFF = z against the baseline and dF/F as % change from it
    (when the mode is 'My baseline' or 'Compare both')."""
    if not cfg.get("on") or stats is None or not stats.get("ok") or not stats["sd"] > 0:
        return df
    out = df.copy()
    col = f"{roi}_dFF_percent"
    y = (pd.to_numeric(out[col], errors="coerce").to_numpy(float) if col in out.columns else
         100.0 * pd.to_numeric(out[f"{roi}_dFF"], errors="coerce").to_numpy(float))
    out[f"{roi}_z_dFF"] = bl.z_to_baseline(y, stats)
    pct = bl.pct_change_dff(y, stats["mean"])
    if col in out.columns:
        out[col] = pct
    if f"{roi}_dFF" in out.columns:
        out[f"{roi}_dFF"] = pct / 100.0
    return out


def shade(fig, cfg):
    """Baseline (blue) and response window (amber) on every panel of a figure."""
    if not cfg or cfg.get("base") is None:
        return fig
    bands = [(cfg["base"], BAND, EDGE)]
    if cfg.get("resp") is not None and cfg.get("mode") != "Whole recording":
        bands.append((cfg["resp"], RESP, RESP_EDGE))
    for (a, b), fill, _edge in bands:
        try:
            fig.add_vrect(x0=a, x1=b, fillcolor=fill, line_width=0, layer="below", row="all", col="all")
        except Exception:
            fig.add_vrect(x0=a, x1=b, fillcolor=fill, line_width=0, layer="below")
    return fig


# -----------------------------------------------------------------------------
# the explorer graph
# -----------------------------------------------------------------------------

def _thin(t, y, n=6000):
    idx = gt.minmax_indices(y, n)
    return (t, y) if idx is None else (t[idx], y[idx])


def explorer(df, roi, cfg, key, clock_start=None, height=460):
    """The whole recording; drag to choose the baseline / response window."""
    t, y, zw = _signal(df, roi)
    st_ = stats_for(df, roi, cfg)
    have = st_ is not None and st_.get("ok") and st_["sd"] > 0
    zsig = cfg["signal"] == "z-score"
    whole = zw if zsig else y
    unit_w = "z (whole recording)" if zsig else "dF/F (%)"
    based, unit_b = None, None
    if have:
        based = bl.z_to_baseline(y, st_) if zsig else bl.pct_change_dff(y, st_["mean"])
        unit_b = "z (your baseline)" if zsig else "% change from baseline"
    mode = cfg["mode"]
    panels = []
    if mode == "Whole recording" or not have:
        panels.append((whole, unit_w, "Normalised to the whole recording", "#475569"))
    elif mode == "My baseline":
        panels.append((based, unit_b, "Normalised to your baseline", "#0072B2"))
    else:
        panels.append((whole, unit_w, "Normalised to the whole recording", "#475569"))
        panels.append((based, unit_b, "Normalised to your baseline", "#0072B2"))
    n = len(panels)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.12 if n > 1 else 0.05,
                        subplot_titles=[p[2] for p in panels])
    for r, (yy, unit, _title, colr) in enumerate(panels, start=1):
        tt, vv = _thin(t, yy)
        fig.add_trace(go.Scattergl(x=tt, y=vv, mode="lines", line=dict(color=colr, width=1.1), name=unit,
                                   hovertemplate="%{y:.3g}<extra></extra>", showlegend=False), row=r, col=1)
        if zsig:
            fig.add_hline(y=0, line=dict(color="#94a3b8", width=1, dash="dot"), row=r, col=1)
        fig.update_yaxes(title_text=unit, row=r, col=1, title_standoff=6)
    shade(fig, dict(cfg, mode="Compare both"))
    vals, labs = gt.axis_ticks(float(np.nanmin(t)), float(np.nanmax(t)), clock_start)
    for r in range(1, n + 1):
        fig.update_xaxes(tickvals=vals, ticktext=labs if r == n else None, showticklabels=(r == n),
                         showgrid=True, gridcolor="#eef2f7", row=r, col=1)
    fig.update_xaxes(title_text=gt.axis_title_for(clock_start), row=n, col=1)
    fig.update_layout(template="plotly_white", height=int(height * (1.0 if n == 1 else 1.55)),
                      margin=dict(l=70, r=20, t=40, b=70), dragmode="select", selectdirection="h",
                      hovermode="x unified", font=dict(color="#111827"))
    fig.update_annotations(font=dict(size=13))
    gt.hide_unified_title(fig)
    ev = st.plotly_chart(fig, width="stretch", key=_k(key, "explorer"), on_select="rerun",
                         selection_mode=("box",), config={"displaylogo": False, "scrollZoom": False,
                                                          "modeBarButtonsToRemove": ["lasso2d"]})
    box = None
    try:
        sel = ev.selection if hasattr(ev, "selection") else ev.get("selection", {})
        boxes = sel.get("box", []) if isinstance(sel, dict) else getattr(sel, "box", [])
        if boxes:
            box = boxes[0].get("x")
    except Exception:
        box = None
    if box and len(box) == 2:
        a, b = sorted(float(v) for v in box)
        fp = (round(a, 3), round(b, 3), cfg["drag"])
        if fp != st.session_state.get(_k(key, "lastbox")):
            st.session_state[_k(key, "lastbox")] = fp
            a, b = max(a, cfg["t_min"]), min(b, cfg["t_max"])
            if b - a > 0:
                names = ("a", "b") if cfg["drag"] == "Baseline" else ("ra", "rb")
                pend = {names[0]: gt.fmt_hms(a, 1), names[1]: gt.fmt_hms(b, 1)}
                if cfg["drag"] == "Baseline" and cfg["mode"] == "Whole recording":
                    pend["mode"] = "Compare both"
                st.session_state[_k(key, "pending")] = pend
                st.rerun()
    st.caption("Drag across the graph to choose the **" + cfg["drag"].lower() + "** (switch above). Blue = "
               "baseline, amber = response window. Double-click the graph to clear the drag box; zoom with the "
               "buttons above it.")


# -----------------------------------------------------------------------------
# numbers
# -----------------------------------------------------------------------------

def response_panel(df, roi, cfg, key, clock_start=None):
    """Peak / dip in the response window against the chosen baseline."""
    if cfg.get("base") is None or cfg.get("resp") is None:
        return None
    t, y, _ = _signal(df, roi)
    (a, b), (ra, rb) = cfg["base"], cfg["resp"]
    c = st.columns([1.2, 1, 3])
    direction = c[0].selectbox("Look for", ["Larger change", "Peak (up)", "Dip (down)"], key=_k(key, "dir"))
    dt = float(np.nanmedian(np.diff(t))) if t.size > 1 else 1.0
    smooth = c[1].number_input("Smooth (s)", 0.0, 3600.0, float(max(1.0, 2 * dt)), 0.5, key=_k(key, "sm"),
                               help="Running mean before finding the peak, so one noisy sample is not the peak.")
    res = bl.measure_response(t, y, a, b, ra, rb,
                              {"Larger change": "auto", "Peak (up)": "up", "Dip (down)": "down"}[direction], smooth)
    if not res.get("ok"):
        st.warning(res.get("message"))
        return res
    m = st.columns(6)
    m[0].metric("Change at the peak", f"{res['peak_change_pct']:+.2f} %",
                help="dF/F at the peak as % change from the baseline level.")
    m[1].metric("z vs your baseline", f"{res['peak_z']:+.2f}", help="(peak − baseline mean) ÷ baseline SD.")
    m[2].metric("z vs whole recording", f"{float(_z_whole_at(df, roi, ra + res['peak_time_s'])):+.2f}",
                help="The same moment on the whole-recording z-score.")
    m[3].metric("Time to peak", gt.fmt_hms(res["peak_time_s"], 1), help="From the start of the response window.")
    m[4].metric("τ (63 %)", gt.fmt_hms(res["tau_s"], 1) if res.get("tau_s") is not None else "—",
                help="Time from the start of the response window until the signal has covered 63 % (1 − 1/e) of "
                     "the way from the baseline level to the peak: a time constant of the rise or fall.")
    m[5].metric("Back to baseline", gt.fmt_hms(res["return_s"], 1) if res.get("return_s") is not None else "not yet",
                help="First time after the peak that the smoothed signal is within 1 SD of the baseline mean.")
    word = "peak" if res["direction"] == "up" else "dip"
    st.caption(f"The {word} is {abs(res['peak_z']):.1f} baseline SDs {'above' if res['peak_z'] > 0 else 'below'} the "
               f"baseline. " + (res.get("message") or ""))
    row = {k: res.get(k) for k in ("direction", "peak_time_s", "peak_dff_pct", "peak_change_pct", "peak_z",
                                   "mean_z", "auc_z", "onset_s", "tau_s", "return_s", "duration_s",
                                   "baseline_mean_pct", "baseline_sd_pct", "baseline_n")}
    row.update({"baseline_start_s": a, "baseline_end_s": b, "response_start_s": ra, "response_end_s": rb,
                "smooth_s": smooth})
    st.download_button("Download these numbers (CSV)", pd.DataFrame([row]).to_csv(index=False).encode(),
                       file_name=f"{key}_response_vs_baseline.csv", mime="text/csv", key=_k(key, "dl"))
    return res


def _z_whole_at(df, roi, x):
    t, _, z = _signal(df, roi)
    i = int(np.argmin(np.abs(t - x)))
    return z[i]


# -----------------------------------------------------------------------------
# lights on / off
# -----------------------------------------------------------------------------

def lights_panel(df, roi, key, clock_start=None, height=460):
    """Every lights-off (or -on) in the recording, each normalised to the X min before it."""
    if clock_start is None:
        st.info("This recording has no clock time, so the lights changes cannot be found.")
        return
    t, y, _ = _signal(df, roi)
    c = st.columns([1.3, 0.9, 0.9, 0.9, 1.2, 1.0])
    which = c[0].radio("Transition", ["Lights off", "Lights on"], horizontal=True, key=_k(key, "lt"))
    pre = c[1].number_input("Baseline: min before", 1.0, 720.0, 30.0, 5.0, key=_k(key, "lpre"))
    post = c[2].number_input("Show: min after", 1.0, 720.0, 120.0, 10.0, key=_k(key, "lpost"))
    win = c[3].number_input("Measure: first … min", 1.0, 720.0, 60.0, 5.0, key=_k(key, "lwin"),
                            help="The change is the mean over this many minutes after the lights change minus "
                                 "the baseline mean.")
    sig = c[4].radio("As", ["% change (dF/F)", "z (baseline SD)"], horizontal=True, key=_k(key, "lsig"))
    sm = c[5].number_input("Smooth (min)", 0.0, 60.0, 1.0, 0.5, key=_k(key, "lsm"))
    hour = gt.LIGHTS_OFF_H if which == "Lights off" else gt.LIGHTS_ON_H
    tr = bl.light_transitions(clock_start, float(np.nanmin(t)), float(np.nanmax(t)), hour)
    R = bl.transition_responses(t, y, tr, pre * 60, post * 60, win * 60,
                                "z" if sig.startswith("z") else "pct", sm * 60)
    if not R["rows"]:
        st.info(f"No {which.lower()} ({gt.fmt_tod(hour)}) with {pre:g} min of data before it and some after it in "
                "this recording. Lights times are set in the sidebar (Graph display).")
        return
    unit = "z (baseline SD)" if sig.startswith("z") else "% change from baseline"
    fig = go.Figure()
    fig.add_vrect(x0=-pre, x1=0, fillcolor=BAND, line_width=0, layer="below")
    fig.add_vrect(x0=0, x1=win, fillcolor=RESP, line_width=0, layer="below")
    for i, (cur, rr) in enumerate(zip(R["curves"], R["rows"])):
        fig.add_trace(go.Scatter(x=R["x_min"], y=cur, mode="lines", line=dict(width=1, color="#94a3b8"),
                                 name=rr["label"], hovertemplate=rr["label"] + ": %{y:.3g}<extra></extra>"))
    if len(R["curves"]) > 1:
        fig.add_trace(go.Scatter(x=np.r_[R["x_min"], R["x_min"][::-1]],
                                 y=np.r_[R["mean"] + R["sem"], (R["mean"] - R["sem"])[::-1]], fill="toself",
                                 fillcolor="rgba(0,114,178,0.18)", line_width=0, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=R["x_min"], y=R["mean"], mode="lines", line=dict(color="#0072B2", width=2.6),
                             name=f"mean ± SEM (n = {len(R['curves'])})" if len(R["curves"]) > 1 else "this day"))
    fig.add_vline(x=0, line=dict(color="#111827", width=1.4, dash="dot"))
    fig.add_annotation(x=0, y=1.0, yref="paper", text=which.lower(), showarrow=False, xanchor="left", yanchor="top",
                       xshift=4, font=dict(size=11, color="#111827"), bgcolor="rgba(255,255,255,0.7)")
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=70, r=20, t=50, b=60),
                      xaxis_title=f"minutes from {which.lower()} ({gt.fmt_tod(hour)})", yaxis_title=unit,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hovermode="x unified",
                      font=dict(color="#111827"))
    st.plotly_chart(fig, width="stretch", key=_k(key, "lfig"))
    tab = pd.DataFrame(R["rows"])
    st.dataframe(tab.round(3), hide_index=True, width="stretch")
    th.explain("How this is calculated",
               f"Each {which.lower()} in the recording is cut out from {pre:g} min before to {post:g} min after. "
               f"The {pre:g} min before it (blue) are that day's baseline: "
               + ("the curve is (dF/F − baseline mean) ÷ baseline SD." if sig.startswith("z") else
                  "the curve is the % change of the corrected fluorescence from the baseline level, "
                  "(1 + dF/F) ÷ (1 + baseline dF/F) − 1.")
               + f" **Change** = mean over the first {win:g} min after the lights change (amber) minus the baseline "
               "mean (0 by construction). Grey lines: each day; blue: their mean ± SEM. With one recording the days "
               "are not independent animals; compare animals in Group analysis → Lights on/off.")
    st.download_button("Download (CSV)", tab.to_csv(index=False).encode(), f"{key}_{which.replace(' ', '_')}.csv",
                       "text/csv", key=_k(key, "ldl"))


__all__ = ["controls", "current_cfg", "explorer", "stats_for", "apply", "shade", "response_panel", "lights_panel"]
