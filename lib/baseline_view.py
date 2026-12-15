from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import baseline as bl
import graph_tools as gt
import signal_check as sc
import theme as th

BAND = "rgba(37, 99, 235, 0.13)"
RESP = "rgba(245, 158, 11, 0.14)"
WHOLE_C = "#94a3b8"
CUSTOM_C = "#0072B2"
MODES = ["Whole recording", "Custom baseline", "Both on one graph", "Side by side"]
OLD_MODES = {"My baseline": MODES[1], "Compare both": MODES[2]}
SCALES = ["Baseline SD", "Whole-recording SD"]
PRESETS = ["Drag on the graph or type the times", "The X min before a time", "The X min before lights off",
           "The X min before lights on", "The first X min of the recording"]
NAMES = ("mode", "sig", "drag", "a", "b", "ra", "rb", "scale", "sm_on", "sm_w", "sm_sig")
DEFAULTS = {"mode": MODES[0], "sig": "z-score", "drag": "Baseline", "a": "", "b": "", "ra": "", "rb": "",
            "scale": SCALES[0], "sm_on": False, "sm_w": "0:01:00", "sm_sig": True}


def _parse_time(text, clock_start, duration=None, name=None, after=0.0):
    import group_view as gv
    txt = str(text or "").strip()
    if not txt:
        return None
    import timeparse as tp
    if clock_start is not None and tp.looks_like_clock(txt):
        return gv.parse_clock_time(txt, clock_start, duration=duration, name=name, after=after)
    return gv.parse_recording_time(txt)


def _fmt(sec, clock_start):
    s = gt.fmt_hms(sec, 1)
    if clock_start is not None:
        s += f" ({gt.fmt_clock(clock_start, sec, date=False, decimals=0)})"
    return s


def _signal(df, roi):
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


def _store(key, duration=None):
    store = st.session_state.setdefault(_k(key, "store"), dict(DEFAULTS))
    if duration is not None and not store.get("_sm_set"):
        on, w, _ = sc.recommend_smoothing(duration)
        gw = gt._parse_window(gt.SM_WINDOW)
        if gw and gw > 0:
            w = gw
        if gt.SM_MODE != "Automatic":
            on = gt.SM_MODE == "On"
        store.update(sm_on=bool(on), sm_w=gt.fmt_hms(w, 0), sm_sig=bool(gt.SM_SHOW_SIGNAL), _sm_set=True)
    store["mode"] = OLD_MODES.get(store.get("mode"), store.get("mode", MODES[0]))
    return store


def _apply_pending(key, duration):
    pend = st.session_state.pop(_k(key, "pending"), None)
    store = _store(key, duration)
    if pend:
        for name, val in pend.items():
            st.session_state[_k(key, name)] = val
            store[name] = val
    for name in NAMES:
        cur = st.session_state.get(_k(key, name))
        if cur is None or (name == "mode" and cur not in MODES):
            st.session_state[_k(key, name)] = store.get(name, DEFAULTS[name])


def _save(key):
    store = _store(key)
    for name in NAMES:
        store[name] = st.session_state.get(_k(key, name), DEFAULTS[name])


def _window_vals(vals, a_name, b_name, clock_start, duration=None):
    a = _parse_time(vals.get(a_name, ""), clock_start, duration)
    b = _parse_time(vals.get(b_name, ""), clock_start, duration, after=(a or 0.0) + 0.001)
    if a is None or b is None:
        return None
    a, b = (a, b) if a <= b else (b, a)
    return (a, b) if b - a > 0 else None


def _cfg(key, vals, t_min, t_max, clock_start):
    base = _window_vals(vals, "a", "b", clock_start, t_max)
    resp = _window_vals(vals, "ra", "rb", clock_start, t_max)
    resp_set = resp is not None
    if base is not None and resp is None:
        ln = base[1] - base[0]
        resp = (base[1], min(t_max, base[1] + max(ln, 60.0)))
    mode = OLD_MODES.get(vals.get("mode"), vals.get("mode", MODES[0]))
    sm = _parse_time(vals.get("sm_w", ""), None) if vals.get("sm_on") else None
    return {"key": key, "mode": mode, "signal": vals.get("sig", "z-score"), "drag": vals.get("drag", "Baseline"),
            "base": base, "resp": resp, "resp_set": resp_set, "t_min": t_min, "t_max": t_max,
            "scale": vals.get("scale", SCALES[0]), "smooth_s": float(sm) if sm and sm > 0 else 0.0,
            "sm_sig": bool(vals.get("sm_sig", True)),
            "on": bool(base is not None and mode != MODES[0])}


def _limits(df):
    t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
    return float(np.nanmin(t)), float(np.nanmax(t))


def current_cfg(key, df, clock_start=None):
    t_min, t_max = _limits(df)
    return _cfg(key, dict(_store(key, t_max - t_min)), t_min, t_max, clock_start)


def controls(key, df, roi, clock_start=None):
    t_min, t_max = _limits(df)
    _apply_pending(key, t_max - t_min)
    with st.container(border=True):
        top = st.columns([2.8, 1.3, 1.7])
        top[0].radio("Normalisation", MODES, horizontal=True, key=_k(key, "mode"),
                     help="Whole recording: the original, z-scored over the whole recording. Custom baseline: the "
                          "whole recording z-scored to the period you pick (its mean = 0, its SD = 1). Both on one "
                          "graph: the two drawn on the same axes. Side by side: the original next to the new one. "
                          "Every other graph of this recording follows this choice.")
        top[1].radio("Show", ["z-score", "dF/F"], horizontal=True, key=_k(key, "sig"))
        top[2].radio("Dragging on the graph sets", ["Baseline", "Response window"], horizontal=True,
                     key=_k(key, "drag"))
        row = st.columns([1, 1, 1, 1])
        row[0].text_input("Baseline from", key=_k(key, "a"), placeholder="drag, or 0:55:00 / 2:05 PM")
        row[1].text_input("Baseline to", key=_k(key, "b"), placeholder="drag, or 1:00:00 / 2:10 PM")
        row[2].text_input("Response from (optional)", key=_k(key, "ra"), placeholder="default: baseline end")
        row[3].text_input("Response to (optional)", key=_k(key, "rb"), placeholder="default: + baseline length")
        row2 = st.columns([2.1, 1.3, 1.1, 1.7])
        row2[0].radio("z: divide by", SCALES, horizontal=True, key=_k(key, "scale"),
                      help="Baseline SD: the classic z-score; a quiet baseline makes every value larger. "
                           "Whole-recording SD: 0 is still your baseline, but the unit is the same as on the "
                           "whole-recording z-score, so a quiet baseline does not inflate the numbers.")
        row2[1].toggle("Sliding mean", key=_k(key, "sm_on"), help=sc.SMOOTHING_HELP)
        row2[2].text_input("Window (H:MM:SS)", key=_k(key, "sm_w"),
                           disabled=not st.session_state.get(_k(key, "sm_on")))
        row2[3].checkbox("Show the signal too", key=_k(key, "sm_sig"),
                         disabled=not st.session_state.get(_k(key, "sm_on")),
                         help="The sliding mean only changes what is drawn. The baseline mean and SD always come "
                              "from the unsmoothed signal.")
        with st.expander("Set the baseline with a preset (e.g. the minutes before lights off)", expanded=False):
            pc = st.columns([2.2, 0.9, 1.6, 0.9])
            preset = pc[0].selectbox("Baseline =", PRESETS, key=_k(key, "preset"))
            mins = pc[1].number_input("X (min)", 0.1, 24 * 60.0, 30.0, 1.0, key=_k(key, "pmin"))
            target = None
            if preset == PRESETS[1]:
                when = pc[2].text_input("Time", key=_k(key, "ptime"), placeholder="1:30:00, 3:05 PM or day 2, 3pm")
                target = _parse_time(when, clock_start, t_max) if when else None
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
                pend = {"a": gt.fmt_hms(a, 1), "b": gt.fmt_hms(target, 1), "mode": MODES[2]}
                if preset in (PRESETS[2], PRESETS[3]):
                    pend.update(ra=gt.fmt_hms(target, 1), rb=gt.fmt_hms(min(t_max, target + mins * 60.0), 1))
                st.session_state[_k(key, "pending")] = pend
                st.rerun()
            st.caption(f"Lights off {gt.fmt_tod(gt.LIGHTS_OFF_H)}, on {gt.fmt_tod(gt.LIGHTS_ON_H)} "
                       "(sidebar → Graph display).")
        _save(key)
        cfg = _cfg(key, dict(_store(key)), t_min, t_max, clock_start)
        base, resp = cfg["base"], cfg["resp"]
        others = [k for k in st.session_state.get("_bl_all_keys", []) if k != key]
        if base is not None and others:
            bc = st.columns([1.6, 3])
            if bc[0].button("Use this period for every recording", key=_k(key, "toall"),
                            help="Copies the period (as typed: a clock time such as 2:05 PM means the same moment "
                                 "of the day in each recording), the normalisation and the z unit to every loaded "
                                 "recording."):
                vals = {n: st.session_state.get(_k(key, n), DEFAULTS[n]) for n in ("a", "b", "ra", "rb", "mode",
                                                                                    "scale", "sig")}
                for k in others:
                    st.session_state.setdefault(_k(k, "store"), dict(DEFAULTS)).update(vals)
                    st.session_state[_k(k, "pending")] = dict(vals)
                bc[1].success(f"Applied to {len(others)} other recording(s).")
        if (st.session_state.get(_k(key, "a")) or st.session_state.get(_k(key, "b"))) and base is None:
            st.caption(":red[Baseline times not understood: use H:MM:SS (recording time) or a clock time with "
                       "AM/PM.]")
        if base is None:
            st.caption("No baseline chosen yet: **drag across the graph below** over the stretch that should be "
                       "the baseline, type the times, or use a preset.")
        else:
            msg = f"Baseline **{_fmt(base[0], clock_start)} → {_fmt(base[1], clock_start)}**"
            if resp is not None:
                msg += f" · response window {_fmt(resp[0], clock_start)} → {_fmt(resp[1], clock_start)}"
            if base[0] < t_min - 1 or base[1] > t_max + 1:
                msg += " · :orange[part of it lies outside the recording]"
            st.caption(msg)
    return cfg


def stats_for(df, roi, cfg):
    if cfg.get("base") is None:
        return None
    t, y, _ = _signal(df, roi)
    a, b = cfg["base"]
    s = bl.baseline_stats(t, y, b, b - a)
    s["sd_baseline"] = s.get("sd")
    s["sd_whole"] = float(np.nanstd(y, ddof=1))
    if cfg.get("scale") == SCALES[1] and s.get("ok"):
        s["sd"] = s["sd_whole"]
    return s


def apply(df, roi, cfg, stats):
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
    if not cfg or cfg.get("base") is None:
        return fig
    bands = [(cfg["base"], BAND)]
    if cfg.get("resp") is not None and cfg.get("resp_set") and cfg.get("mode") != MODES[0]:
        bands.append((cfg["resp"], RESP))
    for (a, b), fill in bands:
        try:
            fig.add_vrect(x0=a, x1=b, fillcolor=fill, line_width=0, layer="below", row="all", col="all")
        except Exception:
            fig.add_vrect(x0=a, x1=b, fillcolor=fill, line_width=0, layer="below")
    return fig


def _thin(t, y, n=6000):
    d = np.diff(t)
    d = d[np.isfinite(d) & (d > 0)]
    step = float(np.median(d)) if d.size else None
    idx = gt.minmax_indices(y, n)
    if idx is not None:
        t, y = t[idx], y[idx]
    if step:
        bucket = (float(np.nanmax(t)) - float(np.nanmin(t))) / max(1, n // 2)
        pos = gt.gap_positions(t, step=max(50.0 * step, 4.0 * bucket if idx is not None else 0.0), factor=1.0)
        t, y = gt.break_at([t, y], pos)
    return t, y


def relation(whole, custom):
    """custom = slope * whole + offset (exact: any baseline normalisation is a straight-line rescale)."""
    ok = np.isfinite(whole) & np.isfinite(custom)
    if ok.sum() < 3 or np.nanstd(whole[ok]) == 0:
        return None
    slope, offset = np.polyfit(whole[ok], custom[ok], 1)
    return float(slope), float(offset)


def explorer(df, roi, cfg, key, clock_start=None, height=460):
    t, y, zw = _signal(df, roi)
    st_ = stats_for(df, roi, cfg)
    have = st_ is not None and st_.get("ok") and st_["sd"] > 0
    zsig = cfg["signal"] == "z-score"
    whole = zw if zsig else y
    unit = "z-score" if zsig else "dF/F (%)"
    custom = None
    if have:
        custom = bl.z_to_baseline(y, st_) if zsig else bl.pct_change_dff(y, st_["mean"])
    mode = cfg["mode"] if have else MODES[0]
    sm = cfg.get("smooth_s", 0.0)
    base = cfg.get("base") if have else None
    sbs = mode == MODES[3]
    if sbs:
        same = st.checkbox("Same y-axis on both", value=False, key=_k(key, "sbs_same"),
                           help="Off: each graph gets its own y range. On: the same range, so heights compare "
                                "directly.")
        fig = make_subplots(rows=1, cols=2, shared_yaxes=bool(same), horizontal_spacing=0.06,
                            subplot_titles=("Original: z-scored to the whole recording" if zsig else
                                            "Original: dF/F",
                                            "New: z-scored to your period" if zsig else
                                            "New: % change from your period"))
        panels = [(whole, "Original", "#475569", 1), (custom, "New (your period)", CUSTOM_C, 2)]
    else:
        fig = go.Figure()
        panels = []
        if mode in (MODES[0], MODES[2]):
            panels.append((whole, "Whole recording", WHOLE_C if mode == MODES[2] else "#475569", None))
        if mode in (MODES[1], MODES[2]):
            panels.append((custom, "Z-scored to your period" if zsig else "% change from your period", CUSTOM_C,
                           None))
    for yy, name, colr, col in panels:
        heavy = 2.4 if (mode == MODES[2] and name == "Whole recording") else 1.1
        _add_line(fig, t, yy, name, colr, sm, cfg.get("sm_sig", True), heavy, base, col)
    for col in ([1, 2] if sbs else [None]):
        kw = dict(row=1, col=col) if col else {}
        fig.add_hline(y=0, line=dict(color="#64748b", width=1, dash="dot"), **kw)
    _shade_period(fig, cfg, sbs)
    vals, labs = gt.axis_ticks(float(np.nanmin(t)), float(np.nanmax(t)), clock_start)
    fig.update_xaxes(tickvals=vals, ticktext=labs, showgrid=True, gridcolor="#eef2f7",
                     title_text=gt.axis_title_for(clock_start))
    if sbs:
        fig.update_xaxes(matches="x")
        fig.update_yaxes(title_text=unit, row=1, col=1)
        if same:
            fig.update_yaxes(showticklabels=True, row=1, col=2)
        title = "Original and new side by side"
    else:
        title = {MODES[0]: "Normalised to the whole recording", MODES[1]: "Z-scored to your period" if zsig else
                 "Normalised to your period", MODES[2]: "Both normalisations on the same axes"}[mode]
        fig.update_layout(yaxis_title=unit)
    if sm > 0:
        title += f" · sliding mean {gt.fmt_hms(sm, 0)}"
    fig.update_layout(template="plotly_white", height=height, title=dict(text=title, x=0, font=dict(size=14)),
                      margin=dict(l=70, r=20, t=90 if sbs else 70, b=70), dragmode="select", selectdirection="h",
                      hovermode="x unified", font=dict(color="#111827"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.06 if sbs else 1.0, x=1, xanchor="right"))
    gt.hide_unified_title(fig)
    ev = st.plotly_chart(fig, width="stretch", key=_k(key, "explorer"), on_select="rerun",
                         selection_mode=("box",), config={"displaylogo": False, "scrollZoom": False,
                                                          "modeBarButtonsToRemove": ["lasso2d"]})
    _handle_drag(ev, cfg, key)
    st.caption("Drag across the graph to set the **" + cfg["drag"].lower() + "** (switch above). Blue band and "
               "pale line = the period the mean and SD come from; amber band = response window; the rest of the "
               "line is drawn normally. Grey = original (whole recording), blue = z-scored to your period. "
               "Double-click to clear the drag box.")
    if have and mode != MODES[0]:
        _scale_note(whole, custom, zsig, st_)


def _handle_drag(ev, cfg, key):
    box = None
    try:
        sel = ev.selection if hasattr(ev, "selection") else ev.get("selection", {})
        boxes = sel.get("box", []) if isinstance(sel, dict) else getattr(sel, "box", [])
        if boxes:
            box = boxes[0].get("x")
    except Exception:
        box = None
    if not box or len(box) != 2:
        return
    a, b = sorted(float(v) for v in box)
    fp = (round(a, 3), round(b, 3), cfg["drag"])
    if fp == st.session_state.get(_k(key, "lastbox")):
        return
    st.session_state[_k(key, "lastbox")] = fp
    a, b = max(a, cfg["t_min"]), min(b, cfg["t_max"])
    if b - a <= 0:
        return
    names = ("a", "b") if cfg["drag"] == "Baseline" else ("ra", "rb")
    pend = {names[0]: gt.fmt_hms(a, 1), names[1]: gt.fmt_hms(b, 1)}
    if cfg["drag"] == "Baseline" and cfg["mode"] == MODES[0]:
        pend["mode"] = MODES[1]
    st.session_state[_k(key, "pending")] = pend
    st.rerun()


def _scale_note(whole, custom, zsig, stats):
    rel = relation(whole, custom)
    if rel is None:
        return
    slope, offset = rel
    shift = "up" if offset > 0 else "down"
    if zsig:
        txt = (f"**What your baseline did:** custom = **{slope:.2f} ×** whole-recording z "
               f"{'+' if offset >= 0 else '−'} {abs(offset):.2f}. The shape is identical; the y values are "
               f"stretched {slope:.2f}× and moved {shift} by {abs(offset):.2f}.")
        ratio = stats["sd_whole"] / stats["sd_baseline"] if stats.get("sd_baseline") else np.nan
        if stats["sd"] == stats.get("sd_baseline") and np.isfinite(ratio) and ratio >= 2:
            st.warning(f"Your baseline is {ratio:.1f}× quieter than the recording as a whole, so every z value is "
                       f"about {ratio:.1f}× larger than on the whole-recording scale. The signal did not change: "
                       "only the unit did. To compare animals or days, switch **z: divide by** to "
                       "*Whole-recording SD*, or use dF/F (% change).")
        elif stats["sd"] == stats.get("sd_baseline") and np.isfinite(ratio) and ratio <= 0.5:
            st.warning(f"Your baseline is {1 / ratio:.1f}× noisier than the recording as a whole, so z values are "
                       "shrunk. Pick a quieter stretch, or divide by the whole-recording SD.")
    else:
        txt = (f"**What your baseline did:** custom = {slope:.3f} × dF/F {'+' if offset >= 0 else '−'} "
               f"{abs(offset):.2f} %. For dF/F a custom baseline mainly moves the line {shift} by about "
               f"{abs(offset):.2f} points (0 = the baseline level)" + (
                   "; heights of peaks barely change." if abs(slope - 1) < 0.02 else
                   f" and scales heights by {slope:.2f}, because % change is taken relative to the baseline's "
                   "own brightness."))
    st.markdown(txt)


def response_panel(df, roi, cfg, key, clock_start=None):
    if cfg.get("base") is None or cfg.get("resp") is None:
        return None
    t, y, _ = _signal(df, roi)
    (a, b), (ra, rb) = cfg["base"], cfg["resp"]
    c = st.columns([1.2, 1, 3])
    direction = c[0].selectbox("Look for", ["Larger change", "Peak (up)", "Dip (down)"], key=_k(key, "dir"))
    dt = float(np.nanmedian(np.diff(t))) if t.size > 1 else 1.0
    smooth = c[1].number_input("Smooth for the peak (s)", 0.0, 3600.0, float(max(1.0, 2 * dt)), 0.5,
                               key=_k(key, "sm"),
                               help="Running mean before finding the peak, so one noisy sample is not the peak.")
    res = bl.measure_response(t, y, a, b, ra, rb,
                              {"Larger change": "auto", "Peak (up)": "up", "Dip (down)": "down"}[direction], smooth)
    if not res.get("ok"):
        st.warning(res.get("message"))
        return res
    sd_whole = float(np.nanstd(y, ddof=1))
    z_whole_sd = (res["peak_dff_pct"] - res["baseline_mean_pct"]) / sd_whole if sd_whole > 0 else np.nan
    m = st.columns(6)
    m[0].metric("Change at the peak", f"{res['peak_change_pct']:+.2f} %",
                help="dF/F at the peak as % change from the baseline level.")
    m[1].metric("z (baseline SD)", f"{res['peak_z']:+.2f}", help="(peak − baseline mean) ÷ baseline SD.")
    m[2].metric("z (whole-recording SD)", f"{z_whole_sd:+.2f}",
                help="(peak − baseline mean) ÷ SD of the whole recording. Not inflated by a quiet baseline; "
                     "better for comparing animals or days.")
    m[3].metric("Time to peak", gt.fmt_hms(res["peak_time_s"], 1), help="From the start of the response window.")
    m[4].metric("τ (63 %)", gt.fmt_hms(res["tau_s"], 1) if res.get("tau_s") is not None else "—",
                help="Time until the signal has covered 63 % of the way from the baseline level to the peak.")
    m[5].metric("Back to baseline", gt.fmt_hms(res["return_s"], 1) if res.get("return_s") is not None else "not yet",
                help="First time after the peak that the smoothed signal is within 1 SD of the baseline mean.")
    word = "peak" if res["direction"] == "up" else "dip"
    st.caption(f"The {word} is {abs(res['peak_z']):.1f} baseline SDs, or {abs(z_whole_sd):.1f} whole-recording SDs, "
               f"{'above' if res['peak_z'] > 0 else 'below'} the baseline. " + (res.get("message") or ""))
    if np.isfinite(res.get("peak_z_excess", np.nan)):
        st.caption(f"Noise alone gives a {word} too: the same search in the last stretch of the baseline (as long "
                   f"as the response window) finds z = {res['baseline_peak_z']:+.2f}. **The {word} exceeds that by "
                   f"{res['peak_z_excess']:+.2f} SD** (about 0 when nothing happened). Use this value, not the raw "
                   f"peak z, when asking whether a response exists."
                   + ("" if res.get("excess_window_matched") else " The baseline is shorter than the response "
                      "window, so this comparison favours the response; lengthen the baseline."))
    row = {k: res.get(k) for k in ("direction", "peak_time_s", "peak_dff_pct", "peak_change_pct", "peak_z", "peak_z_excess", "baseline_peak_z",
                                   "mean_z", "auc_z", "onset_s", "tau_s", "return_s", "duration_s",
                                   "baseline_mean_pct", "baseline_sd_pct", "baseline_n")}
    row.update({"peak_z_whole_sd": z_whole_sd, "whole_sd_pct": sd_whole, "baseline_start_s": a,
                "baseline_end_s": b, "response_start_s": ra, "response_end_s": rb, "smooth_s": smooth})
    st.download_button("Download these numbers (CSV)", pd.DataFrame([row]).to_csv(index=False).encode(),
                       file_name=f"{key}_response_vs_baseline.csv", mime="text/csv", key=_k(key, "dl"))
    return res


def lights_panel(df, roi, key, clock_start=None, height=460):
    if clock_start is None:
        st.info("This recording has no clock time, so the lights changes cannot be found.")
        return
    t, y, _ = _signal(df, roi)
    c = st.columns([1.3, 0.9, 0.9, 0.9, 1.2, 1.0])
    which = c[0].radio("Transition", ["Lights off", "Lights on"], horizontal=True, key=_k(key, "lt"))
    pre = c[1].number_input("Baseline: min before", 1.0, 720.0, 30.0, 5.0, key=_k(key, "lpre"))
    post = c[2].number_input("Show: min after", 1.0, 720.0, 120.0, 10.0, key=_k(key, "lpost"))
    win = c[3].number_input("Measure: first … min", 1.0, 720.0, 60.0, 5.0, key=_k(key, "lwin"))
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
    for cur, rr in zip(R["curves"], R["rows"]):
        fig.add_trace(go.Scatter(x=R["x_min"], y=cur, mode="lines", line=dict(width=1, color=WHOLE_C),
                                 name=rr["label"], hovertemplate=rr["label"] + ": %{y:.3g}<extra></extra>"))
    if len(R["curves"]) > 1:
        fig.add_trace(go.Scatter(x=np.r_[R["x_min"], R["x_min"][::-1]],
                                 y=np.r_[R["mean"] + R["sem"], (R["mean"] - R["sem"])[::-1]], fill="toself",
                                 fillcolor="rgba(0,114,178,0.18)", line_width=0, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=R["x_min"], y=R["mean"], mode="lines", line=dict(color=CUSTOM_C, width=2.6),
                             meta={"sm": 60.0},
                             name=f"mean ± SEM (n = {len(R['curves'])})" if len(R["curves"]) > 1 else "this day"))
    fig.add_vline(x=0, line=dict(color="#111827", width=1.4, dash="dot"))
    fig.add_annotation(x=0, y=1.0, yref="paper", text=which.lower(), showarrow=False, xanchor="left", yanchor="top",
                       xshift=4, font=dict(size=11, color="#111827"), bgcolor="rgba(255,255,255,0.7)")
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=70, r=20, t=50, b=60),
                      xaxis_title=f"minutes from {which.lower()} ({gt.fmt_tod(hour)})", yaxis_title=unit,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), hovermode="x unified",
                      font=dict(color="#111827"))
    gt.plot(fig, _k(key, "lfig"))
    import graph_help as gh
    gh.show("lights_single", pre=pre, win=win, which=which.lower())
    tab = pd.DataFrame(R["rows"])
    st.dataframe(tab.round(3), hide_index=True, width="stretch")
    st.download_button("Download (CSV)", tab.to_csv(index=False).encode(), f"{key}_{which.replace(' ', '_')}.csv",
                       "text/csv", key=_k(key, "ldl"))


__all__ = ["controls", "current_cfg", "explorer", "stats_for", "apply", "shade", "response_panel", "lights_panel",
           "relation", "MODES", "SCALES"]


def _split(t, y, base):
    """y outside the period and y inside it (each NaN elsewhere; the inside part reaches one point past each edge)."""
    if base is None:
        return y, None
    a, b = base
    inside = (t >= a) & (t <= b)
    if not inside.any():
        return y, None
    edge = inside.copy()
    idx = np.flatnonzero(inside)
    edge[max(idx[0] - 1, 0)] = True
    edge[min(idx[-1] + 1, len(t) - 1)] = True
    return np.where(inside, np.nan, y), np.where(edge, y, np.nan)


def _pale(colr):
    c = colr.lstrip("#")
    r, g, b = (int(c[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},0.35)"


def _add_line(fig, t, yy, name, colr, sm, show_sig, width, base, col):
    kw = dict(row=1, col=col) if col else {}
    layers = []
    if sm <= 0 or show_sig:
        layers.append((yy, name, 1.0 if sm > 0 else width, 0.35 if sm > 0 else 1.0))
    if sm > 0:
        layers.append((bl.smooth_by_time(t, yy, sm, gt.SM_TRAILING), f"{name} · sliding mean", 2.6, 1.0))
    for vals, lab, w, op in layers:
        out, ins = _split(t, vals, base)
        tt, vv = _thin(t, out)
        fig.add_trace(go.Scattergl(x=tt, y=vv, mode="lines", name=lab, opacity=op, legendgroup=lab,
                                   line=dict(color=colr, width=w), hovertemplate=lab + ": %{y:.3g}<extra></extra>"),
                      **kw)
        if ins is not None:
            tt, vv = _thin(t, ins)
            fig.add_trace(go.Scattergl(x=tt, y=vv, mode="lines", name=lab + " (your period)", legendgroup=lab,
                                       showlegend=False, opacity=op, line=dict(color=_pale(colr), width=w),
                                       hovertemplate=lab + " (your period): %{y:.3g}<extra></extra>"), **kw)


def _shade_period(fig, cfg, sbs):
    if cfg.get("base") is None:
        return
    bands = [(cfg["base"], BAND, "your period")]
    if cfg.get("resp") is not None and (cfg.get("resp_set") or cfg.get("drag") != "Baseline"):
        bands.append((cfg["resp"], RESP, ""))
    for col in ([1, 2] if sbs else [None]):
        kw = dict(row=1, col=col) if col else {}
        for (a, b), fill, lab in bands:
            fig.add_vrect(x0=a, x1=b, fillcolor=fill, line_width=0, layer="below", annotation_text=lab,
                          annotation_position="top left", annotation_font=dict(size=11, color="#1e40af"), **kw)
