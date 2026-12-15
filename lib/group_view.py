from __future__ import annotations

import io

import zlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import fed3
import fed_view
import graph_tools as gt
import group_analysis as ga
import interpret
import theme as th
import graph_help as gh
import signal_check as sc

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#332288", "#882255"]
_SIG = "#0072B2"
_FED = "#b45309"
_DARK = "rgba(15,23,42,0.055)"

SIMPLE_VIEWS = ["Combined (group mean)", "Each recording", "Heatmap", "Average response ± SEM"]
VIEWS = ["Combined (group mean)", "Each recording", "Heatmap", "Quantify groups (time windows)",
         "Average response ± SEM", "Lights on/off transitions", "Daily rhythm (ZT, cosinor)",
         "Fluctuation & ultradian rhythm",
         "Actogram (days, double-plotted)", "Meals: size & timing", "Meal size vs response",
         "Event response & signal check", "Meal-aligned (group)", "Feeding pattern table"]
RATIO = "465 ÷ 405 ratio (raw)"
RAW_KINDS = (fed_view.RAW_BOTH, RATIO, "465 raw", "405 raw", "465 filtered")
_UV = "#009E73"
_EV = "#dc2626"
EVENT_TIME_KINDS = ["Recording time", "Clock time"]
BIN_OPTS = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600]
MEAL_PRESETS = {
    "Gap ≥ 300 s between meals, ≥ 2 pellets": (300.0, 2),
    "Gap ≥ 300 s, any size (a single pellet counts as a meal)": (300.0, 1),
    "FED3 paper (2021): gap < 60 s, ≥ 5 pellets": (60.0, 5),
    "Short meals: gap < 60 s, ≥ 2 pellets": (60.0, 2),
    "Custom": None,
}

REFERENCES = (
    "Methods follow: Douglass et al. 2025, <i>Cell Metabolism</i> (pyPhotometry + Doric mini-cubes, recordings up "
    "to a month: 30-min running mean, group mean ± SEM on ZT, meals ≥ 300 s apart); Loewinger et al. 2024, "
    "<i>eLife</i> (animal as the unit for group statistics); Matikainen-Ankney et al. 2021, <i>eLife</i> (FED3: "
    "meals, pellets per hour as mean ± SEM).")


def _rgba(hex_color, a):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def _nice_step(span_s, target=8):
    for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200, 86400):
        if span_s / s <= target:
            return s
    return 86400 * max(1, int(span_s / 86400 / target))


def _elapsed(v, step=60):
    """Signed elapsed time for ticks: m:ss under an hour of steps < 1 min, else HH:MM."""
    sgn = "−" if v < 0 else ""
    v = abs(v)
    if step < 60:
        return f"{sgn}{int(v // 60)}:{int(round(v % 60)):02d}" if v < 3600 else \
            f"{sgn}{int(v // 3600)}:{int(v % 3600 // 60):02d}:{int(round(v % 60)):02d}"
    return f"{sgn}{int(v // 3600):02d}:{int(v % 3600 // 60):02d}"


def _elapsed_long(v):
    sgn = "−" if v < 0 else ""
    v = abs(v)
    return f"{sgn}{int(v // 3600)}:{int(v % 3600 // 60):02d}:{v % 60:04.1f}"


def axis_labeler(alignment, ref_clock, lights_on=None):
    """x seconds -> (short tick label, long hover label)."""
    if alignment.startswith("Clock"):
        def f(x):
            ts = pd.Timestamp(ref_clock) + pd.Timedelta(seconds=float(x))
            return gt.fmt12(ts, 0, date=False, seconds=False), f"{ts:%b %d} {gt.fmt12(ts, 0, date=False)}"
        return f
    if alignment.startswith("Time of day"):
        def f(x):
            day = int(x // 86400) + 1
            ts = pd.Timestamp("2000-01-01") + pd.Timedelta(seconds=float(x % 86400))
            zt = ""
            if lights_on is not None:
                z = ((x / 3600.0) - lights_on) % 24
                zt = f" · ZT {z:.1f}".replace(".0", "")
            return (gt.fmt12(ts, 0, date=False, seconds=False),
                    f"day {day} {gt.fmt12(ts, 0, date=False)}{zt}")
        return f
    name = ("after first pellet" if "first pellet" in alignment else
            "from the event" if "event" in alignment else "into recording")

    def f(x):
        return _elapsed(x), f"{_elapsed_long(x)} {name}"
    return f


_SAME_START = [False]
_REF_OFFSET = [0.0]


def ticks(alignment, x0, x1, ref_clock, lights_on=None):
    step = _nice_step(x1 - x0)
    if alignment.startswith("Clock"):
        return gt.axis_ticks(x0, x1, ref_clock, rec_offset=_REF_OFFSET[0])
    if alignment.startswith("Time since recording") and _SAME_START[0] and ref_clock is not None \
            and gt.TIME_LABELS != "Recording time":
        vals, labs = gt.axis_ticks(x0, x1, ref_clock)
        return vals, labs
    lab = axis_labeler(alignment, ref_clock, lights_on)
    start = np.ceil(x0 / step) * step
    vals = np.arange(start, x1 + 1e-9, step)
    out = []
    for v in vals:
        short = _elapsed(v, step) if not alignment.startswith("Time of day") else lab(v)[0]
        if alignment.startswith("Time of day"):
            if v % 86400 == 0 or v == vals[0]:
                short = f"Day {int(v // 86400) + 1}<br>{short}"
            if lights_on is not None:
                z = ((v / 3600.0) - lights_on) % 24
                short += f"<br><span style='color:#64748b'>ZT {z:g}</span>"
        out.append(short)
    return vals, out


def axis_title(alignment, event_label=None):
    if alignment.startswith("Clock") and gt.TIME_LABELS.startswith("Clock +"):
        return "Clock time  ·  <span style='color:#64748b'>time since the first recording started</span>"
    if alignment.startswith("Time since recording") and _SAME_START[0] and gt.TIME_LABELS != "Recording time":
        return ("Clock time  ·  <span style='color:#64748b'>time since the recordings started</span>"
                if gt.TIME_LABELS.startswith("Clock +") else "Clock time (all recordings started together)")
    return {"Clock": "Clock time", "Time of day": "Time of day (recordings from different days overlaid)",
            "Time since recording": "Time since each recording started (0 = start)",
            "Time since first pellet": "Time since each animal's first pellet",
            "Time since an event": f"Time from '{event_label or 'event'}' in each recording (0 = event)"}[
        next(k for k in ("Clock", "Time of day", "Time since recording", "Time since first pellet",
                         "Time since an event") if alignment.startswith(k))]


def dark_bands(alignment, x0, x1, ref_clock, on_h, off_h):
    """Dark-phase intervals on the shared axis (clock and time-of-day only)."""
    if on_h is None or off_h is None or on_h == off_h:
        return []
    if alignment.startswith("Clock"):
        base = (pd.Timestamp(ref_clock) - pd.Timestamp(ref_clock).normalize()).total_seconds()
    elif alignment.startswith("Time of day"):
        base = 0.0
    else:
        return []
    out = []
    d0 = int(np.floor((x0 + base) / 86400)) - 1
    d1 = int(np.ceil((x1 + base) / 86400)) + 1
    for d in range(d0, d1 + 1):
        day = d * 86400 - base
        if off_h > on_h:
            a, b = day + off_h * 3600, day + (24 + on_h) * 3600
        else:
            a, b = day + off_h * 3600, day + on_h * 3600
        a, b = max(a, x0), min(b, x1)
        if b > a:
            out.append((a, b))
    return out


def _x_hover(fig, labeler):
    """Readable x at the top of the hover box (first trace on every x axis)."""
    done = set()
    for tr in fig.data:
        if tr.type not in ("scatter", "scattergl", "bar") or tr.x is None or tr.visible in (False, "legendonly"):
            continue
        ax = tr.xaxis or "x"
        if ax in done or (tr.type != "bar" and tr.fill not in (None, "none")):
            continue
        x = np.asarray(tr.x, float)
        lab = np.array([labeler(v)[1] if np.isfinite(v) else "" for v in x], dtype=object)
        body = tr.hovertemplate or f"{tr.name}: %{{y:.4g}}<extra></extra>"
        tr.update(customdata=lab, hovertemplate="<b>%{customdata}</b><br>" + body.replace("<extra></extra>", "")
                  + "<extra></extra>")
        done.add(ax)
    if done:
        gt.hide_unified_title(fig)


def _style(fig, height):
    fig.update_layout(template="plotly_white", height=height, hovermode="x unified", dragmode="pan",
                      margin=dict(l=70, r=30, t=50, b=70), font=dict(color="#111827"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=12)))
    fig.update_yaxes(showgrid=True, gridcolor="#eef2f7", zeroline=False)
    fig.update_xaxes(showgrid=True, gridcolor="#eef2f7")
    return fig


def _apply_axis(fig, S, alignment, ref, lights_on, rows=None):
    x0, x1 = S["e0"], S["e0"] + S["n_bins"] * S["bin_s"]
    vals, labs = ticks(alignment, x0, x1, ref, lights_on)
    kw = dict(tickvals=vals, ticktext=labs, range=[x0, x1])
    if rows:
        for r in rows:
            fig.update_xaxes(row=r, col=1, **kw)
    else:
        fig.update_xaxes(**kw)
    return x0, x1


def _event_lines(fig, evs, rows=None, x_span=None):
    """Dashed red line for every (x, label); one label per cluster at the top."""
    evs = [(float(x), str(l)) for x, l in evs if x is not None and np.isfinite(x)]
    if not evs:
        return
    for x in sorted({round(x, 3) for x, _ in evs}):
        kw = dict(x=x, line=dict(color=_EV, width=1.1, dash="dash"), layer="above")
        if rows:
            for r in rows:
                fig.add_vline(row=r, col=1, **kw)
        else:
            fig.add_vline(**kw)
    tol = (x_span or (max(x for x, _ in evs) - min(x for x, _ in evs) or 1.0)) * 0.012
    clusters = []
    for x, lab in sorted(evs):
        if clusters and clusters[-1][2] == lab and x - clusters[-1][1] <= tol:
            clusters[-1][1] = x
            clusters[-1][3] += 1
        else:
            clusters.append([x, x, lab, 1])
    level = []
    for a, b, lab, n in clusters:
        y = 1.0 - 0.045 * (sum(1 for xx in level if abs(xx - a) < tol * 8) % 3)
        level.append(a)
        fig.add_annotation(x=(a + b) / 2, y=y, xref="x", yref="paper", showarrow=False, yanchor="bottom",
                           text=f"{lab}" + (f" ×{n}" if n > 1 else ""), font=dict(size=11, color=_EV),
                           bgcolor="rgba(255,255,255,0.75)")

def _band_traces(fig, x, c, lo, hi, n, color, name, row=None, show=True, unit="", sm=1.0):
    kw = dict(row=row, col=1) if row else {}
    ok = np.isfinite(lo) & np.isfinite(hi)
    if ok.any():
        xb = np.r_[x[ok], x[ok][::-1]]
        yb = np.r_[hi[ok], lo[ok][::-1]]
        fig.add_trace(go.Scatter(x=xb, y=yb, fill="toself", fillcolor=_rgba(color, 0.18), line=dict(width=0),
                                 hoverinfo="skip", showlegend=False, name=f"{name} band"), **kw)
    fig.add_trace(go.Scatter(x=x, y=c, mode="lines", name=name, line=dict(color=color, width=2),
                             customdata=n, showlegend=show, meta={"sm": sm} if sm else None,
                             hovertemplate=f"{name}: %{{y:.3g}}{unit} (n = %{{customdata}})<extra></extra>"), **kw)


def combined_figure(S, F, stat, alignment, ref, lights_on, darks, show_each, sig_label, fed_label, height,
                    S2=None, evs=None, min_n=1):
    groups = list(dict.fromkeys(S["groups"])) if S else list(dict.fromkeys(F["groups"]))
    colors = {g: (PALETTE[i % len(PALETTE)] if len(groups) > 1 else None) for i, g in enumerate(groups)}
    rows = 2 if (S and F) else 1
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        row_heights=[0.58, 0.42][:rows],
                        subplot_titles=[t for t, ok in ((f"{sig_label}: {stat}", S), (f"Food: {fed_label}, {stat}", F))
                                        if ok])
    r = 1
    for M_, row, base_color, unit in ((S, 1, _SIG, ""), (F, rows, _FED, "")):
        if not M_:
            continue
        for g in groups:
            sel = [i for i, gg in enumerate(M_["groups"]) if gg == g]
            if not sel:
                continue
            col = colors[g] or base_color
            if show_each:
                for k, i in enumerate(sel):
                    fig.add_trace(go.Scatter(x=M_["x"], y=M_["M"][i], mode="lines",
                                             line=dict(color=_rgba(col, 0.35), width=0.9),
                                             name=f"{M_['animals'][i]}", legendgroup=f"each{row}",
                                             showlegend=False,
                                             hovertemplate=f"{M_['animals'][i]}: %{{y:.3g}}<extra></extra>"),
                                  row=row, col=1)
            c, lo, hi, n = ga.group_stat(M_["M"][sel], stat)
            if M_ is S and min_n > 1:
                few = n < min(min_n, len(sel))
                c, lo, hi = np.where(few, np.nan, c), np.where(few, np.nan, lo), np.where(few, np.nan, hi)
            what = ("465" if S2 is not None else "signal") if M_ is S else "food"
            name = (f"{g} " if len(groups) > 1 else "") + what + f" (n = {len(sel)})"
            _band_traces(fig, M_["x"], c, lo, hi, n, col, name, row=row, show=(M_ is S or len(groups) > 1),
                         sm=1.0 if M_ is S else None)
            if M_ is S and S2 is not None:
                sel2 = [i for i, gg in enumerate(S2["groups"]) if gg == g]
                if sel2:
                    c2, lo2, hi2, n2 = ga.group_stat(S2["M"][sel2], stat)
                    if min_n > 1:
                        few = n2 < min(min_n, len(sel2))
                        c2, lo2, hi2 = (np.where(few, np.nan, v_) for v_ in (c2, lo2, hi2))
                    _band_traces(fig, S2["x"], c2, lo2, hi2, n2, _UV,
                                 (f"{g} " if len(groups) > 1 else "") + f"405 (n = {len(sel2)})", row=1)
        r += 1
    ref_S = S or F
    for row in range(1, rows + 1):
        for a, b in darks:
            fig.add_vrect(x0=a, x1=b, fillcolor=_DARK, line_width=0, layer="below", row=row, col=1)
    x0, x1 = _apply_axis(fig, ref_S, alignment, ref, lights_on, rows=list(range(1, rows + 1)))
    _event_lines(fig, evs or [], rows=list(range(1, rows + 1)), x_span=x1 - x0)
    fig.update_xaxes(title_text=axis_title(alignment), row=rows, col=1)
    if S:
        fig.update_yaxes(title_text=sig_label, row=1, col=1)
        fig.add_hline(y=0, line=dict(color="#94a3b8", width=0.8, dash="dot"), row=1, col=1)
    if F:
        fig.update_yaxes(title_text=fed_label, row=rows, col=1, rangemode="tozero")
    return _style(fig, height)


def _overlay_whole(fig, S_whole, stat, min_n=1):
    groups = list(dict.fromkeys(S_whole["groups"]))
    for g in groups:
        sel = [i for i, gg in enumerate(S_whole["groups"]) if gg == g]
        c, _lo, _hi, n = ga.group_stat(S_whole["M"][sel], stat)
        if min_n > 1:
            c = np.where(n < min(min_n, len(sel)), np.nan, c)
        name = (f"{g} " if len(groups) > 1 else "") + "whole recording"
        fig.add_trace(go.Scatter(x=S_whole["x"], y=c, mode="lines", name=name, meta={"sm": 1.0},
                                 line=dict(color="#94a3b8", width=1.8, dash="dot"),
                                 hovertemplate=name + ": %{y:.3g}<extra></extra>"), row=1, col=1)


def _group_scale_note(S, S_whole):
    import baseline_view as bv
    a = np.asarray(S_whole["M"], float).ravel()
    b = np.asarray(S["M"], float).ravel()
    if a.size != b.size:
        return
    rel = bv.relation(a, b)
    if rel is None:
        return
    slope, off = rel
    st.caption(f"Grey dotted = the same animals normalised to their whole recordings; coloured = your custom "
               f"baseline. On average custom ≈ {slope:.2f} × whole {'+' if off >= 0 else '−'} {abs(off):.2f}: the "
               "shape is the same, only the scale and zero move." + (
                   f" Values are about {slope:.1f}× larger because the baseline is quieter than the recordings "
                   "overall; to compare groups without this, use *Baseline-centred z (whole-recording SD)* or "
                   "% change." if slope >= 2 else ""))


def each_figure(S, F_counts, members, alignment, ref, lights_on, darks, layout, sig_label, show_bars, height_mult,
                S2=None, row_events=None, own_axis_405=False):
    """row_events: {row index: [(x, label), ...]} on the shared axis."""
    names = S["rows"]
    k = len(names)
    row_events = row_events or {}
    if layout == "One graph":
        fig = go.Figure()
        for i, nm in enumerate(names):
            col = PALETTE[i % len(PALETTE)]
            fig.add_trace(go.Scatter(x=S["x"], y=S["M"][i], mode="lines", name=S["animals"][i], meta={"sm": 1.0},
                                     line=dict(color=col, width=1.4), legendgroup=str(i),
                                     hovertemplate=f"{S['animals'][i]}: %{{y:.3g}}<extra></extra>"))
            if S2 is not None and i < len(S2["M"]):
                fig.add_trace(go.Scatter(x=S2["x"], y=S2["M"][i], mode="lines", name=f"{S['animals'][i]} 405",
                                         meta={"sm": 1.0},
                                         line=dict(color=col, width=1.0, dash="dot"), legendgroup=str(i),
                                         showlegend=False,
                                         hovertemplate=f"{S['animals'][i]} 405: %{{y:.3g}}<extra></extra>"))
        for a, b in darks:
            fig.add_vrect(x0=a, x1=b, fillcolor=_DARK, line_width=0, layer="below")
        x0, x1 = _apply_axis(fig, S, alignment, ref, lights_on)
        _event_lines(fig, [e for v in row_events.values() for e in v], x_span=x1 - x0)
        if S2 is not None:
            fig.add_annotation(x=1, y=-0.16, xref="paper", yref="paper", showarrow=False, xanchor="right",
                               text="solid: 465 · dotted: 405", font=dict(size=11, color="#64748b"))
        fig.update_xaxes(title_text=axis_title(alignment))
        fig.update_yaxes(title_text=sig_label)
        return _style(fig, int(560 * height_mult))
    total_h = int((175 * k + 150) * height_mult)
    gap_px = 42
    fig = make_subplots(rows=k, cols=1, shared_xaxes=True,
                        vertical_spacing=min(0.3 / max(k - 1, 1), gap_px / max(total_h - 130, 1)) if k > 1 else 0.0,
                        specs=[[{"secondary_y": True}] for _ in range(k)],
                        subplot_titles=[f"{S['animals'][i]} · {S['groups'][i]}" if len(set(S["groups"])) > 1
                                        else S['rows'][i] if S['animals'][i] == S['rows'][i]
                                        else f"{S['animals'][i]}  ·  {S['rows'][i]}" for i in range(k)])
    by_name = {m["name"]: m for m in members}
    for i in range(k):
        row = i + 1
        y = S["M"][i]
        fig.add_trace(go.Scatter(x=S["x"], y=y, mode="lines", meta={"sm": 1.0},
                                 name="465" if S2 is not None else S["animals"][i],
                                 showlegend=bool(S2 is not None and i == 0), legendgroup="465",
                                 line=dict(color=_SIG, width=1.2),
                                 hovertemplate=f"{S['animals'][i]}" + (" 465" if S2 is not None else "")
                                 + ": %{y:.4g}<extra></extra>"),
                      row=row, col=1, secondary_y=False)
        if S2 is not None and i < len(S2["M"]):
            fig.add_trace(go.Scatter(x=S2["x"], y=S2["M"][i], mode="lines", name="405", showlegend=(i == 0),
                                     meta={"sm": 1.0},
                                     legendgroup="405", line=dict(color=_UV, width=1.1),
                                     hovertemplate=f"{S['animals'][i]} 405: %{{y:.4g}}<extra></extra>"),
                          row=row, col=1, secondary_y=own_axis_405)
            if own_axis_405:
                fig.update_yaxes(secondary_y=True, row=row, col=1, showgrid=False, nticks=3,
                                 title_text="405" if i == k // 2 else None, title_font=dict(color=_UV),
                                 tickfont=dict(color=_UV))
        if show_bars and F_counts is not None and not own_axis_405:
            j = next((jj for jj, a in enumerate(F_counts["animals"]) if a == S["animals"][i]
                      and F_counts["groups"][jj] == S["groups"][i]), None)
            if j is not None:
                fig.add_trace(go.Bar(x=F_counts["x"], y=F_counts["M"][j], marker_color=_rgba(_FED, 0.55),
                                     name="pellets", showlegend=False,
                                     hovertemplate="%{y:.0f} pellets<extra></extra>"),
                              row=row, col=1, secondary_y=True)
                fig.update_yaxes(secondary_y=True, row=row, col=1, showgrid=False, rangemode="tozero",
                                 nticks=3, tickformat=".0f", title_text="pellets" if i == k // 2 else None)
        m = by_name.get(S["rows"][i].split(" (mean of")[0])
        if m is not None and m["pellets"].size:
            off = ga.align_offset(m, alignment, ref)
            if off is not None:
                a, b = ga.window_of(m)
                p = m["pellets"][(m["pellets"] >= a) & (m["pellets"] <= b)] + off
                top = np.nanpercentile(y, 99) if np.isfinite(y).any() else 1
                fig.add_trace(go.Scatter(x=p, y=np.full(p.size, top), mode="markers", showlegend=False,
                                         marker=dict(symbol="line-ns-open", size=7, color=_FED, line=dict(width=1)),
                                         hoverinfo="skip", name="pellet"), row=row, col=1, secondary_y=False)
        for a, b in darks:
            fig.add_vrect(x0=a, x1=b, fillcolor=_DARK, line_width=0, layer="below", row=row, col=1)
        for x, lab in row_events.get(i, []):
            fig.add_vline(x=x, line=dict(color=_EV, width=1.1, dash="dash"), row=row, col=1)
    x0, x1 = _apply_axis(fig, S, alignment, ref, lights_on, rows=list(range(1, k + 1)))
    allev = [e for v in row_events.values() for e in v]
    if allev:
        tmp = go.Figure()
        _event_lines(tmp, allev, x_span=x1 - x0)
        for a in tmp.layout.annotations:
            fig.add_annotation(a)
    fig.update_xaxes(title_text=axis_title(alignment), row=k, col=1)
    fig.update_yaxes(title_text=sig_label, row=(k + 1) // 2, col=1, secondary_y=False)
    fig.update_annotations(font=dict(size=12, color="#334155"))
    return _style(fig, total_h)


def group_colors(*group_lists):
    """{group: colour}: the same order-of-first-appearance palette the other group views use."""
    order = list(dict.fromkeys(g for groups in group_lists if groups is not None for g in groups))
    return {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(order)}


def group_row_order(groups, keep_together=True):
    """Row order for a heatmap: each group's rows together (groups in order of first appearance)."""
    if not keep_together:
        return list(range(len(groups)))
    first = {g: i for i, g in enumerate(dict.fromkeys(groups))}
    return sorted(range(len(groups)), key=lambda i: (first[groups[i]], i))


def heatmap_figure(S, F, alignment, ref, lights_on, sig_label, centred, height_mult, row_events=None,
                   sort_groups=True, group_bars=True):
    """Heatmap, one row per animal. With more than one group every row gets a colour bar for its
    group at the left (same colours as the other group views) and the groups are named in a legend."""
    rows = 2 if F is not None else 1
    multi = len(set(S["groups"])) > 1 or (F is not None and len(set(F["groups"])) > 1)
    colors = group_colors(S["groups"], F["groups"] if F is not None else None)
    bars = group_bars and multi
    order = group_row_order(list(S["groups"]), sort_groups and multi)
    s_groups = [S["groups"][i] for i in order]
    labels = [f"{S['animals'][i]} · {S['groups'][i]}" if len(set(S["groups"])) > 1 else S["animals"][i]
              for i in order]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.16 if rows > 1 else 0.05,
                        subplot_titles=[sig_label, "Pellets per bin"][:rows])
    zmax = np.nanpercentile(np.abs(S["M"]), 98) if np.isfinite(S["M"]).any() else 1
    _hx, _hz = gt.heatmap_arrays(S["x"], np.asarray(S["M"])[order])
    fig.add_trace(go.Heatmap(x=_hx, y=labels, z=_hz, colorscale="RdBu_r" if centred else "Viridis",
                             zmid=0 if centred else None, zmin=-zmax if centred else None,
                             zmax=zmax if centred else None,
                             colorbar=dict(title=dict(text=sig_label, side="right"), len=0.55 if rows > 1 else 1,
                                           y=1, yanchor="top", thickness=12),
                             hovertemplate="%{y}<br>%{z:.3g}<extra></extra>"), row=1, col=1)
    pos = {orig: k for k, orig in enumerate(order)}
    ex, ey, et = [], [], []
    for i, evs in (row_events or {}).items():
        for x, lab in evs:
            ex.append(x)
            ey.append(labels[pos[i]])
            et.append(lab)
    if ex:
        fig.add_trace(go.Scatter(x=ex, y=ey, mode="markers", marker=dict(symbol="line-ns", size=18,
                                 line=dict(color="#111827", width=2.5)), text=et, name="events",
                                 showlegend=False, hovertemplate="%{y}: %{text}<extra></extra>"), row=1, col=1)
    f_groups = []
    if F is not None:
        f_order = group_row_order(list(F["groups"]), sort_groups and multi)
        f_groups = [F["groups"][i] for i in f_order]
        fl = [f"{F['animals'][i]} · {F['groups'][i]}" if len(set(F["groups"])) > 1 else F["animals"][i]
              for i in f_order]
        _fx, _fz = gt.heatmap_arrays(F["x"], np.asarray(F["M"])[f_order], decimals=3)
        fig.add_trace(go.Heatmap(x=_fx, y=fl, z=_fz, colorscale=[[0, "#fff7ed"], [1, "#9a3412"]],
                                 colorbar=dict(title=dict(text="pellets", side="right"), len=0.4, y=0,
                                               yanchor="bottom", thickness=12),
                                 hovertemplate="%{y}<br>%{z:.0f} pellets<extra></extra>"), row=2, col=1)
    _apply_axis(fig, S, alignment, ref, lights_on, rows=list(range(1, rows + 1)))
    fig.update_xaxes(title_text=axis_title(alignment), row=rows, col=1)
    fig.update_yaxes(autorange="reversed")
    if bars:
        for r, groups in ((1, s_groups), (2, f_groups)):
            ax = "" if r == 1 else str(r)
            for k, g in enumerate(groups):
                fig.add_shape(type="rect", xref=f"x{ax} domain", yref=f"y{ax}", x0=-0.016, x1=-0.004,
                              y0=k - 0.5, y1=k + 0.5, fillcolor=colors[g], line=dict(width=0), layer="above",
                              name=f"group bar|{r}|{k}|{g}")
            # a white line between two groups, so sorted blocks read as blocks
            for k in range(1, len(groups)):
                if groups[k] != groups[k - 1]:
                    fig.add_shape(type="line", xref=f"x{ax} domain", yref=f"y{ax}", x0=-0.016, x1=1,
                                  y0=k - 0.5, y1=k - 0.5, line=dict(color="#ffffff", width=2), layer="above")
        fig.update_yaxes(ticklabelstandoff=16)
        for g in dict.fromkeys(list(S["groups"]) + (list(F["groups"]) if F is not None else [])):
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=str(g), showlegend=True,
                                     marker=dict(symbol="square", size=12, color=colors[g]),
                                     hoverinfo="skip"), row=1, col=1)
    n = len(labels)
    fig.update_layout(template="plotly_white", height=int((140 + 34 * n * rows + 120) * height_mult),
                      margin=dict(l=126 if bars else 110, r=40, t=78 if bars else 50, b=70),
                      font=dict(color="#111827"), showlegend=bars,
                      legend=dict(orientation="h", yanchor="top", y=1.0, yref="container", x=0, xanchor="left",
                                  title=dict(text="Group  "), font=dict(size=12)))
    return fig


def aligned_group_figure(G, R, base, resp, show_each, unit_label, height):
    fig = go.Figure()
    gs = list(G)
    for gi, g in enumerate(gs):
        col = PALETTE[gi % len(PALETTE)] if len(gs) > 1 else _SIG
        if show_each:
            for r in R:
                if r is None or r["group"] != g or r["n_meals"] == 0:
                    continue
                fig.add_trace(go.Scatter(x=r["tax"], y=r["curve"], mode="lines", showlegend=False,
                                         line=dict(color=_rgba(col, 0.35), width=0.9), name=r["animal"],
                                         hovertemplate=f"{r['animal']} ({r['n_meals']} meals): %{{y:.3g}}"
                                                       "<extra></extra>"))
        v = G[g]
        name = (f"{g}: " if len(gs) > 1 else "") + f"mean of {v['n_animals']} animals"
        _band_traces(fig, v["tax"], v["centre"], v["lo"], v["hi"], v["n"], col, name)
    fig.add_vrect(x0=base[0], x1=base[1], fillcolor="rgba(100,116,139,0.10)", line_width=0, layer="below")
    fig.add_vrect(x0=resp[0], x1=resp[1], fillcolor="rgba(37,99,235,0.08)", line_width=0, layer="below")
    fig.add_vline(x=0, line=dict(color="#b45309", width=1.2))
    fig.add_hline(y=0, line=dict(color="#94a3b8", width=0.8, dash="dot"))
    fig.add_annotation(x=0, y=1.0, yref="paper", text="meal onset", showarrow=False, yanchor="bottom",
                       font=dict(size=11, color="#b45309"))
    fig.update_xaxes(title_text="Seconds from meal onset")
    fig.update_yaxes(title_text=unit_label)
    return _style(fig, height)


def _default_bin(span_s):
    """Bin width (s) giving roughly 600-900 bins over the span."""
    want = max(span_s, 1.0) / 800.0
    return min(BIN_OPTS, key=lambda b: abs(np.log(b / want)))


def _bin_label(b):
    return f"{b:g} s" if b < 60 else f"{b / 60:g} min" if b < 3600 else f"{b / 3600:g} h"


def parse_recording_time(text):
    """'75', '75.5', '1:15', '0:01:15', '1m15s' -> seconds (or None)."""
    s = str(text or "").strip().lower().replace(" ", "")
    if not s:
        return None
    neg = s.startswith(("-", "−"))
    s = s.lstrip("-−")
    try:
        if ":" in s:
            parts = [float(p) for p in s.split(":")]
            v = 0.0
            for p in parts:
                v = v * 60 + p
        elif any(c in s for c in "hms"):
            import re
            v = 0.0
            for num, unit in re.findall(r"([\d.]+)([hms])", s):
                v += float(num) * {"h": 3600, "m": 60, "s": 1}[unit]
        else:
            v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def parse_clock_time(text, clock_start, duration=None, name=None, after=0.0):
    """'8:25:30 PM', 'day 2, 4pm', '11/25 4pm' -> seconds since clock_start (or None). Day 1 is the date the
    recording started; a bare time is the first one inside the recording when its length is known (timeparse)."""
    import timeparse as tp
    return tp.seconds(text, clock_start, duration, after, name=name)


def resolve_events(ev_df, recordings, clock_starts):
    """Event table -> {recording: [(seconds since its start, label), ...]} and a list of problems."""
    out = {r: [] for r in recordings}
    bad = []
    if ev_df is None or ev_df.empty:
        return out, bad
    for i, row in ev_df.iterrows():
        label = str(row.get("event") or "").strip() or "Event"
        target = str(row.get("recording") or "All recordings")
        when = row.get("time")
        kind = str(row.get("time is") or EVENT_TIME_KINDS[0])
        if when is None or str(when).strip() in ("", "nan", "None"):
            continue
        targets = recordings if target.startswith("All") else [target] if target in out else []
        for r in targets:
            if kind.startswith("Clock"):
                sec = parse_clock_time(when, clock_starts.get(r), name=r)
            else:
                sec = parse_recording_time(when)
            if sec is None:
                bad.append(f"row {i + 1} ('{label}', {when}): time not understood"
                           + (" (this recording has no clock time)" if kind.startswith("Clock")
                              and clock_starts.get(r) is None else ""))
                break
            out[r].append((float(sec), label))
    return out, bad


def _events_editor(names, clock_starts):
    """Event table (any number of events, each for all or one recording) with a quick-add row."""
    ss = st.session_state
    cols = ["event", "recording", "time", "time is"]
    if "grp_events_base" not in ss:
        ss["grp_events_base"] = pd.DataFrame([], columns=cols)
        ss["grp_events_ver"] = 0
    with st.expander("Events", expanded=not len(ss["grp_events_base"])):
        th.explain("How events work",
                   "Mark moments in the recordings, e.g. food going in or an injection.\n\n"
                   "* **Recording time**: `60`, `1:00` or `0:01:00` all mean one minute after that recording "
                   "started.\n* **Clock time**: the time of day, e.g. `8:25:30 PM`; each recording places it on "
                   "its own timeline. For a recording over more than one day add the day: `day 2, 4pm` (also "
                   "`day2,4pm`, `d2 4pm`). Day 1 is the date the recording started; a time without a day is the "
                   "first one inside the recording.\n* One row can apply to every recording or to one.\n\n"
                   "Events show as dashed red lines in every group graph, can be used to line recordings up "
                   "(*Line recordings up by → Time since an event*), are graded in *Event response & signal "
                   "check*, and the AI can answer questions about them.")
        q = st.columns([1.3, 1.0, 1.1, 1.0])
        lab = q[0].text_input("Event", "Food in", key="grp_q_label")
        when = q[1].text_input("Time", "1:00", key="grp_q_time")
        kind = q[2].selectbox("Time is", EVENT_TIME_KINDS, key="grp_q_kind")
        q[3].write("")
        if q[3].button("Add to every recording", key="grp_q_add", width="stretch"):
            cur = ss.get("grp_events_cur", ss["grp_events_base"])
            ss["grp_events_base"] = pd.concat([cur, pd.DataFrame([{"event": lab, "recording": "All recordings",
                                                                   "time": when, "time is": kind}])],
                                              ignore_index=True)
            ss["grp_events_ver"] += 1
            st.rerun()
        ed = st.data_editor(ss["grp_events_base"], key=f"grp_events_{ss['grp_events_ver']}", num_rows="dynamic",
                            hide_index=True, width="stretch",
                            column_config={
                                "event": st.column_config.TextColumn("Event", required=True),
                                "recording": st.column_config.SelectboxColumn(
                                    "Recording", options=["All recordings"] + list(names), required=True,
                                    default="All recordings"),
                                "time": st.column_config.TextColumn("Time", help="Recording time: 60, 1:00, 0:01:00 or "
                                                                 "30:00:00. Clock time: 4pm, 8:25:30 PM, or "
                                                                 "day 2, 4pm for a later day."),
                                "time is": st.column_config.SelectboxColumn("Time is", options=EVENT_TIME_KINDS,
                                                                            default=EVENT_TIME_KINDS[0]),
                            })
        ss["grp_events_cur"] = ed
        ev, bad = resolve_events(ed, list(names), clock_starts)
        fe = ss.get("file_events") or {}
        if fe and ss.get("show_file_events", True):
            n_fe = 0
            for r in names:
                for e in fe.get(r, []):
                    ev[r].append((float(e["start"]), str(e["label"])))
                    n_fe += 1
                ev[r].sort()
            if n_fe:
                st.caption(f"Also included: {n_fe} events from event files (sidebar → Events from event files).")
        for b in bad:
            st.markdown(f'<div class="pp-note warn">Event {b}</div>', unsafe_allow_html=True)
        if any(ev.values()):
            import timeparse as tp

            def _when(r, s_):
                cs_ = clock_starts.get(r)
                if cs_ is None:
                    return ""
                ts_ = pd.Timestamp(cs_) + pd.Timedelta(seconds=s_)
                anc = tp.anchor_for(cs_)
                multi = tp.SPANS.get(r) and tp.day_of(pd.Timestamp(cs_) + pd.Timedelta(
                    seconds=float(tp.SPANS[r][1] or 0)), anc) > 1
                return (f" ({tp.day_label(ts_, anc)}, " if multi else " (") + \
                    gt.fmt12(ts_, 0, date=False) + ")"
            th.explain("Where each event landed", "\n".join(
                f"* **{r}**: " + ", ".join(f"{l} at {gt.fmt_hms(s_, 1)}" + _when(r, s_) for s_, l in v)
                for r, v in ev.items() if v))
    ss["grp_events"] = ev
    return ev


def _row_events(S, members, alignment, ref, label=None):
    """{row index of S: [(x on the shared axis, label)]}; collapsed animal rows get all their recordings' events."""
    out = {}
    by_name = {m["name"]: m for m in members}
    for i, rname in enumerate(S["rows"]):
        if rname in by_name:
            mm = [by_name[rname]]
        else:
            mm = [m for m in members if (m["animal"] or m["name"]) == S["animals"][i] and m["group"] == S["groups"][i]]
        evs = []
        for m in mm:
            off = ga.align_offset(m, alignment, ref)
            if off is None:
                continue
            evs += [(sec + off, lab) for sec, lab in m.get("events", []) if label is None or lab == label]
        if evs:
            out[i] = evs
    return out


def _series(df, roi, kind):
    """-> t, y, unit, y405 (or None). Raw kinds use the 10 Hz-filtered channels when present."""
    cols = df.columns

    def col(*names):
        return next((c for c in names if c in cols), None)
    t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
    if kind in (fed_view.RAW_BOTH, RATIO):
        c465 = col(f"{roi}_sig_raw", f"{roi}_sig_filt", f"{roi}_sig_filt_10Hz_lowpass")
        c405 = col(f"{roi}_uv_raw", f"{roi}_uv_filt", f"{roi}_uv_filt_10Hz_lowpass")
        if not (c465 and c405):
            raise KeyError("raw 465 and 405 columns")
        y = pd.to_numeric(df[c465], errors="coerce").to_numpy(float)
        u = pd.to_numeric(df[c405], errors="coerce").to_numpy(float)
        if kind == RATIO:
            with np.errstate(divide="ignore", invalid="ignore"):
                return t, y / u, "465/405", None
        return t, y, "V", u
    t, y, unit, _ = gt._panel_series(df, roi, kind, 0.0)
    return t, y, unit, None


def _raw_for_check(df, roi):
    """t, 465, 405, dF/F % for the signal check (filtered channels preferred)."""
    c = df.columns

    def col(*names):
        return next((x for x in names if x in c), None)
    t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
    c465 = col(f"{roi}_sig_filt", f"{roi}_sig_filt_10Hz_lowpass", f"{roi}_sig_raw")
    c405 = col(f"{roi}_uv_filt", f"{roi}_uv_filt_10Hz_lowpass", f"{roi}_uv_raw")
    sig = pd.to_numeric(df[c465], errors="coerce").to_numpy(float) if c465 else None
    iso = pd.to_numeric(df[c405], errors="coerce").to_numpy(float) if c405 else None
    dff = None
    try:
        _, dff, _, _ = gt._panel_series(df, roi, next(k for k in gt.panel_types(df, roi) if k.startswith("dF/F")),
                                        0.0)
    except (StopIteration, KeyError):
        pass
    return t, sig, iso, dff


def render(results, fed, roi, prepare_df, max_points=12_000, height_mult=1.0, config=None):
    if len(results) < 1:
        st.info("Load two or more recordings to analyse them together.")
        return
    ss = st.session_state
    animals = list(fed.animals) if fed is not None and not fed.events.empty else []

    th.explain("About this view",
               "Analyse several recordings together: the group mean with its spread, every recording on the same "
               "time axis, heatmaps, responses to events you mark (with a grade for each recording), and the meal "
               "response with each animal as one data point.\n\n" + REFERENCES)

    rows = []
    saved = ss.get("grp_assign") or {}
    # linear maze recordings start in their condition's group (lactating / non-lactating)
    _alnum = lambda n: "".join(ch for ch in str(n).lower() if ch.isalnum())
    _mzc = {_alnum(k): v for k, v in (ss.get("maze_conditions") or {}).items()}
    _mzm = {_alnum(k): v for k, v in (ss.get("maze_mice") or {}).items()}
    for i, r in enumerate(results):
        sid = (r.get("settings") or {}).get("subject_ID", "")
        guess = (ss.get("_fed_mouse_of") or {}).get(str(r["name"])) if animals else None
        if animals and guess not in animals:
            _cs = gt.clock_start_of(r["df"], r.get("settings"))
            _t = pd.to_numeric(r["df"]["time_sec"], errors="coerce")
            _m = fed3.match_recording(r["name"], fed, _cs, _cs + pd.Timedelta(seconds=float(_t.max())), sid) \
                if _cs is not None and len(_t) else fed3.match_recording(r["name"], fed, subject_id=sid)
            guess = _m.ids[0] if _m.ids else None
        short = str(r["name"]).split("_")[0].split("-")[0] or str(r["name"])
        row = {"include": True, "recording": str(r["name"]),
               "animal": guess or _mzm.get(_alnum(r["name"])) or fed3.animal_from_name(r["name"]) or short,
               "group": _mzc.get(_alnum(r["name"])) or "All"}
        prev = saved.get(str(r["name"])) or {}
        for k in ("include", "animal", "group"):
            if k in prev and prev[k] is not None:
                row[k] = bool(prev[k]) if k == "include" else str(prev[k])
        rows.append(row)
    base_df = pd.DataFrame(rows)
    names_sig = zlib.crc32("|".join(base_df["recording"]).encode()) % 10 ** 8
    with st.expander("Recordings, animals and groups", expanded=len(results) <= 8):
        st.caption("Untick a recording to leave it out. Type any **animal** name (click a cell and type) and a "
                   "**group** label to compare conditions or days (e.g. Day 1 / Day 7, or Control / Drug). "
                   "Recordings with the same animal name in one group are averaged as one animal; the same animal "
                   "in two groups is compared as a paired design.")
        if animals:
            st.caption("FED3 IDs found: " + ", ".join(f"`{a}`" for a in animals) + ". Use these names to link "
                       "a recording to its FED3 data.")
        ed = st.data_editor(base_df, key=f"grp_editor_{ss.get('grp_editor_ver', 0)}_{names_sig}", hide_index=True,
                            width="stretch",
                            disabled=["recording"],
                            column_config={
                                "include": st.column_config.CheckboxColumn("Use", width="small"),
                                "recording": st.column_config.TextColumn("Recording"),
                                "animal": st.column_config.TextColumn(
                                    "Animal", help="Any name. Recordings of the same mouse should share it."),
                                "group": st.column_config.TextColumn("Group"),
                            })
        ed = ed.copy()
        ed["animal"] = [(str(a).strip() if a is not None and str(a).strip() not in ("", "nan", "None") else
                         str(r)) for a, r in zip(ed["animal"], ed["recording"])]
        ed["group"] = [(str(g).strip() if g is not None and str(g).strip() not in ("", "nan", "None") else "All")
                       for g in ed["group"]]
        inc = ed[ed["include"].astype(bool)]
        dup_same = inc[inc.duplicated(["animal", "group"], keep=False)]
        if not dup_same.empty:
            lines = [f"**{a}** in group **{g}**: " + ", ".join(f"`{x}`" for x in d["recording"])
                     for (a, g), d in dup_same.groupby(["animal", "group"], sort=False)]
            th.note("These recordings share an animal name inside one group, so they are averaged as <b>one "
                    "animal</b>. If they are different mice, give them different names:<br>"
                    + "<br>".join(lines), kind="warn")
        paired = inc.groupby("animal")["group"].nunique()
        paired = paired[paired > 1]
        if len(paired):
            st.caption("Paired (same animal in more than one group): " + ", ".join(f"`{a}`" for a in paired.index)
                       + ". If these are different mice, rename them.")
        if animals:
            unmatched = sorted(a for a in set(inc["animal"]) if fed.resolve(a) is None)
            if unmatched:
                st.caption("Not linked to FED3 data (name is not a FED3 ID): " +
                           ", ".join(f"`{a}`" for a in unmatched))
        if st.button("Reset names and groups", key="grp_reset",
                     help="Forget the names and groups typed for these recordings and start again from the "
                          "names guessed from the file names."):
            for n in base_df["recording"]:
                ss.get("grp_assign", {}).pop(str(n), None)
            ss["grp_editor_ver"] = int(ss.get("grp_editor_ver", 0)) + 1
            st.rerun()
    ss["grp_assign"] = {**(ss.get("grp_assign") or {}),
                        **{str(r["recording"]): {"include": bool(r["include"]), "animal": str(r["animal"]),
                                                 "group": str(r["group"])} for _, r in ed.iterrows()}}
    ed = ed[ed["include"]]
    if ed.empty:
        st.warning("No recording selected.")
        return
    ss["grp_groups"] = dict(zip(ed["recording"], ed["group"].fillna("All").astype(str).str.strip()
                                .replace("", "All")))
    by_name = {str(r["name"]): r for r in results}
    chosen = [by_name[n] for n in ed["recording"]]
    clock_starts = {str(r["name"]): gt.clock_start_of(r["df"], r.get("settings")) for r in chosen}
    durations = [float(pd.to_numeric(r["df"]["time_sec"], errors="coerce").max()
                       - pd.to_numeric(r["df"]["time_sec"], errors="coerce").min()) for r in chosen]

    events = _events_editor(list(ed["recording"]), clock_starts)
    ev_labels = list(dict.fromkeys(l for v in events.values() for _, l in v))

    first = chosen[0]
    kinds = [k for k in fed_view.signal_kinds(first["df"], roi) if "running mean" not in k]
    if fed_view.RAW_BOTH in kinds:
        kinds.insert(kinds.index(fed_view.RAW_BOTH) + 1, RATIO)
    cs_known = [v for v in clock_starts.values() if v is not None]
    spread = (max(cs_known) - min(cs_known)).total_seconds() if len(cs_known) >= 2 else 0.0
    med_dur = float(np.median(durations)) if durations else 0.0
    no_clock = [n for n, v in clock_starts.items() if v is None]
    starts_differ = spread > max(60.0, 0.05 * med_dur) or bool(no_clock)
    pick_on = False if th.is_simple() else st.toggle(
                        "Custom baseline: drag across the graph (same stretch of the time axis for every "
                        "recording)", key="grp_bl_pick_on",
                        help="Every recording is normalised to the same stretch of the time axis, chosen by dragging "
                             "across the graph or typing it. Show your baseline, the whole recording, or both on one "
                             "graph. Drag a response window too, and 'Response against your baseline' gives every "
                             "recording's peak or dip against that baseline, with group mean ± SEM.")
    if pick_on:
        for _k in ("grp_norm_raw", "grp_norm_proc"):
            if "baseline" not in str(st.session_state.get(_k, "")).lower():
                st.session_state[_k] = "z-score to a baseline period"
    c = st.columns([1.5, 1.3, 1.6, 1.2])
    alignment = c[0].selectbox("Line recordings up by", ga.ALIGNMENTS, index=2 if starts_differ else 0,
                               key="grp_align",
                               help="Clock time: same moment (animals recorded together). Time of day: recordings "
                                    "from different days overlaid by time of day (longitudinal). Time since start: "
                                    "every recording starts at 0. Time since the first pellet or an event: each "
                                    "recording's own zero.")
    kind = c[1].selectbox("Signal", kinds, index=next((i for i, k in enumerate(kinds) if k.startswith("dF/F")), 0),
                          key="grp_kind",
                          help="dF/F and z-score are motion-corrected. 'Raw 465 + 405' shows both raw channels; "
                               "the 465 ÷ 405 ratio cancels bleaching and light-path changes common to both.")
    is_raw = kind in RAW_KINDS
    norm_opts = ga.NORMS
    norm = c[2].selectbox("Normalise each recording", norm_opts,
                          index=norm_opts.index("% change from baseline mean") if is_raw else 0,
                          key=f"grp_norm_{'raw' if is_raw else 'proc'}",
                          help="Raw channels are in volts that depend on LED power and fibre, so compare them as "
                               "% change from a baseline.")
    stat = c[3].selectbox("Group line and band", ga.STATS, key="grp_stat")
    span0 = max(durations) if durations else 3600.0
    ga.SETTLE_MIN = 30.0 if span0 >= 2 * 3600 else 0.0
    bl_choose = False
    bl_show = "Custom baseline"
    if st.session_state.get("grp_bl_show") in ("My baseline", "Compare both"):
        st.session_state["grp_bl_show"] = {"My baseline": "Custom baseline",
                                           "Compare both": "Both on one graph"}[st.session_state["grp_bl_show"]]
    if "baseline" in norm.lower() and pick_on:
        bl_choose = True
        sel = st.session_state.get("grp_bl_sel")
        if sel is not None and sel != st.session_state.get("grp_bl_sel_done"):
            st.session_state["grp_bl_sel_done"] = sel
            names = ("grp_bl_a", "grp_bl_b") if st.session_state.get("grp_bl_drag", "Baseline") == "Baseline" \
                else ("grp_bl_ra", "grp_bl_rb")
            st.session_state[names[0]] = _fmt_axis(sel[0], alignment, st.session_state.get("grp_ref"))
            st.session_state[names[1]] = _fmt_axis(sel[1], alignment, st.session_state.get("grp_ref"))
        _bc = st.columns([1.05, 1.05, 1.05, 1.05, 1.9, 1.5])
        _bc[0].text_input("Baseline from", key="grp_bl_a", placeholder="drag, or 1:00:00 / 3:00 PM")
        _bc[1].text_input("Baseline to", key="grp_bl_b", placeholder="drag, or 1:30:00 / 3:30 PM")
        _bc[2].text_input("Response from", key="grp_bl_ra", placeholder="default: baseline end")
        _bc[3].text_input("Response to", key="grp_bl_rb", placeholder="default: + baseline length")
        bl_show = _bc[4].radio("Show", ["Custom baseline", "Whole recording", "Both on one graph"], horizontal=True,
                               key="grp_bl_show",
                               help="Flip between the normalisation to your baseline and the whole-recording "
                                    "z-score; the chosen baseline is kept. 'Both on one graph' draws the "
                                    "whole-recording group line in grey on the same axes.")
        _bc[5].radio("Dragging sets", ["Baseline", "Response window"], horizontal=True, key="grp_bl_drag")
        base_min = 30.0
    elif "baseline" in norm.lower():
        _bc = st.columns([0.7, 0.7, 0.9, 2.0])
        dflt_h, dflt_m = (0, 30.0) if span0 >= 2 * 3600 else (0, 0.5)
        bl_h = _bc[0].number_input("Baseline: hours", 0, 96, dflt_h, 1, key="grp_bl_h")
        bl_m = _bc[1].number_input("minutes", 0.0, 59.99, dflt_m, 0.5, key=f"grp_bl_m_{dflt_m:g}")
        base_min = max(bl_h * 60.0 + bl_m, 0.05)
        _settle_d = 30.0 if span0 >= 2 * 3600 else 0.0
        ga.SETTLE_MIN = float(_bc[2].number_input(
            "Skip first (min)", 0.0, 600.0, _settle_d, 5.0, key=f"grp_bl_settle_{_settle_d:g}",
            help="Minutes left out at the start of each recording before the baseline begins. Bleaching is "
                 "fastest in the first minutes and the animal has just been handled and plugged in, so a "
                 "baseline taken there is not a resting level. Not used when lined up on an event or pellet."))
        _bc[3].caption("Baseline: these minutes of each recording, after the skipped start (or the minutes before "
                       "the event / first pellet when lined up on it). To choose the stretch yourself, switch on "
                       "**Custom baseline** above.")
    else:
        base_min = 30.0 if span0 >= 2 * 3600 else 0.5
    ev_label = None
    if alignment.startswith("Time since an event"):
        if not ev_labels:
            st.markdown('<div class="pp-note warn">Add an event above (Events) to line recordings up on it. '
                        'Showing time since recording start meanwhile.</div>', unsafe_allow_html=True)
            alignment = ga.ALIGNMENTS[2]
        else:
            ev_label = st.selectbox("Event to line up on (0 = its first occurrence in each recording)", ev_labels,
                                    key="grp_align_event")
    if no_clock and alignment.startswith(("Clock", "Time of day")):
        st.markdown(f'<div class="pp-note warn">{len(no_clock)} recording(s) have no clock time (e.g. Plexon '
                    f'files), so they cannot be placed by clock time or time of day. Choose <b>Time since '
                    f'recording start</b> or <b>Time since an event</b>.</div>', unsafe_allow_html=True)
    elif starts_differ and alignment.startswith("Clock"):
        th.explain("Why don't the recordings overlap?",
                   f"These recordings started at different clock times ({gt.fmt12(min(cs_known), 0, date=False)} "
                   f"to {gt.fmt12(max(cs_known), 0, date=False)}), so on a clock axis they sit side by side. "
                   "Choose **Time since recording start** to put every start at 0.")
    view = th.level_radio("Group view", VIEWS, SIMPLE_VIEWS, "grp_view", horizontal=True)

    span_guess = max(durations) if durations else 3600.0
    with st.expander("More settings", expanded=False):
        d = st.columns(4)
        sessions_all = fed.sessions["session"].tolist() if animals and not fed.sessions.empty else []
        sessions = d[0].multiselect("FED sessions", sessions_all,
                                    default=[s for s in sessions_all if not str(s).lower().startswith("test")],
                                    key="grp_sessions") if sessions_all else None
        mg = d[1].number_input("Pellet mass (mg)", 1.0, 1000.0, float(ss.get("fed_mg", 20.0)), 1.0, key="grp_mg")
        preset = d[2].selectbox("Meal definition", list(MEAL_PRESETS), key="grp_meal")
        if MEAL_PRESETS[preset] is None:
            gap = d[3].number_input("Max gap (s)", 5.0, 3600.0, 120.0, 5.0, key="grp_gap")
            minp = d[3].number_input("Min pellets", 1, 50, 2, 1, key="grp_minp")
        else:
            gap, minp = MEAL_PRESETS[preset]
            d[3].caption(f"Meals: pellets less than {gap:g} s apart, at least {minp} pellet(s).")
        e = st.columns(4)
        _on_t = e[0].text_input("Lights on", gt.fmt_tod(gt.LIGHTS_ON_H), key="grp_on_t",
                                help="e.g. 10:00 PM, 7:00 am or 22:00. Default: reversed cycle, lights on "
                                     "10 PM to 10 AM.")
        _off_t = e[1].text_input("Lights off (dark starts)", gt.fmt_tod(gt.LIGHTS_OFF_H), key="grp_off_t",
                                 help="e.g. 10:00 AM, 7:00 pm or 10:00")
        lights_on, lights_off = gt.parse_tod(_on_t), gt.parse_tod(_off_t)
        if lights_on is None or lights_off is None:
            e[0].warning("Times not understood; using lights on 10:00 PM and off 10:00 AM.")
            lights_on, lights_off = 22.0, 10.0
        shade = e[2].checkbox("Shade the dark phase", True, key="grp_shade")
        f = st.columns(4)
        per_animal = f[0].checkbox("Average recordings of the same animal first", True, key="grp_peranimal",
                                   help="So each animal counts once (Loewinger et al. 2024).")
        fed_only = f[1].checkbox("Add FED-only animals to the food plots", False, key="grp_fedonly",
                                 help="Animals with FED data but no recording (clock / time-of-day alignment).")
        pre_post = f[2].text_input("Meal window: before, after (s)", "300, 600", key="grp_prepost")
        bw = f[3].text_input("Baseline, response (s)", "-100,-50 / 0,50", key="grp_windows")

    try:
        pre, post = (float(v) for v in pre_post.split(","))
        b_s, r_s = bw.split("/")
        base = tuple(float(v) for v in b_s.split(","))
        resp = tuple(float(v) for v in r_s.split(","))
        assert pre > 0 and post > 0 and base[0] < base[1] and resp[0] < resp[1]
    except Exception:
        st.warning("Meal windows not understood; using 300, 600 and -100,-50 / 0,50.")
        pre, post, base, resp = 300.0, 600.0, (-100.0, -50.0), (0.0, 50.0)

    if view == "Event response & signal check":
        _signal_check_view(ed, by_name, events, ev_labels, roi, prepare_df, config, height_mult, clock_starts)
        return

    members, problems = [], []
    for _, row in ed.iterrows():
        r = by_name[row["recording"]]
        df = prepare_df(r["df"])
        if df is None or df.empty:
            problems.append(f"{row['recording']}: no data in the visual window")
            continue
        try:
            t, y, unit, y405 = _series(df, roi, kind)
        except Exception as ex:
            problems.append(f"{row['recording']}: {kind} not available ({ex})")
            continue
        cs = clock_starts.get(row["recording"])
        try:
            ctrl = fed_view._control_405(r["df"], roi)
            ctrl = ctrl if ctrl[0] is not None else None
        except Exception:
            ctrl = None
        an = row["animal"] if row["animal"] not in (None, "", "(none)") else None
        m = ga.make_member(row["recording"], an, ss["grp_groups"][row["recording"]], t, y, cs,
                           fed if animals else None, sessions,
                           (r.get("settings") or {}).get("fit_R2"), ctrl, mg / 1000.0)
        m["y405"] = y405
        m["dff_percent"] = bool(unit == "%" and str(kind).lower().startswith("df/f"))
        m["events"] = events.get(row["recording"], [])
        if ev_label:
            hits = [sec for sec, l in m["events"] if l == ev_label]
            m["event_t"] = min(hits) if hits else None
        members.append(m)
    for p in problems:
        st.markdown(f'<div class="pp-note warn">{p}</div>', unsafe_allow_html=True)
    if not members:
        return
    unit = _series(prepare_df(first["df"]), roi, kind)[2]
    norm_short = {"z-score (whole recording)": "z", "Robust z (median / MAD)": "robust z",
                  "z-score to a baseline period": "z vs baseline",
                  "Baseline-centred z (whole-recording SD)": "z vs baseline, whole SD", "Subtract baseline mean": f"Δ {unit}".strip(),
                  "% change from baseline mean": "% change", "As recorded": unit,
                  "Scale 0–1 (1st–99th percentile)": "0–1 scaled"}[norm]
    kname = "465 raw" if kind == fed_view.RAW_BOTH else kind.split(" (")[0]
    sig_label = f"{kname} ({norm_short})" if norm_short else kname
    centred = norm.startswith(("z", "Robust", "Subtract", "%", "Baseline-centred"))

    fed_members = list(members)
    if fed_only and animals and alignment.startswith(("Clock", "Time of day")):
        have = {m.get("fed_id") or m["animal"] for m in members}
        dflt = ed["group"].mode().iat[0] if not ed["group"].mode().empty else "All"
        for an in animals:
            if an in have:
                continue
            cov = fed.coverage_of(an, sessions)
            if len(cov):
                fed_members.append(ga.make_member(f"FED {an}", an, dflt, None, None, cov["start"].min(), fed,
                                                  sessions, None, None, mg / 1000.0))
    ref = ga.reference_clock(fed_members)
    st.session_state["grp_ref"] = ref
    _starts = [m["cs"] for m in members if m.get("cs") is not None]
    _REF_OFFSET[0] = (ref - min(_starts)).total_seconds() if (_starts and ref is not None) else 0.0
    _SAME_START[0] = bool(_starts) and len(_starts) == len(members) and \
        (max(_starts) - min(_starts)).total_seconds() <= 120
    bl_end, bl_resp = None, None
    st.session_state["grp_bl_end_used"] = None
    if bl_choose:
        ta, tb = st.session_state.get("grp_bl_a", ""), st.session_state.get("grp_bl_b", "")
        xa = _parse_axis(ta, alignment, ref) if ta else None
        xb = _parse_axis(tb, alignment, ref) if tb else None
        if (ta or tb) and (xa is None or xb is None):
            st.warning("The baseline times were not understood; use the units of the x axis (clock time with AM/PM, "
                       "or H:MM:SS).")
        if xa is not None and xb is not None and xb != xa:
            xa, xb = sorted((xa, xb))
            bl_end, base_min = xb, (xb - xa) / 60.0
            st.session_state["grp_bl_end_used"] = bl_end
            st.session_state["grp_bl_min_used"] = base_min
            ra, rb = st.session_state.get("grp_bl_ra", ""), st.session_state.get("grp_bl_rb", "")
            xra = _parse_axis(ra, alignment, ref) if ra else None
            xrb = _parse_axis(rb, alignment, ref) if rb else None
            bl_resp = tuple(sorted((xra, xrb))) if xra is not None and xrb is not None and xra != xrb else \
                (xb, xb + max(xb - xa, 60.0))
        else:
            st.info("Drag across the graph below over the stretch to use as the baseline (switch on **🎯 Select by "
                    "dragging** above the graph), or type it. Until then the whole-recording z-score is shown.")
    norm_shown = norm
    z_family = norm.startswith(("z", "Baseline-centred"))
    if bl_choose and (bl_end is None or bl_show == "Whole recording"):
        norm_shown = "z-score (whole recording)" if z_family else "As recorded"
    spans = []
    for m in members:
        off = ga.align_offset(m, alignment, ref)
        if off is not None:
            a, b = ga.window_of(m)
            spans += [a + off, b + off]
    _durs = [d_ for d_ in durations if d_ and d_ > 0]
    if norm_shown.startswith(("z-score (whole", "Robust z")) and _durs and (
            max(_durs) > 1.25 * min(_durs) or max(_durs) >= 6 * 3600):
        st.caption("⚠️ Whole-recording z divides by each recording's own SD, which over many hours includes the "
                   "day-night swing and any lasting change. "
                   + ("These recordings differ in length by more than 25 %, so their z units are not the same. "
                      if max(_durs) > 1.25 * min(_durs) else "")
                   + "A z of 1 therefore means something different in each recording, and a group difference in "
                   "SD shows up as a difference in the trace. For comparing groups, prefer **z-score to a baseline "
                   "period** or **% change from baseline mean** over the same stretch in every recording.")
    span = (max(spans) - min(spans)) if spans else 3600
    if view == "Fluctuation & ultradian rhythm":
        bin_s, sm_on, k, fed_mode, show_each, min_n = _default_bin(span), False, 1, "Pellets per bin", False, 1
    else:
        g1 = st.columns([1.3, 1.0, 1.0, 1.4, 1.3])
        dflt_bin = _default_bin(span)
        bin_s = g1[0].select_slider("Bin", BIN_OPTS, value=dflt_bin, format_func=_bin_label,
                                    key=f"grp_binsec_{dflt_bin:g}",
                                    help="Each recording is averaged in bins of this width before the group "
                                         "statistics; the default gives ~800 points across the graph.")
        rec_on, rec_w, why = sc.recommend_smoothing(max(durations) if durations else span)
        sm_on = g1[1].toggle("Sliding mean", value=rec_on, key=f"grp_sm_on_{int(rec_on)}",
                             help=sc.SMOOTHING_HELP)
        if max(durations or [span]) < 2 * 3600:
            sm_min = g1[2].number_input("Window (s)", 0.5, 7200.0, float(rec_w), 1.0, key=f"grp_sm_ws_{rec_w:g}",
                                        disabled=not sm_on, help="Recommended for this recording length: " + why) / 60.0
        else:
            sm_min = g1[2].number_input("Window (min)", 0.05, 240.0, float(round(rec_w / 60.0, 2)), 0.25,
                                        key=f"grp_sm_w_{rec_w:g}", disabled=not sm_on,
                                        help="Recommended for this recording length: " + why)
        fed_mode = g1[3].selectbox("Food shown as", ga.FED_MODES, key="grp_fedmode") \
            if animals and view == "Combined (group mean)" else "Pellets per bin"
        show_each = g1[4].checkbox("Show each animal faintly", True, key="grp_each") \
            if view in ("Combined (group mean)", "Meal-aligned (group)") else False
        min_n = 1
        if view == "Combined (group mean)" and len(members) >= 3:
            min_n = g1[4].number_input("Hide the mean where fewer animals have data than", 1, len(members),
                                       min(3, len(members)), 1, key="grp_min_n",
                                       help="Recordings of different lengths: at the end only one or two animals are "
                                            "left, and their 'mean' is not a group mean.")
        k = max(1, int(round(sm_min * 60.0 / bin_s))) if sm_on else 1
        if sm_on and k <= 1:
            st.caption(f"The sliding mean ({sm_min:g} min) is not longer than one bin ({_bin_label(bin_s)}), so it "
                       "changes nothing; use a smaller bin or a longer window.")
        notes = [ga.METHOD_NOTES.get(norm, ""), ga.METHOD_NOTES.get(stat, "")]
        if view == "Combined (group mean)" and animals:
            notes.append(ga.METHOD_NOTES.get(fed_mode, ""))
        th.explain("What these settings do",
                   f"**Sliding mean** ({'on' if sm_on else 'off'}). Recommended for these recordings: {why}\n\n"
                   + sc.SMOOTHING_HELP + "\n\n" + f"**{norm}.** {notes[0]}\n\n**{stat}.** {notes[1]}"
                   + (f"\n\n**{fed_mode}.** {notes[2]}" if len(notes) > 2 and notes[2] else ""))
    S = ga.signal_matrix(members, alignment, norm_shown, bin_s, k, base_min, ref, per_animal, baseline_end=bl_end)
    S_whole = None
    if bl_choose and bl_end is not None and bl_show == "Both on one graph":
        S_whole = ga.signal_matrix(members, alignment, "z-score (whole recording)" if z_family
                                   else "As recorded", bin_s, k, base_min, ref, per_animal)
    if S is None:
        st.warning("None of the selected recordings can be lined up this way (e.g. no pellets for "
                   "'Time since first pellet', or no event).")
        return
    S2 = None
    if kind == fed_view.RAW_BOTH:
        m405 = [dict(m, y=m["y405"]) for m in members if m.get("y405") is not None]
        S2 = ga.signal_matrix(m405, alignment, norm_shown, bin_s, k, base_min, ref, per_animal,
                              baseline_end=bl_end) if m405 else None
    if bl_end is not None and not np.isfinite(S["M"]).any():
        st.warning("No recording has data in the chosen baseline period, so nothing can be normalised to it. "
                   "Choose a baseline end inside the recordings.")
    if S["skipped"]:
        st.markdown(f'<div class="pp-note warn">Left out (cannot be aligned this way): '
                    f'{", ".join(S["skipped"])}</div>', unsafe_allow_html=True)
    lab = axis_labeler(alignment, ref, lights_on)
    x0, x1 = S["e0"], S["e0"] + S["n_bins"] * S["bin_s"]
    darks = dark_bands(alignment, x0, x1, ref, lights_on, lights_off) if shade else []
    h = height_mult
    clock_for_ruler = ref if alignment.startswith("Clock") else None
    rev = _row_events(S, members, alignment, ref)

    def retitle(fig):
        if ev_label:
            for ax in fig.layout:
                if ax.startswith("xaxis") and fig.layout[ax].title.text:
                    fig.layout[ax].title.text = fig.layout[ax].title.text.replace("'event'", f"'{ev_label}'")
        if bl_end is not None:
            for (x0_, x1_), fill in (((bl_end - base_min * 60.0, bl_end), "rgba(37,99,235,0.13)"),
                                     (bl_resp, "rgba(245,158,11,0.14)")):
                try:
                    fig.add_vrect(x0=x0_, x1=x1_, fillcolor=fill, line_width=0, layer="below", row="all", col=1)
                except Exception:
                    fig.add_vrect(x0=x0_, x1=x1_, fillcolor=fill, line_width=0, layer="below")
        return fig
    pick = "grp_bl_sel" if bl_choose else None

    if view == "Combined (group mean)":
        F = ga.fed_matrix(fed_members, alignment, bin_s, fed_mode, ref, per_animal=per_animal) \
            if animals else None
        fed_label = {"Pellets per bin": f"pellets / {_bin_label(bin_s)}", "Cumulative intake (g)": "cumulative g",
                     "Cumulative, % of own total": "% of own total", "Animals eating (%)": "% of animals eating",
                     "Eating rate (pellets/h, rolling)": "pellets / h"}[fed_mode]
        fig = combined_figure(S, F, stat, alignment, ref, lights_on if alignment.startswith("Time of day") else None,
                              darks, show_each, sig_label, fed_label, int(760 * h), S2=S2,
                              evs=[e for v in rev.values() for e in v], min_n=min_n)
        _x_hover(fig, lab)
        if S_whole is not None:
            _overlay_whole(fig, S_whole, stat, min_n)
        gt.chart_block(retitle(fig), key="grp_combined", max_points=max_points, clock_start=clock_for_ruler,
                       config=config, pick_key=pick, pick_default=bl_choose and bl_end is None)
        gh.show("group_combined", stat=stat, food=bool(F), whole=S_whole is not None, baseline=bl_end is not None)
        if S_whole is not None:
            _group_scale_note(S, S_whole)
        _downloads(S, F, stat, lab, "combined", S2)
        if bl_end is not None:
            _baseline_response_table(members, alignment, ref, bl_end, base_min, sig_label, stat, h, bl_resp)

    elif view == "Each recording":
        layout = st.radio("Layout", ["Stacked panels", "One graph"], horizontal=True, key="grp_layout")
        own_axis = S2 is not None and norm.startswith("As recorded")
        bars = st.checkbox("Pellets per bin behind each trace", True, key="grp_bars") \
            if layout == "Stacked panels" and animals and not own_axis else False
        Fc = ga.fed_matrix(members, alignment, bin_s, "Pellets per bin", ref, per_animal=per_animal) \
            if bars else None
        fig = each_figure(S, Fc, members, alignment, ref, lights_on if alignment.startswith("Time of day") else None,
                          darks, layout, sig_label, bars, h, S2=S2, row_events=rev, own_axis_405=own_axis)
        _x_hover(fig, lab)
        gt.chart_block(retitle(fig), key="grp_each_fig", max_points=max_points * 2, clock_start=clock_for_ruler,
                       config=config, pick_key=pick, pick_default=bl_choose and bl_end is None)
        if bl_end is not None:
            _baseline_response_table(members, alignment, ref, bl_end, base_min, sig_label, stat, h, bl_resp)
        gh.show("group_each")
        _downloads(S, None, stat, lab, "each", S2)

    elif view == "Heatmap":
        F = ga.fed_matrix(members, alignment, bin_s, "Pellets per bin", ref, per_animal=per_animal) \
            if animals else None
        _multi = len(set(S["groups"])) > 1
        _hc = st.columns([2.2, 1.6, 2.4])
        hm_sort = _hc[0].checkbox("Keep each group's rows together", True, key="grp_heat_sort", disabled=not _multi,
                                  help="Sorts the rows by group (for example all lactating mice, then all "
                                       "non-lactating). Untick to keep the order of the table above.")
        hm_bars = _hc[1].checkbox("Group colour bars", True, key="grp_heat_bars", disabled=not _multi,
                                  help="A colour bar at the left of every row shows its group, in the same "
                                       "colours the other group views use.")
        if not _multi:
            _hc[2].caption("Give the recordings two or more group labels (table above) to get group colour "
                           "bars and sorting.")
        fig = heatmap_figure(S, F, alignment, ref, lights_on if alignment.startswith("Time of day") else None,
                             sig_label, centred, h, row_events=rev, sort_groups=hm_sort, group_bars=hm_bars)
        if S2 is not None:
            th.explain("How to read this graph", "The heatmap shows the 465 channel; see *Each recording* for 405.")
        st.plotly_chart(retitle(fig), width="stretch", config=config, key="grp_heat")
        gh.show("group_heatmap")

    elif view == "Quantify groups (time windows)":
        _quantify_view(members, norm_shown, base_min, bl_end, alignment, ref, sig_label, h)

    elif view == "Average response ± SEM":
        _avg_response_view(members, norm_shown, base_min, bl_end, alignment, ref, gap, minp, ev_labels, stat,
                           sig_label, config, h)

    elif view == "Lights on/off transitions":
        _lights_view(members, stat, sig_label, config, h)

    elif view == "Daily rhythm (ZT, cosinor)":
        _rhythm_view(members, norm_shown, base_min, bl_end, alignment, ref, lights_on, stat, sig_label, config, h,
                     lights_off)

    elif view == "Fluctuation & ultradian rhythm":
        import fluct_view
        fluct_view.render(members, norm_shown, base_min, bl_end, alignment, ref, stat, sig_label, config, h)

    elif view == "Actogram (days, double-plotted)":
        _actogram_view(members, norm, base_min, bl_end, alignment, ref, bin_s, lights_on, lights_off, sig_label,
                       centred, config, h)

    elif view == "Meals: size & timing":
        _meals_view(fed_members if animals else members, alignment, ref, gap, minp, lights_on, lights_off, darks,
                    S, config, h)

    elif view == "Meal size vs response":
        _meal_size_view(members, norm, base_min, bl_end, alignment, ref, gap, minp, lights_on, lights_off,
                        sig_label, config, h)

    elif view == "Meal-aligned (group)":
        _aligned_view(members, norm, base_min, alignment, gap, minp, pre, post, base, resp, stat, show_each,
                      sig_label, config, h)

    else:
        tab, summ = ga.meal_table(fed_members if animals else members, gap, minp, lights_on, lights_off)
        if tab.empty or not animals:
            st.info("Load FED3 data to see feeding patterns.")
            return
        st.markdown("**Group mean ± SEM**")
        st.dataframe(summ, hide_index=True, width="stretch")
        st.markdown("**Each animal**")
        st.dataframe(tab.round(3), hide_index=True, width="stretch")
        th.explain("What these columns mean", f"Meals: pellets less than {gap:g} s apart, at least {minp} pellet(s). Satiety ratio: minutes "
                   "without eating after a meal per pellet in that meal. Hours logged excludes times the FED "
                   "was not recording. % pellets in dark uses the lights-off/on hours under More settings.")
        st.download_button("Download feeding pattern (CSV)", gt.csv_bytes(tab),
                           "feeding_pattern_per_animal.csv", "text/csv")


def _pair(text, default):
    try:
        a, b = (float(v) for v in str(text).replace("to", ",").split(","))
        return (a, b) if a < b else default
    except Exception:
        return default


def is_plexon(r):
    return (r.get("settings") or {}).get("input_type") == "plexon_csv"


def run_signal_check(recs, roi, event_times, signal=sc.SIGNALS[0], baseline=sc.BASELINE, response=sc.RESPONSE,
                     direction=sc.DIRECTIONS[0], prepare_df=None, bouts=None, plx_baseline=sc.PLX_BASELINE,
                     label="event"):
    """recs: [(name, animal, result)], event_times: {name: seconds}. -> list of (name, animal, assessment)."""
    out = []
    for name, animal, r in recs:
        if name not in event_times or event_times[name] is None:
            continue
        df = prepare_df(r["df"]) if prepare_df else r["df"]
        t, sig, iso, dff = _raw_for_check(df, roi)
        if sig is None:
            continue
        if is_plexon(r) and dff is not None:
            bb = list((bouts or {}).get(name) or [(float(event_times[name]), None)])
            shift = float(event_times[name]) - bb[0][0]
            bb = [(a_ + shift, (b_ + shift) if b_ is not None else None) for a_, b_ in bb]
            a = sc.assess_bouts(t, dff, bb, iso=iso, sig=sig, baseline=plx_baseline, direction=direction,
                                label=label)
            a["_t"], a["_sig"], a["_iso"], a["_dff"] = t, sig, iso, dff
            out.append((name, animal, a))
            continue
        a = sc.assess(t, sig, iso, float(event_times[name]), signal=signal, dff=dff, baseline=baseline,
                      response=response, direction=direction)
        a["_t"], a["_sig"], a["_iso"], a["_dff"] = t, sig, iso, dff
        out.append((name, animal, a))
    return out


def _trace_pct(a, which):
    """Event-aligned % change trace of one assessment: 'graded', '465' or '405'."""
    t, sig, iso, dff = a["_t"], a["_sig"], a["_iso"], a["_dff"]
    ev, base = a["event_s"], a["baseline"]
    if a.get("method") == "plexon":
        if which == "405" and iso is not None:
            x, y = sc.diff_trace(t, iso, ev, base)
            ys = sc._roll(t, iso, 2.0)
            nz = float(np.nanstd((iso - ys)[t > t[0] + 20])) or 1.0
            return x, y / nz
        x, y = sc.diff_trace(t, dff, ev, base)
        return x, y / (a.get("noise") or 1.0)
    if which == "465":
        return sc.pct_trace(t, sig, ev, base)
    if which == "405":
        return sc.pct_trace(t, iso, ev, base) if iso is not None else (t - ev, np.full_like(t, np.nan))
    if a["signal"].startswith("465 ÷ 405") and iso is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            return sc.pct_trace(t, sig / iso, ev, base)
    if a["signal"].startswith("dF/F") and dff is not None:
        return sc.diff_trace(t, dff, ev, base)
    return sc.pct_trace(t, sig, ev, base)


def _thin(x, y, dt=0.25):
    """Bin-average to dt for plotting (20 Hz x 13 recordings is a lot of points)."""
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return x, y
    x, y = x[ok], y[ok]
    idx = np.floor((x - x[0]) / dt).astype(int)
    s = np.bincount(idx, y)
    c = np.bincount(idx)
    k = c > 0
    return x[0] + (np.flatnonzero(k) + 0.5) * dt, s[k] / c[k]


def signal_check_figure(A, pre, post, layout, height_mult, smooth_s=1.0):
    base, resp = A[0][2]["baseline"], A[0][2]["response"]
    unit = "% change" if not A[0][2]["signal"].startswith("dF/F") else "Δ dF/F (% points)"
    if all(a.get("method") == "plexon" for _, _, a in A):
        unit = "change ÷ noise"
    sig_name = A[0][2]["signal"].split(" (")[0]
    if layout == "Grid: 465 and 405 for each":
        n = len(A)
        ncol = 3 if n > 4 else 2 if n > 1 else 1
        nrow = int(np.ceil(n / ncol))
        fig = make_subplots(rows=nrow, cols=ncol, shared_xaxes=True, shared_yaxes=True,
                            vertical_spacing=min(0.08, 0.5 / nrow), horizontal_spacing=0.04,
                            subplot_titles=[f"{an or nm} · {a['tier']} ({a['score']:.1f}× noise)"
                                            if a.get("method") == "plexon" and np.isfinite(a.get("score", np.nan))
                                            else f"{an or nm} · {a['tier']} ({a.get('change', np.nan):+.1f}%)"
                                            if np.isfinite(a.get("change", np.nan)) else f"{an or nm} · {a['tier']}"
                                            for nm, an, a in A])
        for i, (nm, _, a) in enumerate(A):
            r, cc = i // ncol + 1, i % ncol + 1
            for which, col, w in (("465", _SIG, 1.1), ("405", _UV, 1.0)):
                x, y = _trace_pct(a, which)
                k = (x >= -pre) & (x <= post)
                x, y = _thin(x[k], y[k], smooth_s)
                fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=col, width=w), name=which,
                                         legendgroup=which, showlegend=(i == 0),
                                         hovertemplate=f"{nm} {which}: %{{y:.1f}}%<extra></extra>"), row=r, col=cc)
            fig.add_vrect(x0=base[0], x1=base[1], fillcolor="rgba(100,116,139,0.10)", line_width=0, layer="below",
                          row=r, col=cc)
            fig.add_vrect(x0=resp[0], x1=resp[1], fillcolor="rgba(37,99,235,0.07)", line_width=0, layer="below",
                          row=r, col=cc)
            fig.add_vline(x=0, line=dict(color=_EV, width=1.1, dash="dash"), row=r, col=cc)
        fig.update_annotations(font=dict(size=11, color="#334155"))
        fig.update_xaxes(title_text="s from event", row=nrow)
        fig.update_yaxes(title_text=unit, col=1)
        return _style(fig, int((210 * nrow + 120) * height_mult))
    fig = go.Figure()
    if layout == "Group mean ± SEM":
        grid = None
        rows = []
        for nm, _, a in A:
            x, y = _trace_pct(a, "graded")
            g, v = sc.aligned(x, y, 0.0, pre, post, step=max(smooth_s, 0.5))
            rows.append(v)
            grid = g
        M = np.vstack(rows)
        c, lo, hi, n = ga.group_stat(M, "Mean ± SEM")
        _band_traces(fig, grid, c, lo, hi, n, _SIG, f"{sig_name}: mean ± SEM of {len(A)} recordings")
        rows2 = []
        for nm, _, a in A:
            x, y = _trace_pct(a, "405")
            rows2.append(sc.aligned(x, y, 0.0, pre, post, step=max(smooth_s, 0.5))[1])
        c2, lo2, hi2, n2 = ga.group_stat(np.vstack(rows2), "Mean ± SEM")
        _band_traces(fig, grid, c2, lo2, hi2, n2, _UV, "405: mean ± SEM")
    else:
        for nm, an, a in A:
            x, y = _trace_pct(a, "graded")
            k = (x >= -pre) & (x <= post)
            x, y = _thin(x[k], y[k], smooth_s)
            col = sc.TIER_COLOR.get(a["tier"], "#64748b")
            val = (f" ({a['score']:.1f}× noise)" if a.get("method") == "plexon" and np.isfinite(a.get("score", np.nan))
                   else f" ({a['change']:+.1f}%)" if np.isfinite(a.get("change", np.nan)) else "")
            fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=f"{an or nm} · {a['tier']}{val}",
                                     line=dict(color=col, width=1.3),
                                     hovertemplate=f"{an or nm} ({a['tier']}): %{{y:.1f}}<extra></extra>"))
    fig.add_vrect(x0=base[0], x1=base[1], fillcolor="rgba(100,116,139,0.10)", line_width=0, layer="below")
    fig.add_vrect(x0=resp[0], x1=resp[1], fillcolor="rgba(37,99,235,0.07)", line_width=0, layer="below")
    fig.add_vline(x=0, line=dict(color=_EV, width=1.2, dash="dash"))
    fig.add_hline(y=0, line=dict(color="#94a3b8", width=0.8, dash="dot"))
    for thr in (-10, 10):
        fig.add_hline(y=thr, line=dict(color="#cbd5e1", width=0.8, dash="dot"))
    fig.update_xaxes(title_text="Seconds from the event")
    fig.update_yaxes(title_text=f"{sig_name} ({unit})")
    fig = _style(fig, int(560 * height_mult))
    fig.update_layout(legend=dict(orientation="v", y=1, yanchor="top", x=1.01, xanchor="left"),
                      margin=dict(r=220))
    return fig


def _signal_check_view(ed, by_name, events, ev_labels, roi, prepare_df, config, height_mult, clock_starts):
    ss = st.session_state
    if not ev_labels:
        st.info("Add an event first (Events, above), e.g. 'Food in' at 1:00 in every recording. Each recording "
                "is then graded by how much its signal changes after the event.")
        return
    c = st.columns([1.2, 1.7, 1.5, 1.0, 1.0])
    label = c[0].selectbox("Event", ev_labels, key="sc_event")
    direction = c[1].selectbox("Expected change", sc.DIRECTIONS, index=2, key="sc_dir",
                               help="AgRP neurons fall when food appears; most other responses rise.")
    signal = c[2].selectbox("Signal graded", sc.SIGNALS, key="sc_signal",
                            help="465 ÷ 405 of the raw channels (default) cancels bleaching and light-path changes "
                                 "that hit both channels; '465 raw' is the plain % change of 465; dF/F uses the "
                                 "motion-corrected trace.")
    base = _pair(c[3].text_input("Baseline (s)", f"{sc.BASELINE[0]:g}, {sc.BASELINE[1]:g}", key="sc_base"),
                 sc.BASELINE)
    resp = _pair(c[4].text_input("Response (s)", f"{sc.RESPONSE[0]:g}, {sc.RESPONSE[1]:g}", key="sc_resp"),
                 sc.RESPONSE)

    recs = [(n, a, by_name[n]) for n, a in zip(ed["recording"], ed["animal"])]
    n_plx = sum(1 for _, _, r in recs if is_plexon(r))
    plx_base = sc.PLX_BASELINE
    bouts = {}
    if n_plx:
        pc_ = st.columns([1.2, 3.8])
        plx_base = _pair(pc_[0].text_input("Plexon: before each bout (s)",
                                           f"{sc.PLX_BASELINE[0]:g}, {sc.PLX_BASELINE[1]:g}", key="sc_plx_base"),
                         sc.PLX_BASELINE)
        pc_[1].caption(f"{n_plx} Plexon recording(s): graded on the rise of the motion-corrected dF/F during each "
                       f"'{label}' bout, divided by the recording's noise (see Method). The settings above apply "
                       "to the pyPhotometry recordings.")
        fe = ss.get("file_events") or {}
        for n, _, r in recs:
            if not is_plexon(r):
                continue
            from_file = [(float(e["start"]), e.get("end")) for e in fe.get(n, []) if str(e["label"]) == label]
            bouts[n] = from_file or [(s_, None) for s_, l in sorted(events.get(n, [])) if l == label]
    first_ev = {n: min((s_ for s_, l in events.get(n, []) if l == label), default=None) for n, _, _ in recs}
    with st.expander("Event time in each recording (edit if one animal got it at a different moment)",
                     expanded=False):
        tdf = pd.DataFrame({"recording": [n for n, _, _ in recs],
                            "event at (s into recording)": [first_ev[n] for n, _, _ in recs]})
        tdf["clock time"] = [gt.fmt12(pd.Timestamp(clock_starts[n]) + pd.Timedelta(seconds=v), 1, date=False)
                             if v is not None and clock_starts.get(n) is not None else ""
                             for n, v in zip(tdf["recording"], tdf["event at (s into recording)"])]
        key = f"sc_times_{abs(hash((label, tuple(first_ev.items())))) % 10 ** 8}"
        tdf = st.data_editor(tdf, key=key, hide_index=True, width="stretch",
                             disabled=["recording", "clock time"],
                             column_config={"event at (s into recording)": st.column_config.NumberColumn(
                                 format="%.1f", help="Seconds since that recording started")})
        st.caption("The first occurrence of the event is used. The response often starts a little later than the "
                   "event (the animal has to notice the food); the default response window starts 30 s after it.")
    times = {n: (float(v) if v is not None and np.isfinite(v) else None)
             for n, v in zip(tdf["recording"], tdf["event at (s into recording)"])}

    A = run_signal_check(recs, roi, times, signal, base, resp, direction, prepare_df, bouts=bouts,
                         plx_baseline=plx_base, label=label)
    if not A:
        st.warning("No recording has this event inside it.")
        return
    order = {n: i for i, n in enumerate(sc.TIER_NAMES + ["Not testable"])}
    A.sort(key=lambda x: (order.get(x[2]["tier"], 99), -(x[2].get("score") if np.isfinite(x[2].get("score", np.nan))
                                                         else -1e9)))
    tab = sc.table(A)
    ss["sc_last"] = {"event": label, "signal": signal, "direction": direction, "baseline": base, "response": resp,
                     "rows": tab.drop(columns=["notes"]).to_dict("records")}

    all_plx = all(a.get("method") == "plexon" for _, _, a in A)
    G = sc.group_summary([(n_, an_, dict(a, change=a.get("score"))) for n_, an_, a in A] if all_plx else A)
    chips = " ".join(f'<span style="display:inline-block;padding:2px 10px;margin:2px;border-radius:999px;'
                     f'background:{sc.TIER_COLOR[n]};color:white;font-size:0.85rem">{n}: {k}</span>'
                     for n, k in G["counts"].items() if k)
    good = sum(G["counts"][n] for n in ("Excellent", "Very good", "Good"))
    txt = f"<b>{label}</b>: {len(A)} recordings graded"
    if G.get("n", 0) >= 3:
        txt += (f" · mean rise ÷ noise {G['mean']:.1f} ± {G['sem']:.1f} SEM" if all_plx
                else f" · mean change {G['mean']:+.1f} % ± {G['sem']:.1f} SEM")
    st.markdown(f'<div class="pp-note">{chips}<br>{txt}</div>', unsafe_allow_html=True)
    stats_md = ""
    if G.get("n", 0) >= 3:
        stats_md = (f"\n\n#### This group\n\n{good} of {len(A)} recordings change by at least 10 %. Across "
                    f"recordings the change is {G['mean']:+.1f} % ± {G['sem']:.1f} SEM (median {G['median']:+.1f} %); "
                    f"one-sample t-test against no change p = {G['t_p']:.2g}"
                    + (f", Wilcoxon p = {G['wilcoxon_p']:.2g}" if np.isfinite(G.get("wilcoxon_p", np.nan)) else "")
                    + ". Each recording counts once.")
    if all_plx:
        stats_md = stats_md.replace("change by at least 10 %", "score Good or better").replace(" %", "")
    plx_md = sc.PLEXON_CRITERIA_MD.format(b0=plx_base[0], b1=plx_base[1], pw=sc.PLX_POINT_WINDOW,
                                          mb=sc.PLX_MIN_BOUT) if n_plx else ""
    th.explain("Method of classification · why signals look the way they do",
               (plx_md if all_plx else plx_md + "\n\n---\n\n**pyPhotometry recordings**\n\n" if n_plx else "")
               + ("" if all_plx else sc.CRITERIA_MD.format(b0=base[0], b1=base[1], r0=resp[0], r1=resp[1],
                                                           signal=signal)) + stats_md
               + f"\n\n**In the graph:** grey = before ({base[0]:+g} to {base[1]:+g} s), blue = after "
                 f"({resp[0]:+g} to {resp[1]:+g} s), dotted lines at ±10 %.")

    lay = st.radio("Graph", ["Overlay, coloured by grade", "Grid: 465 and 405 for each", "Group mean ± SEM"],
                   horizontal=True, key="sc_layout")
    g = st.columns([1, 1, 1])
    pre = g[0].number_input("Show before (s)", 5.0, 3600.0, float(max(60.0, -base[0] + 10)), 5.0, key="sc_pre")
    post = g[1].number_input("Show after (s)", 10.0, 7200.0, float(max(180.0, resp[1] + 30)), 10.0, key="sc_post")
    sm = g[2].number_input("Plot smoothing (s)", 0.05, 30.0, 1.0, 0.25, key="sc_sm",
                           help="Only for drawing; the grades use the full-resolution data.")
    fig = signal_check_figure(A, pre, post, lay, height_mult, sm)
    gt.chart_block(fig, key="sc_fig", max_points=60_000, clock_start=None, config=config, ruler=False)
    gh.show("group_signal_check")

    show = tab.copy()
    for col_ in ("change %", "deepest 10 s %", "465 %", "405 %", "noise %", "change ÷ noise", "time to half (s)",
                 "event at (s)", "405 follows 465 (r)"):
        show[col_] = pd.to_numeric(show[col_], errors="coerce").round(
            2 if "(r)" in col_ else 3 if col_ == "noise %" and all_plx else 1)
    show = show.dropna(axis=1, how="all")

    def colour(v):
        return f"background-color:{sc.TIER_COLOR.get(v, '#e2e8f0')};color:white;font-weight:600"
    try:
        sty = show.style.map(colour, subset=["grade"]).format(precision=1, na_rep="–")
        if "405 follows 465 (r)" in show.columns:
            sty = sty.format(precision=2, subset=["405 follows 465 (r)"], na_rep="–")
        if all_plx and "noise %" in show.columns:
            sty = sty.format(precision=3, subset=["noise %"], na_rep="–")
    except AttributeError:
        sty = show.style.applymap(colour, subset=["grade"]).format(precision=1, na_rep="–")
    st.dataframe(sty, hide_index=True, width="stretch",
                 column_config={"notes": st.column_config.TextColumn(width="large")})
    dl = st.columns(2)
    dl[0].download_button("Download grades (CSV)", gt.csv_bytes(tab), "signal_check_grades.csv",
                          "text/csv", key="sc_dl1")
    grid = None
    out = {}
    for nm, _, a in A:
        for which in ("graded", "465", "405"):
            x, y = _trace_pct(a, which)
            grid, v = sc.aligned(x, y, 0.0, pre, post, step=0.5)
            out[f"{nm} {which if which != 'graded' else signal.split(' (')[0]}"] = v
    tr = pd.DataFrame({"seconds_from_event": grid, **out})
    dl[1].download_button("Download event-aligned traces (CSV, 0.5 s)", gt.csv_bytes(tr),
                          "signal_check_traces.csv", "text/csv", key="sc_dl2")


def _downloads(S, F, stat, lab, tag, S2=None):
    out = pd.DataFrame({"x_seconds": S["x"], "time": [lab(v)[1] for v in S["x"]]})
    for i, a in enumerate(S["animals"]):
        out[f"signal {a} [{S['groups'][i]}]"] = S["M"][i]
    if S2 is not None and len(S2["x"]) == len(S["x"]):
        for i, a in enumerate(S2["animals"]):
            out[f"405 {a} [{S2['groups'][i]}]"] = S2["M"][i]
    for g in dict.fromkeys(S["groups"]):
        sel = [i for i, gg in enumerate(S["groups"]) if gg == g]
        c, lo, hi, n = ga.group_stat(S["M"][sel], stat)
        out[f"signal {g} centre"], out[f"signal {g} low"], out[f"signal {g} high"], out[f"signal {g} n"] = c, lo, hi, n
    if F is not None and len(F["x"]) == len(S["x"]):
        for i, a in enumerate(F["animals"]):
            out[f"food {a} [{F['groups'][i]}]"] = F["M"][i]
    st.download_button("Download the group data (CSV, one column per animal)", gt.csv_bytes(out),
                       f"group_{tag}.csv", "text/csv", key=f"dl_{tag}")


def _aligned_view(members, norm, base_min, alignment, gap, minp, pre, post, base, resp, stat, show_each,
                  sig_label, config, h):
    with_fed = [m for m in members if m["pellets"].size]
    if not with_fed:
        st.info("No recording has FED pellets matched to it. Set the animal for each recording above.")
        return
    R = []
    with st.spinner("Aligning to meals and testing against random times for every animal…"):
        for m in with_fed:
            mm = dict(m)
            bm = ga.baseline_mask(m, alignment, base_min, st.session_state.get("grp_bl_end_used"),
                                  st.session_state.get("grp_ref")) if "baseline" in norm.lower() else None
            mm["y"] = ga.normalise(m["t"], m["y"], norm, bm, dff_percent=bool(m.get("dff_percent")))
            R.append(ga.member_meal_response(mm, gap, minp, pre, post, base, resp, n_perm=1000))
    G = ga.group_meal_response(R, stat)
    if not G:
        st.info("No meals with a full window inside the recordings.")
        return
    fig = aligned_group_figure(G, R, base, resp, show_each, f"{sig_label}, baseline-subtracted", int(520 * h))
    gt.chart_block(fig, key="grp_aligned", max_points=40_000, clock_start=None, config=config, ruler=False)
    gh.show("group_meal_aligned")

    for g, v in G.items():
        chk = v["check"]
        cls = {"good": "ok", "uncertain": "warn"}.get(chk["level"], "")
        rs = "".join(f"<br>· {r}" for r in chk["reasons"])
        wil = (f"Wilcoxon p = {v['wilcoxon_p']:.3g}" if np.isfinite(v["wilcoxon_p"]) else "Wilcoxon n/a")
        floor = (f" (with {v['n_animals']} animals it cannot go below {v['wilcoxon_min_p']:.3g})"
                 if np.isfinite(v["wilcoxon_min_p"]) and v["n_animals"] <= 6 else "")
        st.markdown(
            f'<div class="pp-note {cls}">🧪 <b>{g}: {chk["label"]}</b><br>{chk["verdict"]}{rs}<br><br>'
            f'Across animals (n = {v["n_animals"]}): mean change {v["mean_delta"]:+.3g} ± {v["sem_delta"]:.2g} SEM; '
            f'one-sample t-test p = {v["t_p"]:.3g}; {wil}{floor}. '
            f'{v["n_sig_animals"]} of {v["n_animals"]} animals change significantly on their own'
            + (f', {v["n_sig_clean"]} of them with a flat 405 control. ' if v["n_sig_clean"] != v["n_sig_animals"]
               else '. ')
            + f'<span style="opacity:.75">Pooling all {v["pooled_meals"]} meals as if independent would give a mean of '
            f'{v["pooled_mean"]:+.3g}; that n is not the number of animals.</span></div>',
            unsafe_allow_html=True)

    gs = list(G)
    if len(gs) >= 2:
        comp = []
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                c = ga.compare_groups(R, gs[i], gs[j])
                if c:
                    comp.append({"comparison": f"{gs[j]} − {gs[i]}", "design": c["design"],
                                 "difference": round(c["diff"], 4), "t-test p": round(c["t_p"], 4),
                                 c["nonparam"] + " p": round(c["nonparam_p"], 4) if np.isfinite(c["nonparam_p"])
                                 else None})
        if comp:
            st.markdown("**Between groups** (animal-level)")
            st.dataframe(pd.DataFrame(comp), hide_index=True, width="stretch")

    tbl = pd.DataFrame([{
        "animal": r["animal"], "group": r["group"], "meals used": r["n_meals"],
        "mean change": round(r["mean_delta"], 4) if np.isfinite(r["mean_delta"]) else None,
        "p vs random times": round(r["p_vs_random"], 4) if np.isfinite(r["p_vs_random"]) else None,
        "405 change": round(r["control"]["effect"], 3) if r["control"]["effect"] is not None else None,
        "405 p": round(r["control"]["p"], 4) if r["control"]["p"] is not None else None,
        "data check": r["check"]["label"]} for r in R if r is not None])
    st.dataframe(tbl, hide_index=True, width="stretch")
    per_meal = []
    for r in R:
        if r is None:
            continue
        for tm, dlt in zip(r["meal_times"], r["deltas_all"]):
            per_meal.append({"animal": r["animal"], "group": r["group"], "recording": r["name"],
                             "meal_onset_sec_into_recording": round(float(tm), 2), "change": float(dlt)})
    st.download_button("Download per-meal changes (CSV, for a mixed model with animal as random effect)",
                       gt.csv_bytes(pd.DataFrame(per_meal)), "meal_changes_per_meal.csv", "text/csv")


def _fmt_axis(x, alignment, ref):
    """A time on the shared axis, written the way it is typed back."""
    if x is None:
        return ""
    if alignment.startswith("Clock") and ref is not None:
        return gt.fmt12(pd.Timestamp(ref) + pd.Timedelta(seconds=float(x)), decimals=0, date=False)
    if alignment.startswith("Time of day"):
        return gt.fmt_tod((float(x) / 3600.0) % 24)
    return gt.fmt_hms(float(x), 1)


def _parse_axis(text, alignment, ref):
    """Typed time -> seconds on the shared axis (None if not understood)."""
    if not text:
        return None
    if alignment.startswith("Clock") and ref is not None:
        import timeparse as tp
        if tp.looks_like_clock(text):
            return parse_clock_time(text, ref)
        return parse_recording_time(text)
    if alignment.startswith("Time of day"):
        h = gt.parse_tod(text)
        return None if h is None else h * 3600.0
    return parse_recording_time(text)


def _baseline_response_table(members, alignment, ref, end_x, base_min, sig_label, stat="Mean ± SEM", h=1.0,
                             resp=None):
    """Graph + table: every recording against the SAME baseline stretch on the shared axis; the peak / dip"""
    import baseline as bl
    with st.expander("Response against your baseline: graph, table and group comparison", expanded=True):
        c = st.columns([1, 1, 3])
        direction = c[0].selectbox("Look for", ["Larger change", "Peak (up)", "Dip (down)"], key="grp_bl_dir")
        smooth = c[1].number_input("Smooth (s)", 0.0, 600.0, 2.0, 0.5, key="grp_bl_sm")
        base_s = base_min * 60.0
        ra, rb = resp if resp is not None else (end_x, end_x + max(base_s, 60.0))
        resp_s = max(rb, end_x) - end_x
        rows, curves = [], []
        npts = 600
        grid_step = (base_s + max(resp_s, 1.0)) / npts
        for m in members:
            off = ga.align_offset(m, alignment, ref)
            if off is None or m["t"] is None:
                continue
            x = m["t"] + off
            r = bl.measure_response(x, m["y"], end_x - base_s, end_x, ra, rb,
                                    {"Larger change": "auto", "Peak (up)": "up", "Dip (down)": "down"}[direction],
                                    smooth)
            row = {"group": m["group"], "animal": m["animal"] or "", "recording": m["name"]}
            if r.get("ok"):
                row.update({"baseline mean": r["baseline_mean_pct"], "baseline SD": r["baseline_sd_pct"],
                            "peak z above baseline noise": r["peak_z_excess"],
                            "peak z (baseline only)": r["peak_z"],
                            "peak z (baseline + response)": r["peak_z_whole_window"],
                            "time to peak (s)": r["peak_time_s"],
                            "tau 63 % (s)": r["tau_s"] if r["tau_s"] is not None else np.nan,
                            "back within 1 SD (s)": r["return_s"] if r["return_s"] is not None else np.nan,
                            "mean z over response": r["mean_z"], "AUC (z·s)": r["auc_z"]})
                if m.get("dff_percent"):
                    row["peak, % change from baseline"] = r["peak_change_pct"]
                ys = bl.smooth_by_time(x, m["y"], smooth)
                zb = (ys - r["baseline_mean_pct"]) / r["baseline_sd_pct"]
                curves.append((m["name"], m["group"], ga.bin_mean(x - end_x, zb, -base_s, grid_step, npts)))
            else:
                row["note"] = r.get("message", "")
            rows.append(row)
        if not rows:
            st.info("No recording covers the baseline.")
            return
        if curves:
            tx = -base_s + (np.arange(npts) + 0.5) * grid_step
            unit = 60.0 if base_s + resp_s > 600 else 1.0
            fig = go.Figure()
            fig.add_vrect(x0=-base_s / unit, x1=0, fillcolor="rgba(37,99,235,0.13)", line_width=0, layer="below")
            fig.add_vrect(x0=(ra - end_x) / unit, x1=(rb - end_x) / unit, fillcolor="rgba(245,158,11,0.14)",
                          line_width=0, layer="below")
            fig.add_hrect(y0=-1, y1=1, fillcolor="rgba(100,116,139,0.10)", line_width=0, layer="below")
            groups = list(dict.fromkeys(g for _, g, _ in curves))
            for gi, g in enumerate(groups):
                col = PALETTE[gi % len(PALETTE)]
                M = np.vstack([v for _, gg, v in curves if gg == g])
                for nm, gg, v in curves:
                    if gg == g:
                        fig.add_trace(go.Scatter(x=tx / unit, y=v, mode="lines", name=nm, legendgroup=g,
                                                 line=dict(color=col, width=0.9), opacity=0.35, showlegend=False,
                                                 hovertemplate=f"{nm}: %{{y:.2f}}<extra></extra>"))
                gc, glo, ghi, _n = ga.group_stat(M, stat)
                okb = np.isfinite(glo) & np.isfinite(ghi)
                if okb.any():
                    fig.add_trace(go.Scatter(x=np.r_[tx[okb], tx[okb][::-1]] / unit,
                                             y=np.r_[ghi[okb], glo[okb][::-1]], fill="toself",
                                             fillcolor=_rgba(col, 0.2), line_width=0, hoverinfo="skip",
                                             showlegend=False, legendgroup=g))
                fig.add_trace(go.Scatter(x=tx / unit, y=gc, mode="lines", name=f"{g} ({stat}, n={M.shape[0]})",
                                         meta={"sm": float(unit)},
                                         line=dict(color=col, width=2.6), legendgroup=g))
            fig.add_vline(x=0, line=dict(color="#2563eb", width=1.4, dash="dot"))
            fig.update_layout(template="plotly_white", height=int(460 * h), margin=dict(l=60, r=20, t=40, b=50),
                              legend=dict(orientation="h", y=1.1, x=0), hovermode="x unified",
                              xaxis_title=f"{'minutes' if unit == 60 else 'seconds'} from the end of the baseline",
                              yaxis_title="z against the baseline")
            gt.plot(fig, "grp_bl_fig")
            gh.show("group_baseline_response")
        tab = pd.DataFrame(rows)
        st.dataframe(tab.round(3), width="stretch", hide_index=True)
        if "baseline SD" in tab and tab["group"].nunique() > 1:
            _sd = tab.groupby("group")["baseline SD"].median()
            if _sd.min() > 0 and _sd.max() / _sd.min() > 1.5:
                st.warning(f"The baseline SD differs between groups ({', '.join(f'{g}: {v:.3g}' for g, v in _sd.items())}"
                           f"; {_sd.max() / _sd.min():.1f}-fold). z against the baseline divides by this SD, so the "
                           "group with the quieter baseline gets larger z values for the same change. Compare the "
                           "groups on **peak, % change from baseline** as well; if the two disagree, the difference "
                           "is in the baseline noise, not the response.")
        st.caption("Set the baseline and response windows before looking at the response (from the protocol, or "
                   "from a separate pilot cohort). Windows dragged to fit what the graph shows will fit noise too "
                   "and make the test below too optimistic (Kriegeskorte et al. 2009).")
        num = [c_ for c_ in tab.columns if c_ not in ("recording", "animal", "group", "note")]
        summ = []
        for g, sub in tab.groupby("group", sort=False):
            r = {"group": g, "n": int(len(sub))}
            for c_ in num:
                v = pd.to_numeric(sub[c_], errors="coerce").to_numpy(float)
                v = v[np.isfinite(v)]
                r[c_] = (f"{v.mean():.3g} ± {v.std(ddof=1) / np.sqrt(v.size):.2g}" if v.size > 1 else
                         (f"{v[0]:.3g}" if v.size else ""))
            summ.append(r)
        st.markdown("**Group mean ± SEM**")
        st.dataframe(pd.DataFrame(summ).astype(str), width="stretch", hide_index=True)
        st.caption(f"Signal: {sig_label} before normalising. Baseline = your {base_min:g}-min stretch (blue); the "
                   "peak / dip is looked for in the response window (amber); times are from the start of the "
                   "response window. z = (signal − baseline mean) ÷ baseline SD of each recording; grey band = ±1 "
                   "SD. 'Baseline + response' is the same peak z-scored over both windows together, for comparison.")
        _group_compare_block(tab, "grp_bl_cmp", h)
        st.download_button("Download (CSV)", gt.csv_bytes(tab), "peak_vs_baseline_group.csv",
                           "text/csv", key="grp_bl_dl")


def _normalised(m, norm, base_min, bl_end, alignment, ref):
    bm = ga.baseline_mask(m, alignment, base_min, bl_end, ref) if "baseline" in norm.lower() else None
    return ga.normalise(m["t"], m["y"], norm, bm, dff_percent=bool(m.get("dff_percent")))


def _actogram_view(members, norm, base_min, bl_end, alignment, ref, bin_s, lights_on, lights_off, sig_label,
                   centred, config, h):
    import longitudinal as lg
    c = st.columns([1, 1, 2])
    abin = c[0].select_slider("Bin", [60, 120, 300, 600, 900, 1800, 3600], value=300 if bin_s <= 300 else 900,
                              format_func=_bin_label, key="grp_acto_bin",
                              help="Width of one coloured cell. 5-15 min suits day-long recordings.")
    ticks = c[1].checkbox("Pellet ticks", True, key="grp_acto_ticks")
    recs = [m for m in members if m["t"] is not None]
    if not recs:
        st.info("No recordings to show.")
        return
    no_clock = [m["name"] for m in recs if m["cs"] is None]
    if no_clock:
        st.caption(f"No clock time for {', '.join(no_clock)}: their rows are 24-h blocks from the start of the "
                   "recording, not calendar days.")
    darks = lg.dark_spans_48h(lights_on, lights_off)
    for m in recs:
        y = _normalised(m, norm, base_min, bl_end, alignment, ref)
        A = lg.actogram(m["t"], y, m["cs"], float(abin), m["pellets"] if ticks else None)
        if A is None:
            continue
        nd = len(A["day_labels"])
        fin = A["M"][np.isfinite(A["M"])]
        zmax = float(np.nanpercentile(np.abs(fin), 98)) if fin.size else 1.0
        _ax, _az = gt.heatmap_arrays(A["x"], A["M"], max_cols=0)
        fig = go.Figure(go.Heatmap(
            x=_ax, y=list(range(nd)), z=_az,
            colorscale="RdBu_r" if centred else "Viridis", zmid=0 if centred else None,
            zmin=-zmax if centred else None, zmax=zmax if centred else None,
            colorbar=dict(title=dict(text=sig_label, side="right"), thickness=12),
            hovertemplate="%{customdata}<br>%{z:.3g}<extra></extra>",
            customdata=[[f"{A['day_labels'][min(r + (1 if xx >= 24 else 0), nd - 1)]} "
                         f"{gt.fmt_tod(xx % 24)}" for xx in A["x"]] for r in range(nd)]))
        if ticks and A["ticks_x"].size:
            fig.add_trace(go.Scatter(x=A["ticks_x"], y=A["ticks_row"] - 0.32, mode="markers", name="pellet",
                                     marker=dict(symbol="line-ns", size=9, line=dict(color="#111827", width=1.6)),
                                     hoverinfo="skip", showlegend=False))
        for a, b in darks:
            fig.add_shape(type="rect", x0=a, x1=b, y0=1.0, y1=1.04, yref="paper", fillcolor="#111827",
                          line_width=0)
        fig.add_shape(type="rect", x0=0, x1=48, y0=1.0, y1=1.04, yref="paper", fillcolor="rgba(0,0,0,0)",
                      line=dict(color="#111827", width=0.6))
        fig.add_vline(x=24, line=dict(color="#475569", width=1))
        tv = list(range(0, 49, 6))
        fig.update_xaxes(range=[0, 48], tickvals=tv, ticktext=[gt.fmt_tod(v % 24).replace(":00 ", " ") for v in tv],
                         title_text="time of day (each row: that day, then the next)" if A["has_clock"]
                         else "hours (each row: that 24 h, then the next)")
        fig.update_yaxes(tickvals=list(range(nd)), ticktext=A["day_labels"], autorange="reversed")
        fig.update_layout(template="plotly_white", height=int((150 + 46 * nd) * h),
                          title=dict(text=f"{m['name']}" + (f" · {m['animal']}" if m["animal"] else ""),
                                     font=dict(size=14)),
                          margin=dict(l=90, r=30, t=60, b=60), font=dict(color="#111827"))
        st.plotly_chart(fig, width="stretch", config=config, key=f"grp_acto_{m['name']}")
    gh.show("group_actogram")
    th.explain("How to read the actogram",
               "Every row is one day, and it shows that day **and the next one** (0-48 h), so anything that "
               "crosses midnight stays in one piece; each day therefore appears twice, once on the right of a row "
               "and once on the left of the row below. Colour is the signal (" + sig_label + ") in "
               f"{_bin_label(abin)} bins; black ticks are pellets. The black bar on top marks the dark phase "
               "(More settings → lights on/off). Rhythms show up as vertical stripes; a shift in the stripes from "
               "day to day is a change in timing.")


def _meal_size_view(members, norm, base_min, bl_end, alignment, ref, gap, minp, lights_on, lights_off, sig_label,
                    config, h):
    import longitudinal as lg
    with_fed = [m for m in members if m["t"] is not None and m["pellets"].size]
    if not with_fed:
        st.info("No recording has FED pellets matched to it. Set the animal for each recording above.")
        return
    c = st.columns([1.2, 1.2, 1, 2])
    bw = c[0].text_input("Before the meal (s)", "-300, -30", key="grp_ms_base",
                         help="Window before the first pellet of the meal used as its baseline.")
    rw = c[1].text_input("After the meal starts (s)", "0, 600", key="grp_ms_resp",
                         help="Window after the first pellet over which the response is averaged.")
    xs = c[2].selectbox("Meal size as", ["pellets", "grams"], key="grp_ms_x")
    try:
        base = tuple(float(v) for v in bw.split(","))
        resp = tuple(float(v) for v in rw.split(","))
        assert len(base) == 2 and len(resp) == 2 and base[0] < base[1] and resp[0] < resp[1]
    except Exception:
        st.warning("Windows not understood; using -300, -30 and 0, 600.")
        base, resp = (-300.0, -30.0), (0.0, 600.0)
    parts = []
    for m in with_fed:
        mm = dict(m, y=_normalised(m, norm, base_min, bl_end, alignment, ref))
        parts.append(lg.meal_responses(mm, gap, minp, base, resp, lights_on, lights_off))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not df.empty:
        for c_ in ("response", "base", "after", "pellets", "grams", "hour_of_day", "onset_s", "duration_s"):
            df[c_] = pd.to_numeric(df[c_], errors="coerce")
        df = df[np.isfinite(df["response"].to_numpy(float))]
    if df.empty:
        st.info("No meal has both windows inside a recording. Shorten the windows or check the meal definition "
                "(More settings).")
        return
    groups = list(dict.fromkeys(df["group"].astype(str)))
    cm = st.columns([1.6, 1.3, 1.5, 1.6])
    mode = cm[0].radio("Colour by", ["Group", "Animal"], index=0 if len(groups) > 1 else 1, horizontal=True,
                       key="grp_ms_mode",
                       help="Group: one colour per group, with the group's line (mean of its animals' lines) and "
                            "its SEM band. Animal: one colour and one line per animal.")
    show_pts = cm[1].checkbox("Show every meal", value=True, key="grp_ms_pts",
                              help="Untick to see only the lines.")
    show_each = cm[2].checkbox("Each animal's line", value=mode == "Animal", key="grp_ms_each",
                               disabled=mode == "Animal")
    fig = go.Figure()
    animals = list(dict.fromkeys(df["animal"]))
    lines = {}
    for an in animals:
        sub = df[df["animal"] == an]
        if sub[xs].nunique() >= 2 and len(sub) >= 3:
            lines[an] = tuple(np.polyfit(sub[xs].to_numpy(float), sub["response"].to_numpy(float), 1))
    jit_w = 0.12 if xs == "pellets" else 0.002
    for i, an in enumerate(animals):
        sub = df[df["animal"] == an]
        g = str(sub["group"].iloc[0])
        col = PALETTE[(groups.index(g) if mode == "Group" else i) % len(PALETTE)]
        leg, lgrp = (f"{g}", g) if mode == "Group" else (f"{an}", an)
        if show_pts:
            for dark, sym, nm in ((True, "circle", "dark"), (False, "circle-open", "light"), (None, "diamond", "")):
                ss_ = sub[sub["dark"].isna()] if dark is None else sub[sub["dark"] == dark]
                if ss_.empty:
                    continue
                fig.add_trace(go.Scatter(
                    x=ss_[xs] + np.random.default_rng(i).uniform(-jit_w, jit_w, len(ss_)),
                    y=ss_["response"], mode="markers", name=leg + (f" ({nm})" if nm else ""), legendgroup=lgrp,
                    showlegend=mode == "Animal" or (an == next(a for a in animals
                                                             if str(df.loc[df["animal"] == a, "group"].iloc[0]) == g)),
                    opacity=0.55 if mode == "Group" else 1.0,
                    marker=dict(color=col, symbol=sym, size=7 if mode == "Group" else 8, line=dict(color=col, width=1.2)),
                    customdata=np.c_[ss_["pellets"], ss_["hour_of_day"].fillna(-1)],
                    hovertemplate=f"{an} · {g}<br>%{{customdata[0]}} pellets<br>response %{{y:.3g}}<extra></extra>"))
        if an in lines and (mode == "Animal" or show_each):
            k, b0 = lines[an]
            xx = np.array([sub[xs].min(), sub[xs].max()], float)
            fig.add_trace(go.Scatter(x=xx, y=k * xx + b0, mode="lines",
                                     line=dict(color=col, width=2 if mode == "Animal" else 1.2),
                                     opacity=1.0 if mode == "Animal" else 0.55, legendgroup=lgrp,
                                     showlegend=mode == "Animal" and not show_pts, name=leg,
                                     hovertemplate=f"{an}: slope {k:.3g} per {xs[:-1]}<extra></extra>"))
    if mode == "Group":
        for gi, g in enumerate(groups):
            col = PALETTE[gi % len(PALETTE)]
            gl = [lines[a] for a in animals if a in lines and str(df.loc[df["animal"] == a, "group"].iloc[0]) == g]
            sub = df[df["group"].astype(str) == g]
            if not gl:
                continue
            xx = np.linspace(float(sub[xs].min()), float(sub[xs].max()), 40)
            Y = np.array([k * xx + b0 for k, b0 in gl])
            mean = Y.mean(axis=0)
            nm = f"{g}: mean of {len(gl)} animal line{'s' if len(gl) != 1 else ''}"
            if len(gl) > 1:
                sem = Y.std(axis=0, ddof=1) / np.sqrt(len(gl))
                fig.add_trace(go.Scatter(x=np.r_[xx, xx[::-1]], y=np.r_[mean + sem, (mean - sem)[::-1]],
                                         fill="toself", fillcolor=_rgba(col, 0.18), line_width=0, hoverinfo="skip",
                                         showlegend=False, legendgroup=g))
            ks = np.array([k for k, _ in gl])
            fig.add_trace(go.Scatter(x=xx, y=mean, mode="lines", line=dict(color=col, width=3.6), name=nm,
                                     legendgroup=g, showlegend=True,
                                     hovertemplate=f"{g}: mean slope {ks.mean():.3g} per {xs[:-1]}"
                                                   f"<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="#94a3b8", width=1, dash="dot"))
    fig.update_layout(template="plotly_white", height=int(520 * h), margin=dict(l=70, r=20, t=40, b=60),
                      xaxis_title="meal size (" + xs + ")", yaxis_title=f"change in {sig_label}",
                      legend=dict(orientation="h", y=1.08, x=0), font=dict(color="#111827"))
    st.plotly_chart(fig, width="stretch", config=config, key="grp_mealsize")
    gh.show("group_meal_size")
    per, grp = lg.slope_stats(df)
    st.dataframe(per, width="stretch", hide_index=True)
    if not grp.empty:
        st.dataframe(grp, width="stretch", hide_index=True)
    if len(groups) > 1 and not per.empty:
        _group_compare_block(per, "grp_ms_cmp", h, default_metric="slope per pellet",
                             title="Compare the slopes (or mean response) between groups")
    th.explain("How to read this graph",
               f"Every point is one meal: its size (x) and how much the signal changed from before the meal "
               f"({base[0]:g} to {base[1]:g} s) to after it started ({resp[0]:g} to {resp[1]:g} s). Filled points: "
               "meals in the dark phase; open: light phase. Thin lines: least-squares fit per animal. In 'Colour by "
               "Group', the thick line is the mean of the group's animal lines (each animal counts once) and the "
               "band its SEM. The table gives "
               "each animal's Spearman ρ and slope, and the group's mean slope tested against 0 with every animal "
               "counted once (meals of one animal are not independent). Neurons that track the calories eaten, "
               "like AgRP neurons, give a slope that is clearly not 0 (Beutler et al. 2017; Su et al. 2017). "
               "Meals close together share windows, so with frequent meals use shorter windows.")
    st.download_button("Download every meal (CSV)", gt.csv_bytes(df), "meal_size_vs_response.csv",
                       "text/csv", key="grp_ms_dl")


def _meals_view(members, alignment, ref, gap, minp, lights_on, lights_off, darks, S, config, h):
    """Every meal on the time axis: size, duration, gap before it, satiety ratio; per-meal and per-animal tables."""
    ML = ga.meal_list(members, gap, minp, lights_on, lights_off)
    if ML.empty:
        st.info("No meals: load FED3 data and set the animal for each recording (or check the meal definition "
                "under More settings).")
        return
    animals = list(dict.fromkeys(ML["animal"].replace("", np.nan).fillna(ML["recording"])))
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Meal size (pellets); bar = meal duration",
                                        "Time since the previous meal ended (min)",
                                        "Satiety ratio (min without food after the meal, per pellet)"))
    by_name = {m["name"]: m for m in members}
    for i, an in enumerate(animals):
        sub = ML[(ML["animal"].replace("", np.nan).fillna(ML["recording"])) == an]
        col = PALETTE[i % len(PALETTE)]
        xs = []
        for _, rr in sub.iterrows():
            off = ga.align_offset(by_name[rr["recording"]], alignment, ref)
            xs.append(np.nan if off is None else rr["onset_s"] + off)
        xs = np.asarray(xs, float)
        when = [gt.fmt12(v, decimals=0) if pd.notna(v) else "" for v in sub["onset_clock"]]
        cd = np.c_[sub["meal"], sub["pellets"], sub["duration_min"].round(2), sub["gap_before_min"].round(1),
                   sub["satiety_ratio"].round(2), np.array(when, dtype=object)]
        hov = ("<b>" + str(an) + "</b> meal %{customdata[0]} · %{customdata[5]}<br>%{customdata[1]} pellets over "
               "%{customdata[2]} min<br>%{customdata[3]} min since the previous meal<br>satiety ratio "
               "%{customdata[4]} min/pellet<extra></extra>")
        fig.add_trace(go.Scatter(x=xs, y=sub["pellets"], mode="markers", name=str(an), legendgroup=str(an),
                                 marker=dict(color=col, size=7 + 2.2 * np.sqrt(sub["pellets"].to_numpy(float)),
                                             line=dict(color="white", width=0.8)),
                                 error_x=dict(type="data", symmetric=False,
                                              array=sub["duration_min"].to_numpy(float) * 60.0,
                                              arrayminus=np.zeros(len(sub)), color=col, thickness=2, width=0),
                                 customdata=cd, hovertemplate=hov), row=1, col=1)
        fig.add_trace(go.Scatter(x=xs, y=sub["gap_before_min"], mode="markers+lines", legendgroup=str(an),
                                 showlegend=False, line=dict(color=col, width=1), marker=dict(color=col, size=6),
                                 customdata=cd, hovertemplate=hov), row=2, col=1)
        fig.add_trace(go.Scatter(x=xs, y=sub["satiety_ratio"], mode="markers", legendgroup=str(an),
                                 showlegend=False, marker=dict(color=col, size=6, symbol="diamond"),
                                 customdata=cd, hovertemplate=hov), row=3, col=1)
    for r in (1, 2, 3):
        for a, b in darks:
            fig.add_vrect(x0=a, x1=b, fillcolor=_DARK, line_width=0, layer="below", row=r, col=1,
                          exclude_empty_subplots=False)
    _apply_axis(fig, S, alignment, ref, lights_on if alignment.startswith("Time of day") else None, rows=[1, 2, 3])
    fig.update_xaxes(title_text=axis_title(alignment), row=3, col=1)
    fig.update_yaxes(title_text="pellets", rangemode="tozero", row=1, col=1)
    fig.update_yaxes(title_text="min", rangemode="tozero", row=2, col=1)
    fig.update_yaxes(title_text="min / pellet", rangemode="tozero", row=3, col=1)
    fig.update_layout(template="plotly_white", height=int(820 * h), margin=dict(l=70, r=20, t=60, b=60),
                      legend=dict(orientation="h", y=1.06, x=0), font=dict(color="#111827"), dragmode="pan")
    st.plotly_chart(fig, width="stretch", config=config, key="grp_meals_fig")
    gh.show("group_meals")

    d = make_subplots(rows=1, cols=3, subplot_titles=("Meal size (pellets)", "Meal duration (min)",
                                                      "Inter-meal interval (min)"))
    for i, an in enumerate(animals):
        sub = ML[(ML["animal"].replace("", np.nan).fillna(ML["recording"])) == an]
        col = PALETTE[i % len(PALETTE)]
        for k, colname in enumerate(("pellets", "duration_min", "gap_before_min"), start=1):
            d.add_trace(go.Box(y=sub[colname], name=str(an), marker_color=col, boxpoints="all", jitter=0.4,
                               pointpos=0, showlegend=False, line=dict(width=1.4)), row=1, col=k)
    d.update_layout(template="plotly_white", height=int(360 * h), margin=dict(l=50, r=20, t=50, b=40),
                    font=dict(color="#111827"))
    st.plotly_chart(d, width="stretch", config=config, key="grp_meals_box")

    tab, summ = ga.meal_table(members, gap, minp, lights_on, lights_off)
    st.markdown("**Each animal**")
    st.dataframe(tab.round(3), hide_index=True, width="stretch")
    if not summ.empty:
        st.markdown("**Group mean ± SEM**")
        st.dataframe(summ.astype(str), hide_index=True, width="stretch")
    st.markdown("**Every meal**")
    show = ML.drop(columns=["onset_s", "offset_s"]).copy()
    show["onset_clock"] = [gt.fmt12(v, decimals=0) if pd.notna(v) else "" for v in show["onset_clock"]]
    show.insert(4, "onset (time on axis)", [_fmt_axis(x + (ga.align_offset(by_name[r], alignment, ref) or 0.0),
                                                     alignment, ref) for x, r in zip(ML["onset_s"], ML["recording"])])
    show["dark"] = show["dark"].map({True: "dark", False: "light"}).fillna("")
    show = show.rename(columns={"onset_clock": "onset (clock)", "hour_of_day": "hour of day",
                                "duration_min": "duration (min)", "pellets_per_min": "pellets / min in meal",
                                "gap_before_min": "min since previous meal", "interval_after_min": "min until next meal",
                                "satiety_ratio": "satiety ratio (min/pellet)"})
    st.dataframe(show.round(3), hide_index=True, width="stretch")
    th.explain("What these numbers mean",
               f"**Meal**: pellets less than {gap:g} s apart, at least {minp} pellet(s) (More settings → meal "
               "definition). **Duration**: first to last pellet of the meal. **Eating rate in the meal**: "
               "(pellets − 1) ÷ duration. **Time since the previous meal** (inter-meal interval): end of the "
               "previous meal to the start of this one. **Satiety ratio**: time from the end of this meal to the "
               "start of the next, per pellet eaten in it (a longer pause after a smaller meal = a stronger "
               "satiating effect per pellet). The last meal has no next meal, so no satiety ratio. Dark/light "
               "uses the lights-off/on hours under More settings. Only pellets inside each recording's window "
               "count (or inside the FED's logged time for FED-only animals).")
    c = st.columns(2)
    c[0].download_button("Download every meal (CSV)", gt.csv_bytes(ML), "meals_every_meal.csv",
                         "text/csv", key="grp_meals_dl")
    c[1].download_button("Download per animal (CSV)", gt.csv_bytes(tab), "meals_per_animal.csv",
                         "text/csv", key="grp_meals_dl2")


def _group_compare_block(tab, key, h=1.0, default_metric=None, title="Compare groups", allow_zero_test=False):
    """Pick a measure from `tab` (one row per recording: group, animal, recording, measures...) and"""
    num = [c for c in tab.columns if c not in ("group", "animal", "recording", "note", "label")
           and pd.to_numeric(tab[c], errors="coerce").notna().any()]
    if not num or tab.empty:
        return
    if "recording" not in tab.columns:
        tab = tab.assign(recording=tab["animal"].astype(str))
    st.markdown(f"**{title}**")
    c = st.columns([2, 1.2, 2])
    metric = c[0].selectbox("Measure", num, index=num.index(default_metric) if default_metric in num else 0,
                            key=f"{key}_metric")
    by_animal = c[1].radio("One value per", ["animal", "recording"], horizontal=True, key=f"{key}_unit",
                           help="Animal (recommended): recordings of the same animal are averaged first, so every "
                                "animal counts once. Recording: every recording counts once.") == "animal"
    d = ga.per_animal_values(tab, metric, by_animal)
    if d.empty:
        st.info("No values for this measure.")
        return
    extreme = ga.is_extreme_measure(metric) and not allow_zero_test
    summ, tests = ga.compare_groups_values(d, metric, vs_zero=not extreme)
    fig = go.Figure()
    groups = list(summ["group"])
    for i, g in enumerate(groups):
        col = PALETTE[i % len(PALETTE)]
        v = d.loc[d["group"] == g, metric].to_numpy(float)
        u = d.loc[d["group"] == g, "unit"].astype(str).to_numpy()
        row = summ[summ["group"] == g].iloc[0]
        fig.add_trace(go.Bar(x=[i], y=[row["mean"]], width=0.55,
                             marker=dict(color=_rgba(col, 0.25), line=dict(color=col, width=2)),
                             error_y=dict(type="data", array=[row["SEM"] if np.isfinite(row["SEM"]) else 0],
                                          color=col, thickness=2, width=10),
                             name=g, showlegend=False, hovertemplate=f"{g}: mean %{{y:.3g}}<extra></extra>"))
        jit = np.random.default_rng(i).uniform(-0.16, 0.16, v.size) if v.size > 1 else np.zeros(v.size)
        fig.add_trace(go.Scatter(x=i + jit, y=v, mode="markers", showlegend=False,
                                 marker=dict(color=col, size=10, line=dict(color="white", width=1)),
                                 customdata=u, hovertemplate="%{customdata}: %{y:.3g}<extra></extra>"))
    fig.update_xaxes(tickvals=list(range(len(groups))), ticktext=groups, range=[-0.6, len(groups) - 0.4])
    fig.add_hline(y=0, line=dict(color="#94a3b8", width=1))
    fig.update_layout(template="plotly_white", height=int(380 * h), margin=dict(l=70, r=20, t=30, b=50),
                      yaxis_title=metric, font=dict(color="#111827"), bargap=0.45)
    cc = st.columns([1.2, 1])
    cc[0].plotly_chart(fig, width="stretch", key=f"{key}_fig")
    gh.show("group_quantify", container=cc[0])
    with cc[1]:
        st.dataframe(summ.round(4), hide_index=True, width="stretch")
        if tests:
            st.dataframe(pd.DataFrame(tests).round(4), hide_index=True, width="stretch")
        elif extreme and len(groups) == 1:
            st.warning("A peak or dip is the largest value in a window, and the largest value of pure noise is "
                       "never 0 (about +2 baseline SDs for a typical window). Testing it against 0 is therefore "
                       "'significant' in every data set, so no test is shown. Use **peak z above baseline noise** "
                       "(the same peak minus the peak found in an equally long stretch of the baseline, about 0 "
                       "when nothing happened), **mean z over response**, or compare two groups.")
        else:
            st.caption("Not enough animals for a test (need at least 2 per group, or 3 in a single group).")
        if metric == "peak (ZT h)":
            import longitudinal as _lg
            rows_c = []
            for g in groups:
                cs_ = _lg.circular_stats(d.loc[d["group"] == g, metric].to_numpy(float))
                rows_c.append({"group": g, "circular mean (ZT h)": cs_["mean"], "concentration R": cs_["R"],
                               "Rayleigh p": cs_["p"]})
            st.dataframe(pd.DataFrame(rows_c).round(4), hide_index=True, width="stretch")
            if len(groups) == 2:
                ct = _lg.circular_two_sample(d.loc[d["group"] == groups[0], metric].to_numpy(float),
                                             d.loc[d["group"] == groups[1], metric].to_numpy(float))
                if np.isfinite(ct["p"]):
                    st.markdown(f"**Circular test** ({groups[1]} − {groups[0]}): difference "
                                f"{ct['difference_h']:+.2f} h, permutation p = {ct['p']:.3g}.")
            st.caption("Peak time is a clock time and wraps at ZT 24 = ZT 0, so use the circular mean and the "
                       "circular test above; the t-test in the table is wrong when peaks fall on both sides of "
                       "ZT 0. Rayleigh p < 0.05: the animals' peak times agree with each other.")
        n_tests = st.session_state.get("_n_compare", set())
        n_tests.add((key, metric))
        st.session_state["_n_compare"] = n_tests
        if len(n_tests) > 1:
            st.caption(f"You have looked at {len(n_tests)} measure and view combinations this session. Each p-value "
                       "is uncorrected for that. Decide the one primary measure and window before looking, and "
                       f"treat the others as exploratory, or require p < {0.05 / len(n_tests):.3g} "
                       f"(Bonferroni for {len(n_tests)} looks).")
        st.caption("Bars: mean ± SEM; dots: each " + ("animal" if by_animal else "recording") + ". Two groups: "
                   "Welch's t-test (does not assume equal variances) and Mann-Whitney U (no normality assumption). "
                   "Three or more: one-way ANOVA and Kruskal-Wallis, then pairwise Welch t-tests with Holm "
                   "correction. One group: tested against 0 (not offered for peaks and dips, "
                   "whose no-effect value is not 0). With few animals, report the dots, not just p.")


def _quantify_view(members, norm, base_min, bl_end, alignment, ref, sig_label, h):
    """Mean / AUC / peak of each recording's (normalised) signal in a window of the shared time axis,"""
    st.caption("Choose a window on the graph's time axis (the same moment for every recording, as lined up "
               "above). Optionally a second window: the measure is then window A minus window B, e.g. after food "
               "minus before food.")
    c = st.columns(5)
    a0 = c[0].text_input("Window A from", key="grp_win_a0", placeholder="1:00:00 or 3:00 PM")
    a1 = c[1].text_input("Window A to", key="grp_win_a1", placeholder="2:00:00 or 4:00 PM")
    b0 = c[2].text_input("Window B from (optional)", key="grp_win_b0", placeholder="0:00:00")
    b1 = c[3].text_input("Window B to (optional)", key="grp_win_b1", placeholder="1:00:00")
    stat_kind = c[4].selectbox("Measure", ["Mean", "Area (per hour)", "Maximum", "Minimum"], key="grp_win_kind",
                               help="Area per hour = mean × hours of data in the window, i.e. the area under the curve (exact "
                                    "when the window has no gaps; with gaps the missing time is not counted), so windows of "
                                    "different length compare fairly when you keep the length fixed.")
    A = (_parse_axis(a0, alignment, ref), _parse_axis(a1, alignment, ref))
    B = (_parse_axis(b0, alignment, ref), _parse_axis(b1, alignment, ref)) if (b0 or b1) else None
    if None in A:
        st.info("Type window A (in the units of the x axis: clock time with AM/PM when lined up by clock or time of "
                "day, otherwise H:MM:SS).")
        return
    if B is not None and None in B:
        st.warning("Window B not understood; it is ignored.")
        B = None

    def measure(x, y, w):
        lo, hi = sorted(w)
        k = (x >= lo) & (x <= hi) & np.isfinite(y)
        if k.sum() < 2:
            return np.nan, 0.0
        v = y[k]
        cover = float(x[k].max() - x[k].min()) / max(hi - lo, 1e-9)
        if stat_kind == "Mean":
            return float(v.mean()), cover
        if stat_kind == "Area (per hour)":
            return float(np.trapezoid(v, x[k]) / 3600.0) if hasattr(np, "trapezoid") else \
                float(np.trapz(v, x[k]) / 3600.0), cover
        return float(v.max() if stat_kind == "Maximum" else v.min()), cover

    rows = []
    for m in members:
        if m["t"] is None:
            continue
        off = ga.align_offset(m, alignment, ref)
        if off is None:
            continue
        y = _normalised(m, norm, base_min, bl_end, alignment, ref)
        x = m["t"] + off
        va, ca = measure(x, y, A)
        row = {"group": m["group"], "animal": m["animal"] or "", "recording": m["name"],
               f"A: {stat_kind.lower()}": va, "A covered (%)": 100 * ca}
        if B is not None:
            vb, cb = measure(x, y, B)
            row.update({f"B: {stat_kind.lower()}": vb, "B covered (%)": 100 * cb, "A − B": va - vb})
        rows.append(row)
    if not rows:
        st.info("No recording covers the window.")
        return
    tab = pd.DataFrame(rows)
    st.dataframe(tab.round(4), hide_index=True, width="stretch")
    if (tab["A covered (%)"] < 90).any():
        st.caption(":orange[Some recordings cover less than 90 % of window A (they started later or ended "
                   "earlier); their value is over the part they cover.]")
    _group_compare_block(tab, "grp_win_cmp", h, default_metric="A − B" if B is not None else f"A: {stat_kind.lower()}")
    st.caption(f"Signal: {sig_label}, normalised as chosen above ('{norm}').")
    st.download_button("Download (CSV)", gt.csv_bytes(tab), "group_windows.csv", "text/csv",
                       key="grp_win_dl")


HM_ORDERS = ["Animal, then time", "Animal, then biggest change first", "Animal, then biggest meal first",
             "Group only, biggest change first"]


def _pool_cols(Z, tax, max_cols=480):
    k = int(np.ceil(Z.shape[1] / max_cols))
    if k <= 1:
        return Z, tax
    n = Z.shape[1] // k * k
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(Z[:, :n].reshape(Z.shape[0], -1, k), axis=2), tax[:n].reshape(-1, k).mean(axis=1)


def event_heatmap_figure(E, tax, base, resp, unit, title, order, height_mult=1.0, groups=None, fmt=None):
    """Every event as one row, grouped by group then animal (or by group only), like the group heatmap.

    E: list of dicts with group, animal, onset (s), size (pellets or NaN), delta, trace (on `tax`)."""
    groups = groups or list(dict.fromkeys(e["group"] for e in E))
    rows = []
    for g in groups:
        eg = [e for e in E if e["group"] == g]
        if order.startswith("Group only"):
            rows.append((g, None, sorted(eg, key=lambda e: -np.nan_to_num(e["delta"], nan=-np.inf))))
            continue
        for an in dict.fromkeys(e["animal"] for e in eg):
            ea = [e for e in eg if e["animal"] == an]
            if "change" in order:
                ea.sort(key=lambda e: -np.nan_to_num(e["delta"], nan=-np.inf))
            elif "meal" in order:
                ea.sort(key=lambda e: (-np.nan_to_num(e["size"], nan=-1), e["onset"]))
            else:
                ea.sort(key=lambda e: e["onset"])
            rows.append((g, an, ea))
    ordered = [e for _, _, ea in rows for e in ea]
    Z = np.vstack([e["trace"] for e in ordered])
    Z, tx = _pool_cols(Z, np.asarray(tax, float))
    fin = Z[np.isfinite(Z)]
    lim = float(np.percentile(np.abs(fin), 98)) if fin.size else 1.0
    lim = lim if lim > 0 else 1.0
    n = len(ordered)
    span = float(tx[-1] - tx[0]) if tx.size > 1 else 1.0
    strip = 0.03 * span
    fig = go.Figure(go.Heatmap(z=Z, x=tx, y=np.arange(n), colorscale="RdBu_r", zmid=0, zmin=-lim, zmax=lim,
                               colorbar=dict(title=dict(text=unit, side="right"), thickness=14, len=0.8),
                               hovertemplate="%{x:.0f} s: %{z:.3g}<extra></extra>"))
    hov = []
    for i, e in enumerate(ordered):
        sz = f", {int(e['size'])} pellets" if np.isfinite(e.get("size", np.nan)) else ""
        hov.append(f"{e['animal']} · {e['group']}<br>event at {e.get('when') or (fmt or (lambda v: gt.fmt_hms(v, decimals=0)))(e['onset'])}{sz}<br>change "
                   f"{e['delta']:+.3g}")
    fig.add_trace(go.Scatter(x=np.full(n, tx[0] - strip / 2), y=np.arange(n), mode="markers",
                             marker=dict(size=4, color="rgba(0,0,0,0)"), hovertext=hov, hoverinfo="text",
                             showlegend=False))
    tickv, tickt, start = [], [], 0
    prev_g = None
    for g, an, ea in rows:
        if not ea:
            continue
        a, b = start - 0.5, start + len(ea) - 0.5
        col = PALETTE[groups.index(g) % len(PALETTE)]
        fig.add_shape(type="rect", x0=tx[0] - strip, x1=tx[0] - strip * 0.15, y0=a, y1=b, xref="x", yref="y",
                      fillcolor=col, line_width=0)
        if start > 0:
            new_group = g != prev_g
            fig.add_shape(type="line", x0=tx[0] - strip, x1=tx[-1], y0=a, y1=a, xref="x", yref="y",
                          line=dict(color="#111827" if new_group else "#64748b", width=1.6 if new_group else 0.6))
        tickv.append((a + b) / 2)
        n_an = len({e["animal"] for e in ea})
        tickt.append(f"{an} · {g} ({len(ea)})" if an is not None else f"{g} ({len(ea)} events, {n_an} animals)")
        start += len(ea)
        prev_g = g
    for x0, x1 in (base, resp):
        for xv in (x0, x1):
            fig.add_vline(x=xv, line=dict(color="#475569", width=0.8, dash="dot"))
    fig.add_vline(x=0, line=dict(color="#111827", width=1.3, dash="dash"))
    px = int(min(1300, max(340, 150 + 2.4 * n + 16 * len(rows))) * height_mult)
    fig.update_yaxes(tickvals=tickv, ticktext=tickt, autorange=False, showgrid=False, zeroline=False,
                     range=[n - 0.5, -0.5])
    fig.update_xaxes(range=[tx[0] - strip, tx[-1]], title_text="seconds from the event", showgrid=False)
    fig.update_layout(template="plotly_white", height=px, margin=dict(l=150, r=20, t=50, b=60),
                      title=dict(text=title, x=0.5, font=dict(size=14)), font=dict(color="#111827"),
                      hovermode="closest")
    return fig


def _event_heatmap_block(E, tax, base, resp, unit, kind, h, config, key, fmt=None):
    if not E:
        return
    st.markdown("##### Every event, one row each")
    orders = [o for o in HM_ORDERS if "meal" not in o or kind.startswith("Meal")]
    c = st.columns([1.6, 3])
    order = c[0].selectbox("Order the rows", orders, key=f"{key}_order")
    groups = list(dict.fromkeys(e["group"] for e in E))
    fig = event_heatmap_figure(E, tax, base, resp, unit, f"{len(E)} events, {len({e['animal'] for e in E})} "
                               f"animals", order, h, groups, fmt)
    gt.plot(fig, f"{key}_fig", config=config)
    th.explain("How to read this heatmap",
               "Each row is one event (one meal, pellet or marked event) and each column a moment around it "
               "(0 = the event). Colour is the same quantity the average above is made of: the signal minus its own "
               "mean just before the event, so red = higher than just before, blue = lower. Rows are grouped by "
               "group (coloured strip on the left, thick dark lines between groups) and by animal (thin lines), "
               "and the label gives the number of events. The average curve above is these rows averaged within "
               "each animal and then across animals, so an animal with many events does not dominate it. Hover "
               "the left edge of a row for the animal, the time of the event and its change.")


RESP_PRESETS = {
    "Meals (Douglass 2025): renormalise to 200 s before; −100…−50 s vs 0…50 s": ((-200.0, 0.0), (-100.0, -50.0),
                                                                                (0.0, 50.0), 300.0, 600.0),
    "Bouts / pellets (Douglass 2025): renormalise to 20 s before; −40…−20 s vs 0…20 s": ((-20.0, 0.0), (-40.0, -20.0),
                                                                                       (0.0, 20.0), 120.0, 120.0),
    "Pellet delivered (Neuron 2025): 3 min before vs 3 min after": ((-180.0, 0.0), (-180.0, 0.0), (0.0, 180.0),
                                                                     300.0, 300.0),
    "Custom": None,
}


def _avg_response_view(members, norm, base_min, bl_end, alignment, ref, gap, minp, ev_labels, stat, sig_label,
                       config, h):
    import longitudinal as lg
    c = st.columns([1.3, 2.6, 1.0])
    kind = c[0].selectbox("Line up on", lg.EVENT_KINDS, key="grp_ar_kind",
                          help="Meal start / end use the meal definition under More settings. Isolated pellets: "
                               "pellets with no other pellet in the seconds before them, so one pellet's baseline is "
                               "not the previous pellet's response.")
    preset = c[1].selectbox("Windows", list(RESP_PRESETS), key="grp_ar_preset")
    iso = c[2].number_input("Isolation (s)", 5.0, 3600.0, 45.0, 5.0, key="grp_ar_iso",
                            disabled=kind != "Isolated pellets")
    label = None
    if kind == "Marked event":
        if not ev_labels:
            st.info("No events are marked. Add them under Events above (e.g. 'Food in' at a time).")
            return
        label = st.selectbox("Event", ev_labels, key="grp_ar_label")
    if RESP_PRESETS[preset] is None:
        cc = st.columns(5)
        def _pair(col, lab, d, k):
            try:
                v = tuple(float(x) for x in col.text_input(lab, d, key=k).split(","))
                assert len(v) == 2 and v[0] < v[1]
                return v
            except Exception:
                col.caption(":red[use two numbers, e.g. -100, -50]")
                return tuple(float(x) for x in d.split(","))
        renorm = _pair(cc[0], "Renormalise to (s)", "-200, 0", "grp_ar_rn")
        base = _pair(cc[1], "Before (s)", "-100, -50", "grp_ar_b")
        resp = _pair(cc[2], "After (s)", "0, 50", "grp_ar_r")
        pre = cc[3].number_input("Show before (s)", 10.0, 7200.0, 300.0, 10.0, key="grp_ar_pre")
        post = cc[4].number_input("Show after (s)", 10.0, 7200.0, 600.0, 10.0, key="grp_ar_post")
        need_pre, need_post = -min(renorm[0], base[0], resp[0]) + 10, max(resp[1], base[1], renorm[1]) + 10
        if need_pre > pre or need_post > post:
            st.caption(f"The graph is widened to {max(pre, need_pre):g} s before and {max(post, need_post):g} s "
                       "after so that every window fits inside it.")
        pre, post = max(pre, need_pre), max(post, need_post)
    else:
        renorm, base, resp, pre, post = RESP_PRESETS[preset]
        pre = max(pre, -min(renorm[0], base[0]) + 10)
        post = max(post, resp[1] + 10)
    R, EV = [], []
    # One time step for every recording: recordings exported at different rates (e.g. 2 Hz and 1 Hz) otherwise give
    # traces of different lengths that cannot be averaged together.
    steps = [float(np.median(np.diff(m["t"]))) for m in members if m["t"] is not None and len(m["t"]) > 1]
    dt = max(max(steps, default=0.0), (pre + post) / 1500.0)
    for m in members:
        if m["t"] is None:
            continue
        on = lg.event_onsets(m, kind, gap, minp, iso, label)
        if not on.size:
            continue
        a, b = ga.window_of(m)
        on = on[(on >= a) & (on <= b)]
        y = _normalised(m, norm, base_min, bl_end, alignment, ref)
        r = lg.event_response(m["t"], y, on, pre, post, renorm, base, resp, dt=dt)
        if r["n"]:
            sizes = {}
            if kind in ("Meal start", "Meal end"):
                ml = fed3.find_meals(np.sort(np.asarray(m["pellets"], float)), gap, minp)
                if len(ml):
                    col_ = "onset" if kind == "Meal start" else "offset"
                    sizes = dict(zip(np.round(ml[col_].to_numpy(float), 6), ml["n_pellets"].to_numpy(float)))
            elif kind in ("Every pellet", "Isolated pellets"):
                sizes = {round(float(x), 6): 1.0 for x in r["kept"]}
            for i_ev, t_ev in enumerate(np.asarray(r["kept"], float)):
                EV.append({"group": m["group"], "animal": m["animal"] or m["name"], "onset": float(t_ev),
                           "size": sizes.get(round(float(t_ev), 6), np.nan), "delta": float(r["deltas"][i_ev]),
                           "trace": r["mat"][i_ev]})
            R.append(dict(r, name=m["name"], animal=m["animal"] or m["name"], group=m["group"]))
    if not R:
        st.info("No events with a full window inside the recordings (check the FED3 animal for each recording, or "
                "shorten the windows).")
        return
    by_an = {}
    for r in R:
        by_an.setdefault((r["group"], r["animal"]), []).append(r)
    tax = R[0]["tax"]
    groups = list(dict.fromkeys(g for g, _ in by_an))
    fig = make_subplots(rows=1, cols=2, column_widths=[0.66, 0.34], horizontal_spacing=0.1,
                        subplot_titles=(f"Average around '{kind.lower()}' ({stat})",
                                        "Before vs after, each animal"))
    fig.add_vrect(x0=base[0], x1=base[1], fillcolor="rgba(100,116,139,0.15)", line_width=0, layer="below",
                  row=1, col=1)
    fig.add_vrect(x0=resp[0], x1=resp[1], fillcolor="rgba(37,99,235,0.12)", line_width=0, layer="below",
                  row=1, col=1)
    rows = []
    for gi, g in enumerate(groups):
        col = PALETTE[gi % len(PALETTE)]
        curves, pres, posts = [], [], []
        for (gg, an), lst in by_an.items():
            if gg != g:
                continue
            w = np.array([r["n"] for r in lst], float)
            cur = np.nansum([r["curve"] * r["n"] for r in lst], axis=0) / w.sum()
            pr = float(np.nansum([r["pre"] * r["n"] for r in lst]) / w.sum())
            po = float(np.nansum([r["post"] * r["n"] for r in lst]) / w.sum())
            curves.append(cur)
            pres.append(pr)
            posts.append(po)
            rows.append({"group": g, "animal": an, "recording": ", ".join(r["name"] for r in lst),
                         "events": int(w.sum()), "before (mean)": pr, "after (mean)": po, "change (after − before)":
                         po - pr})
            fig.add_trace(go.Scatter(x=[0, 1], y=[pr, po], mode="lines+markers", line=dict(color=col, width=1.2),
                                     marker=dict(size=7), opacity=0.7, showlegend=False, legendgroup=g,
                                     hovertemplate=f"{an}: %{{y:.3g}}<extra></extra>"), row=1, col=2)
        M = np.vstack(curves)
        gc, glo, ghi, n = ga.group_stat(M, stat)
        okb = np.isfinite(glo) & np.isfinite(ghi)
        if okb.any() and M.shape[0] > 1:
            fig.add_trace(go.Scatter(x=np.r_[tax[okb], tax[okb][::-1]], y=np.r_[ghi[okb], glo[okb][::-1]],
                                     fill="toself", fillcolor=_rgba(col, 0.22), line_width=0, hoverinfo="skip",
                                     showlegend=False, legendgroup=g), row=1, col=1)
        fig.add_trace(go.Scatter(x=tax, y=gc, mode="lines", line=dict(color=col, width=2.4), legendgroup=g,
                                 meta={"sm": 1.0},
                                 name=f"{g} (n = {M.shape[0]} animals)"), row=1, col=1)
        mp, mq = np.mean(pres), np.mean(posts)
        sp = np.std(pres, ddof=1) / np.sqrt(len(pres)) if len(pres) > 1 else 0
        sq = np.std(posts, ddof=1) / np.sqrt(len(posts)) if len(posts) > 1 else 0
        fig.add_trace(go.Scatter(x=[0, 1], y=[mp, mq], mode="lines+markers", showlegend=False, legendgroup=g,
                                 line=dict(color=col, width=3.5), marker=dict(size=12, symbol="square"),
                                 error_y=dict(type="data", array=[sp, sq], color=col, thickness=2, width=8)),
                      row=1, col=2)
    fig.add_vline(x=0, line=dict(color="#111827", width=1.2, dash="dot"), row=1, col=1)
    fig.add_hline(y=0, line=dict(color="#94a3b8", width=1), row=1, col=1)
    fig.update_xaxes(title_text=f"seconds from {kind.lower()}", row=1, col=1)
    fig.update_xaxes(tickvals=[0, 1], ticktext=[f"before<br>{base[0]:g}…{base[1]:g} s",
                                                f"after<br>{resp[0]:g}…{resp[1]:g} s"], range=[-0.35, 1.35],
                     row=1, col=2)
    fig.update_yaxes(title_text=f"{sig_label}, minus the {abs(renorm[0]):g} s before", row=1, col=1)
    fig.update_layout(template="plotly_white", height=int(470 * h), margin=dict(l=70, r=20, t=60, b=70),
                      legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0), hovermode="closest",
                      font=dict(color="#111827"))
    fig.update_annotations(font=dict(size=13))
    gt.plot(fig, "grp_ar_fig", config=config)
    gh.show("group_avg_response", stat=stat)
    tab = pd.DataFrame(rows)
    from scipy import stats as ss
    lines = []
    for g in groups:
        sub = tab[tab["group"] == g]
        d = sub["change (after − before)"].to_numpy(float)
        txt = f"**{g}**: change {np.mean(d):+.3g} ± {np.std(d, ddof=1) / np.sqrt(d.size):.2g} (mean ± SEM, " \
              f"n = {d.size} animals)" if d.size > 1 else f"**{g}**: change {d[0]:+.3g} (1 animal)"
        if d.size >= 3:
            txt += f"; paired t-test before vs after p = {ss.ttest_rel(sub['after (mean)'], sub['before (mean)']).pvalue:.3g}"
            if np.any(d != 0):
                txt += f", Wilcoxon p = {ss.wilcoxon(d).pvalue:.3g}"
        lines.append(txt)
    st.markdown("  \n".join(lines))
    _event_heatmap_block(EV, tax, base, resp, f"{sig_label}<br>minus before", kind, h, config, "grp_ar_hm",
                         fmt=lambda v: _fmt_axis(v, alignment, ref))
    st.dataframe(tab.round(4), hide_index=True, width="stretch")
    if len(groups) > 1:
        _group_compare_block(tab, "grp_ar_cmp", h, default_metric="change (after − before)",
                             title="Compare the change between groups")
    th.explain("How to read this graph (simple)",
               "**Left:** what the signal does, on average, around the moment you lined up on (0 = the meal, pellet "
               "or event). Each animal's events are averaged first, then the animals; the line is the group mean and "
               "the band its spread (SEM: how sure we are of the mean). The curve starts near 0 because every event is "
               "shifted so the seconds just before it are 0. A curve that goes **down** after 0 means the signal "
               "**drops** at that moment; **up** means it rises.\n\n"
               "**Right:** for each animal, the average level in the grey window (before) and in the blue window "
               "(after), joined by a line; the thick line is the group mean ± SEM. If almost every line slopes the "
               "same way, the change is consistent across animals.")
    th.explain("How to read this graph (detail)",
               f"Method of Douglass et al. 2025 (Cell Metabolism 37:708): every event trace is renormalised by "
               f"subtracting its own mean over {renorm[0]:g}…{renorm[1]:g} s, so slow drifts between events do not "
               f"matter. The **change** of an event is mean({resp[0]:g}…{resp[1]:g} s) − mean({base[0]:g}…"
               f"{base[1]:g} s). Each animal's events are averaged, so every animal counts once (n = animals, not "
               f"events); the group trace is {stat}. Before vs after is tested with a paired t-test and Wilcoxon "
               "signed-rank across animals; between groups with Welch's t / Mann-Whitney (2 groups) or ANOVA / "
               "Kruskal-Wallis. The pre-event window starts before 0 on purpose: AgRP activity falls 10-60 s "
               "*before* eating starts (sensory cue), so a window right before 0 would already contain part of the "
               "response. Units: the signal chosen above, normalised as chosen above ('" + norm + "').")
    st.download_button("Download per-animal values (CSV)", gt.csv_bytes(tab),
                       "average_response_per_animal.csv", "text/csv", key="grp_ar_dl")


def _lights_view(members, stat, sig_label, config, h):
    import baseline as bl
    c = st.columns([1.3, 0.9, 0.9, 0.9, 1.3])
    which = c[0].radio("Transition", ["Lights off", "Lights on"], horizontal=True, key="grp_lt")
    pre = c[1].number_input("Baseline: min before", 1.0, 720.0, 30.0, 5.0, key="grp_lt_pre")
    post = c[2].number_input("Show: min after", 1.0, 720.0, 120.0, 10.0, key="grp_lt_post")
    win = c[3].number_input("Measure: first … min", 1.0, 720.0, 60.0, 5.0, key="grp_lt_win")
    unit = c[4].radio("As", ["% change", "z (baseline SD)"], horizontal=True, key="grp_lt_unit",
                      help="% change needs dF/F as the signal (it is the change of the corrected fluorescence "
                           "from the baseline level). For other signals use z.")
    hour = gt.LIGHTS_OFF_H if which == "Lights off" else gt.LIGHTS_ON_H
    use_z = unit.startswith("z")
    rows, by_an, grid = [], {}, None
    for m in members:
        if m["t"] is None or m["cs"] is None:
            continue
        if not use_z and not m.get("dff_percent"):
            continue
        tr = bl.light_transitions(m["cs"], float(np.nanmin(m["t"])), float(np.nanmax(m["t"])), hour)
        R = bl.transition_responses(m["t"], m["y"], tr, pre * 60, post * 60, win * 60, "z" if use_z else "pct",
                                    smooth_s=60.0, n_grid=600)
        if not R["rows"]:
            continue
        grid = R["x_min"]
        an = m["animal"] or m["name"]
        by_an.setdefault((m["group"], an), []).append(np.vstack(R["curves"]))
        ch = [r[f"change, first {win * 60 / 60:g} min"] for r in R["rows"]]
        rows.append({"group": m["group"], "animal": an, "recording": m["name"], "transitions": len(R["rows"]),
                     f"change, first {win:g} min": float(np.nanmean(ch))})
    if not rows:
        st.info(f"No recording has a {which.lower()} ({gt.fmt_tod(hour)}) with {pre:g} min of data before it"
                + ("" if use_z else " and dF/F as the signal (choose dF/F above, or show z)") + ". Lights times are "
                "set in the sidebar (Graph display).")
        return
    fig = go.Figure()
    fig.add_vrect(x0=-pre, x1=0, fillcolor="rgba(37,99,235,0.12)", line_width=0, layer="below")
    fig.add_vrect(x0=0, x1=win, fillcolor="rgba(245,158,11,0.13)", line_width=0, layer="below")
    groups = list(dict.fromkeys(g for g, _ in by_an))
    for gi, g in enumerate(groups):
        col = PALETTE[gi % len(PALETTE)]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            M = np.vstack([np.nanmean(np.vstack(v), axis=0) for (gg, _), v in by_an.items() if gg == g])
        gc, glo, ghi, _n = ga.group_stat(M, stat)
        okb = np.isfinite(glo) & np.isfinite(ghi)
        if okb.any() and M.shape[0] > 1:
            fig.add_trace(go.Scatter(x=np.r_[grid[okb], grid[okb][::-1]], y=np.r_[ghi[okb], glo[okb][::-1]],
                                     fill="toself", fillcolor=_rgba(col, 0.22), line_width=0, hoverinfo="skip",
                                     showlegend=False))
        fig.add_trace(go.Scatter(x=grid, y=gc, mode="lines", line=dict(color=col, width=2.4), meta={"sm": 60.0},
                                 name=f"{g} (n = {M.shape[0]} animals)"))
    fig.add_vline(x=0, line=dict(color="#111827", width=1.3, dash="dot"))
    fig.update_layout(template="plotly_white", height=int(440 * h), margin=dict(l=70, r=20, t=40, b=60),
                      xaxis_title=f"minutes from {which.lower()} ({gt.fmt_tod(hour)})",
                      yaxis_title="z (baseline SD)" if use_z else "% change from the baseline",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0), font=dict(color="#111827"))
    gt.plot(fig, "grp_lt_fig", config=config)
    gh.show("group_lights", stat=stat)
    tab = pd.DataFrame(rows)
    st.dataframe(tab.round(4), hide_index=True, width="stretch")
    _group_compare_block(tab, "grp_lt_cmp", h, default_metric=f"change, first {win:g} min")
    th.explain("How this is calculated",
               f"Every {which.lower()} in every recording is cut from {pre:g} min before to {post:g} min after and "
               f"normalised to its own {pre:g} min before (blue). An animal's days are averaged first, then the "
               f"animals ({stat}). Change = mean over the first {win:g} min after the lights change (amber) minus "
               "the baseline (0). Light changes come from the sidebar (Graph display).")


def _rhythm_view(members, norm, base_min, bl_end, alignment, ref, lights_on, stat, sig_label, config, h,
                 lights_off=None):
    import longitudinal as lg
    lon = lights_on if lights_on is not None else gt.LIGHTS_ON_H
    rows, prof = [], {}
    for m in members:
        if m["t"] is None or m["cs"] is None:
            continue
        y = _normalised(m, norm, base_min, bl_end, alignment, ref)
        means, counts = lg.hourly_profile(m["t"], y, m["cs"], lon)
        hours_cov = int((counts > 0).sum())
        cz = lg.cosinor_series(*lg.hourly_series(m["t"], y, m["cs"], lon))
        an = m["animal"] or m["name"]
        prof.setdefault((m["group"], an), []).append(means)
        row = {"group": m["group"], "animal": an, "recording": m["name"], "hours of the cycle covered":
               hours_cov, "days recorded": cz["cycles"], "mesor": cz["mesor"], "amplitude": cz["amplitude"],
               "peak (ZT h)": cz["acrophase"], "R²": cz["r2"], "rhythm p": cz["p"],
               "drift per day": cz["trend_per_day"]}
        if m.get("control") is not None:
            ct_, cu_ = m["control"]
            c5 = lg.cosinor_series(*lg.hourly_series(ct_, cu_, m["cs"], lon))
            row["405 amplitude"], row["405 rhythm p"] = c5["amplitude"], c5["p"]
        rows.append(row)
    if not rows:
        st.info("Needs recordings with clock time.")
        return
    tab = pd.DataFrame(rows)
    if (tab["days recorded"] < 2).any():
        st.info("**Rhythm p is blank for recordings shorter than 2 days.** One day cannot separate a daily rhythm "
                "from slow drift or leftover bleaching: any slow drift fits one cycle of a 24-h cosine (random "
                "drift with no rhythm gave p < 0.05 in over 80 % of simulated 24-h recordings). For single-day "
                "recordings, the evidence for a rhythm is that the animals' peak times agree: use **Compare "
                "groups** on **peak (ZT h)** (Rayleigh test), and check that the 405 control shows no rhythm.")
    if (tab["hours of the cycle covered"] < 24).any():
        st.warning("Some recordings do not cover all 24 hours of the cycle; their missing hours are blank, and a "
                   "cosinor fitted to part of a day is unreliable (judge it from the graph, not the numbers).")
    fig = go.Figure()
    zt = np.arange(24) + 0.5
    dark_from = ((lights_off if lights_off is not None else gt.LIGHTS_OFF_H) - lon) % 24
    fig.add_vrect(x0=dark_from, x1=24, fillcolor="rgba(17,24,39,0.08)", line_width=0, layer="below")
    groups = list(dict.fromkeys(g for g, _ in prof))
    for gi, g in enumerate(groups):
        col = PALETTE[gi % len(PALETTE)]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            M = np.vstack([np.nanmean(np.vstack(v), axis=0) for (gg, _), v in prof.items() if gg == g])
        gc, glo, ghi, _n = ga.group_stat(M, stat)
        fig.add_trace(go.Scatter(x=zt, y=gc, mode="lines+markers", name=f"{g} (n = {M.shape[0]})",
                                 line=dict(color=col, width=2.4), marker=dict(size=6),
                                 error_y=dict(type="data", symmetric=False, array=np.nan_to_num(ghi - gc),
                                              arrayminus=np.nan_to_num(gc - glo), color=col, thickness=1.2, width=3)))
        cz = lg.cosinor(np.tile(zt, M.shape[0]), M.ravel())
        if np.isfinite(cz["amplitude"]):
            hh = np.linspace(0, 24, 200)
            fig.add_trace(go.Scatter(x=hh, y=cz["mesor"] + cz["amplitude"] * np.cos(2 * np.pi * (hh - cz["acrophase"])
                                                                                     / 24), mode="lines",
                                     line=dict(color=col, width=1.4, dash="dash"), showlegend=False,
                                     hoverinfo="skip"))
    fig.update_xaxes(range=[0, 24], tickvals=list(range(0, 25, 3)),
                     ticktext=[f"ZT {v}<br><span style='color:#64748b'>{gt.fmt_tod((v + lon) % 24)}</span>"
                               for v in range(0, 25, 3)], title_text="Zeitgeber time (ZT 0 = lights on) · clock time")
    fig.update_layout(template="plotly_white", height=int(440 * h), margin=dict(l=70, r=20, t=40, b=80),
                      yaxis_title=sig_label, legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      font=dict(color="#111827"))
    st.plotly_chart(fig, width="stretch", config=config, key="grp_rh_fig")
    gh.show("group_rhythm", stat=stat)
    st.dataframe(tab.round(4), hide_index=True, width="stretch")
    _group_compare_block(tab, "grp_rh_cmp", h, default_metric="peak (ZT h)" if len(groups) > 1 else "amplitude")
    th.explain("How to read this graph",
               "The signal averaged in 1-hour bins of the light-dark cycle (ZT 0 = lights on, ZT 12 = lights off; "
               "dark phase shaded), over all days of each recording; animals averaged per group (error bars: "
               f"{stat}). Dashed: a 24-h cosine fitted to the group (cosinor). Per animal: **mesor** = rhythm-adjusted "
               "mean, **amplitude** = half the peak-to-trough difference, **peak (ZT h)** = acrophase, the time of the "
               "fitted maximum, **R²** = share of the hourly variation (after removing a straight-line drift) the cosine "
               "explains, **drift per day** = that straight-line drift, **p** = F-test of the cosine against drift "
               "alone, given only for recordings of 2 days or more and corrected for the similarity of "
               "neighbouring hours. **405 amplitude / 405 rhythm p**: the same fit on the control channel, the "
               "negative control (Douglass et al. 2025 found no rhythm in 405 or in shuffled data); a rhythm in "
               "405 means the signal's rhythm may be an artefact. 1-h bins, cosinor amplitude and acrophase as in "
               "Douglass et al. 2025. Acrophase is a clock time: compare it between groups with the circular "
               "test shown under Compare groups, not the t-test.")
