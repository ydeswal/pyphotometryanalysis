#!/usr/bin/env python3
"""
fed_view.py
===========

"Feeding (FED3)" view of the app: photometry and FED3 food intake on the
shared PC clock.

  1. Photometry above, food below   signal on top; pellets per bin and
                                    cumulative intake underneath, same time axis
  2. One graph                      signal with every pellet marked ON the trace
                                    and the eating rate on a second axis
  3. Aligned to eating              signal around each pellet or meal onset:
                                    mean +/- SEM, every event, and a test of
                                    whether the change is bigger than around
                                    random times
  4. All animals                    cumulative intake of every animal together,
                                    plus a summary table
  5. FED health                     when each FED was jammed, disconnected, had a
                                    blocked poke or an SD-card error, restarted,
                                    or sent an email alert (FED3 controller 2.0)

FED problems are also drawn on views 1 and 2: a "FED status" lane under the
food panel, and jam / disconnect bands on the signal, so a pause in eating
can be told apart from a FED that could not deliver food.

The signal can be dF/F, z-score, or a raw channel (465 and 405 together on
their own axes, or one at a time). The time axis shows the wall clock and the
time into the recording together, and the hover box gives both for any point.
All graphs carry the time ruler (which also counts pellets between its two
points) and the peaks/troughs tool.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import fed3
import graph_tools as gt
import theme as th

_PELLET = "#b45309"
_MEAL = "rgba(180,83,9,0.13)"
_GAP = "rgba(148,163,184,0.22)"
_CUM = "#7c3aed"
_SIG = "#0072B2"
_UV = "#009E73"

# FED health colours (one per problem kind) and lanes
HEALTH_COLORS = {
    "jam": "rgba(234,88,12,0.55)",
    "jammed": "rgba(220,38,38,0.85)",
    "disconnected": "rgba(71,85,105,0.65)",
    "blocked_left": "rgba(202,138,4,0.70)",
    "blocked_right": "rgba(161,98,7,0.70)",
    "sd_error": "rgba(124,58,237,0.70)",
}
HEALTH_LANE = {"jam": "Jam", "jammed": "Jam", "disconnected": "USB", "blocked_left": "Pokes",
               "blocked_right": "Pokes", "sd_error": "SD card"}
POINT_STYLE = {
    "restart": dict(symbol="x-thin-open", size=13, color="#dc2626", line=dict(width=2.5, color="#dc2626")),
    "reboot_seen": dict(symbol="x-thin-open", size=9, color="#f87171", line=dict(width=1.5, color="#f87171")),
    "aborted": dict(symbol="triangle-down", size=10, color="#ea580c"),
    "error": dict(symbol="square", size=8, color="#64748b"),
    "alert": dict(symbol="diamond", size=11, color="#be123c", line=dict(width=1, color="#fff")),
    "alert_ok": dict(symbol="circle", size=9, color="#16a34a", line=dict(width=1, color="#fff")),
}
LANES = ["Events", "SD card", "Pokes", "USB", "Jam"]

RAW_BOTH = "Raw 465 + 405"
TIME_AXES = ["Clock + recording time", "Clock time", "Recording time"]


def signal_kinds(df, roi):
    """Signal choices: dF/F and z-score first (the default), then the raw
    465 and 405 together, then every other channel the recording has."""
    types = list(gt.panel_types(df, roi))
    main = [k for k in types if k.startswith(("z-score", "dF/F"))]
    both = [RAW_BOTH] if "465 raw" in types and "405 raw" in types else []
    return main + both + [k for k in types if k not in main]


def _signal(df, roi, kind, smooth_min):
    """-> t, y (the main trace), unit, extra. extra is None or (y, label) of
    a second channel drawn on its own axis (the 405 for RAW_BOTH)."""
    if kind == RAW_BOTH:
        t, y, unit, _ = gt._panel_series(df, roi, "465 raw", 0.0)
        _, y2, unit2, _ = gt._panel_series(df, roi, "405 raw", 0.0)
        return t, y, unit, (y2, "405 raw" + (f" ({unit2})" if unit2 else ""))
    t, y, unit, _ = gt._panel_series(df, roi, kind, smooth_min * 60.0)
    return t, y, unit, None


def _gaps(cov_sec, t0, t1):
    """Complement of the FED coverage intervals inside [t0, t1]."""
    out, cur = [], t0
    for a, b in sorted(cov_sec):
        if a > cur:
            out.append((cur, min(a, t1)))
        cur = max(cur, b)
    if cur < t1:
        out.append((cur, t1))
    return [(a, b) for a, b in out if b - a > 1]


def _add_gaps(fig, gaps, rows=None):
    for a, b in gaps:
        kw = dict(x0=a, x1=b, fillcolor=_GAP, line_width=0, layer="below")
        if rows:
            for r in rows:
                fig.add_vrect(row=r, col=1, **kw)
        else:
            fig.add_vrect(**kw)
    if gaps:
        a, b = max(gaps, key=lambda g: g[1] - g[0])
        fig.add_annotation(x=(a + b) / 2, y=0.99, yref="paper", text="FED not logging",
                           showarrow=False, font=dict(size=11, color="#475569"), yanchor="top")


def _band(x0, x1, lo, hi):
    """Many rectangles as one NaN-separated filled trace (fast to draw)."""
    x0 = np.asarray(x0, float)
    x1 = np.asarray(x1, float)
    bx = np.column_stack([x0, x0, x1, x1, np.full_like(x0, np.nan)]).ravel()
    by = np.tile([lo, hi, hi, lo, np.nan], x0.size)
    return bx, by


def _health_sec(fed, animal, sessions, cs):
    """FED problems of one animal in seconds on this clock: (intervals, points)."""
    iv = fed3.health_intervals(fed, animal, sessions)
    pts = fed3.health_points(fed, animal, sessions)
    if len(iv):
        iv = iv.assign(a=fed3.to_seconds(iv["start"], cs), b=fed3.to_seconds(iv["stop"], cs))
    if len(pts):
        pts = pts.assign(x=fed3.to_seconds(pts["time"], cs))
    return iv, pts


def _hover_span(cs, a, b):
    return f"{gt.fmt_clock(cs, a, date=False, decimals=0)} → {gt.fmt_clock(cs, b, date=False, decimals=0)}" \
        if cs is not None else f"{gt.fmt_hms(a, 0)} → {gt.fmt_hms(b, 0)}"


def _health_lane(fig, iv, pts, cs, row=None, col=1, lane_prefix="", legend=True, t0=None, t1=None):
    """Draw FED problems as horizontal bars (one lane per kind) plus event markers."""
    kw = dict(row=row, col=col) if row else {}
    shown = set()
    if len(iv):
        for kind, g in iv.groupby("kind", sort=False):
            a, b = g["a"].to_numpy(float), g["b"].to_numpy(float)
            if t0 is not None:
                a, b = np.maximum(a, t0), np.minimum(b, t1)
            keep = b > a
            if not keep.any():
                continue
            g, a, b = g[keep], a[keep], b[keep]
            dur = np.maximum(b - a, 1.0)
            txt = [f"<b>{lab}</b><br>{_hover_span(cs, x0, x1)} ({gt.fmt_hms(d, 0)})"
                   + (" · still going when logging stopped" if o else "")
                   for lab, x0, x1, d, o in zip(g["label"], a, b, g["duration_s"], g["open"])]
            fig.add_trace(go.Bar(x=dur, base=a, y=[lane_prefix + HEALTH_LANE[kind]] * len(a), orientation="h",
                                 marker=dict(color=HEALTH_COLORS[kind], line_width=0), width=0.7,
                                 name=fed3.HEALTH_LABELS[kind], legendgroup="h_" + kind,
                                 showlegend=legend and kind not in shown, text=txt,
                                 hovertemplate="%{text}<extra></extra>", textposition="none"), **kw)
            shown.add(kind)
    if len(pts):
        p = pts if t0 is None else pts[(pts["x"] >= t0) & (pts["x"] <= t1)]
        for kind, g in p.groupby("kind", sort=False):
            txt = [f"<b>{lab}</b><br>{gt.fmt_clock(cs, x, date=False, decimals=0) if cs is not None else gt.fmt_hms(x, 0)}"
                   + (f"<br>{d}" if d and d != "nan" else "") for lab, x, d in zip(g["label"], g["x"], g["detail"])]
            name = {"restart": "FED restart", "reboot_seen": "restart seen by PC", "aborted": "dispense aborted",
                    "error": "FED error", "alert": "email alert", "alert_ok": "'OK' email"}[kind]
            fig.add_trace(go.Scatter(x=g["x"], y=[lane_prefix + "Events"] * len(g), mode="markers",
                                     marker=POINT_STYLE[kind], name=name, legendgroup="p_" + kind,
                                     showlegend=legend, text=txt, hovertemplate="%{text}<extra></extra>"), **kw)


def _health_bands(fig, iv, pts, rows=None, t0=None, t1=None):
    """Jam / JAMMED / disconnect periods as light bands across the signal and food
    panels, and restarts as dashed lines, so they can be seen against the trace."""
    band = {"jam": "rgba(234,88,12,0.10)", "jammed": "rgba(220,38,38,0.16)",
            "disconnected": "rgba(71,85,105,0.14)"}
    for r in (iv.itertuples() if len(iv) else []):
        if r.kind not in band:
            continue
        a, b = (max(r.a, t0), min(r.b, t1)) if t0 is not None else (r.a, r.b)
        if b <= a:
            continue
        for rr in (rows or [None]):
            k = dict(row=rr, col=1) if rr else {}
            fig.add_vrect(x0=a, x1=b, fillcolor=band[r.kind], line_width=0, layer="below", **k)
    for r in (pts.itertuples() if len(pts) else []):
        if r.kind != "restart" or (t0 is not None and not (t0 <= r.x <= t1)):
            continue
        for rr in (rows or [None]):
            k = dict(row=rr, col=1) if rr else {}
            fig.add_vline(x=r.x, line=dict(color="#dc2626", width=1.2, dash="dash"), **k)


def _health_note(iv, pts, animal):
    """One line under the summary when this FED had problems in the shown window."""
    if not len(iv) and not len(pts):
        return
    parts = []
    for kind, name in (("jammed", "JAMMED"), ("jam", "jam"), ("disconnected", "USB disconnect"),
                       ("blocked_left", "left poke blocked"), ("blocked_right", "right poke blocked"),
                       ("sd_error", "SD card error")):
        g = iv[iv["kind"] == kind] if len(iv) else iv
        if len(g):
            parts.append(f"{len(g)} {name}{'s' if len(g) > 1 and not name.endswith('d') else ''} "
                         f"({gt.fmt_hms(float(g['duration_s'].sum()), 0)})")
    if len(pts):
        n_r = int((pts["kind"] == "restart").sum())
        n_a = int((pts["kind"] == "alert").sum())
        if n_r:
            parts.append(f"{n_r} restart{'s' if n_r > 1 else ''}")
        if n_a:
            parts.append(f"{n_a} email alert{'s' if n_a > 1 else ''}")
    if parts:
        st.markdown(f'<div class="pp-note warn">🛠 <b>{animal}\'s FED</b>: ' + " · ".join(parts)
                    + ". Shown in the <b>FED status</b> lane and as bands; details in the <b>FED health</b> "
                    "view. Food could not be delivered while jammed, and nothing was logged while "
                    "disconnected (grey).</div>", unsafe_allow_html=True)


def _axis_title(cs, mode, has_recording=True):
    if cs is None or mode == "Recording time":
        return "Time into recording (HH:MM:SS)" if has_recording else "Elapsed"
    if mode == "Clock + recording time" and has_recording:
        return "Clock time  ·  <span style='color:#64748b'>time into recording</span>"
    return "Clock time"


def _clock_axis(fig, t0, t1, cs, rows=None, mode="Clock time", has_recording=True):
    """Ticks on round clock times; with "Clock + recording time" each tick
    also shows how far into the recording it is (time_sec of that moment)."""
    if cs is None or (mode == "Recording time" and has_recording):
        vals, labels = gt.time_ticks(t0, t1, None)
    else:
        vals, labels = gt.time_ticks(t0, t1, cs)
        if mode == "Clock + recording time" and has_recording and vals is not None:
            labels = [f"{lab}<br><span style='color:#64748b'>{gt.fmt_hms(v, 0)}</span>"
                      for lab, v in zip(labels, vals)]
    kw = dict(tickvals=vals, ticktext=labels, showgrid=True, gridcolor="#e5e7eb",
              range=[t0, t1])
    if rows:
        for r in rows:
            fig.update_xaxes(row=r, col=1, **kw)
    else:
        fig.update_xaxes(**kw)


def _style(fig, height):
    fig.update_layout(template="plotly_white", height=height, hovermode="x unified",
                      dragmode="pan", margin=dict(l=64, r=64, t=50, b=70),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                                  font=dict(color="#111827", size=12)),
                      font=dict(color="#111827"))
    fig.update_yaxes(showgrid=True, gridcolor="#eef2f7")
    return fig


# =============================================================================
# FIGURES
# =============================================================================

def stacked_figure(t, y, sig_label, pellets_s, meals, bins, gaps, t0, t1, cs,
                   grams_each, bin_min, height, extra=None, time_mode="Clock time",
                   has_recording=True, health=None):
    title = sig_label + (f" and {extra[1]}" if extra is not None else "")
    has_h = health is not None and (len(health[0]) or len(health[1]))
    nrows = 3 if has_h else 2
    fig = make_subplots(rows=nrows, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=[0.52, 0.34, 0.14] if has_h else [0.58, 0.42],
                        specs=[[{"secondary_y": extra is not None}], [{"secondary_y": True}]]
                        + ([[{}]] if has_h else []),
                        subplot_titles=(title, f"Food: pellets per {bin_min:g} min and cumulative")
                        + (("FED status",) if has_h else ()))
    if t is not None:
        fig.add_trace(go.Scatter(x=t, y=y, mode="lines", name=sig_label,
                                 line=dict(color=_SIG, width=1.1)), row=1, col=1)
        if extra is not None:
            fig.add_trace(go.Scatter(x=t, y=extra[0], mode="lines", name=extra[1],
                                     hovertemplate=f"{extra[1]}: %{{y:.4g}}<extra></extra>",
                                     line=dict(color=_UV, width=1.1)), row=1, col=1, secondary_y=True)
        top = float(np.nanmax(y)) if np.isfinite(y).any() else 1.0
        bot = float(np.nanmin(y)) if np.isfinite(y).any() else 0.0
        if len(meals):
            bx, by = _band(meals["onset"], meals["offset"] + 5, bot, top)
            fig.add_trace(go.Scatter(x=bx, y=by, fill="toself", fillcolor=_MEAL, line_width=0,
                                     mode="lines", hoverinfo="skip", name="meals",
                                     showlegend=True), row=1, col=1)
        fig.add_trace(go.Scatter(x=pellets_s, y=np.full(pellets_s.size, top + 0.04 * (top - bot)),
                                 mode="markers", name="pellet taken",
                                 marker=dict(symbol="line-ns-open", size=10, color=_PELLET,
                                             line=dict(width=1.4, color=_PELLET)),
                                 hovertemplate="pellet<extra></extra>"), row=1, col=1)
    ok = bins["pellets"].notna()
    fig.add_trace(go.Bar(x=bins.loc[ok, "mid"], y=bins.loc[ok, "pellets"], width=bin_min * 60 * 0.9,
                         name=f"pellets / {bin_min:g} min", marker_color=_PELLET, opacity=0.75,
                         customdata=np.c_[bins.loc[ok, "pellets"] * grams_each],
                         hovertemplate="%{y:.0f} pellets (%{customdata[0]:.2f} g)<extra></extra>"),
                  row=2, col=1)
    cum = np.arange(1, pellets_s.size + 1)
    fig.add_trace(go.Scatter(x=np.r_[t0, pellets_s], y=np.r_[0, cum] * grams_each, mode="lines",
                             line=dict(color=_CUM, width=2, shape="hv"), name="cumulative food (g)",
                             hovertemplate="%{y:.2f} g eaten so far<extra></extra>"),
                  row=2, col=1, secondary_y=True)
    rows = list(range(1, nrows + 1))
    _add_gaps(fig, gaps, rows=rows)
    if has_h:
        _health_bands(fig, health[0], health[1], rows=[1, 2], t0=t0, t1=t1)
        _health_lane(fig, health[0], health[1], cs, row=3, t0=t0, t1=t1)
        fig.update_yaxes(row=3, col=1, categoryorder="array", categoryarray=LANES, showgrid=False,
                         fixedrange=True)
        fig.update_layout(barmode="overlay")
    _clock_axis(fig, t0, t1, cs, rows=rows, mode=time_mode, has_recording=has_recording)
    fig.update_xaxes(title_text=_axis_title(cs, time_mode, has_recording), row=nrows, col=1)
    if extra is not None:
        fig.update_yaxes(title_text=sig_label, row=1, col=1, title_font=dict(color=_SIG))
        fig.update_yaxes(title_text=extra[1], row=1, col=1, secondary_y=True, showgrid=False,
                         title_font=dict(color=_UV), tickformat=".4g")
    else:
        fig.update_yaxes(title_text=sig_label, row=1, col=1)
    fig.update_yaxes(title_text="pellets / bin", row=2, col=1, rangemode="tozero")
    fig.update_yaxes(title_text="cumulative (g)", row=2, col=1, secondary_y=True,
                     rangemode="tozero", showgrid=False)
    return _style(fig, height)


def overlay_figure(t, y, sig_label, pellets_s, retrieval_s, meals, rate_grid, rate,
                   gaps, t0, t1, cs, rate_win_min, height, extra=None, time_mode="Clock time",
                   health=None):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", name=sig_label,
                             line=dict(color=_SIG, width=1.1)), secondary_y=False)
    if extra is not None:
        # 405 on the right-hand axis; the eating rate moves to a third axis
        # further right so neither is squashed onto the other's scale.
        fig.add_trace(go.Scatter(x=t, y=extra[0], mode="lines", name=extra[1],
                                 hovertemplate=f"{extra[1]}: %{{y:.4g}}<extra></extra>",
                                 line=dict(color=_UV, width=1.1)), secondary_y=True)
    good = np.isfinite(y)
    at = np.interp(pellets_s, t[good], y[good]) if good.any() and pellets_s.size else np.array([])
    hover = [f"pellet {i + 1}" + (f" · taken {r:.1f} s after drop" if np.isfinite(r) else "")
             for i, r in enumerate(retrieval_s)]
    fig.add_trace(go.Scatter(x=pellets_s, y=at, mode="markers", name="pellet taken",
                             marker=dict(size=7, color=_PELLET, line=dict(color="#fff", width=0.8)),
                             text=hover, hovertemplate="%{text}<br>signal %{y:.3g}<extra></extra>"),
                  secondary_y=False)
    rate_tr = go.Scatter(x=rate_grid, y=rate, mode="lines", name=f"eating rate (pellets/h, {rate_win_min:g}-min window)",
                         line=dict(color=_CUM, width=1.6, dash="dot"),
                         hovertemplate="eating rate: %{y:.1f} pellets/h<extra></extra>")
    rate_axis = dict(title_text="pellets per hour", rangemode="tozero", showgrid=False,
                     tickmode="auto", nticks=6, tickformat=".0f")
    if extra is None:
        fig.add_trace(rate_tr, secondary_y=True)
        fig.update_yaxes(secondary_y=True, **rate_axis)
    else:
        rate_tr.update(yaxis="y3")
        fig.add_trace(rate_tr)
        fig.update_layout(xaxis=dict(domain=[0.0, 0.9]),
                          yaxis3=dict(overlaying="y", side="right", anchor="free", position=1.0,
                                      title=dict(text="pellets per hour", font=dict(color=_CUM)),
                                      rangemode="tozero", showgrid=False, nticks=6, tickformat=".0f"))
        fig.update_yaxes(title_text=extra[1], secondary_y=True, showgrid=False,
                         title_font=dict(color=_UV), tickformat=".4g")
    _add_gaps(fig, gaps)
    if health is not None:
        _health_bands(fig, health[0], health[1], t0=t0, t1=t1)
        if len(health[1]):
            # restarts and alerts as markers along the top of the signal
            p = health[1][(health[1]["x"] >= t0) & (health[1]["x"] <= t1)]
            good = np.isfinite(y)
            top = float(np.nanmax(y)) if good.any() else 1.0
            for kind, g in p.groupby("kind", sort=False):
                fig.add_trace(go.Scatter(x=g["x"], y=np.full(len(g), top), mode="markers",
                                         marker=POINT_STYLE[kind], name=str(g["label"].iloc[0]).split(":")[0],
                                         text=g["label"], hovertemplate="%{text}<extra></extra>"),
                              secondary_y=False)
    _clock_axis(fig, t0, t1, cs, mode=time_mode)
    fig.update_xaxes(title_text=_axis_title(cs, time_mode))
    fig.update_yaxes(title_text=sig_label, secondary_y=False,
                     title_font=dict(color=_SIG) if extra is not None else None)
    return _style(fig, height)


def aligned_figure(mat, tax, unit_label, base, resp, title, height):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.5, 0.5],
                        subplot_titles=(f"Mean ± SEM (n = {mat.shape[0]})", "Every event"))
    m = np.nanmean(mat, axis=0)
    n = np.sum(np.isfinite(mat), axis=0)
    sem = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1)) if mat.shape[0] > 1 else np.zeros_like(m)
    fig.add_trace(go.Scatter(x=np.r_[tax, tax[::-1]], y=np.r_[m + sem, (m - sem)[::-1]],
                             fill="toself", fillcolor="rgba(0,114,178,0.18)", line_width=0,
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=tax, y=m, mode="lines", name="mean", line=dict(color=_SIG, width=2)),
                  row=1, col=1)
    for (a, b), col, lab in ((base, "rgba(100,116,139,0.15)", "baseline"),
                             (resp, "rgba(180,83,9,0.15)", "response")):
        fig.add_vrect(x0=a, x1=b, fillcolor=col, line_width=0, row=1, col=1,
                      annotation_text=lab, annotation_position="top left",
                      annotation_font_size=10)
    _hx, _hz = gt.heatmap_arrays(tax, mat)
    fig.add_trace(go.Heatmap(z=_hz, x=_hx, y=list(range(1, mat.shape[0] + 1)), colorscale="RdBu_r",
                             zmid=0, colorbar=dict(title=unit_label, len=0.45, y=0.22)), row=2, col=1)
    for r in (1, 2):
        fig.add_vline(x=0, line=dict(color="#111827", width=1.3, dash="dash"), row=r, col=1)
    fig.update_xaxes(title_text="seconds from event", row=2, col=1)
    fig.update_yaxes(title_text=unit_label, row=1, col=1)
    fig.update_yaxes(title_text="event #", row=2, col=1, autorange="reversed")
    _style(fig, height)
    fig.update_layout(title=dict(text=title, y=0.99, yanchor="top"), margin=dict(t=110),
                      legend=dict(y=1.06))
    return fig


# =============================================================================
# MAIN VIEW
# =============================================================================

def render(results, fed, roi, prepare_df, max_points=12_000, height_mult=1.0, config=None):
    if fed is None or fed.events.empty:
        st.info("Upload FED3 data in the sidebar (**FED3 feeding data**): the zipped "
                "FED3_data folder, session folders' files, or individual *_data.csv files.")
        return

    for w in fed.warnings:
        st.markdown(f'<div class="pp-note warn">{w}</div>', unsafe_allow_html=True)
    with st.expander("What was read", expanded=False):
        for n in fed.notes:
            st.write("- " + n)
        if not fed.sessions.empty:
            ses = fed.sessions.copy()
            for c in ses.columns:
                if pd.api.types.is_datetime64_any_dtype(ses[c]):
                    ses[c] = [gt.fmt12(v, decimals=0) for v in ses[c]]
            st.dataframe(ses, hide_index=True, width="stretch")
        cnt = fed.events.groupby(["animal", "session", "kind"]).size().unstack(fill_value=0)
        st.dataframe(cnt, width="stretch")

    # ---- settings -----------------------------------------------------------
    labels = fed.sessions["session"].tolist() if not fed.sessions.empty else sorted(fed.events["session"].unique())
    default_sessions = [s for s in labels if not str(s).lower().startswith("test")]
    c = st.columns([2.2, 1, 1, 1])
    sessions = c[0].multiselect("FED sessions to use", labels, default=default_sessions, key="fed_sessions",
                                help="Sessions whose name starts with 'test' are left out by default.")
    grams_each = c[1].number_input("Pellet mass (mg)", 1.0, 1000.0, fed3.PELLET_MG_DEFAULT, 1.0,
                                   key="fed_mg") / 1000.0
    bin_min = c[2].selectbox("Intake bins (min)", [5, 10, 15, 30, 60], index=1, key="fed_bin")
    rate_win = c[3].selectbox("Eating-rate window (min)", [10, 30, 60, 120], index=1, key="fed_ratewin")

    # ---- which recording is which animal ------------------------------------
    animals = fed.animals
    rec_names = [str(r["name"]) for r in results]
    st.markdown("**Recording ↔ animal**")
    mcols = st.columns(max(1, min(4, len(results) or 1)))
    rec_of = {}
    for i, r in enumerate(results):
        guess = fed3.guess_animal(r["name"], animals, (r.get("settings") or {}).get("subject_ID", ""))
        opts = ["(none)"] + animals
        a = mcols[i % len(mcols)].selectbox(rec_names[i], opts,
                                            index=opts.index(guess) if guess in opts else 0,
                                            key=f"fed_map_{i}")
        if a != "(none)":
            if a in rec_of:
                st.warning(f"Two recordings are matched to {a}; the second is used.")
            rec_of[a] = i
    if not results:
        st.caption("No photometry loaded; showing food intake only.")
    elif rec_of:
        rows = []
        for a, i in rec_of.items():
            r = results[i]
            cs = gt.clock_start_of(r["df"], r.get("settings"))
            if cs is None:
                continue
            tt = pd.to_numeric(r["df"]["time_sec"], errors="coerce")
            p = fed3.to_seconds(fed.times(a, "pellet", sessions), cs)
            inside = int(((p >= tt.min()) & (p <= tt.max())).sum())
            rows.append({"recording": rec_names[i], "animal": a, "pellets (FED)": int(p.size),
                         "during the recording": inside, "before it started": int((p < tt.min()).sum()),
                         "after it ended": int((p > tt.max()).sum())})
        if rows:
            cov_tab = pd.DataFrame(rows)
            outside = int(cov_tab["before it started"].sum() + cov_tab["after it ended"].sum())
            with st.expander("Pellets during each recording" + (f" ({outside} outside the recordings)"
                                                                 if outside else ""), expanded=False):
                st.dataframe(cov_tab, hide_index=True, width="stretch")
                st.caption("Pellets taken before the photometry started or after it stopped have no signal to "
                           "go with them; they still count in the intake graphs.")

    view = st.radio("Feeding view", ["Photometry above, food below", "One graph: signal + eating",
                                     "Aligned to eating", "All animals", "FED health"],
                    horizontal=True, key="fed_view",
                    help="FED health: when each FED was jammed, disconnected, had a blocked poke or an "
                         "SD-card error, restarted, or sent an email alert (FED3 controller 2.0).")

    ref_clock = None
    if rec_of:
        df0 = prepare_df(results[next(iter(rec_of.values()))]["df"])
        ref_clock = gt.clock_start_of(df0, results[next(iter(rec_of.values()))].get("settings"))
    if ref_clock is None:
        ref_clock = fed.events["time"].min().floor("h")

    if view == "All animals":
        _all_animals(fed, sessions, grams_each, bin_min, ref_clock, max_points, height_mult, config, results, rec_of, roi, prepare_df)
        return
    if view == "FED health":
        _fed_health(fed, sessions, ref_clock, max_points, height_mult, config, results, rec_of, prepare_df)
        return

    animal = st.selectbox("Animal", animals, key="fed_animal")
    pel = fed.times(animal, "pellet", sessions)
    pel_rows = fed.events[(fed.events["animal"] == animal) & (fed.events["kind"] == "pellet")
                          & fed.events["session"].isin(sessions)].sort_values("time")
    cov = fed.coverage_of(animal, sessions)

    if animal in rec_of:
        res = results[rec_of[animal]]
        df = prepare_df(res["df"])
        cs = gt.clock_start_of(df, res.get("settings"))
        kinds = signal_kinds(df, roi)
        sc = st.columns([1.3, 0.9, 2.8])
        kind = sc[0].selectbox("Signal", kinds, key="fed_kind",
                               help="dF/F or z-score, or a raw channel. 'Raw 465 + 405' draws "
                                    "both raw channels, each on its own axis.")
        import signal_check as _sc
        _on, _w, _why = _sc.recommend_smoothing(float(df["time_sec"].max() - df["time_sec"].min()))
        smooth = sc[1].number_input("Running-mean window (min)", 0.05, 240.0, float(round(_w / 60.0, 2)), 0.5,
                                    key=f"fed_smooth_{_w:g}", help="Recommended for this recording: " + _why
                                    + " " + _sc.SMOOTHING_HELP) \
            if "running" in kind else 30.0
        time_mode = sc[2].radio("Time axis", TIME_AXES, key="fed_time_axis", horizontal=True,
                                index=TIME_AXES.index(gt.TIME_LABELS) if gt.TIME_LABELS in TIME_AXES else 0,
                                help="Clock time is the PC wall clock that the FED3 and photometry "
                                     "share. Recording time is the time since this photometry "
                                     "recording started (time 00:00:00).") \
            if view != "Aligned to eating" else "Clock + recording time"
        t, y, unit, extra = _signal(df, roi, kind, smooth)
        if cs is None:
            st.error("This recording has no clock time, so it cannot be lined up with the FED "
                     "data. Re-run the analysis with this version of the app.")
            return
        t0, t1 = float(np.nanmin(t)), float(np.nanmax(t))
        sig_label = ("465 raw" if kind == RAW_BOTH else kind) + (
            f" ({unit})" if unit and unit not in kind else "")
    else:
        df = None
        t = y = extra = None
        res = None
        time_mode = "Clock time"
        cs = ref_clock
        st.caption(f"No photometry recording is matched to {animal}; showing intake only.")
        sig_label = ""
        ps = fed3.to_seconds(pel, cs)
        t0 = float(min(ps.min(), *fed3.to_seconds(cov["start"], cs))) if len(ps) else 0.0
        t1 = float(max(ps.max(), *fed3.to_seconds(cov["stop"], cs))) if len(ps) else 3600.0

    pellets_s = fed3.to_seconds(pel, cs)
    inside = (pellets_s >= t0) & (pellets_s <= t1)
    n_out = int((~inside).sum())
    pellets_s = pellets_s[inside]
    retrieval = pel_rows["retrieval_s"].to_numpy(float)[inside] if "retrieval_s" in pel_rows else np.full(pellets_s.size, np.nan)
    cov_s = list(zip(fed3.to_seconds(cov["start"], cs), fed3.to_seconds(cov["stop"], cs)))
    gaps = _gaps(cov_s, t0, t1)
    mc = st.columns([1, 1, 4])
    gap_s = mc[0].number_input("Meal: max gap between pellets (s)", 5.0, 3600.0, 60.0, 5.0, key="fed_mealgap",
                               help="Pellets closer together than this are one meal.")
    min_p = mc[1].number_input("Meal: min pellets", 1, 50, 2, 1, key="fed_mealmin")
    meals = fed3.find_meals(pellets_s, gap_s, int(min_p))

    _times_strip(res, cs, t0, t1, cov_s)
    hiv, hpts = _health_sec(fed, animal, sessions, cs)
    if len(hiv):
        hiv = hiv[(hiv["b"] >= t0) & (hiv["a"] <= t1)]
    if len(hpts):
        hpts = hpts[(hpts["x"] >= t0) & (hpts["x"] <= t1)]
    health = (hiv, hpts) if (len(hiv) or len(hpts)) else None

    # Summary line
    logged_h = sum(max(0.0, min(b, t1) - max(a, t0)) for a, b in cov_s) / 3600.0
    st.markdown(
        f"**{animal}**: {pellets_s.size} pellets = **{pellets_s.size * grams_each:.2f} g** "
        f"in {logged_h:.1f} h of FED logging ({pellets_s.size / logged_h if logged_h else 0:.1f} pellets/h) · "
        f"{len(meals)} meals, median {np.median(meals['n_pellets']) if len(meals) else 0:.0f} pellets"
        + (f" · {n_out} pellet(s) fall outside the photometry recording and are not shown" if n_out else ""))
    if health is not None:
        _health_note(hiv, hpts, animal)

    h = int(height_mult * 640)
    key = f"fed_{animal}_{view[:6]}"
    counts = [("pellets", pellets_s, grams_each)]

    if view == "Photometry above, food below":
        bins = fed3.intake_bins(pellets_s, t0, t1, bin_min * 60.0, cov_s)
        fig = stacked_figure(t, y, sig_label, pellets_s, meals, bins, gaps, t0, t1, cs,
                             grams_each, bin_min, int(height_mult * (860 if health else 760)), extra=extra,
                             time_mode=time_mode, has_recording=t is not None, health=health)
        gt.chart_block(fig, key=key, max_points=max_points, clock_start=cs, config=config,
                       peaks=t is not None, event_counts=counts,
                       time_hover="clock+recording" if t is not None else "clock")
        th.explain("How to read this", "Grey bands: the FED was not being logged, so intake there is unknown (not zero). "
                   "Ticks above the trace and shaded bands mark pellets and meals. Hover the bars for "
                   "pellets and grams per bin; use the 📏 ruler to count pellets between any two times."
                   + (" <b>FED status</b> lane: orange = clearing a jam, red = JAMMED (no food could be "
                      "delivered), slate = USB disconnected, yellow = poke blocked, purple = SD-card "
                      "error; ✕ = FED restart (also a dashed red line), ◆ = email alert, ● = 'OK' email. "
                      "Hover any of them for the exact times." if health else ""))
    elif view == "One graph: signal + eating":
        if t is None:
            st.info("Match a photometry recording to this animal to see the signal.")
            return
        grid = np.linspace(t0, t1, 3000)
        rate = fed3.rolling_rate(pellets_s, grid, rate_win * 60.0)
        cov_mask = np.zeros(grid.size, bool)
        for a, b in cov_s:
            cov_mask |= (grid >= a) & (grid <= b)
        rate = np.where(cov_mask, rate, np.nan)
        fig = overlay_figure(t, y, sig_label, pellets_s, retrieval, meals, grid, rate, gaps, t0, t1, cs,
                             rate_win, h, extra=extra, time_mode=time_mode, health=health)
        gt.chart_block(fig, key=key, max_points=max_points, clock_start=cs, config=config,
                       peaks=True, event_counts=counts, time_hover="clock+recording")
        th.explain("How to read this", "Each orange dot is a pellet taken, placed on the signal at that moment. Dotted line: "
                   "eating rate. Turn on ▲▼ Peaks to see whether the highest peaks and lowest troughs "
                   "sit near eating; the 📏 ruler gives the time from a pellet to a peak.")
    else:
        if t is None:
            st.info("Match a photometry recording to this animal to align its signal to eating.")
            return
        if extra is not None:
            st.caption("Aligned on the 465 raw channel; the 405 channel is checked as the "
                       "control below.")
        _aligned(t, y, sig_label, pellets_s, meals, cov_s, pel_rows[inside].reset_index(drop=True),
                 cs, animal, grams_each, h, config, df=df, roi=roi,
                 fit_r2=((res or {}).get("settings") or {}).get("fit_R2"))


def _times_strip(res, cs, t0, t1, cov_s):
    """One box with the clock times of the recording, of what is shown, and
    of each stretch of FED logging, each with its time into the recording."""
    def both(v):
        clock = gt.fmt_clock(cs, v, decimals=1)
        return (f"<b>{clock}</b>" if res is None else
                f"<b>{clock}</b> <span style='color:#64748b'>(recording {gt.fmt_hms(v, 1)})</span>")
    parts = []
    if res is not None:
        df = res["df"]
        full = pd.to_numeric(df["time_sec"], errors="coerce")
        r0, r1 = float(full.min()), float(full.max())
        parts.append(f"🕒 <b>Recording</b> {res['name']}: started {both(0.0 if r0 <= 0 <= r1 else r0)} · "
                     f"ended {both(r1)} · length <b>{gt.fmt_hms(r1 - min(r0, 0.0), 0)}</b>")
        if t0 > r0 + 1 or t1 < r1 - 1:
            parts.append(f"Shown (visual crop): {both(t0)} → {both(t1)}")
    else:
        parts.append(f"🕒 Shown: {both(t0)} → {both(t1)}")
    if cov_s:
        segs = []
        for a, b in sorted(cov_s):
            a_, b_ = max(a, t0), min(b, t1)
            if b_ <= a_:
                continue
            seg = f"{gt.fmt_clock(cs, a_, date=False, decimals=0)}–{gt.fmt_clock(cs, b_, date=False, decimals=0)}"
            if res is not None:
                seg += (f" <span style='color:#64748b'>(rec {gt.fmt_hms(a_, 0)}–"
                        f"{gt.fmt_hms(b_, 0)})</span>")
            segs.append(seg)
        if segs:
            parts.append("🍽 <b>FED logging</b>: " + " · ".join(segs))
    st.markdown('<div class="pp-note">' + "<br>".join(parts) + "</div>", unsafe_allow_html=True)


def _control_405(df, roi):
    """
    The 405 channel as a z-score after removing its slow drift (the same
    0.001 Hz baseline idea as F0). If it ALSO changes at eating, movement,
    chewing or blood flow may be behind the 465 response.
    """
    import photometry_core as pc
    col = next((c for c in (f"{roi}_uv_raw", f"{roi}_uv_filt", f"{roi}_uv_filt_10Hz_lowpass")
                if c in df.columns), None)
    if col is None:
        return None, None
    t = pd.to_numeric(df["time_sec"], errors="coerce").to_numpy(float)
    u = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    ok = np.isfinite(u)
    if ok.sum() < 100:
        return None, None
    fs = 1.0 / float(np.median(np.diff(t)))
    filled = np.interp(np.arange(u.size), np.flatnonzero(ok), u[ok])
    slow = pc.lowpass(filled, fs, 0.001)
    return t, np.where(ok, pc.zscore(filled - slow), np.nan)


def _aligned(t, y, sig_label, pellets_s, meals, cov_s, pel_rows, cs, animal, grams_each, h, config,
             df=None, roi=None, fit_r2=None):
    a = st.columns([1.4, 1, 1, 1, 1])
    what = a[0].radio("Align to", ["Meal onsets", "Every pellet"], key="fed_align_to",
                      help="Douglass et al. 2025 compared −100…−50 s with 0…50 s for meals and "
                           "−40…−20 s with 0…20 s for single feeding bouts; those are the defaults.")
    meal_mode = what == "Meal onsets"
    pre = a[1].number_input("Seconds before", 10.0, 3600.0, 300.0 if meal_mode else 120.0, 10.0, key=f"fed_pre_{meal_mode}")
    post = a[2].number_input("Seconds after", 10.0, 3600.0, 600.0 if meal_mode else 180.0, 10.0, key=f"fed_post_{meal_mode}")
    b0 = a[3].text_input("Baseline window (s)", "-100,-50" if meal_mode else "-40,-20", key=f"fed_base_{meal_mode}")
    r0 = a[4].text_input("Response window (s)", "0,50" if meal_mode else "0,20", key=f"fed_resp_{meal_mode}")
    try:
        base = tuple(float(v) for v in b0.split(","))[:2]
        resp = tuple(float(v) for v in r0.split(","))[:2]
        assert base[0] < base[1] and resp[0] < resp[1]
    except Exception:
        st.error("Windows must look like  -100,-50  (start,end in seconds).")
        return
    sub = st.checkbox("Subtract each event's baseline", value=True, key="fed_sub")
    events = meals["onset"].to_numpy(float) if meal_mode else pellets_s
    if events.size == 0:
        st.info("No events in this recording window.")
        return
    mat, tax, kept = fed3.aligned_matrix(t, y, events, pre, post, baseline=base if sub else None)
    if mat.shape[0] == 0:
        st.info("No event has a complete window inside the recording.")
        return
    stats = fed3.permutation_test(t, y, kept, base, resp, allowed_sec=cov_s, n_perm=2000)
    unit = ("Δ " if sub else "") + sig_label
    fig = aligned_figure(mat, tax, unit, base, resp,
                         f"{animal}: {sig_label} around {'meal onsets' if meal_mode else 'pellets'}", int(h * 1.05))
    ct, cu = _control_405(df, roi) if df is not None else (None, None)
    cstats = None
    if ct is not None:
        cmat, ctax, _ = fed3.aligned_matrix(ct, cu, kept, pre, post, baseline=base if sub else None)
        cstats = fed3.permutation_test(ct, cu, kept, base, resp, allowed_sec=cov_s, n_perm=2000)
        # Drawn only on a z-score axis: a z-scored 405 next to dF/F in % would
        # mix units. The verdict below is shown either way.
        if cmat.shape[0] and "z" in sig_label.lower():
            fig.add_trace(go.Scatter(x=ctax, y=np.nanmean(cmat, axis=0), mode="lines",
                                     name="405 control (z, drift removed)",
                                     line=dict(color="#64748b", width=1.6, dash="dot")), row=1, col=1)
    gt.chart_block(fig, key=f"fed_al_{animal}_{meal_mode}", max_points=0, clock_start=None,
                   config=config, peaks=False)
    if stats["n"] >= 3 and np.isfinite(stats["p"]):
        direction = "rises" if stats["observed"] > stats["null_mean"] else "falls"
        verdict = ("a larger change than around random times" if stats["p"] < 0.05
                   else "not different from random times")
        st.markdown(
            f"**Response − baseline = {stats['observed']:+.3g}** (mean over {stats['n']} events). "
            f"Around random times with the FED logging: {stats['null_mean']:+.3g} "
            f"(95% range {stats['ci95'][0]:+.3g} to {stats['ci95'][1]:+.3g}). "
            f"The signal **{direction}** after eating, **{verdict}** "
            f"(permutation p = {stats['p']:.3g}, 2,000 random sets).")
        th.explain("How to read this", "Random times are drawn only when the FED was logging and away from real "
                   "events, so the comparison is fair against slow drifts in the signal.")
        import interpret
        c_eff = c_p = None
        if cstats is not None and np.isfinite(cstats["p"]):
            c_eff, c_p = float(cstats["observed"] - cstats["null_mean"]), float(cstats["p"])
        chk = interpret.assess_response(stats["n"], stats["observed"], stats["p"], stats["null_mean"], c_eff, c_p,
                                        fit_r2, unit="meals" if meal_mode else "pellets")
        kind_ = {"good": "ok", "uncertain": "warn"}.get(chk["level"], "")
        rs = "".join(f"<br>· {r}" for r in chk["reasons"])
        st.markdown(f'<div class="pp-note {kind_}">🧪 <b>Data check: {chk["label"]}</b><br>{chk["verdict"]}{rs}'
                    "</div>", unsafe_allow_html=True)
    else:
        st.caption("Fewer than 3 events with complete windows; no test run.")

    # per-event table
    d_resp = fed3.window_means(t, y, kept, *resp)
    d_base = fed3.window_means(t, y, kept, *base)
    tbl = pd.DataFrame({
        "#": np.arange(1, kept.size + 1),
        "clock time": [gt.fmt_clock(cs, v, decimals=0) for v in kept],
        "recording time": [gt.fmt_hms(v, 1) for v in kept],
        "baseline mean": np.round(d_base, 4), "response mean": np.round(d_resp, 4),
        "change": np.round(d_resp - d_base, 4),
    })
    if meal_mode:
        mm = meals.set_index("onset").reindex(kept)
        tbl.insert(3, "pellets in meal", mm["n_pellets"].to_numpy())
        tbl.insert(4, "meal (g)", np.round(mm["n_pellets"].to_numpy() * grams_each, 3))
        tbl.insert(5, "meal length (s)", np.round(mm["duration_s"].to_numpy(), 1))
    st.dataframe(tbl, hide_index=True, width="stretch", height=min(420, 40 + 35 * len(tbl)))
    gt.download_button("Download this table (CSV)", data=lambda: tbl.to_csv(index=False).encode(),
                       file_name=f"{animal}_{'meals' if meal_mode else 'pellets'}_aligned.csv",
                       mime="text/csv", key=f"fed_dl_{animal}_{meal_mode}")


def _all_animals(fed, sessions, grams_each, bin_min, ref, max_points, height_mult, config,
                 results, rec_of, roi, prepare_df):
    fig = go.Figure()
    rows = []
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#7c3aed", "#111827"]
    t_lo, t_hi = np.inf, -np.inf
    for i, a in enumerate(fed.animals):
        ps = fed3.to_seconds(fed.times(a, "pellet", sessions), ref)
        cov = fed.coverage_of(a, sessions)
        cov_s = list(zip(fed3.to_seconds(cov["start"], ref), fed3.to_seconds(cov["stop"], ref)))
        if ps.size == 0:
            continue
        t_lo, t_hi = min(t_lo, ps.min(), *(c[0] for c in cov_s)), max(t_hi, ps.max(), *(c[1] for c in cov_s))
        fig.add_trace(go.Scatter(x=np.r_[ps[0], ps], y=np.r_[0, np.arange(1, ps.size + 1)] * grams_each,
                                 mode="lines", line=dict(shape="hv", width=2, color=palette[i % len(palette)]),
                                 name=a, hovertemplate=f"{a}: %{{y:.2f}} g<extra></extra>"))
        meals = fed3.find_meals(ps, 60.0, 2)
        logged = sum(b - c for c, b in cov_s) / 3600.0
        rows.append({"animal": a, "pellets": ps.size, "food (g)": round(ps.size * grams_each, 3),
                     "hours logged": round(logged, 2),
                     "pellets / h logged": round(ps.size / logged, 2) if logged else np.nan,
                     "meals (≥2 pellets, gap ≤60 s)": len(meals),
                     "median meal (pellets)": float(np.median(meals["n_pellets"])) if len(meals) else np.nan,
                     "photometry": results[rec_of[a]]["name"] if a in rec_of else "—"})
    if not rows:
        st.info("No pellets in the selected sessions.")
        return
    allcov = []
    for a in fed.animals:
        cov = fed.coverage_of(a, sessions)
        allcov += list(zip(fed3.to_seconds(cov["start"], ref), fed3.to_seconds(cov["stop"], ref)))
    _add_gaps(fig, _gaps(allcov, t_lo, t_hi))
    _clock_axis(fig, t_lo, t_hi, ref)
    fig.update_yaxes(title_text="cumulative food (g)", rangemode="tozero")
    fig.update_xaxes(title_text="Clock time")
    _style(fig, int(height_mult * 520))
    gt.chart_block(fig, key="fed_all", max_points=max_points, clock_start=ref, config=config,
                   time_hover="clock")
    tbl = pd.DataFrame(rows)
    hs = fed3.health_summary(fed, sessions, [r["animal"] for r in rows])
    if len(hs) and (hs.drop(columns="animal").to_numpy(dtype=object) != 0).any():
        tbl = tbl.merge(hs[["animal", "jams", "JAMMED", "jam time (min)", "disconnects", "disconnected (min)",
                            "restarts", "email alerts"]], on="animal", how="left")
    st.dataframe(tbl, hide_index=True, width="stretch")
    th.explain("How to read this", "Grey: no FED logging for any animal. Meals in this table use the default "
               "definition; change it per animal in the other views. Jam / disconnect / restart columns come "
               "from the FED3 controller 2.0 status rows; see the FED health view.")


def _fed_health(fed, sessions, ref, max_points, height_mult, config, results, rec_of, prepare_df):
    """Timeline of every FED problem for every animal, with tables."""
    animals = fed.animals
    summ = fed3.health_summary(fed, sessions)
    has_any = len(fed.health) > 0 or len(fed.alerts) > 0
    if not has_any:
        st.info("No FED status information in these files. It is written by FED3 controller 2.0 with "
                "firmware PCCtrl-2.0 (jams, blocked pokes, SD card, restarts), by the controller "
                "(USB connects/disconnects) and by the email-alert program (alerts_log.csv).")
    c = st.columns([1.4, 1, 3])
    lane_mode = c[0].radio("Show", ["All animals", "One animal"], horizontal=True, key="fed_h_mode")
    show = animals if lane_mode == "All animals" else [c[1].selectbox("Animal", animals, key="fed_h_an")]

    # time range: everything logged for the shown animals
    lo, hi = [], []
    for a in show:
        cov = fed.coverage_of(a, sessions)
        if len(cov):
            lo.append(cov["start"].min())
            hi.append(cov["stop"].max())
        ev = fed.events[(fed.events["animal"] == a) & fed.events["session"].isin(sessions)]
        if len(ev):
            lo.append(ev["time"].min())
            hi.append(ev["time"].max())
    lo = [x for x in lo if pd.notna(x)]
    hi = [x for x in hi if pd.notna(x)]
    if not lo:
        st.info("Nothing logged for the selected sessions.")
        return
    t0, t1 = fed3.to_seconds([min(lo)], ref)[0], fed3.to_seconds([max(hi)], ref)[0]

    fig = go.Figure()
    cats = []
    shown_legend = set()
    for a in show:
        pre = f"{a} · " if len(show) > 1 else ""
        # logged time (green) and pellets (ticks) give the context
        cov = fed.coverage_of(a, sessions)
        cs_ = list(zip(fed3.to_seconds(cov["start"], ref), fed3.to_seconds(cov["stop"], ref)))
        cs_ = [(x, y) for x, y in cs_ if np.isfinite(x) and np.isfinite(y) and y > x]
        if cs_:
            xa = np.array([x for x, _ in cs_])
            xb = np.array([y for _, y in cs_])
            fig.add_trace(go.Bar(x=xb - xa, base=xa, y=[pre + "Logging"] * len(xa), orientation="h",
                                 marker=dict(color="rgba(22,163,74,0.30)", line_width=0), width=0.7,
                                 name="FED logged by the PC", legendgroup="cov",
                                 showlegend="cov" not in shown_legend,
                                 text=[_hover_span(ref, x, y) for x, y in cs_], textposition="none",
                                 hovertemplate="<b>logged</b><br>%{text}<extra></extra>"))
            shown_legend.add("cov")
        ps = fed3.to_seconds(fed.times(a, "pellet", sessions), ref)
        if ps.size:
            fig.add_trace(go.Scatter(x=ps, y=[pre + "Pellets"] * ps.size, mode="markers",
                                     marker=dict(symbol="line-ns-open", size=11, color=_PELLET,
                                                 line=dict(width=1.3, color=_PELLET)),
                                     name="pellet taken", legendgroup="pel",
                                     showlegend="pel" not in shown_legend,
                                     hovertemplate="pellet<extra></extra>"))
            shown_legend.add("pel")
        iv, pts = _health_sec(fed, a, sessions, ref)
        _health_lane(fig, iv, pts, ref, lane_prefix=pre, legend=True)
        cats += [pre + k for k in ["Events", "SD card", "Pokes", "USB", "Jam", "Pellets", "Logging"]]
    # one legend entry per kind, even with several animals
    seen = set()
    for tr in fig.data:
        key = tr.legendgroup or tr.name
        if key in seen:
            tr.showlegend = False
        elif tr.showlegend is not False:
            seen.add(key)
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(categoryorder="array", categoryarray=cats, showgrid=False, fixedrange=True,
                     autorange="reversed")
    _clock_axis(fig, t0, t1, ref)
    fig.update_xaxes(title_text="Clock time")
    _style(fig, int(height_mult * max(360, 150 + 24 * 7 * len(show))))
    fig.update_layout(hovermode="closest")
    gt.chart_block(fig, key="fed_health", max_points=max_points, clock_start=ref, config=config,
                   time_hover="clock")
    th.explain("How to read this",
               "Green: the PC was logging the FED. Ticks: pellets taken. Orange: clearing a jam; red: JAMMED "
               "(no pellet after 100 motor turns, so no food could be delivered); slate: USB disconnected "
               "(the FED kept running and saving to its SD card, but nothing reached the PC, so that time "
               "counts as not logged); yellow: a poke beam broken for over 30 s; purple: SD card error "
               "(the PC still recorded everything). ✕ red: the FED restarted (hover for the cause); "
               "◆ email alert sent; ● 'problem fixed' email. Use the 📏 ruler to measure any period.")

    st.markdown("**Per animal**")
    st.dataframe(summ[summ["animal"].isin(show)], hide_index=True, width="stretch")

    # every problem as one list
    rows = []
    for a in show:
        iv = fed3.health_intervals(fed, a, sessions)
        for r in iv.itertuples():
            rows.append({"animal": a, "what": r.label, "start": gt.fmt12(r.start, decimals=0),
                         "end": gt.fmt12(r.stop, decimals=0) + (" (still going)" if r.open else ""),
                         "duration": gt.fmt_hms(float(r.duration_s), 0), "session": r.session,
                         "_t": r.start, "detail": ""})
        for r in fed3.health_points(fed, a, sessions).itertuples():
            rows.append({"animal": a, "what": r.label, "start": gt.fmt12(r.time, decimals=0), "end": "",
                         "duration": "", "session": "", "_t": r.time,
                         "detail": r.detail if r.detail and r.detail != "nan" else ""})
    if rows:
        lst = pd.DataFrame(rows).sort_values("_t").drop(columns="_t")
        st.markdown(f"**Every FED problem and alert** ({len(lst)})")
        st.dataframe(lst, hide_index=True, width="stretch", height=min(460, 40 + 35 * len(lst)))
        gt.download_button("Download this list (CSV)", data=lambda: lst.to_csv(index=False).encode(),
                           file_name="fed_health_events.csv", mime="text/csv", key="fed_h_dl")
    else:
        st.success("No FED problems recorded for the selected sessions.")
    fb = int(summ["rows timed by PC receive"].sum()) if len(summ) else 0
    if fb:
        st.caption(f"{fb} row(s) had no PC_Timestamp (the FED had just restarted and was not yet re-synced); "
                   "they are timed by when the PC received them, normally within a few milliseconds.")
