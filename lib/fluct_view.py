"""Group view: fluctuation and ultradian rhythm, per animal, light vs dark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import fluctuation as fl
import graph_help as gh
import graph_tools as gt
import group_analysis as ga
import theme as th

PH_LABEL = {"light": "Light phase", "dark": "Dark phase", "whole": "Whole recording"}
PH_FILL = {"light": "rgba(250, 204, 21, 0.10)", "dark": "rgba(17, 24, 39, 0.08)"}
MEASURES = [
    ("sd", "SD", "Variability"),
    ("range_95_5", "range 95–5", "Variability"),
    ("peaks_per_h", "peaks per hour", "Peaks"),
    ("amplitude", "peak-to-trough", "Peaks"),
    ("interval_min", "time between peaks (min)", "Peaks"),
    ("interval_cv", "interval CV", "Peaks"),
    ("band_power", "rhythm power", "Spectrum"),
    ("relative_band", "rhythm share", "Spectrum"),
    ("dominant_period_h", "main period (h), if above chance", "Spectrum"),
    ("period_p", "main period: p vs smooth background", "Spectrum"),
    ("peak_period_h", "highest point in band (h), untested", "Spectrum"),
    ("rhythmicity", "rhythmicity index", "Autocorrelation"),
    ("acf_period_h", "repeat after (h)", "Autocorrelation"),
]
LABEL = {k: lab for k, lab, _ in MEASURES}


def _col(key, phase):
    return f"{LABEL[key]} · {phase}"


def _controls(norm_default):
    with st.container(border=True):
        c = st.columns([1.5, 1.25, 0.8, 0.8])
        norms = list(ga.NORMS)
        norm = c[0].selectbox("Measure on", norms, index=norms.index(norm_default) if norm_default in norms else 0,
                              key="fl_norm",
                              help="The signal chosen above (dF/F or z) is normalised this way before anything is "
                                   "measured. z-score (whole recording): every animal on its own scale, so animals "
                                   "with different brightness compare fairly. As recorded: dF/F in %.")
        split = c[1].radio("Split into", ["Light and dark phase", "Whole recording"], horizontal=False,
                           key="fl_split",
                           help=f"Lights off {gt.fmt_tod(gt.LIGHTS_OFF_H)}, on {gt.fmt_tod(gt.LIGHTS_ON_H)} "
                                "(sidebar → Graph display).")
        b0 = c[2].number_input("Rhythm from (h)", 0.25, 12.0, 1.0, 0.25, key="fl_b0",
                               help="Shortest period counted as the ultradian rhythm.")
        b1 = c[3].number_input("to (h)", 0.5, 24.0, 4.0, 0.25, key="fl_b1",
                               help="Longest period counted as the ultradian rhythm.")
        c2 = st.columns([0.95, 0.95, 1.55, 0.9])
        sm_peak = c2[0].number_input("Smoothing for peaks (min)", 1.0, 120.0, 10.0, 1.0, key="fl_smp",
                                     help="Peaks and troughs are found on the signal averaged over this window.")
        sm_var = c2[1].number_input("Smoothing for spread (min)", 0.5, 60.0, 5.0, 0.5, key="fl_smv",
                                    help="Light smoothing before the SD, the range and the autocorrelation, so "
                                         "single noisy samples do not count as fluctuation.")
        align = c2[2].radio("Window", gt.SM_ALIGN, index=1 if gt.SM_TRAILING else 0, key="fl_align",
                            horizontal=False,
                            help="Centred: mean of the window around each point (peaks stay at their true time). "
                                 "Past only: mean of the window before each point (never uses later data; peaks "
                                 "appear half a window later, their size and spacing do not change).")
        prom = c2[3].number_input("Peak threshold (× SD)", 0.1, 5.0, 0.5, 0.1, key="fl_prom",
                                  help="A peak must rise at least this many SDs of the recording above the dips on "
                                       "both sides. With z-scores, 0.5 = 0.5 z.")
    if b1 <= b0:
        st.warning("'Rhythm to' must be longer than 'from'.")
        b1 = b0 + 0.25
    return {"norm": norm, "split": split == "Light and dark phase", "band": (float(b0), float(b1)),
            "sm_peak": float(sm_peak), "sm_var": float(sm_var), "trailing": align == gt.SM_ALIGN[1],
            "prom": float(prom)}


def _compute(members, P, base_min, bl_end, alignment, ref):
    gv = __import__("group_view")
    cache = st.session_state.setdefault("_fl_cache", {})
    out = []
    for m in members:
        if m["t"] is None or len(m["t"]) < 50:
            continue
        key = (st.session_state.get("_res_gen", 0), m["name"], len(m["t"]), float(m["t"][0]), float(m["t"][-1]), str(m.get("cs")), P["norm"],
               P["split"], P["band"], P["sm_peak"], P["sm_var"], P["trailing"], P["prom"], gt.LIGHTS_OFF_H,
               gt.LIGHTS_ON_H, base_min, str(bl_end), alignment)
        if key not in cache:
            y = gv._normalised(m, P["norm"], base_min, bl_end, alignment, ref)
            cache[key] = fl.analyse_recording(m["t"], y, m["cs"], gt.LIGHTS_OFF_H, gt.LIGHTS_ON_H,
                                              smooth_min=P["sm_peak"], var_smooth_min=P["sm_var"],
                                              trailing=P["trailing"], prominence_sd=P["prom"], band_h=P["band"],
                                              split_phases=P["split"])
        if cache[key] is not None:
            out.append((m, cache[key]))
    if len(cache) > 400:
        st.session_state["_fl_cache"] = {}
    return out


def _table(res):
    rows = []
    for m, R in res:
        row = {"group": m["group"], "animal": m["animal"] or m["name"], "recording": m["name"]}
        for ph, v in R["phases"].items():
            row[f"hours · {ph}"] = round(v["hours"], 2)
            for k, _lab, _sec in MEASURES:
                row[_col(k, ph)] = v.get(k, np.nan)
        if "light" in R["phases"] and "dark" in R["phases"]:
            Lp, Dp = R["phases"]["light"], R["phases"]["dark"]
            for k in ("sd", "range_95_5"):
                d = Dp.get(k, np.nan)
                row[f"{LABEL[k]} · light ÷ dark"] = Lp.get(k, np.nan) / d if d and np.isfinite(d) and d > 0 else np.nan
            for k in ("sd", "range_95_5", "peaks_per_h", "amplitude", "band_power", "rhythmicity"):
                row[f"{LABEL[k]} · light − dark"] = Lp.get(k, np.nan) - Dp.get(k, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def _per_animal(tab, col):
    d = ga.per_animal_values(tab, col, True) if col in tab.columns else pd.DataFrame()
    return d


def _phase_dots(tab, key, phases, groups, ylab, plot_key, h, title=None):
    gv = __import__("group_view")
    fig = go.Figure()
    nG = max(1, len(groups))
    off = np.linspace(-0.18, 0.18, nG) if nG > 1 else np.array([0.0])
    animal_pts = {}
    for gi, g in enumerate(groups):
        col = gv.PALETTE[gi % len(gv.PALETTE)]
        for pi, ph in enumerate(phases):
            d = _per_animal(tab, _col(key, ph))
            if d.empty:
                continue
            v = d.loc[d["group"] == g, _col(key, ph)].to_numpy(float)
            units = d.loc[d["group"] == g, "unit"].astype(str).to_numpy()
            if v.size == 0:
                continue
            x0 = pi + off[gi]
            mean = float(np.mean(v))
            sem = float(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else 0.0
            fig.add_trace(go.Bar(x=[x0], y=[mean], width=0.32 / nG * 1.6, marker=dict(color=gv._rgba(col, 0.22),
                                 line=dict(color=col, width=2)), error_y=dict(type="data", array=[sem], color=col,
                                 thickness=2, width=8), name=g, legendgroup=g, showlegend=pi == 0,
                                 hovertemplate=f"{g} · {PH_LABEL[ph]}: mean %{{y:.3g}} ± {sem:.2g} (n = {v.size})"
                                               "<extra></extra>"))
            jit = np.random.default_rng(gi * 7 + pi).uniform(-0.05, 0.05, v.size)
            fig.add_trace(go.Scatter(x=x0 + jit, y=v, mode="markers", showlegend=False, legendgroup=g,
                                     marker=dict(color=col, size=9, line=dict(color="white", width=1)),
                                     customdata=units, hovertemplate="%{customdata}: %{y:.3g}<extra></extra>"))
            for u, xx, yy in zip(units, x0 + jit, v):
                animal_pts.setdefault((g, u), []).append((xx, yy, col))
    for (g, u), pts in animal_pts.items():
        if len(pts) > 1:
            fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines", showlegend=False,
                                     line=dict(color=pts[0][2], width=0.8), opacity=0.45, hoverinfo="skip"))
    fig.update_xaxes(tickvals=list(range(len(phases))), ticktext=[PH_LABEL[p] for p in phases],
                     range=[-0.6, len(phases) - 0.4])
    fig.update_layout(template="plotly_white", height=int(340 * h), margin=dict(l=70, r=20, t=46 if title else 20,
                      b=40), yaxis_title=ylab, bargap=0.2, barmode="overlay", font=dict(color="#111827"),
                      title=dict(text=title, x=0, font=dict(size=13)) if title else None,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=1, xanchor="right"))
    st.plotly_chart(fig, width="stretch", key=plot_key)


def _dot_row(tab, phases, groups, keys, h, prefix):
    cols = st.columns(len(keys))
    for c, (k, ylab) in zip(cols, keys):
        with c:
            _phase_dots(tab, k, phases, groups, ylab, f"{prefix}_{k}", h, title=_title(k))


def _band(fig, x, lo, hi, color, row=None, col=None):
    """Shaded ± band drawn only where both edges exist (no polygons across missing values)."""
    gv = __import__("group_view")
    x, lo, hi = (np.asarray(v, float) for v in (x, lo, hi))
    ok = np.isfinite(x) & np.isfinite(lo) & np.isfinite(hi)
    for a, b in fl.segments(ok):
        if b - a < 2:
            continue
        tr = go.Scatter(x=np.r_[x[a:b], x[a:b][::-1]], y=np.r_[hi[a:b], lo[a:b][::-1]], fill="toself",
                        fillcolor=gv._rgba(color, 0.18), line_width=0, hoverinfo="skip", showlegend=False)
        if row is not None:
            fig.add_trace(tr, row=row, col=col)
        else:
            fig.add_trace(tr)


def _title(k):
    t = LABEL[k]
    return t[:1].upper() + t[1:]


def _shade_phases(fig, tg, dark, row=None):
    if dark is None:
        return
    for a, b in fl.segments(dark):
        kw = dict(row=row, col=1) if row else {}
        fig.add_vrect(x0=tg[a], x1=tg[min(b, tg.size - 1)], fillcolor=PH_FILL["dark"], line_width=0, layer="below",
                      **kw)


def _peaks_trace(m, R, sig_label, h):
    tg = R["t"]
    fig = go.Figure()
    _shade_phases(fig, tg, R["dark"])
    pos = gt.gap_positions(tg)
    x0, y0 = gt.break_at([tg, R["grid"]], pos)
    x1, y1 = gt.break_at([tg, R["smooth"]], pos)
    fig.add_trace(go.Scatter(x=x0, y=y0, mode="lines", name="signal (30-s means)", line=dict(color="#94a3b8",
                             width=1), opacity=0.6, hovertemplate="%{y:.3g}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x1, y=y1, mode="lines", name="smoothed (peaks found on this)",
                             line=dict(color="#0072B2", width=2.2), hovertemplate="%{y:.3g}<extra></extra>"))
    if R["peaks"].size:
        fig.add_trace(go.Scatter(x=tg[R["peaks"]], y=R["smooth"][R["peaks"]], mode="markers", name="peak",
                                 marker=dict(symbol="triangle-up", size=11, color="#dc2626",
                                             line=dict(color="white", width=1)),
                                 customdata=R["prominences"],
                                 hovertemplate="peak · rises %{customdata:.3g} above the dips<extra></extra>"))
    if R["troughs"].size:
        fig.add_trace(go.Scatter(x=tg[R["troughs"]], y=R["smooth"][R["troughs"]], mode="markers", name="trough",
                                 marker=dict(symbol="triangle-down", size=10, color="#2563eb",
                                             line=dict(color="white", width=1)), hoverinfo="skip"))
    vals, labs = gt.axis_ticks(float(tg[0]), float(tg[-1]), m["cs"])
    fig.update_xaxes(tickvals=vals, ticktext=labs, title_text=gt.axis_title_for(m["cs"]))
    fig.update_layout(template="plotly_white", height=int(380 * h), margin=dict(l=70, r=20, t=50, b=80),
                      yaxis_title=sig_label, hovermode="x unified", font=dict(color="#111827"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    gt.hide_unified_title(fig)
    st.plotly_chart(fig, width="stretch", key="fl_peaks_trace")


def _group_curves(res, groups, phases, getter, x_key, h, ylab, xlab, key, log_x=False, band=None, x_range=None):
    gv = __import__("group_view")
    fig = make_subplots(rows=1, cols=len(phases), shared_yaxes=True, horizontal_spacing=0.06,
                        subplot_titles=[PH_LABEL[p] for p in phases])
    for pi, ph in enumerate(phases):
        if band is not None:
            fig.add_vrect(x0=band[0], x1=band[1], fillcolor="rgba(37, 99, 235, 0.08)", line_width=0, layer="below",
                          row=1, col=pi + 1)
        for gi, g in enumerate(groups):
            col = gv.PALETTE[gi % len(gv.PALETTE)]
            per_animal = {}
            xs = None
            for m, R in res:
                if m["group"] != g or ph not in R["phases"]:
                    continue
                cur = getter(R["phases"][ph])
                if cur is None:
                    continue
                x, y = cur
                xs = x
                per_animal.setdefault(m["animal"] or m["name"], []).append(y)
            if not per_animal or xs is None:
                continue
            with np.errstate(invalid="ignore"):
                M = np.vstack([np.nanmean(np.vstack(v), axis=0) for v in per_animal.values()])
            c, lo, hi, n = ga.group_stat(M, "Mean ± SEM")
            _band(fig, xs, lo, hi, col, row=1, col=pi + 1)
            fig.add_trace(go.Scatter(x=xs, y=c, mode="lines", line=dict(color=col, width=2.4),
                                     name=f"{g} (n = {M.shape[0]})", legendgroup=g, showlegend=pi == 0,
                                     hovertemplate=f"{g}: %{{y:.3g}} at %{{x:.2f}}<extra></extra>"),
                          row=1, col=pi + 1)
    fig.update_xaxes(title_text=xlab, type="log" if log_x else "linear")
    if log_x:
        fig.update_xaxes(tickvals=[0.25, 0.5, 1, 2, 4, 8, 12], ticktext=["0.25", "0.5", "1", "2", "4", "8", "12"])
    if x_range is not None:
        fig.update_xaxes(range=x_range)
    fig.update_yaxes(title_text=ylab, row=1, col=1)
    fig.update_layout(template="plotly_white", height=int(380 * h), margin=dict(l=70, r=20, t=60, b=60),
                      font=dict(color="#111827"), legend=dict(orientation="h", yanchor="bottom", y=1.1, x=0))
    for a in fig.layout.annotations:
        a.font = dict(size=13, color="#111827")
    st.plotly_chart(fig, width="stretch", key=key)


def _spec_getter(band):
    def g(v):
        sp = v.get("spectrum") or {}
        if not sp.get("ok"):
            return None
        f, p = sp["freq"], sp["psd"]
        sel = f > 0
        per = 1.0 / f[sel] / 3600.0
        keep = (per >= 0.2) & (per <= 12)
        y = (f[sel] * p[sel])[keep]
        order = np.argsort(per[keep])
        return per[keep][order], y[order]
    return g


def _acf_getter(v):
    ac = v.get("acf") or {}
    if not ac.get("ok"):
        return None
    return ac["lag_h"], ac["r"]


def _wavelet(res, P, sig_label, h):
    gv = __import__("group_view")
    names = [m["name"] for m, _ in res]
    pick = st.selectbox("Recording", names, key="fl_wav_rec")
    m, R = next((m, R) for m, R in res if m["name"] == pick)
    tg, g = R["t"], R["grid"]
    if tg.size < 60:
        st.info("Too short for a wavelet.")
        return
    gap = ~np.isfinite(g)
    y = np.where(gap, np.nanmean(g), g)
    periods = np.exp(np.linspace(np.log(0.25), np.log(min(12.0, (tg[-1] - tg[0]) / 3600.0 / 2)), 80))
    pw, per, coi, sc = fl.morlet_cwt(y, fl.GRID_SEC, periods)
    var = float(np.nanvar(g))
    Z = pw / var if var > 0 else pw
    Z = np.where(per[:, None] > coi[None, :], np.nan, Z)
    Z[:, gap] = np.nan
    step = max(1, tg.size // 1500)
    fig = go.Figure(go.Heatmap(x=tg[::step], y=per, z=Z[:, ::step], colorscale="Viridis", zmin=0,
                               zmax=float(np.nanpercentile(Z, 99)) if np.isfinite(Z).any() else 1,
                               colorbar=dict(title=dict(text="power ÷ variance", side="right"), thickness=12),
                               hovertemplate="period %{y:.2f} h<br>power %{z:.2f}<extra></extra>"))
    for a, b in fl.segments(R["dark"]) if R["dark"] is not None else []:
        fig.add_vrect(x0=tg[a], x1=tg[min(b, tg.size - 1)], fillcolor="rgba(255,255,255,0)", line=dict(
            color="#f8fafc", width=1, dash="dot"), layer="above")
    fig.add_hrect(y0=P["band"][0], y1=P["band"][1], line=dict(color="white", width=1, dash="dash"),
                  fillcolor="rgba(0,0,0,0)")
    vals, labs = gt.axis_ticks(float(tg[0]), float(tg[-1]), m["cs"])
    fig.update_xaxes(tickvals=vals, ticktext=labs, title_text=gt.axis_title_for(m["cs"]))
    fig.update_yaxes(type="log", title_text="rhythm period (h)", tickvals=[0.25, 0.5, 1, 2, 4, 8, 12],
                     ticktext=["0.25", "0.5", "1", "2", "4", "8", "12"])
    fig.update_layout(template="plotly_white", height=int(400 * h), margin=dict(l=70, r=20, t=30, b=80),
                      font=dict(color="#111827"))
    st.plotly_chart(fig, width="stretch", key="fl_wav_fig")
    gh.show("fl_wavelet", b0=P["band"][0], b1=P["band"][1])
    st.markdown("**Rhythm power through the day, per group**")
    groups = list(dict.fromkeys(m["group"] for m, _ in res))
    fig2 = go.Figure()
    bins = np.arange(0, 24.01, 0.5)
    for gi, grp in enumerate(groups):
        col = gv.PALETTE[gi % len(gv.PALETTE)]
        per_an = {}
        for mm, RR in res:
            if mm["group"] != grp or mm["cs"] is None:
                continue
            gg = RR["grid"]
            if np.isfinite(gg).sum() < 60:
                continue
            yy = np.where(np.isfinite(gg), gg, np.nanmean(gg))
            pr = np.exp(np.linspace(np.log(max(0.25, P["band"][0])), np.log(P["band"][1]), 24))
            pw2, per2, coi2, sc2 = fl.morlet_cwt(yy, fl.GRID_SEC, pr)
            bp = fl.band_power_over_time(pw2, sc2, per2, fl.GRID_SEC, P["band"])
            bp[(P["band"][1] > coi2) | ~np.isfinite(gg)] = np.nan
            cs = pd.Timestamp(mm["cs"])
            hod = (cs.hour + cs.minute / 60 + cs.second / 3600 + RR["t"] / 3600.0) % 24
            idx = np.digitize(hod, bins) - 1
            prof = np.array([np.nanmean(bp[idx == i]) if np.any((idx == i) & np.isfinite(bp)) else np.nan
                             for i in range(48)])
            per_an.setdefault(mm["animal"] or mm["name"], []).append(prof)
        if not per_an:
            continue
        with np.errstate(invalid="ignore"):
            M = np.vstack([np.nanmean(np.vstack(v), axis=0) for v in per_an.values()])
        c, lo, hi, n = ga.group_stat(M, "Mean ± SEM")
        xh = bins[:-1] + 0.25
        _band(fig2, xh, lo, hi, col)
        fig2.add_trace(go.Scatter(x=xh, y=c, mode="lines", line=dict(color=col, width=2.4),
                                  name=f"{grp} (n = {M.shape[0]})"))
    off, on = gt.LIGHTS_OFF_H % 24, gt.LIGHTS_ON_H % 24
    spans = [(off, on)] if off < on else [(off, 24), (0, on)]
    for a, b in spans:
        fig2.add_vrect(x0=a, x1=b, fillcolor=PH_FILL["dark"], line_width=0, layer="below")
    fig2.update_xaxes(range=[0, 24], tickvals=list(range(0, 25, 3)), ticktext=[gt.fmt_tod(v % 24) for v in
                                                                                 range(0, 25, 3)],
                      title_text="time of day")
    fig2.update_layout(template="plotly_white", height=int(320 * h), margin=dict(l=70, r=20, t=40, b=60),
                       yaxis_title=f"{P['band'][0]:g}–{P['band'][1]:g} h rhythm power", font=dict(color="#111827"),
                       legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig2, width="stretch", key="fl_wav_day")
    gh.show("fl_wavelet_day", b0=P["band"][0], b1=P["band"][1])


def _interaction(tab, groups):
    if len(groups) != 2:
        return None
    rows = []
    for k in ("sd", "range_95_5", "peaks_per_h", "amplitude", "band_power", "rhythmicity"):
        col = f"{LABEL[k]} · light − dark"
        if col not in tab.columns:
            continue
        d = ga.per_animal_values(tab, col, True)
        if d.empty:
            continue
        summ, tests = ga.compare_groups_values(d, col)
        r = {"measure": LABEL[k]}
        for _, s in summ.iterrows():
            r[f"{s['group']}: light − dark"] = s["mean"]
        for t_ in tests or []:
            nm = str(t_.get("test", ""))
            if "Welch" in nm:
                r["Welch p"] = t_.get("p")
            elif "Mann" in nm:
                r["Mann-Whitney p"] = t_.get("p")
        rows.append(r)
    return pd.DataFrame(rows) if rows else None


def render(members, norm_default, base_min, bl_end, alignment, ref, stat, sig_label, config, h):
    gv = __import__("group_view")
    st.caption("How much, and how regularly, each animal's signal goes up and down. Everything is measured per "
               "animal first (its recordings averaged), then the groups are compared, so a flat group average "
               "caused by animals peaking at different times is not mistaken for a flat signal.")
    P = _controls(norm_default)
    with st.spinner("Measuring each recording..."):
        res = _compute(members, P, base_min, bl_end, alignment, ref)
    if not res:
        st.info("No recordings long enough to measure.")
        return
    tab = _table(res)
    groups = list(dict.fromkeys(tab["group"]))
    phases = [p for p in ("light", "dark", "whole") if any(f"hours · {p}" in c for c in tab.columns)]
    hrs = {p: tab[f"hours · {p}"] for p in phases}
    short = [f"{r['recording']} ({p}: {r[f'hours · {p}']:.1f} h)" for p in phases for _, r in tab.iterrows()
             if 0 < r[f"hours · {p}"] < 2 * P["band"][1]]
    if any(not m["cs"] for m, _ in res) and P["split"]:
        st.caption("Recordings without clock time are measured as a whole.")
    if short:
        st.caption(":orange[Short stretches (less than twice the longest rhythm period): rhythm measures are "
                   "unreliable for] " + ", ".join(short[:8]) + (" …" if len(short) > 8 else ""))
    empty = [p for p in phases if (hrs[p] <= 0).all()]
    phases = [p for p in phases if p not in empty]
    if empty:
        st.caption(f"No data in the {', '.join(PH_LABEL[p].lower() for p in empty)} for these recordings.")
    sig_unit = "z" if P["norm"].startswith(("z", "Robust", "Baseline-centred")) else sig_label
    t_var, t_peak, t_spec, t_acf, t_wav, t_stat = st.tabs(
        ["Variability", "Peaks & troughs", "Rhythm power", "Regularity", "Wavelet over time", "Statistics"])
    with t_var:
        _dot_row(tab, phases, groups, [("sd", sig_unit), ("range_95_5", sig_unit)], h, "fl_var")
        gh.show("fl_variability", sm=P["sm_var"])
        if "light" in phases and "dark" in phases:
            cols = [c for c in tab.columns if c.endswith("light ÷ dark")]
            if cols:
                gv._group_compare_block(tab[["group", "animal", "recording"] + cols], "fl_ratio_cmp", h,
                                        default_metric=cols[0], title="Light ÷ dark, per animal")
    with t_peak:
        names = [m["name"] for m, _ in res]
        pick = st.selectbox("Check the detected peaks in", names, key="fl_peak_rec")
        m, R = next((m, R) for m, R in res if m["name"] == pick)
        _peaks_trace(m, R, sig_label if sig_unit != "z" else "z", h)
        st.caption(f"Peak threshold for this recording: rises at least {R['prominence_threshold']:.3g} "
                   f"({P['prom']:g} × its SD of {R['sd_recording']:.3g}) above the dips on both sides.")
        _dot_row(tab, phases, groups, [("peaks_per_h", "peaks / h"), ("amplitude", sig_unit),
                                       ("interval_cv", "CV")], h, "fl_pk")
        gh.show("fl_peaks", sm=P["sm_peak"], k=P["prom"])
    with t_spec:
        _group_curves(res, groups, phases, _spec_getter(P["band"]), "period", h,
                      "variance at each period", "rhythm period (h)", "fl_spec_fig", log_x=True, band=P["band"],
                      x_range=[np.log10(0.25), np.log10(12)])
        gh.show("fl_spectrum", b0=P["band"][0], b1=P["band"][1])
        _dot_row(tab, phases, groups, [("band_power", f"{sig_unit}²"), ("relative_band", "share (0–1)"),
                                       ("dominant_period_h", "h")], h, "fl_sp")
    with t_acf:
        _group_curves(res, groups, phases, _acf_getter, "lag", h, "autocorrelation r", "shift (h)", "fl_acf_fig",
                      band=P["band"])
        gh.show("fl_acf")
        _dot_row(tab, phases, groups, [("rhythmicity", "r at first repeat"), ("acf_period_h", "h")], h, "fl_ac")
    with t_wav:
        _wavelet(res, P, sig_label, h)
    with t_stat:
        st.caption("Every measure, one row per recording. Pick a measure to compare the groups; the animal is the "
                   "unit.")
        st.dataframe(tab.round(4), hide_index=True, width="stretch")
        gt.download_button("Download the table (CSV)", data=gt.csv_bytes(tab),
                           file_name="fluctuation_measures.csv", mime="text/csv", key="fl_dl")
        num = [c for c in tab.columns if c not in ("group", "animal", "recording") and not c.startswith("hours")]
        default = next((c for c in num if c.startswith("SD · light")), num[0] if num else None)
        gv._group_compare_block(tab, "fl_cmp", h, default_metric=default, title="Compare groups")
        it = _interaction(tab, groups)
        if it is not None:
            st.markdown("**Does the light-phase change differ between the groups?** (light − dark per animal, "
                        "compared between the groups; for two groups this is the group × phase interaction)")
            st.dataframe(it.round(4), hide_index=True, width="stretch")
        gh.show("fl_stats")
    th.explain("How every number is calculated", _METHODS.format(b0=P["band"][0], b1=P["band"][1],
                                                                 sm=P["sm_peak"], smv=P["sm_var"], k=P["prom"]))


_METHODS = r"""
**Preparation.** Each recording is normalised as chosen ("Measure on"), averaged into 30-s bins (empty bins stay empty;
nothing is drawn or measured across gaps), and split into light and dark phase by its clock time.

**Variability.** After a {smv:g}-min moving mean: **SD** (n − 1) of all bins in the phase, and the **robust range**
= 95th − 5th percentile (the band that holds the middle 90 % of the values; single spikes cannot set it).
**Light ÷ dark** divides an animal's light value by its own dark value.

**Peaks.** On a {sm:g}-min moving mean, a peak is a local maximum that rises at least {k:g} × the recording's SD above
the higher of the two dips on either side (its *prominence*, `scipy.signal.find_peaks`). **Peaks per hour** = peaks in
the phase ÷ hours of data in the phase. **Peak-to-trough** = median prominence (median, so a peak cut by the start of a
phase does not drag it down). **Interval** = time between neighbouring peaks inside one stretch without gaps;
**CV** = SD ÷ mean of the intervals (0 = clockwork, around 0.5 or more = irregular).

**Rhythm power.** For every uninterrupted stretch of the phase at least {b1:g} h long (gaps under 10 min filled by
straight lines): linear trend removed, Hann window, power spectral density (`scipy.signal.periodogram`, density
scaling), stretches averaged weighted by length. **Rhythm power** = area of the spectrum between periods {b0:g} and
{b1:g} h = the variance carried by those rhythms (a pure wave of height A gives A²/2). **Rhythm share** = that area ÷ the
area at all periods. **Main period** = the period with the most power between {b0:g}/2 and 2 × {b1:g} h. The graph
shows frequency × power on a log period axis, so equal areas mean equal variance.

**Regularity.** Autocorrelation of the {smv:g}-min smoothed signal (each stretch's mean removed), pooled over the phase's
stretches: r(shift) = mean of x(t)·x(t + shift) ÷ variance, using only pairs inside the same stretch.
**Rhythmicity index** = r at the first peak after the first dip (a regular wave repeats: high r; random bumps: near 0).
**Repeat after** = that shift.

**Wavelet.** Complex Morlet wavelet (ω₀ = 6), Torrence & Compo (1998): power at each moment and period, divided by the
recording's variance. The pale region near the start and end (cone of influence) is left out. **Rhythm power through the
day** = scale-averaged wavelet power over {b0:g}–{b1:g} h (Torrence & Compo eq. 24, the band's variance at each moment),
averaged in 30-min bins of the time of day per animal, then mean ± SEM per group.

**Past-only window.** With "Past only" every moving mean uses only the window before each point. Sizes, rates and
intervals are unchanged; peaks are placed half a window later.

**Checked** on test signals with known answers (a 2-h wave of height A: SD = A/√2, 0.5 peaks per hour, peak-to-trough
2A, interval 120 min with CV ≈ 0, rhythm power A²/2, main period 2 h, rhythmicity ≈ 1 at 2 h, wavelet band power A²/2).
"""
