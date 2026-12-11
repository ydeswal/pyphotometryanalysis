"""Linear maze analysis sections: door to trial end, first success vs failures, retrieval, slopes."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import graph_tools as gt
import linear_maze as lm
import maze_view as mv
import theme as th

BASELINES = ["First minutes of the recording (pre-test)", "Seconds before each door opening"]
BASELINE_NORM = {BASELINES[0]: lm.NORMS[1], BASELINES[1]: lm.NORMS[2]}
WHOLE = "Whole recording (the app's z-score)"
OK_COL, BAD_COL = mv.OUTCOME_COLORS["retrieved"], mv.OUTCOME_COLORS["not_retrieved"]
INK = "#111827"

ABOUT_BASELINE = (
    "**How the signal is scaled (z-score).** Every trace is dF/F turned into a z-score: "
    "z = (dF/F − baseline mean) ÷ baseline SD, so 0 is the baseline level and 1 is one baseline standard "
    "deviation above it. You choose what the baseline is:\n\n"
    "- **First minutes of the recording (pre-test)**: the quiet period at the start, before any pup is in "
    "the maze (the first 5 minutes by default). One baseline per recording, so all of a mouse's trials are "
    "on the same scale and a slow drift across the session stays visible. The window never runs past the "
    "first door opening.\n"
    "- **Seconds before each door opening**: each trial has its own baseline, a short window just before "
    "its door opens (20 s by default; set *from 20 to 10* to use the window from 20 s to 10 s before the "
    "door). Every trial then starts near 0, which removes drift between trials and shows the change the "
    "door opening causes.\n\n"
    "The baseline windows used are listed under the graphs and in the table.")


def _hid(text):
    return hashlib.md5(str(text).encode()).hexdigest()[:8]


def _baseline_controls(key, cols, whole=False):
    """Baseline choice + its window. -> dict for `_cut`."""
    opts = BASELINES + ([WHOLE] if whole else [])
    which = cols[0].selectbox("Baseline for the z-score", opts, key=f"{key}_bl",
                              help="Pre-test: mean and SD of the quiet first minutes of the recording. "
                                   "Before each door: mean and SD of a short window before that trial's "
                                   "door opens.")
    b = {"which": which, "mode": BASELINE_NORM.get(which, lm.NORMS[0]), "pre_a": 0.0, "pre_b": 300.0,
         "door_base": 20.0, "door_gap": 0.0}
    if which == BASELINES[0]:
        b["pre_a"] = cols[1].number_input("Baseline from (s)", 0.0, 3600.0, 0.0, 10.0, key=f"{key}_pa",
                                          help="Seconds from the start of the recording.")
        b["pre_b"] = cols[2].number_input("Baseline to (s)", 10.0, 3600.0, 300.0, 10.0, key=f"{key}_pb",
                                          help="300 s = the first 5 minutes. It never runs past the first "
                                               "door opening of that recording.")
    elif which == BASELINES[1]:
        b["door_base"] = cols[1].number_input("From (s before door)", 2.0, 300.0, 20.0, 5.0, key=f"{key}_db",
                                              help="The baseline window starts this many seconds before "
                                                   "the door opens.")
        b["door_gap"] = cols[2].number_input("To (s before door)", 0.0, 290.0, 0.0, 5.0, key=f"{key}_dg",
                                             help="...and ends this many seconds before the door. 0 = at "
                                                  "the door. From 20 to 10 = the window 20 to 10 s before.")
        b["door_gap"] = min(b["door_gap"], b["door_base"] - 1.0)
    b["ylab"] = lm.NORM_SHORT[b["mode"]]
    return b


def _baseline_caption(b, ctx, info):
    if b["which"] == BASELINES[0]:
        return "Pre-test baseline: " + "; ".join(
            f"{ctx['label_of'][n]} {lm.mmss(b['pre_a'])}–{lm.mmss(pb)}" for n, pb in info.items()) + "."
    if b["which"] == BASELINES[1]:
        return (f"Baseline of every trial: from {b['door_base']:g} s to {b['door_gap']:g} s before its own "
                "door opening.")
    return "z-score of the whole recording (mean and SD of the entire trace)."


def _cut(ctx, n, b, align_col, pre, post, clip=None, kinds=("pup",)):
    """(grid, rows, pre-test end) for one recording, or None when it has no signal."""
    sig = mv._signals(ctx["by_name"][n], ctx["roi"])
    if sig is None:
        st.warning(f"{n}: no dF/F column found for ROI '{ctx['roi']}'.")
        return None
    t, dff, z = sig
    tr = lm.trials_for(ctx["ev"], n, include_chow=True)
    first_door = tr.loc[tr["kind"] == "pup", "start_s"].min()
    pb = min(b["pre_b"], first_door) if np.isfinite(first_door) else b["pre_b"]
    tr = tr[tr["kind"].isin(kinds)]
    grid, rows = lm.trial_traces(t, dff, z, tr, b["mode"], align_col, pre, post, b["pre_a"], pb,
                                 b["door_base"], door_gap=b["door_gap"], clip=clip)
    return grid, rows, pb


def _n_smooth(grid, seconds):
    dt = float(np.median(np.diff(grid))) if len(grid) > 1 else 0.05
    return int(round(seconds / max(dt, 1e-6)))


def _yrange(arrays):
    v = np.concatenate([a[np.isfinite(a)] for a in arrays]) if arrays else np.array([])
    if not len(v):
        return None
    lo, hi = float(v.min()), float(v.max())
    pad = 0.06 * (hi - lo or 1.0)
    return [lo - pad, hi + pad]


def _layout(fig, title, xlab, ylab, h, yr=None, legend=True):
    th.style_figure(fig, height=h, showlegend=legend)
    fig.update_layout(title=dict(text=title, font=dict(size=14)), hovermode="closest",
                      legend=dict(orientation="h", yref="container", yanchor="bottom", y=0.0, x=0,
                                  font=dict(size=11)),
                      margin=dict(l=58, r=14, t=44, b=128 if legend else 54))
    fig.update_xaxes(title_text=xlab)
    fig.update_yaxes(title_text=ylab, range=yr)
    return fig


def _band(fig, x, mean, sem, color, name, width=2.2, **kw):
    ok = np.isfinite(mean) & np.isfinite(sem)
    if ok.any():
        xx, lo, hi = x[ok], (mean - sem)[ok], (mean + sem)[ok]
        r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
        fig.add_trace(go.Scatter(x=np.concatenate([xx, xx[::-1]]), y=np.concatenate([hi, lo[::-1]]),
                                 fill="toself", fillcolor=f"rgba({r},{g},{b},0.18)", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False, name=f"{name} ± SEM"), **kw)
    fig.add_trace(go.Scatter(x=x, y=mean, mode="lines", name=name, line=dict(color=color, width=width),
                             hovertemplate="%{x:.1f} s: %{y:.2f}<extra>" + name + "</extra>"), **kw)


def _mean_sem(M):
    M = np.atleast_2d(M)
    with np.errstate(invalid="ignore"):
        cnt = np.sum(np.isfinite(M), axis=0)
        mean = np.where(cnt > 0, np.nansum(M, axis=0) / np.maximum(cnt, 1), np.nan)
        sd = np.sqrt(np.where(cnt > 1, np.nansum((M - mean) ** 2, axis=0) / np.maximum(cnt - 1, 1), np.nan))
    return mean, sd / np.sqrt(np.maximum(cnt, 1)), cnt


def _title(ctx, n):
    c = ctx["cond_of"][n]
    return ctx["label_of"][n] + (f" · {c}" if c else "")


def _grid_of_charts(ctx, names, make, per_row, key):
    for i in range(0, len(names), per_row):
        cols = st.columns(per_row)
        for col, n in zip(cols, names[i:i + per_row]):
            with col:
                fig = make(n)
                if fig is not None:
                    st.plotly_chart(fig, width="stretch", config=ctx["config"], key=f"{key}_{_hid(n)}")


def _table(tab, file_name, key, label="Download this table (CSV)"):
    num = [c for c in tab.columns if tab[c].dtype.kind == "f"]
    st.dataframe(tab.style.format({c: "{:.3f}" for c in num}, na_rep=""), hide_index=True, width="stretch")
    gt.download_button(label, lambda: gt.csv_bytes(tab), file_name=file_name, mime="text/csv", key=key)


def _trial_name(r):
    return f"Trial {r['trial']} · {lm.OUTCOME_LABEL.get(r['outcome'], '').lower()}"


PEAK_SMOOTH_S = 1.0


def _win_stats(grid, y, a, b):
    """(mean, peak) of y between a and b seconds. The mean uses the raw samples. The peak is the
    highest 1-second average, so a single noisy 20 Hz sample cannot set it."""
    m = (grid >= a) & (grid <= b) & np.isfinite(y)
    if not m.any():
        return np.nan, np.nan
    ys = lm.smooth(np.where(m, y, np.nan), max(_n_smooth(grid, PEAK_SMOOTH_S), 1))
    return float(np.mean(y[m])), float(np.nanmax(ys[m]))


# ---------------------------------------------------------------------------------------------
# Door to trial end
# ---------------------------------------------------------------------------------------------

def door_section(ctx):
    th.explain("About this view",
               "**What you see.** One graph per mouse. Each line is one pup trial, cut out of the recording "
               "from shortly before its door opens to the **end of that trial** (the retrieval, or the moment "
               "a failed trial was stopped). This is the same idea as the meal graphs: every trial is lined "
               "up on its own start, here the door opening, so time 0 is always *door opens*.\n\n"
               "**Where the times come from.** Door, reach and retrieval times are the ones typed into the "
               "lab's event sheet (minutes:seconds from the start of the recording). The table under "
               "*Event times* shows them and can be edited.\n\n"
               "**Colours and marks.** Blue lines are retrieved trials, orange lines are trials without a "
               "retrieval. ▲ marks the moment the mouse reached the pup, ● the retrieval, ✕ the end of a "
               "trial without retrieval. A line stops where its trial ends, so short lines are quick "
               "retrievals.\n\n" + ABOUT_BASELINE + "\n\n"
               "**Best-fit lines.** Tick *Best-fit lines* to draw a straight line through each trial from "
               "the door to the trial's end. Its slope (z per minute) and R² are in the table.\n\n"
               "**Table.** Mean and peak are measured from the door opening to the end of the trial. The "
               "mean uses the raw signal; the peak is the highest 1-second average, so one noisy sample "
               "cannot set it. Longer trials have more chances for a high peak, so compare peaks between "
               "trials of similar length. *Before door* is the mean of the seconds shown before time 0.",
               )
    c = st.columns([2.2, 1, 1, 1, 1])
    b = _baseline_controls("mzd", c)
    pre = c[3].number_input("Seconds before door", 0.0, 300.0, 30.0, 5.0, key="mzd_pre")
    tail = c[4].number_input("Seconds after trial end", 0.0, 120.0, 0.0, 5.0, key="mzd_tail",
                             help="How much of the signal after the retrieval / end of the trial to keep.")
    c = st.columns([1, 1.3, 1, 1, 1, 1])
    smooth_s = c[0].number_input("Smooth lines (s)", 0.0, 30.0, 1.0, 0.5, key="mzd_smooth",
                                 help="Moving average on the drawn lines only; the numbers use the raw signal.")
    show = c[1].selectbox("Show", mv.SHOW, key="mzd_show")
    per_row = int(c[2].number_input("Graphs per row", 1, 4, 2, 1, key="mzd_cols"))
    fits = c[3].checkbox("Best-fit lines", False, key="mzd_fit",
                         help="A straight line through each trial from door to trial end (dashed).")
    same_y = c[4].checkbox("Same y-axis", True, key="mzd_samey")
    marks = c[5].checkbox("Mark events", True, key="mzd_marks")

    ev = ctx["ev"]
    pup = ev[(ev["kind"] == "pup") & np.isfinite(ev["start_s"]) & np.isfinite(ev["end_s"])]
    if pup.empty:
        st.info("No trial has both a door time and an end time.")
        return
    post = float((pup["end_s"] - pup["start_s"]).max()) + tail
    data, info = {}, {}
    for n in ctx["recs"]:
        got = _cut(ctx, n, b, "start_s", pre, post, clip=(pre, tail))
        if got is None:
            continue
        grid, rows, pb = got
        rows = [r for r in rows if np.isfinite(r["end_s"]) and mv._passes(r, show)]
        if rows:
            data[n] = (grid, rows)
            info[n] = pb
    if not data:
        st.info("No trials to show with this filter.")
        return
    ns = _n_smooth(next(iter(data.values()))[0], smooth_s)
    yr = _yrange([lm.smooth(r["y"], ns) for g, rows in data.values() for r in rows]) if same_y else None
    h = int(400 * ctx["height_mult"])

    def make(n):
        grid, rows = data[n]
        fig = go.Figure()
        for r in rows:
            col = BAD_COL if r["outcome"] == "not_retrieved" else mv.OUTCOME_COLORS.get(r["outcome"], OK_COL)
            name = _trial_name(r) + f" · {r['latency_end_s']:.0f} s"
            y = lm.smooth(r["y"], ns)
            fig.add_trace(go.Scatter(x=grid, y=y, mode="lines", name=name, legendgroup=name,
                                     line=dict(color=col, width=1.5),
                                     hovertemplate="%{x:.1f} s: %{y:.2f}<extra>" + name + "</extra>"))
            if marks:
                for k, sym, what in (("reach_s", "triangle-up", "reaches the pup"),
                                     ("end_s", "circle" if r["outcome"] == "retrieved" else "x",
                                      "retrieved" if r["outcome"] == "retrieved" else "trial ends")):
                    x = r["rel"].get(k)
                    if x is None or not np.isfinite(x):
                        continue
                    fig.add_trace(go.Scatter(x=[x], y=[np.interp(x, grid, np.where(np.isfinite(y), y, np.nan))],
                                             mode="markers", legendgroup=name, showlegend=False,
                                             marker=dict(symbol=sym, size=10, color=col,
                                                         line=dict(color="#ffffff", width=1.2)),
                                             hovertemplate=f"{name}: {what} at %{{x:.0f}} s<extra></extra>"))
            if fits and np.isfinite(r["slope_per_min"]):
                xs = np.array([r["fit_from"], r["fit_to"]])
                fig.add_trace(go.Scatter(x=xs, y=r["fit_intercept"] + r["slope_per_min"] * xs / 60.0,
                                         mode="lines", legendgroup=name, showlegend=False,
                                         line=dict(color=col, width=2.4, dash="dash"),
                                         hovertemplate=f"{name}: slope {r['slope_per_min']:+.2f} per min, "
                                                       f"R² {r['fit_r2']:.2f}<extra></extra>"))
        fig.add_vline(x=0, line=dict(color="#64748b", width=1, dash="dot"))
        _layout(fig, _title(ctx, n), "Seconds from door opening", b["ylab"], h, yr)
        fig.update_xaxes(range=[-pre, post])
        return fig

    _grid_of_charts(ctx, list(data), make, per_row, "mzd_fig")
    st.caption(_baseline_caption(b, ctx, info) + " Time 0 = door opens; each line ends "
               + (f"{tail:g} s after " if tail else "at ") + "the end of its trial.")
    out = []
    for n, (grid, rows) in data.items():
        for r in rows:
            mean, peak = _win_stats(grid, r["y"], 0.0, r["rel"]["end_s"])
            out.append({"mouse": ctx["label_of"][n], "condition": ctx["cond_of"][n], "trial": r["trial"],
                        "outcome": lm.OUTCOME_LABEL.get(r["outcome"], ""), "door opens": lm.mmss(r["start_s"]),
                        "trial length (s)": r["latency_end_s"], "mean before door": r["mean_before"],
                        "mean door to end": mean, "peak door to end": peak,
                        "slope (per min)": r["slope_per_min"], "R²": r["fit_r2"],
                        "baseline mean dF/F (%)": 100 * r.get("baseline_mean", np.nan),
                        "baseline SD dF/F (%)": 100 * r.get("baseline_sd", np.nan), "recording": n})
    st.markdown("##### Every trial, door to end")
    _table(pd.DataFrame(out), "linear_maze_door_to_end.csv", "mzd_dl")


# ---------------------------------------------------------------------------------------------
# First success vs failures
# ---------------------------------------------------------------------------------------------

MEASURE = ["Matched window (door to the first success's retrieval)", "Whole trial (door to end)",
           "First seconds after the door"]


def first_success_table(ctx, b, pre, measure=None, first_s=30.0):
    """(per-mouse table, {recording: (grid, first row, failure rows)}, pre-test ends).

    Mice without both a retrieved and a not-retrieved trial are in the table with `skipped` filled."""
    measure = measure or MEASURE[0]
    ev = ctx["ev"]
    pup = ev[(ev["kind"] == "pup") & np.isfinite(ev["start_s"]) & np.isfinite(ev["end_s"])]
    post = float((pup["end_s"] - pup["start_s"]).max()) if len(pup) else 180.0
    out, data, info = [], {}, {}
    for n in ctx["recs"]:
        first, fails, reason = lm.first_success_split(lm.trials_for(ev, n))
        row = {"mouse": ctx["label_of"][n], "condition": ctx["cond_of"][n],
               "first success (trial)": "" if first is None else str(first["trial"]),
               "failed trials": ", ".join(str(f["trial"]) for f in fails), "n failures": len(fails)}
        got = None if reason else _cut(ctx, n, b, "start_s", pre, post, clip=(pre, 0.0))
        if got is None:
            out.append({**row, "skipped": reason or "no signal", "recording": n})
            continue
        grid, rows, pb = got
        by_trial = {str(r["trial"]): r for r in rows}
        s = by_trial.get(str(first["trial"]))
        f = [by_trial[str(x["trial"])] for x in fails if str(x["trial"]) in by_trial]
        if s is None or not f:
            out.append({**row, "skipped": "trial times missing", "recording": n})
            continue

        limit = {MEASURE[0]: s["rel"]["end_s"], MEASURE[1]: np.inf, MEASURE[2]: first_s}[measure]

        def stats(r):
            return _win_stats(grid, r["y"], 0.0, min(r["rel"]["end_s"], limit))

        sm, sp = stats(s)
        fm, fp = (float(np.nanmean(v)) for v in zip(*[stats(r) for r in f]))
        out.append({**row, "first success time to retrieve (s)": s["latency_end_s"],
                    "window after door (s)": float(limit) if np.isfinite(limit) else np.nan,
                    "mean z, first success": sm, "mean z, failures": fm, "difference in mean z": sm - fm,
                    "peak z, first success": sp, "peak z, failures": fp, "difference in peak z": sp - fp,
                    "skipped": "", "recording": n})
        data[n] = (grid, s, f)
        info[n] = pb
    cols = ["mouse", "condition", "first success (trial)", "failed trials", "n failures",
            "first success time to retrieve (s)", "window after door (s)", "mean z, first success",
            "mean z, failures",
            "difference in mean z", "peak z, first success", "peak z, failures", "difference in peak z",
            "skipped", "recording"]
    return pd.DataFrame(out, columns=cols), data, info


def first_section(ctx):
    th.explain("About this view",
               "**What you see.** For each mouse, its **first successful trial** (the lowest-numbered trial "
               "marked retrieved, thick blue line) against **all of that mouse's unsuccessful trials** (thin "
               "orange lines, with their mean as a dark orange line). Every trial is lined up on its door "
               "opening (time 0) and runs to the end of that trial.\n\n"
               "**The numbers.** For every trial the mean z and the peak z are measured after the door "
               "opening. By default the window is **matched**: it runs from the door to the moment of the "
               "first success's retrieval, and the *same number of seconds* is used for that mouse's failed "
               "trials. This matters because a failed trial lasts about 3 minutes and a retrieval only "
               "seconds: a longer window gives a higher peak by chance alone and mixes in signal from long "
               "after the door. You can also measure over each whole trial or over a fixed number of seconds. "
               "The mean uses the raw signal; the peak is the highest 1-second average. Failures are "
               "averaged within the mouse, then *difference = first success − failures*. One row per mouse, "
               "so each mouse counts once. With this few mice, read the differences as descriptive.\n\n"
               "**Skipped mice.** A mouse needs at least one retrieved and one not-retrieved trial. Mice "
               "that have only one kind are listed as skipped, with the reason, and stay in the downloaded "
               "table.\n\n" + ABOUT_BASELINE)
    c = st.columns([2.2, 1, 1, 1, 1])
    b = _baseline_controls("mzf", c)
    pre = c[3].number_input("Seconds before door", 0.0, 300.0, 30.0, 5.0, key="mzf_pre")
    smooth_s = c[4].number_input("Smooth lines (s)", 0.0, 30.0, 1.0, 0.5, key="mzf_smooth")
    c = st.columns([1.6, 1, 1, 2.4])
    measure = c[0].selectbox("Measure mean and peak over", MEASURE, key="mzf_measure",
                             help="Matched window: door to the first success's retrieval time, and the "
                                  "same number of seconds for that mouse's failed trials (recommended, "
                                  "because windows of equal length are compared). Whole trial: door to "
                                  "the end of each trial (failed trials are much longer). First seconds: "
                                  "the same fixed window after the door for every trial.")
    first_s = c[1].number_input("Seconds after door", 5.0, 600.0, 30.0, 5.0, key="mzf_first",
                                disabled=measure != MEASURE[2])
    per_row = int(c[2].number_input("Graphs per row", 1, 4, 2, 1, key="mzf_cols"))
    tab, data, info = first_success_table(ctx, b, pre, measure, first_s)
    skipped = tab[tab["skipped"] != ""]
    if len(skipped):
        th.note("Skipped (needs one retrieved and one not-retrieved trial): "
                + "; ".join(f"<b>{r.mouse}</b>, {r.skipped}" for r in skipped.itertuples()), kind="warn")
    if not data:
        st.info("No mouse has both a retrieved and a not-retrieved trial.")
        _table(tab, "linear_maze_first_success_vs_failures.csv", "mzf_dl")
        return
    ns = _n_smooth(next(iter(data.values()))[0], smooth_s)
    yr = _yrange([lm.smooth(r["y"], ns) for g, s, f in data.values() for r in [s] + f])
    h = int(400 * ctx["height_mult"])

    def make(n):
        grid, s, f = data[n]
        fig = go.Figure()
        for r in f:
            fig.add_trace(go.Scatter(x=grid, y=lm.smooth(r["y"], ns), mode="lines", opacity=0.75,
                                     name=f"Failed: trial {r['trial']}", line=dict(color=BAD_COL, width=1.1),
                                     hovertemplate="%{x:.1f} s: %{y:.2f}<extra>failed trial "
                                                   + str(r["trial"]) + "</extra>"))
        if len(f) > 1:
            m, _, _ = _mean_sem(np.vstack([r["y"] for r in f]))
            fig.add_trace(go.Scatter(x=grid, y=lm.smooth(m, ns), mode="lines", name=f"Mean of {len(f)} failures",
                                     line=dict(color=mv.MEAN_COLORS["not_retrieved"], width=2.2),
                                     hovertemplate="%{x:.1f} s: %{y:.2f}<extra>mean of failures</extra>"))
        fig.add_trace(go.Scatter(x=grid, y=lm.smooth(s["y"], ns), mode="lines",
                                 name=f"First success: trial {s['trial']} ({s['latency_end_s']:.0f} s)",
                                 line=dict(color=OK_COL, width=2.6),
                                 hovertemplate="%{x:.1f} s: %{y:.2f}<extra>first success</extra>"))
        fig.add_vline(x=0, line=dict(color="#64748b", width=1, dash="dot"))
        if measure != MEASURE[1]:
            fig.add_vrect(x0=0, x1=first_s if measure == MEASURE[2] else s["rel"]["end_s"],
                          fillcolor="rgba(100,116,139,0.10)", line_width=0, layer="below")
        _layout(fig, _title(ctx, n), "Seconds from door opening", b["ylab"], h, yr)
        fig.update_xaxes(range=[-pre, float(grid[-1])])
        return fig

    _grid_of_charts(ctx, list(data), make, per_row, "mzf_fig")
    st.caption(_baseline_caption(b, ctx, info))

    used = tab[tab["skipped"] == ""]
    if len(used):
        st.markdown("##### First success against failures, one line per mouse")
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Mean z", "Peak z"], horizontal_spacing=0.12)
        conds = list(dict.fromkeys(c_ or "not given" for c_ in used["condition"]))
        seen = set()
        for r in used.itertuples(index=False):
            row = dict(zip(used.columns, r))
            cname = row["condition"] or "not given"
            col = mv.COND_COLORS[conds.index(cname) % len(mv.COND_COLORS)] if len(conds) > 1 else INK
            for ci, k in enumerate(("mean z", "peak z"), start=1):
                fig.add_trace(go.Scatter(
                    x=["Failures", "First success"], y=[row[f"{k}, failures"], row[f"{k}, first success"]],
                    mode="lines+markers+text", text=["", row["mouse"]], textposition="middle right",
                    textfont=dict(size=10, color=col), line=dict(color=col, width=1.4),
                    marker=dict(size=8, color=col), name=cname, legendgroup=cname,
                    showlegend=len(conds) > 1 and ci == 1 and cname not in seen,
                    hovertemplate=row["mouse"] + ": %{y:.2f}<extra>%{x}</extra>"), row=1, col=ci)
            seen.add(cname)
        th.style_figure(fig, height=int(380 * ctx["height_mult"]), showlegend=len(conds) > 1)
        fig.update_yaxes(title_text=b["ylab"], row=1, col=1)
        fig.update_xaxes(range=[-0.35, 1.6])
        fig.update_layout(margin=dict(l=58, r=14, t=50, b=90),
                          legend=dict(orientation="h", yref="container", yanchor="bottom", y=0.0, x=0,
                                      font=dict(size=11)))
        st.plotly_chart(fig, width="stretch", config=ctx["config"], key="mzf_pairs")
    st.markdown("##### Per-mouse differences")
    _table(tab, "linear_maze_first_success_vs_failures.csv", "mzf_dl")
    st.caption(f"Signal: {b['ylab']}. Measured over: "
               + {MEASURE[0]: "door opening to the first success's retrieval time, the same number of "
                              "seconds for the failed trials (grey band)",
                  MEASURE[1]: "door opening to the end of each trial",
                  MEASURE[2]: f"the first {first_s:g} s after the door, or to trial end if shorter (grey "
                              "band)"}[measure]
               + ". Mean from the raw signal, peak = highest 1-second average. Difference = first success "
                 "− mean of that mouse's failures.")


# ---------------------------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------------------------

WIN_PRE, WIN_POST = 30.0, 10.0


def retrieval_window(ctx, b, pre=WIN_PRE, post=WIN_POST):
    """{recording: (grid, rows)} of retrieved trials lined up on the retrieval, plus pre-test ends."""
    data, info = {}, {}
    for n in ctx["recs"]:
        got = _cut(ctx, n, b, "end_s", pre, post)
        if got is None:
            continue
        grid, rows, pb = got
        rows = [r for r in rows if r["outcome"] == "retrieved"]
        if rows:
            data[n] = (grid, rows)
            info[n] = pb
    return data, info


def retrieval_section(ctx):
    th.explain("About this view",
               "**Which trials.** Only trials marked **retrieved**. Failed and partial trials are left out.\n\n"
               "**Time 0 is the retrieval** (the time typed in the sheet's *retrieved* column), so everything "
               "left of 0 is the approach and carry, and right of 0 is after the pup is back.\n\n"
               "**1. The full retrieval.** Each retrieved trial from its door opening to shortly after the "
               "retrieval. Trials that took longer start further to the left. ◆ marks the door opening, "
               "▲ the moment the mouse reached the pup.\n\n"
               "**2. The −30 to +10 s window.** The same trials cut to exactly 30 s before and 10 s after "
               "the retrieval. Per mouse: the mean of its retrieved trials with ± SEM across those trials "
               "(a mouse with one retrieved trial has no band). All mice: one thin line per mouse (its mean) "
               "and the **group mean ± SEM across mice** as the thick line, so each mouse counts once. In a "
               "quick retrieval the door opening itself can fall inside the 30 s before.\n\n" + ABOUT_BASELINE,
               )
    c = st.columns([2.2, 1, 1, 1, 1])
    b = _baseline_controls("mzr", c)
    smooth_s = c[3].number_input("Smooth lines (s)", 0.0, 30.0, 1.0, 0.5, key="mzr_smooth")
    per_row = int(c[4].number_input("Graphs per row", 1, 4, 2, 1, key="mzr_cols"))
    ev = ctx["ev"]
    ok = ev[(ev["kind"] == "pup") & (ev["outcome"] == "retrieved") & np.isfinite(ev["start_s"])
            & np.isfinite(ev["end_s"])]
    if ok.empty:
        st.info("No retrieved trial with a door time and a retrieval time.")
        return
    h = int(400 * ctx["height_mult"])

    st.markdown("##### 1. The full retrieval (door opening to retrieval)")
    lead, tail = 5.0, WIN_POST
    longest = float((ok["end_s"] - ok["start_s"]).max())
    full, info = {}, {}
    for n in ctx["recs"]:
        got = _cut(ctx, n, b, "end_s", longest + lead, tail, clip=(lead, tail))
        if got is None:
            continue
        rows = [r for r in got[1] if r["outcome"] == "retrieved"]
        if rows:
            full[n] = (got[0], rows)
            info[n] = got[2]
    if not full:
        st.info("No retrieved trials.")
        return
    ns = _n_smooth(next(iter(full.values()))[0], smooth_s)
    yr = _yrange([lm.smooth(r["y"], ns) for g, rows in full.values() for r in rows])
    ramp = lambda k, n_: "#%02x%02x%02x" % tuple(
        int(round(a + (c_ - a) * (k / max(n_ - 1, 1)))) for a, c_ in zip(*mv.RAMP))

    def make_full(n):
        grid, rows = full[n]
        fig = go.Figure()
        for k, r in enumerate(rows):
            col = ramp(k, len(rows)) if len(rows) > 1 else OK_COL
            name = f"Trial {r['trial']} · {r['latency_end_s']:.0f} s to retrieve"
            y = lm.smooth(r["y"], ns)
            fig.add_trace(go.Scatter(x=grid, y=y, mode="lines", name=name, legendgroup=name,
                                     line=dict(color=col, width=1.6),
                                     hovertemplate="%{x:.1f} s: %{y:.2f}<extra>" + name + "</extra>"))
            for kk, sym, what in (("start_s", "diamond", "door opens"), ("reach_s", "triangle-up", "reaches the pup")):
                x = r["rel"].get(kk)
                if x is None or not np.isfinite(x):
                    continue
                fig.add_trace(go.Scatter(x=[x], y=[np.interp(x, grid, np.where(np.isfinite(y), y, np.nan))],
                                         mode="markers", legendgroup=name, showlegend=False,
                                         marker=dict(symbol=sym, size=10, color=col,
                                                     line=dict(color="#ffffff", width=1.2)),
                                         hovertemplate=f"{name}: {what} at %{{x:.0f}} s<extra></extra>"))
        fig.add_vline(x=0, line=dict(color="#64748b", width=1, dash="dot"))
        _layout(fig, _title(ctx, n), "Seconds from retrieval", b["ylab"], h, yr)
        xmin = min(r["rel"]["start_s"] for r in rows) - lead
        fig.update_xaxes(range=[xmin, tail])
        return fig

    _grid_of_charts(ctx, list(full), make_full, per_row, "mzr_full")
    st.caption("Each line runs from 5 s before its door opening to 10 s after the retrieval. Darker blue = "
               "later trial. " + _baseline_caption(b, ctx, info))

    st.markdown(f"##### 2. Around the retrieval: −{WIN_PRE:g} to +{WIN_POST:g} s")
    data, _ = retrieval_window(ctx, b)
    names = list(data)
    grid = data[names[0]][0]
    stats = {n: _mean_sem(np.vstack([r["y"] for r in rows])) for n, (g, rows) in data.items()}   # raw, for tables
    # what is drawn: every trial smoothed first, then mean and SEM across those smoothed trials
    drawn = {n: _mean_sem(np.vstack([lm.smooth(r["y"], ns) for r in rows])) for n, (g, rows) in data.items()}
    yr2 = _yrange([lm.smooth(r["y"], ns) for g, rows in data.values() for r in rows])
    conds = list(dict.fromkeys(ctx["cond_of"][n] or "not given" for n in names))

    def make_win(n):
        g, rows = data[n]
        mean, sem, _ = drawn[n]
        fig = go.Figure()
        for r in rows:
            fig.add_trace(go.Scatter(x=g, y=lm.smooth(r["y"], ns), mode="lines", showlegend=False, opacity=0.55,
                                     line=dict(color="#9aa3ad", width=0.9), name=f"Trial {r['trial']}",
                                     hovertemplate="%{x:.1f} s: %{y:.2f}<extra>trial " + str(r["trial"])
                                                   + "</extra>"))
        _band(fig, g, mean, sem if len(rows) > 1 else np.full(len(g), np.nan),
              OK_COL, f"Mean of {len(rows)} retrieved trial{'s' if len(rows) != 1 else ''}"
              + (" ± SEM" if len(rows) > 1 else " (one trial, no SEM)"))
        fig.add_vline(x=0, line=dict(color="#64748b", width=1, dash="dot"))
        _layout(fig, _title(ctx, n), "Seconds from retrieval", b["ylab"], int(340 * ctx["height_mult"]), yr2)
        fig.update_layout(margin=dict(b=96))
        fig.update_xaxes(range=[-WIN_PRE, WIN_POST])
        return fig

    _grid_of_charts(ctx, names, make_win, max(per_row, 3) if len(names) > 2 else per_row, "mzr_win")

    st.markdown("##### All mice: mouse means and the group mean")
    by_cond = len(conds) > 1 and st.checkbox("One group mean per condition", False, key="mzr_bycond",
                                             help="Draws a separate group mean ± SEM for lactating and "
                                                  "non-lactating mice instead of one for all mice.")
    fig = go.Figure()
    for n in names:
        cname = ctx["cond_of"][n] or "not given"
        col = mv.COND_COLORS[conds.index(cname) % len(mv.COND_COLORS)] if len(conds) > 1 else "#6b7280"
        fig.add_trace(go.Scatter(x=grid, y=drawn[n][0], mode="lines", opacity=0.8,
                                 line=dict(color=col, width=1.1),
                                 name=f"{ctx['label_of'][n]} ({len(data[n][1])})"
                                      + (f" · {cname}" if len(conds) > 1 else ""),
                                 hovertemplate="%{x:.1f} s: %{y:.2f}<extra>" + ctx["label_of"][n] + "</extra>"))
    groups = [(c_, [n for n in names if (ctx["cond_of"][n] or "not given") == c_]) for c_ in conds] \
        if by_cond else [("all", names)]
    for c_, members in groups:
        M = np.vstack([drawn[n][0] for n in members])
        gm, gs, _ = _mean_sem(M)
        col = mv.COND_COLORS[conds.index(c_) % len(mv.COND_COLORS)] if by_cond else INK
        _band(fig, grid, gm, gs if len(members) > 1 else np.full(len(grid), np.nan),
              col, (f"{c_}: " if by_cond else "Group ") + f"mean of {len(members)} "
              f"{'mice' if len(members) != 1 else 'mouse'} ± SEM", width=2.8)
    fig.add_vline(x=0, line=dict(color="#64748b", width=1, dash="dot"))
    _layout(fig, "Retrieved trials, lined up on the retrieval", "Seconds from retrieval", b["ylab"],
            int(460 * ctx["height_mult"]))
    fig.update_xaxes(range=[-WIN_PRE, WIN_POST])
    st.plotly_chart(fig, width="stretch", config=ctx["config"], key="mzr_group")
    st.caption("Thin lines: each mouse's mean of its retrieved trials (number of trials in brackets). Thick "
               "line and band: mean ± SEM across mice.")

    out = []
    for n in names:
        g, rows = data[n]
        mean = stats[n][0]
        pre_m, _ = _win_stats(g, mean, -WIN_PRE, 0.0)
        post_m, post_pk = _win_stats(g, mean, 0.0, WIN_POST)
        out.append({"mouse": ctx["label_of"][n], "condition": ctx["cond_of"][n], "retrieved trials": len(rows),
                    "trials": ", ".join(str(r["trial"]) for r in rows),
                    f"mean −{WIN_PRE:g} to 0 s": pre_m, f"mean 0 to +{WIN_POST:g} s": post_m,
                    "change": post_m - pre_m, "peak after retrieval": post_pk, "recording": n})
    tab = pd.DataFrame(out)
    _table(tab, "linear_maze_retrieval_window.csv", "mzr_dl")

    def _traces():
        w = {"time_from_retrieval_s": np.round(grid, 4)}
        for n in names:
            w[f"{ctx['label_of'][n]}_mean"] = stats[n][0]
            w[f"{ctx['label_of'][n]}_sem"] = stats[n][1]
            for r in data[n][1]:
                w[f"{ctx['label_of'][n]}_trial{r['trial']}"] = r["y"]
        return pd.DataFrame(w).to_csv(index=False, float_format="%.6g").encode("utf-8")

    gt.download_button("Download the −30 to +10 s traces (CSV)", _traces,
                       file_name="linear_maze_retrieval_traces.csv", mime="text/csv", key="mzr_dl_tr")


# ---------------------------------------------------------------------------------------------
# Slopes
# ---------------------------------------------------------------------------------------------

def period_table(ctx, period_min=20.0, own_z=True):
    """(table of period slopes, {recording: (t, y, periods)})."""
    out, data = [], {}
    for n in ctx["recs"]:
        sig = mv._signals(ctx["by_name"][n], ctx["roi"])
        if sig is None:
            continue
        t, dff, z = sig
        ps = lm.period_slopes(t, dff if own_z else z, period_min * 60.0, own_z=own_z)
        data[n] = (t, dff if own_z else z, ps)
        for p in ps:
            out.append({"mouse": ctx["label_of"][n], "condition": ctx["cond_of"][n], "period": p["period"],
                        "from": lm.mmss(p["from_s"]), "to": lm.mmss(p["to_s"]),
                        "minutes": (p["to_s"] - p["from_s"]) / 60.0,
                        "slope (z per min)": p["slope_per_min"], "R²": p["r2"], "samples": p["n"], "recording": n})
    return pd.DataFrame(out), data


def slopes_section(ctx):
    th.explain("About this view",
               "**What a slope is here.** A straight line fitted by least squares to the z-scored signal "
               "against time. The slope is how fast the signal rises (+) or falls (−), in **z per minute**. "
               "**R²** says how much of the signal's variation the line explains (1 = a perfect line, "
               "0 = no trend).\n\n"
               "**1. Over 20-minute periods.** Each recording is cut into back-to-back periods (20 minutes by "
               "default) from its start. Each period is z-scored on its own (its own mean and SD), then a line "
               "is fitted, so the slope reads as *z per minute within that period*. Untick the box to fit the "
               "app's whole-recording z-score instead. A last piece shorter than half a period is left out. "
               "The graph shows the signal in grey and each period's line in colour; faint vertical lines "
               "are door openings.\n\n"
               "**2. Within trials.** One line per trial, fitted from the door opening to the end of that "
               "trial, in the baseline you choose. To see these lines on the traces, open *Door to trial end* "
               "and tick *Best-fit lines*. Very short trials have few points, so read their slope with the "
               "sample count in mind.\n\n" + ABOUT_BASELINE)
    st.markdown("##### 1. Slope over consecutive periods of the recording")
    c = st.columns([1, 1.6, 1, 2])
    period = c[0].number_input("Period (minutes)", 1.0, 120.0, 20.0, 1.0, key="mzs_period")
    own_z = c[1].checkbox("z-score each period on its own", True, key="mzs_own",
                          help="On: every period is z-scored by its own mean and SD before the fit. Off: the "
                               "fit uses the whole-recording z-score.")
    per_row = int(c[2].number_input("Graphs per row", 1, 4, 2, 1, key="mzs_cols"))
    tab, data = period_table(ctx, period, own_z)
    h = int(360 * ctx["height_mult"])
    pal = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

    def make(n):
        t, y, ps = data[n]
        if not ps:
            return None
        fig = go.Figure()
        dt = float(np.nanmedian(np.diff(t)))
        k = max(int(round(1.0 / dt)), 1)
        for i, p in enumerate(ps):
            m = (t >= p["from_s"]) & (t < p["to_s"])
            v = (y[m] - p["mean"]) / p["sd"] if own_z else y[m]
            sm = lm.smooth(v, k)[::k]
            fig.add_trace(go.Scatter(x=t[m][::k] / 60.0, y=sm, mode="lines", showlegend=False,
                                     line=dict(color="#9aa3ad", width=0.9), name="signal (1 s mean)",
                                     hovertemplate="%{x:.1f} min: %{y:.2f}<extra></extra>"))
            xs = np.array([p["from_s"], p["to_s"]])
            fig.add_trace(go.Scatter(x=xs / 60.0, y=p["intercept"] + p["slope_per_min"] * (xs - p["from_s"]) / 60.0,
                                     mode="lines", line=dict(color=pal[i % len(pal)], width=2.6),
                                     name=f"{lm.mmss(p['from_s'])}–{lm.mmss(p['to_s'])}: "
                                          f"{p['slope_per_min']:+.3f} z/min, R² {p['r2']:.2f}",
                                     hovertemplate="%{x:.1f} min: %{y:.2f}<extra>best-fit line</extra>"))
            if i:
                fig.add_vline(x=p["from_s"] / 60.0, line=dict(color="#334155", width=1))
        doors = ctx["ev"][(ctx["ev"]["recording"] == n) & (ctx["ev"]["kind"] == "pup")]["start_s"]
        for d in doors[np.isfinite(doors)]:
            fig.add_vline(x=d / 60.0, line=dict(color="#cbd5e1", width=1, dash="dot"), layer="below")
        _layout(fig, _title(ctx, n), "Minutes from the start of the recording",
                "z (each period on its own)" if own_z else "z (whole recording)", h)
        fig.update_layout(margin=dict(b=100))
        return fig

    _grid_of_charts(ctx, [n for n in data if data[n][2]], make, per_row, "mzs_fig")
    short = [ctx["label_of"][n] for n in data if not data[n][2]]
    if short:
        st.caption("Shorter than half a period, no slope: " + ", ".join(short) + ".")
    if len(tab):
        _table(tab, "linear_maze_period_slopes.csv", "mzs_dl")
        st.caption(f"Periods of {period:g} min from the start of each recording; a last piece shorter than "
                   f"{period / 2:g} min is left out. Faint dotted lines in the graphs are door openings.")

    st.markdown("##### 2. Slope within each trial (door opening to trial end)")
    c = st.columns([2.2, 1, 1, 1.8])
    b = _baseline_controls("mzs", c)
    out = []
    for n in ctx["recs"]:
        ev_n = lm.trials_for(ctx["ev"], n)
        post = float((ev_n["end_s"] - ev_n["start_s"]).max()) if len(ev_n) else 180.0
        got = _cut(ctx, n, b, "start_s", 0.0, post if np.isfinite(post) else 180.0)
        if got is None:
            continue
        for r in got[1]:
            if not np.isfinite(r["slope_per_min"]):
                continue
            out.append({"mouse": ctx["label_of"][n], "condition": ctx["cond_of"][n], "trial": r["trial"],
                        "outcome": lm.OUTCOME_LABEL.get(r["outcome"], ""), "_o": r["outcome"],
                        "trial length (s)": r["latency_end_s"], "slope (z per min)": r["slope_per_min"],
                        "R²": r["fit_r2"], "samples": r["fit_n"], "recording": n})
    if not out:
        st.info("No trial with a door time and an end time.")
        return
    tt = pd.DataFrame(out)
    fig = go.Figure()
    for o, lab, col in (("retrieved", "Retrieved", OK_COL), ("not_retrieved", "Not retrieved", BAD_COL),
                        ("partial", "Partial", mv.OUTCOME_COLORS["partial"])):
        g = tt[tt["_o"] == o]
        if g.empty:
            continue
        fig.add_trace(go.Scatter(x=g["mouse"], y=g["slope (z per min)"], mode="markers", name=lab,
                                 marker=dict(size=9, color=col, opacity=0.85, line=dict(color="#ffffff", width=1)),
                                 customdata=np.stack([g["trial"].astype(str), g["R²"], g["trial length (s)"]], axis=1),
                                 hovertemplate="%{x}, trial %{customdata[0]}: %{y:+.2f} z/min<br>R² "
                                               "%{customdata[1]:.2f}, %{customdata[2]:.0f} s<extra></extra>"))
    fig.add_hline(y=0, line=dict(color="#94a3b8", width=1, dash="dot"))
    _layout(fig, "Slope of every trial", "", "Slope (z per minute)", int(380 * ctx["height_mult"]))
    fig.update_layout(margin=dict(b=90))
    st.plotly_chart(fig, width="stretch", config=ctx["config"], key="mzs_trials")
    _table(tt.drop(columns=["_o"]), "linear_maze_trial_slopes.csv", "mzs_dl_tr")
    st.caption(f"Signal: {b['ylab']}. Each slope is the least-squares line from the door opening to the end "
               "of the trial, on the unsmoothed signal.")


def render(section, ctx):
    if section == mv.SECTIONS[1]:
        door_section(ctx)
    elif section == mv.SECTIONS[2]:
        first_section(ctx)
    elif section == mv.SECTIONS[3]:
        retrieval_section(ctx)
    elif section == mv.SECTIONS[4]:
        slopes_section(ctx)
