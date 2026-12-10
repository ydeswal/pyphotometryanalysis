from __future__ import annotations

from collections import defaultdict

import streamlit as st

TERMS = {
    "dF/F": "how much brighter or dimmer the sensor is than its own slow baseline, in %, after the 405 nm "
            "control has removed movement and bleaching. 0 = the usual level.",
    "z": "the signal measured in standard deviations (SD): 0 = the average level, +2 = two typical wiggles above "
         "it. Lets animals with different brightness be averaged. The size depends on which stretch the mean and "
         "SD come from.",
    "SEM": "standard error of the mean: how sure we are of the group average. A narrow band = the animals agree; "
           "a wide band = they differ or there are few of them. Roughly, where two groups' bands do not overlap, "
           "they probably differ there (the tests in the tables say for sure).",
    "baseline": "the stretch the signal is compared to. Everything is drawn as change from it, so the baseline "
                "itself sits at 0.",
    "sliding mean": "each point replaced by the average of the window around it. Shows slow trends, hides "
                    "anything shorter than the window.",
    "dark": "grey shaded columns are the dark phase (lights off). Lights times are set in the sidebar.",
    "ZT": "Zeitgeber time: hours since lights on. ZT 0 = lights on, ZT 12 = lights off.",
    "bin": "the signal is averaged in short pieces of time (bins) before averaging animals, so every animal "
           "has a value at the same moments.",
    "n": "n = number of animals behind a line (each animal counts once, its recordings or days averaged first).",
}

HELP = {
    "overview": dict(
        what="The steps from the raw light signals to the corrected signal, top to bottom.",
        colours=["blue = 465 nm (the calcium sensor)", "green = 405 nm (the control, not calcium-dependent)",
                 "pink = the 405 scaled onto the 465", "orange = 465 minus the scaled 405 (the corrected change)"],
        read=["Top: both raw channels slowly fall (bleaching); that is normal.",
              "Middle: pink should follow the slow shape of blue. Where it does not, motion or bleaching was not "
              "fully removed.",
              "Bottom: what is left is the sensor's real activity."],
        careful="Fast steps that appear in both 465 and 405 at once are movement, not neural activity.",
        terms=[]),
    "raw_channels": dict(
        what="The two raw light channels in volts, each on its own axis.",
        colours=["blue = 465 nm (calcium sensor)", "green = 405 nm (control)"],
        read=["A slow fall in both = bleaching (normal).",
              "A change only in blue = sensor activity. A change in both at once = movement or a cable bump."],
        careful="Raw volts depend on LED power and fibre, so do not compare them between animals.",
        terms=[]),
    "main_dff": dict(
        what="The corrected signal (dF/F) over the whole recording.",
        colours=["faint orange = dF/F", "bold orange = its sliding mean (switch and window above the graph)",
                 "blue / amber bands = your custom baseline and response window (when set)"],
        read=["Above 0 = more activity than usual; below 0 = less.",
              "Use the sliding mean to see slow trends over hours; switch it off to see single events."],
        careful="",
        terms=["dF/F", "sliding mean"]),
    "z_sliding": dict(
        what="The signal as a z-score, with a sliding mean to show slow changes.",
        colours=["thin grey = z-score", "thick blue = sliding mean", "grey shading = dark phase (when on)"],
        read=["0 = the recording's average; +1 = one SD above it.",
              "Look at the blue line for slow day/night or hunger changes."],
        careful="z is relative to this recording only; it does not say whether one animal is more active than "
                "another.",
        terms=["z", "sliding mean"]),
    "z_range": dict(
        what="The z-score with the time ranges you typed, and the average z in each range.",
        colours=["coloured shading = your ranges", "orange lines = the average z inside each range",
                 "thick blue = sliding mean"],
        read=["Compare the orange lines: a higher line = more activity in that range."],
        careful="",
        terms=["z"]),
    "custom_baseline": dict(
        what="The whole recording, normalised either to all of it or to a stretch you choose (the custom "
             "baseline).",
        colours=["grey line = the original, z-scored to the whole recording",
                 "blue line = the whole recording z-scored to your period",
                 "blue band and pale line = your period (the mean and SD come from here)",
                 "amber band = the response window", "dotted line = 0"],
        read=["Drag across a stretch: it becomes the reference (its mean = 0, its SD = 1) and the whole recording "
              "is re-scaled to it.",
              "Side by side puts the original and the new graph next to each other; zooming one zooms both.",
              "Every other graph of this recording (Overview, Main dFF, ...) uses the same normalisation until you "
              "switch back to Whole recording. 'Use this period for every recording' copies it to the others.",
              "On one graph, blue and grey have exactly the same shape. A custom baseline never changes the "
              "signal, only the numbers on the y axis: it moves the zero (to your baseline) and, for z, stretches "
              "the scale by (SD of the whole recording ÷ SD of the baseline).",
              "So a quiet baseline makes every z value bigger. The line under the graph says by how much."],
        careful="A big z against a quiet baseline is not a bigger effect, just a smaller unit. To compare animals "
                "or days, use dF/F (% change) or set **z: divide by** to *Whole-recording SD*: 0 stays at your "
                "baseline, but the unit stays the same for everyone.",
        terms=["z", "baseline", "sliding mean"]),
    "lights_single": dict(
        what="What the signal does around every {which} in this recording, each compared to the {pre:g} min "
             "before it.",
        colours=["blue band = the {pre:g} min before (that day's baseline, set to 0)",
                 "amber band = the first {win:g} min after, where the change is measured",
                 "thin grey lines = each day", "thick blue line = the average of the days",
                 "light blue band = ± SEM across days", "dotted vertical line = the moment of {which}"],
        read=["Line above 0 after the dotted line = the signal rises when the lights change; below 0 = it drops.",
              "Grey lines close together = the same thing happens every day."],
        careful="The days come from one animal, so they are not independent; compare animals in Group analysis.",
        terms=["SEM", "baseline"]),
    "group_combined": dict(
        what="The group average over time, with every recording lined up on the same time axis.",
        colours=["thick coloured line = group {stat_centre} (one colour per group)",
                 "shaded band around it = {stat_band}", "faint thin lines = each animal",
                 "grey columns = dark phase", "dashed red lines = events you marked",
                 "lower panel (brown) = food eaten per bin"],
        read=["Where the line goes up, the group's signal rises at that time; where it goes down, it falls.",
              "Narrow band = animals agree; wide band = they differ.",
              "Two groups whose bands do not overlap probably differ at that time; check with "
              "*Quantify groups*."],
        careful="",
        extra_whole="grey dotted line = the same animals normalised to their whole recordings (same shape, "
                    "different scale)",
        extra_base="blue band = custom baseline, amber band = response window",
        terms=["SEM", "n", "bin", "dark"]),
    "group_each": dict(
        what="Every recording on its own row, on one shared time axis.",
        colours=["blue = signal (465)", "green = 405 control (when shown)", "brown bars = pellets per bin",
                 "small ticks above a trace = single pellets", "grey columns = dark phase",
                 "dashed red lines = events"],
        read=["Look down a column to see whether all animals change at the same moment."],
        careful="",
        terms=["dark"]),
    "group_heatmap": dict(
        what="Each animal is one row; colour shows the signal over time.",
        colours=["red = above 0 (more activity), blue = below 0, white ≈ 0 (for z / % change)",
                 "for other units: dark purple = low, yellow = high",
                 "lower strip: darker brown = more pellets", "black ticks = events"],
        read=["A vertical stripe of the same colour = all animals change together at that time.",
              "Each row is labelled with the animal (and its group when there are several)."],
        careful="",
        terms=[]),
    "group_quantify": dict(
        what="One number per animal (or recording), compared between groups.",
        colours=["bar = group mean", "error bar = ± SEM", "dots = each animal", "grey line = 0"],
        read=["Bars far apart with dots that do not overlap much = a real difference. The table gives the test "
              "and p value."],
        careful="With few animals, look at the dots, not only p.",
        terms=["SEM", "n"]),
    "group_avg_response": dict(
        what="The average signal around an event (meal, pellet or a marked event), and how much it changes.",
        colours=["left: thick line = group average, band = {stat_band}",
                 "grey band = 'before' window, blue band = 'after' window", "0 on the x axis = the event",
                 "right: each animal's before → after (thin lines), group mean (thick)"],
        read=["The curve is set to 0 just before the event, so it shows change caused around the event.",
              "Going down after 0 = the signal drops when the event happens; up = it rises.",
              "Right panel: most lines sloping the same way = a consistent effect across animals."],
        careful="Each animal's events are averaged first, so n = animals, not events. The heatmap below shows "
                "every event that went into the average, one row each.",
        terms=["SEM", "n"]),
    "group_lights": dict(
        what="What the signal does when the lights change, averaged over days and then over animals.",
        colours=["blue band = the minutes before the lights change (baseline, set to 0)",
                 "amber band = the window where the change is measured",
                 "thick coloured line = group average (one colour per group)",
                 "shaded band = {stat_band}", "dotted vertical line = the lights change"],
        read=["Line rising above 0 after the dotted line = the signal goes up when the lights change.",
              "Narrow band = animals respond alike."],
        careful="Gaps in a recording are left blank; the line is not drawn across them.",
        terms=["SEM", "baseline", "n"]),
    "group_rhythm": dict(
        what="The daily rhythm: the average signal in each hour of the light-dark cycle.",
        colours=["points and line = group average per hour", "error bars = {stat_band}",
                 "dashed curve = best-fitting 24-h wave (cosinor)", "grey = dark phase"],
        read=["The hour where the curve peaks = when the signal is highest in the day ('peak (ZT h)' in the "
              "table).", "Amplitude = how big the day-night swing is; a flat curve = no rhythm."],
        careful="",
        terms=["ZT", "SEM"]),
    "group_actogram": dict(
        what="One row per day, showing that day and the next (double-plotted), so rhythms line up vertically.",
        colours=["colour = signal: red above 0, blue below 0 (z or % change); yellow high, purple low "
                 "(other units)", "black ticks = pellets",
                 "black bar on top = dark phase"],
        read=["Vertical stripes = the same thing happens at the same time every day.",
              "Stripes slanting = the timing drifts from day to day."],
        careful="",
        terms=[]),
    "group_meals": dict(
        what="Every meal: how big it was, when it happened and how long the animal waited before the next one.",
        colours=["one colour per animal", "grey columns = dark phase"],
        read=["Bigger dots = bigger meals. Box plots: the box covers the middle half of the meals, the line in it "
              "is the median."],
        careful="",
        terms=["dark"]),
    "group_meal_size": dict(
        what="Does a bigger meal give a bigger signal change?",
        colours=["each point = one meal, coloured by group (or by animal)", "filled = dark phase, open = light phase",
                 "thick line = the group's mean of its animals' fit lines, band = SEM; thin lines = each animal"],
        read=["Lines sloping the same way in every animal = the signal tracks how much was eaten.",
              "Untick 'Show every meal' to compare only the group lines."],
        careful="Meals of one animal are not independent; the test uses one slope per animal.",
        terms=[]),
    "group_meal_aligned": dict(
        what="The average signal around the start of a meal.",
        colours=["thick line = group average", "band = spread", "faint lines = each animal",
                 "grey band = before, blue band = after", "brown line = meal start"],
        read=["Going down after the brown line = the signal drops when eating starts."],
        careful="",
        terms=["SEM", "n"]),
    "group_signal_check": dict(
        what="Each recording's response to the event, graded so weak or noisy recordings stand out.",
        colours=["blue = 465 (sensor)", "green = 405 (control)", "grey band = before, blue band = after",
                 "dotted lines = ±10 %"],
        read=["A good recording: blue changes after the event, green stays flat.",
              "Both changing together = movement or light artefact."],
        careful="",
        terms=[]),
    "group_baseline_response": dict(
        what="Every animal's signal against the custom baseline you chose.",
        colours=["blue band = the baseline", "amber band = the response window",
                 "grey horizontal band = within ±1 baseline SD (normal noise)",
                 "thick line = group average, faint lines = each animal"],
        read=["The line leaving the grey band = a change bigger than the baseline's normal noise."],
        careful="These are classic baseline z values: a quiet baseline makes them larger.",
        terms=["z", "baseline"]),
    "fl_variability": dict(
        what="How much each animal's signal moves around, in the light and in the dark phase.",
        colours=["bar = group mean, error bar = ± SEM", "dots = animals (one colour per group)",
                 "thin line = the same animal in the light and the dark"],
        read=["Higher = the signal swings more. SD counts every value; the 95–5 range is the band holding the middle "
              "90 % of values, so a single spike cannot set it.",
              "Light ÷ dark above 1 = that animal fluctuates more in the light. Each animal is its own reference, so "
              "differences in brightness between animals cancel out."],
        careful="Computed on each animal's own trace ({sm:g}-min smoothing), not on the group average: animals that "
                "peak at different times average out to a flat group line even when each one fluctuates a lot.",
        terms=["SEM", "z"]),
    "fl_peaks": dict(
        what="The slow waves counted one by one: how often they come, how big they are and how regular.",
        colours=["grey = the signal (30-s means)", "blue = smoothed ({sm:g} min); peaks are found on this line",
                 "red ▲ = peak, blue ▼ = trough", "grey columns = dark phase",
                 "bars, dots and lines below: as in Variability"],
        read=["Check the triangles first: they should sit on the waves you see by eye. If they catch noise, raise the "
              "threshold or the smoothing; if they miss waves, lower them.",
              "Peaks per hour = how often. Peak-to-trough = how far a peak rises above the dips on both sides (the "
              "median over all peaks). Interval CV = how regular: 0 = clockwork, about 0.5 or more = irregular."],
        careful="A peak must rise {k:g} × the recording's SD above both neighbouring dips. Keep the same threshold "
                "and smoothing for every animal and phase you compare.",
        terms=["z"]),
    "fl_spectrum": dict(
        what="Which rhythm periods carry the fluctuation, and how much of it, per group and phase.",
        colours=["line = group mean, band = ± SEM", "blue shaded column = the {b0:g}–{b1:g} h rhythm range"],
        read=["A hump inside the blue column = a rhythm with that period; its position is the period, its area is "
              "how much of the signal's variance that rhythm carries.",
              "Rhythm power = that area (a wave of height A gives A²/2). Rhythm share = that area as a fraction of "
              "all variance (0–1). Main period = where the hump peaks, given only when the peak stands above "
              "the recording's own smooth background spectrum (p < 0.05, corrected for the periods searched). Slow "
              "drift alone always has a highest point in the band (about 3.4 h in simulations with no rhythm), so "
              "that untested point is listed separately and should not be reported as a period."],
        careful="Needs uninterrupted stretches at least as long as the longest period ({b1:g} h); shorter stretches "
                "are left out. The period axis is logarithmic. A main period sitting at the edge of the range "
                "means there is no clear rhythm inside it.",
        terms=[]),
    "fl_acf": dict(
        what="How strongly the signal repeats itself after a shift in time: the regularity of the rhythm.",
        colours=["line = group mean autocorrelation, band = ± SEM", "blue shaded column = the rhythm range"],
        read=["At shift 0 every signal matches itself (r = 1). A regular rhythm dips and then rises again at its "
              "period; the height of that second rise is the rhythmicity index.",
              "High index (e.g. above 0.3) = a regular rhythm; near 0 or below = bumps without a steady beat."],
        careful="",
        terms=[]),
    "fl_wavelet": dict(
        what="When, and at what period, the recording oscillates.",
        colours=["colour = rhythm power at that moment and period (yellow strong, dark purple weak), as a multiple "
                 "of the recording's overall variance", "white dashed lines = the {b0:g}–{b1:g} h rhythm range",
                 "dotted white lines = start and end of each dark phase", "blank edges = cone of influence (too "
                 "close to the start or end to measure)"],
        read=["A yellow band running across the plot = a steady rhythm at that period. A band that appears only in "
              "one phase = a rhythm that switches on with the lights."],
        careful="",
        terms=[]),
    "fl_wavelet_day": dict(
        what="The strength of the {b0:g}–{b1:g} h rhythm through the day, per group.",
        colours=["line = group mean, band = ± SEM", "grey columns = dark phase"],
        read=["Higher = stronger rhythm at that time of day. Compare when each group's rhythm rises and fades."],
        careful="Each animal is averaged over its days in 30-min bins first.",
        terms=["SEM"]),
    "fl_stats": dict(
        what="Statistics for any of the measures, with the animal as the unit.",
        colours=["bar = group mean, error bar = ± SEM, dots = animals"],
        read=["Two groups: Welch's t-test and Mann-Whitney U. Three or more: ANOVA and Kruskal-Wallis with pairwise "
              "tests.",
              "The light − dark table answers 'is the light-phase change bigger in one group?'. For two groups and "
              "two phases this is exactly the group × phase interaction."],
        careful="With few animals per group, report the dots and both tests, not just one p value.",
        terms=["SEM", "n"]),
    "combine_preview": dict(
        what="A preview of the combined recording before anything is made.",
        colours=["each coloured bar = one recording, placed where it will end up",
                 "light grey bar behind = where it was before shifting", "red = overlap (data would be lost)",
                 "white space = a gap (left blank, no line drawn across it)"],
        read=["Bars touching end to end = no gap. Shifting moves a recording's clock times by that amount."],
        careful="Shifting changes the clock time of every sample in that part, so food (FED) timestamps no "
                "longer match it. Keep real times when you want to line up with FED data.",
        terms=[]),
}

_STAT = {"Mean ± SEM": ("mean", "± SEM (how sure we are of the mean)"),
         "Mean ± 95% CI (bootstrap)": ("mean", "95 % confidence interval of the mean"),
         "Median & IQR": ("median", "middle half of the animals (interquartile range)"),
         "Mean ± SD": ("mean", "± SD (how much animals differ)")}


SM_LINE = "a faint line with a bold line of the same colour = the signal and its sliding mean (switch above the graph)"
SM_VIEWS = {"group_combined", "group_each", "group_lights", "lights_single", "group_avg_response",
            "group_meal_aligned", "group_baseline_response", "custom_baseline", "group_signal_check"}


def text(name, **kw):
    h = dict(HELP[name])
    if name in SM_VIEWS:
        h["colours"] = list(h["colours"]) + [SM_LINE]
        h["terms"] = list(h.get("terms", [])) + (["sliding mean"] if "sliding mean" not in h.get("terms", []) else [])
    stat = kw.get("stat", "Mean ± SEM")
    kw.setdefault("stat_centre", _STAT.get(stat, ("mean", ""))[0])
    kw.setdefault("stat_band", _STAT.get(stat, ("", "spread"))[1])
    f = defaultdict(str, kw)
    colours = [c.format_map(f) for c in h["colours"]]
    if kw.get("whole") and h.get("extra_whole"):
        colours.append(h["extra_whole"])
    if kw.get("baseline") and h.get("extra_base"):
        colours.append(h["extra_base"])
    if kw.get("food") is False:
        colours = [c for c in colours if "food" not in c]
    body = ["**Colours**", *[f"- {c}" for c in colours], "", "**How to read it**",
            *[f"- {r.format_map(f)}" for r in h["read"]]]
    if h.get("careful"):
        body += ["", "**Careful:** " + h["careful"].format_map(f)]
    if h.get("terms"):
        body += ["", "**Words used**", *[f"- **{t}**: {TERMS[t]}" for t in h["terms"]]]
    return h["what"].format_map(f), "\n".join(body)


def show(name, container=None, **kw):
    what, body = text(name, **kw)
    import theme as th
    where = container if container is not None else st
    where.caption("**What this shows:** " + what)
    th.explain("📖 How to read this graph", body, container=container)


def glossary():
    return "\n".join(f"- **{k}**: {v}" for k, v in TERMS.items())
