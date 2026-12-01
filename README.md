# pyPhotometry Analysis (Sweeney Lab)

Streamlit app for analysing pyPhotometry `.ppd` and `.csv` fiber photometry
recordings: motion correction, dF/F0, z-scoring, long-timescale visualisation,
and lickometer analysis.

Run locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Every formula is explained in [`METHODS_EXPLAINED.md`](METHODS_EXPLAINED.md)**,
which is also shown inside the app in the **Methods & math** tab.

---

## Run it on your own computer

Download or clone this repository, then double-click:

| | |
|---|---|
| **macOS** | `run_local.command` (first time: right-click → **Open** → **Open**, because macOS blocks downloaded scripts) |
| **Windows** | `run_local.bat` |
| **Linux** | `bash run_local.sh` |

The first run creates a private Python environment in `.venv` and installs the
packages (1–3 minutes). After that it starts in seconds. The app opens at
<http://localhost:8501>. Keep the window open while you work, and close it to
stop. You need Python 3.11 or 3.12 from <https://www.python.org/downloads/>.
On a local machine there is no cloud memory cap, and uploads up to 4 GB are
allowed.

---

## 1 December 2026 (v14): baseline explorer, combine / cut, group comparisons, paper methods

**Run it on a Mac:** double-click **PyPhotometry Analysis.app** (see `MAC_INSTALL.md` for the one-time setup;
no command line or git needed).

**Baseline explorer** (one recording → *Baseline explorer*). The whole recording is shown. Drag across any
stretch and it becomes the baseline (blue); switch **Normalisation** between *Whole recording*, *My baseline*
and *Compare both* (stacked, same time axis) as often as you like, and every other graph of the recording follows
the choice. *Dragging on the graph sets → Response window* marks where to look for the peak (amber), e.g. take the
dip before a peak as the baseline and the peak as the response. The numbers: change at the peak (% of the baseline
level), z against the baseline, z on the whole-recording scale, time to peak, τ (63 % of the change), return to
baseline. Presets: the X min before a time, before lights off, before lights on, the first X min.

**Lights on/off** (one recording, and Group analysis → *Lights on/off transitions*): every lights change cut out,
each normalised to its own X min before; each day, mean ± SEM, change over the first Y min, τ. Light times are a
global setting (sidebar → Graph display; default lights off 10 AM, on 10 PM).

**Group analysis**
- *Baseline I choose*: drag the baseline (and response window) on the group graph; show your baseline, the whole
  recording or both stacked; *Response against your baseline* gives a graph, a table and a group comparison.
- *Quantify groups (time windows)*: mean / area / max / min of every recording in window A (optionally minus window
  B), then **compare groups**: dots for every animal, mean ± SEM, Welch's t + Mann-Whitney (2 groups), ANOVA +
  Kruskal-Wallis + Holm-corrected pairwise tests (3+), one-sample tests (1 group). Animals are the unit
  (recordings of one animal are averaged first). The same comparison block appears under every new analysis.
- *Average response ± SEM* (Douglass et al. 2025, Cell Metab.): line up on meal start, meal end, every pellet,
  isolated pellets (no other pellet in the previous 45 s, as in the Lowell lab's 2025 Neuron paper) or a marked
  event; each event renormalised to its own pre-event mean (200 s for meals, 20 s for bouts), averaged per animal,
  then mean ± SEM; right panel: before vs after for every animal with paired t-test and Wilcoxon. With simple and
  detailed reading guides.
- *Daily rhythm (ZT, cosinor)*: 1-h bins of the light-dark cycle, group mean ± SEM, a 24-h cosinor per animal
  (mesor, amplitude, acrophase, R², p), as in Douglass et al. 2025.
- Clock time and recording time on every time axis (sidebar → Graph display → Time labels).

**Combine or cut recordings** (new display). Join recordings (e.g. consecutive days):
- *No offset*: every part keeps its real time stamps; the time between sessions is left empty.
- *Offset*: you choose which recording(s) to shift and by how much.
- Each part keeps the dF/F of its own session. z is recomputed over the combined recording, or each part keeps
  its own.
- Cut a stretch out of a recording as a recording of its own: it starts at 0 and keeps its clock times.
- New recordings appear in every view and download as processed CSVs the app reads back.

**Fixed / checked**
- Panel titles no longer overlap the graphs in *Each recording* and *Heatmap*.
- The Cell Metabolism paper is cited as Douglass et al. 2025 (37:708; online Dec 2024) everywhere. Before, it was
  partly cited as 2024.
- The new maths has its own tests, checked against hand calculations: `test_analyses.py` covers a peak measured
  against the dip before it, τ of a 50-s rise = 50 s, +10 % at lights off, cosinor parameters recovered exactly,
  ZT bins, event averages, the animal as the unit and Welch's t. `test_recording_tools.py` covers gaps, overlaps,
  shifts, three days, cuts and z.

## 17 November 2026 (b): group baseline you can see, meals by size and timing

**Group analysis → "Normalise to a baseline I choose"** is now a switch at the top of the group settings. Turn it
on and the graph is ready for a click (**📍 Set baseline end** is switched on for you): click where the
baseline should end, or type the time. Every recording is then z-scored to the same period on the time axis,
the graph is redrawn, the baseline is shaded blue, and **Response after the baseline** opens underneath with
a graph (each recording faintly, group mean ± SEM, z against the baseline, ±1 SD band) and a table per
recording plus a separate group mean ± SEM table. (Before, the choice was hidden behind the normalisation
menu, and the table mixed numbers and "mean ± SEM" text, which Streamlit had to convert: the
"Serialization of dataframe to Arrow table" message.)

**Group analysis → "Meals: size & timing"**: every meal on the time axis (size, with a bar for its duration;
time since the previous meal; satiety ratio), box plots of meal size, duration and inter-meal interval per
animal, and three tables: each animal, group mean ± SEM, and every meal (clock time, hour of day,
dark/light, pellets, grams, duration, eating rate within the meal, time since the previous / until the next
meal, satiety ratio). Downloadable.

**Checked by hand** (`test_meals.py`, 30 checks): every meal value on a pellet list worked out on paper, the
per-animal table equal to the averages of the meal list, dark/light for the 10 AM–10 PM cycle, the group
baseline mask on the shared clock axis, z = 0 ± 1 inside each baseline, and z = step ÷ SD after a step. On real
data (k_M2, 4 Nov) the app's numbers (206 pellets, 35 meals, 5.886 pellets/meal, 2.416 min, 19.31 min
between meals, satiety ratio 4.218) equal a separate calculation straight from the FED3 CSV.

## 17 November 2026: one ZIP in, everything out; baseline you choose; new acquisition build

**Upload one ZIP and it runs.** The main uploader now takes `.ppd`, `.csv`, `.json` and `.zip`. A ZIP may
hold the recordings and a zipped `FED3_data` folder (ZIPs inside ZIPs are opened). Every file is sorted
(`intake.py`):

| Found | Goes to |
|---|---|
| `.ppd`, pyPhotometry CSV recordings (`Analog1, Analog2, …` + `.json` header) | photometry |
| `FED###_<animal>_data.csv`, `_pc_events.csv`, `session_info.json`, `alerts_log.csv` | FED3 feeding data (no second upload needed) |
| Plexon exports and their event CSVs, CSVs already processed by the app | photometry, as before |
| snapshots (`_snap-`, `_autosnap-`, header `snapshot: true`) | used only if the finished recording is missing (newest one) |
| `.xlsx` copies, notes, images | left out, listed under "file(s) not used" with the reason |

The analysis starts by itself after an upload (switch: *Run automatically when files are added*).
Recordings are paired with FED animals by the ID in the name (`Gp3_P1_8424G-….ppd` ↔ `FED000_P1_8424G_data.csv`).
*Feeding (FED3)* now lists how many pellets fall during each recording and how many before/after it.

Fixed: a FED3 `_data.csv` put in the main uploader went to the photometry CSV reader (it took
`Device_Number` for time and failed with "Could not identify raw 405/isosbestic and 465/signal columns").

**New pyPhotometry build (16 Nov 2026).** Read and checked against files written in its exact format:
header padded to 4096 bytes, 16 bytes per sample (4 data words + float64 PC time), `pc_clock.source =
"system_clock"`. For these files the time axis now follows the per-sample system-clock stamps (jitter
removed), because that is the clock the FED3 controller writes into `PC_Timestamp`; in a test with a
30 ppm board crystal every sample landed within 1 ms of its true PC time, while the board's sample clock
would have been 72 ms off after 40 min. Older files keep the sample clock (their stamps drifted).
Sidebar → Processing method → *Time axis*: **Automatic** (default), or force either. Also new:
Windows clock adjustments listed in the header (`clock_summary.clock_steps`) are not mistaken for lost
samples; dropped chunks (`skipped_chunks`, `corrupt_chunks`) are reported; an `end_time` equal to the
start time (file copied while recording, or the program closed without Stop) is explained instead of
flagged; snapshot files are labelled; LED on-time / duty are shown; CSV recordings (`.csv` + `.json`)
are read with their `PC_timestamp` column.

The report that "the app reads these files as 8 bytes per sample" was not right for this app: the reader has
handled the 16-byte layout since 15 Oct 2026 (it reads `bytes_per_sample` from the header). It is now also
tested with the padded header.

**Normalise to a baseline you choose** (one recording, and Group analysis). One recording: switch on
*Normalise to a baseline period*, give the length (hours + minutes) and set where it ends, either by typing
the time (`1:30:00`, or `3:05 PM`) or by switching on **📍 Set baseline end** above any graph and clicking.
Every graph of that recording is redrawn: z = (dF/F − baseline mean) ÷ baseline SD, and dF/F as % change
from the baseline level ((1 + dF/F) ÷ (1 + baseline) − 1). The baseline is shaded blue.
*Response after the baseline* then gives the peak (or dip): % change, z against the baseline alone, the same
peak z-scored over baseline + response together (what a whole-recording z does), time to peak, and when the
signal is back within 1 SD. Example (a test in `test_intake.py`): 5 min flat, then a 6 % peak that is gone
in ~3 min: z = 12 against the baseline, z = 3 over the whole 8 min.
Group analysis: *Normalise each recording → z-score to a baseline period* (or % change / subtract), then
*Baseline ends at → A time I choose on the graph*; the same moment on the shared time axis is used for every
recording, with a per-recording peak table (mean ± SEM per group).

**Lights.** Default cycle is now lights OFF 10:00 AM – 10:00 PM, ON 10:00 PM – 10:00 AM (single-recording
z-score shading, on by default for clock-timed recordings ≥ 2 h, and Group analysis).

**Two new Group analysis views** (`longitudinal.py`):
- *Actogram (days, double-plotted)*: each row is a day and the next one (0–48 h), signal as colour, pellets as
  ticks, the dark phase as a bar on top; the standard way to see daily rhythms and their drift
  (cf. Douglass et al. 2025, Cell Metab.).
- *Meal size vs response*: every meal's signal change (before vs after its first pellet) against its size,
  a fit per animal, Spearman ρ and slope per animal, and the group's slopes tested against 0 with the animal as
  the unit (Loewinger et al. 2024). Calorie-tracking neurons such as AgRP neurons should give a slope that is
  not 0 (Beutler et al. 2017; Su et al. 2017).

**Local launch vs the website.** The run_local scripts installed packages only when missing, so a local `.venv`
made earlier kept old versions (e.g. plotly 5.x), while the website always gets the newest. With the oldest
versions requirements.txt allowed (Streamlit 1.50, plotly 5.24), parts of the app crashed: the Group analysis
graphs ("Invalid property … 'unifiedhovertitle'", a plotly ≥ 6.1 feature) and every "download" button
("Invalid binary data format: function", a Streamlit ≥ 1.52 feature). Both now fall back gracefully, the
scripts run `pip install --upgrade -r requirements.txt`, and requirements.txt asks for streamlit ≥ 1.52 and
plotly ≥ 6.1. The full browser test passes on both the newest versions and Streamlit 1.50 + plotly 5.24.
Heatmaps are also sent as plain, capped (≤ 2000 columns) lists, which every Plotly version draws.

Tests: `test_intake.py` (new, 44 checks) plus all earlier test files.

## 13 November 2026: new default dF/F pipeline ("Robust isosbestic"), Plexon dark level

Sidebar → Processing method → **Pipeline**. The default is now **Robust isosbestic**; the Douglass 2025
and pyPhotometry pipelines are unchanged and still selectable, so older results can be reproduced.

What the robust pipeline does, for pyPhotometry (Doric minicube, 465/405) and Plexon (465/410) alike:

1. **Background first.** Plexon: the camera reads about 15 with no fluorescence (seen on the unused,
   flat 560 channel). It is found per file and subtracted from both channels (sidebar checkbox
   "Subtract the camera dark level"). Without this, every dF/F is too small by the factor
   signal ÷ (signal − 15), often 5–8×. pyPhotometry: optional "Background to subtract (V)" if you measured
   the reading with the fibre unplugged from the animal; default 0.
2. **Robust fit of the control to the signal** (Tukey bisquare, tuning 1.4; Keevers &
   Jean-Richard-dit-Bressel 2025). Real responses get no weight, so they do not bend the fit. It is run
   from several starting points and the line the bulk of the recording agrees on is kept.
3. **dF/F = (signal − fitted control) ÷ fitted control.** The fitted control carries bleaching and
   movement together, so both are removed in one step, and the denominator bleaches with the signal.
4. **The control is checked before it is trusted.** 405 nm (GCaMP) and 410 nm (GRAB sensors) are not
   exactly isosbestic, so the "control" can carry an inverted copy of the response. If its fast changes
   run against the signal's (r < −0.10) or the fitted slope is negative, it is **not subtracted**. Then:
   bleaching is taken from the control's own bleaching curve, scaled to the signal, and if the control's
   fast changes still go with the signal's (r > 0.30) those alone (movement, light-source noise) are
   removed. A processing note says which of these happened for each recording.
5. **Guard against swallowing sustained responses.** If the free fit is more than 3× steeper than the
   465 ÷ control ratio (a lasting response coinciding with bleaching), the control is scaled in proportion
   instead, which is the plain 465 ÷ control ratio.

"Use the control channel": Automatic (default) / Always / Never.

Checked on: simulated recordings with a known true dF/F (`test_pipeline.py`: recovers it within 1 % RMS,
better than the previous default; a 40 % sustained fall is kept; a block of response does not bend the
fit); 28 AgRP food-response recordings (new dF/F change equals the raw 465 ÷ 405 change within 1 point in 25 of
28 and within 2 points in all); 13 rated Plexon GRAB recordings (grades unchanged except 8781B Excellent → Very good
and 8786B Good → OK, both recordings where the 410 channel could not be used as a whole).

Limits that no software removes: when the control is rejected, slow movement artefacts stay in the
trace; bleaching is then assumed to be the same fraction in both channels; over 18 h recordings the
slow baseline of dF/F is not trustworthy with either method when the control disagrees with the signal
(all five k_ longitudinal recordings are in that state) - use events and transients, not the absolute
level. A control LED at the sensor's true isosbestic point is the only real fix for that.

Also fixed: the analysis script failed with "File name too long" when the settings grew.

## 9 November 2026 (e): AI sees events added a moment ago

* Fixed: right after adding an event in Group analysis, the AI could answer "no events are marked". The chat
  panel was built before the group view had saved the new event, and later questions reused that stale copy.
  The panel now stays in the same place on the page but is filled after every view has run.
* The AI no longer ranks signal quality by the 405→465 fit R² (that only says how much the control explained).
* AI graphs for Plexon recordings use rise ÷ noise, like the Plexon signal check.

## 9 November 2026 (d): Plexon recordings graded the Plexon way

* **pyPhotometry first.** .ppd files and CSVs in the app's own format are processed as pyPhotometry with no
  question. The "These look like Plexon files. Are they?" question appears only when a CSV has Plexon columns
  (`RawF_<nm>_F<k>`) or is a Plexon event list.
* **Signal check for Plexon recordings** (pyPhotometry recordings are unchanged). Raw Plexon channels sit on a
  large camera background (~15 counts of ~17-19), so % changes are shrunk several-fold. Plexon recordings are
  graded like the lab's GRAB cohort-4 signal-check slides: the rise of the motion-corrected dF/F during each bout
  (best 2-s mean minus the mean 20 to 2 s before), divided by the recording's fast noise. Excellent ≥ 20, Very
  good 15-20, Good 10-15, OK 5-10, Weak 3-5, No response < 3. Bouts come from the event files (start-end); an
  event without an end is scored over the next 30 s. On the 13 cohort-4 recordings with event files, every
  *good* scored 12-26, *ok / weak / recheck* 5-7, every *no / sack* under 3.

## 9 November 2026 (c): Plexon files, graphs in AI answers, AM/PM dark cycle

* **Plexon (PMPS) CSV exports.** When CSV files are uploaded the app asks **"Are these Plexon files?"** (it guesses
  from the columns). For Plexon files you pick the fibre, the signal wavelength (465 nm) and the control
  (410 nm); the raw fluorescence goes through the same pipeline as pyPhotometry data, and Plexon's own ΔF/F is
  kept as `plexon_R_<nm>`. Event files (`Event, Start Time (s), End Time (s)`) are paired with the recording of
  the same name (`8786N-events.csv`, `8781R=events.csv`, `8784Revents.csv` all work), drawn on the graphs (bouts
  with an end time are shaded), added to Group analysis → Events, and given to the AI. Plexon files have no
  clock time, so group graphs start on *Time since recording start*. Code: `plexon.py`, tests: `test_plexon.py`.
* **AI answers with graphs.** The AI can ask the app to draw a graph (`show_graph`: a signal window, raw
  465/405, each recording around an event, signal-check grades, cumulative intake). The app draws it from the
  data, never from numbers the AI wrote. When the AI does not ask for one, the app adds the graph matching
  the main data it used.
* **Shorter data check.** Under each answer: one line ("Data check: Uncertain") with the full reasons behind a
  *Details* button. The chat area has its own soft grey background; your questions are tinted blue.
* **Dark cycle in AM/PM.** Lights on / lights off are typed as clock times (`7:00 PM`, `6:30 am`, `19:00`) in
  the group view and in the z-score dark-cycle shading.
* Signal check: *Expected change* now defaults to *Either direction* (choose *Decrease* for AgRP food tests).

## 9 November 2026 (b): cleaner pages, explanations on request, signal check checked on a 2nd cohort

* **Explanations only when you ask.** Notes that used to sit on the page are now small buttons (*About this view*,
  *How to read this graph*, *What these settings do*, *What is a hidden region?* …) that open on a click.
* **Processing notes once.** Warnings that repeated under every recording (short-recording F0, negative 405 fit
  slope, clock source …) are listed once, in one collapsed *Processing notes* box, with the recordings each one
  applies to. Under each recording only its start → end local time is shown.
* **Signal check:** the coloured grade chips stay; the explanation moved to **Method of classification · why
  signals look the way they do**, written in plain language. New checks: *405 follows 465* (r of the fast ups and
  downs; ≥ 0.8 lowers the grade), *changing before the event* (the animal noticed the food before the marked
  time), *brief, recovered* (a short dip that came back). The noise check now needs the change to be 2× (not 3×)
  the baseline wobble, because active AgRP baselines wobble a lot.
* **Checked on two cohorts (28 mice):** the app's ranking matches hand ratings with rank correlation 0.93; every
  "bad / no signal" mouse is *No response*; every "questionable" mouse is *Weak* or *No response*.
* **ROI name is optional** (no more "BLA" by default). Old CSVs keep their own ROI prefix automatically.
* Header badges removed; the AI panel is now simply **Ask AI**, in a calmer colour. "Events" has no emoji.

## 9 November 2026: events, signal checks, raw traces in groups, sliding-mean guidance

### Events (Group analysis → 📍 Events, and the sidebar event lines)
Mark moments such as *Food in*, an injection or a stimulus, as **recording time** (`60`, `1:00`, `0:01:00`) or
**clock time** (`8:25:30 PM`). One row can apply to every recording or to one. Events are dashed red lines in
every group graph, can be used to line recordings up (**Line recordings up by → Time since an event**), are
graded in *Event response & signal check*, and the AI can answer questions about them (`list_events`,
`event_signal_check`). The sidebar event lines also accept clock times now; each recording places them on its
own timeline.

### Event response & signal check (new group view)
Each recording is graded on how much its signal changes after the event (built for the AgRP signal check:
fasted mice, food in the cage). Defaults: graded signal = raw **465 ÷ 405** (cancels bleaching and light-path
changes), baseline −30 to −5 s, response +30 to +120 s, expected change = decrease.

| Grade | Change | Meaning |
|---|---|---|
| Excellent | ≥ 25 % | large, unmistakable |
| Very good | 15–25 % | clear |
| Good | 10–15 % | passes the 10 % cut-off Deem et al. 2020 (*eLife*) used to accept AgRP mice |
| OK | 5–10 % | below that cut-off; use with care |
| Weak | 2–5 % | barely there |
| No response | < 2 % or wrong way | likely miss / poor expression |

A grade drops one step if the change is < 3× the baseline noise, or if 405 moves the **same** way as 465 by at
least half as much (movement / light path). A small 405 **rise** with a 465 fall is expected for real calcium
(405 nm is a few nm below GCaMP's isosbestic point). Also shown: deepest 10 s, time to half, 465 and 405
changes, noise, a group test across recordings, and per-recording traces (overlay by grade, 465/405 grid, or
mean ± SEM). Event times can be edited per recording. Code: `signal_check.py`; tests: `test_signal_check.py`.

### Group analysis
* Any signal: dF/F, z, **Raw 465 + 405** (both channels, 405 in green), **465 ÷ 405 ratio**, filtered/raw
  channels. Raw channels default to **% change from baseline mean**.
* When recordings started at different clock times, the view starts on **Time since recording start**.
* Bins down to 0.5 s for short recordings; option to hide the mean where only a few animals still have data.

### Sliding mean: on/off everywhere, with a recommended window
A sliding mean shows slow trends and hides anything shorter than its window. Recommended: **off** for
recordings under 30 min and for events lasting seconds; otherwise about 1/50 of the recording (1 h → 1 min,
4 h → 5 min, 12 h → 15 min, ≥ 24 h → 30 min, the Douglass et al. 2025 window). The single-recording dF/F and
z-score graphs, side-by-side graphs, feeding view and group view all start with this recommendation.

### Clearer pipeline warnings
A negative 405→465 fit slope is now explained as what it usually is in strong recordings (calcium falls, 405
rises slightly), and a low fit R² no longer says "fine if the animal moved little".

## 7 November 2026: Group analysis, a sturdier and faster AI

### Group analysis (Display → Group analysis)

For several recordings together, e.g. an ad-lib test on five animals, or the
same animals on several days. Pick which recordings to use, their animal
(FED ID) and an optional **group** label (Day 1 / Day 7, Control / Drug).

| View | What it shows |
|---|---|
| Combined (group mean) | Group line ± band for the signal, and FED intake underneath on the same axis; each animal faintly behind it |
| Each recording | Every recording in its own panel on one shared axis (pellet ticks and pellets-per-bin bars), or all overlaid in one graph |
| Heatmap | Animals × time, signal and intake |
| Meal-aligned (group) | Signal around meal onsets, averaged per animal first, then across animals; animal-level t-test and Wilcoxon, between-group test (paired when the same animals are in both), 405 check per animal |
| Feeding pattern table | Pellets, grams, rate, meals, meal size and duration, inter-meal interval, satiety ratio, first-pellet latency, % in the dark; per animal and group mean ± SEM |

Options, and why:

- **Line recordings up by** clock time (recorded together), time of day
  (different days overlaid, ZT ticks and dark-phase shading), time since
  each recording started, or time since each animal's first pellet.
- **Normalise each recording**: z-score (default), robust z (median/MAD, for
  long recordings with big transients), z-score or subtraction against a
  baseline period, as recorded, or 0–1 scaling. z removes size differences
  between animals; compare amplitudes in dF/F.
- **Group line and band**: mean ± SEM (standard), mean ± 95% bootstrap CI
  (resamples animals, no normality assumption), median & IQR (robust with
  few animals), mean ± SD (spread).
- **Food shown as**: pellets per bin, cumulative grams, cumulative % of each
  animal's own total (removes differences in appetite, shows timing), % of
  animals eating, or rolling eating rate. Times without FED logging are
  missing, never zero.
- **Meal definition** presets: Douglass et al. 2025 (gap ≥ 300 s, any size;
  default, keeps a clean baseline before each meal), FED3 paper (gap < 60 s,
  ≥ 5 pellets), short meals (gap < 60 s, ≥ 2), or custom.
- **Smoothing** including the 30-min running mean used for long recordings.
- **Animals are the unit.** Recordings of the same animal in a group are
  averaged first; meal responses are averaged within each animal, then
  across animals. The per-meal changes can be downloaded with animal IDs for
  a mixed model.

References: Douglass AM et al. (2025) *Cell Metabolism* 37:708 (pyPhotometry
with Doric mini-cubes, recordings up to a month: 30-min running mean, group
mean ± SEM on a ZT axis, double-plotted heatmaps, meals ≥ 300 s apart,
baseline-subtracted meal responses). Loewinger G et al. (2024) *eLife*, article 95802
(animal and session as units; problems of pooling trials). Matikainen-Ankney BA
et al. (2021) *eLife* 10:e66173 (FED3; meals, pellets per hour as mean ± SEM).

### The AI cannot overstate a result any more

- Fixed rules in `interpret.py` (not AI) decide how far a result can be
  trusted: significant against random times; **405 control** changes in either
  direction → at most "uncertain"; low 405 fit R² → motion correction removed
  almost nothing (never "low motion"); few events or animals → at most
  "moderate". The Feeding view, the Group view and the AI all show the same
  verdict.
- Every answer carries a **🧪 Data check by the app** box with that verdict,
  whatever the AI wrote.
- If the AI's draft uses stronger words than the verdict allows ("confirms",
  "genuine", "high confidence", "rules out", "low motion" …) or leaves out a
  required point, the app sends it back for correction automatically, and
  flags it if it still overstates.
- Numbers written with a sign must match the sign in the data.
- New AI tools for groups: `group_meal_response` (animals as the unit) and
  `meal_patterns`.

### Faster answers

- A model that fails (busy, out of quota, too slow) is remembered and skipped
  for a few minutes; the next model is tried at once, with no waiting.
- The model that answered last is tried first.
- Gemini runs with low "thinking" (the data tools do the analysis); the
  request time-out is 40 s instead of 90 s.
- Each answer shows how long it took.

---

## 6 November 2026: 12-hour clock times

Every clock time the app shows is now 12-hour with AM/PM (3:57:31 PM): graph
axes, hover boxes, the times box, ruler and peak readouts, tables, data
previews, recording notes and the AI chat (which also understands "1:40 pm").
Times into the recording (rec 05:23:41) are durations and keep the
stopwatch form. Saved files keep the standard 24-hour `clock_time` column,
because the app and other software read it back.

---

## 6 November 2026: "Ask the data" AI chat

Under the **Display** buttons, **Ask AI** answers questions
about one or more graphs, the raw recordings and the FED3 data, for free.
Set up the keys once (see `DEPLOY.md`).

- **It computes, it does not guess.** The AI is never shown a picture. It
  answers by calling data tools that run on the loaded data and return exact
  numbers: signal statistics in any window, binned traces, peaks and troughs,
  window comparisons, the original `.ppd` at full rate, processing and
  quality settings, FED events, meals, intake, the meal-aligned response with
  its permutation test and 405 control, signal-vs-intake correlation, and a
  calculator for any arithmetic.
- **Every answer is checked.** Each number and clock time in the answer is
  matched against the computed results. Anything that cannot be traced is
  listed under the answer as unverified. *How this was answered* shows every
  data call and its result.
- **Times** can be asked as clock time (13:40), date and time, or recording
  time (rec 01:25:00), and answers give both.
- **One or more graphs:** the *Graphs / data to ask about* box follows what is
  on screen; pick several recordings or animals to compare them.
- **Free and efficient:** Google Gemini Flash's free tier first (about 1,500
  requests a day), Groq's gpt-oss-120b as the automatic fallback (1,000 a
  day). A typical question uses 2-3 requests because the AI asks for several
  calculations at once, and repeated identical calculations are reused.
- `python test_ai_chat.py` tests the tools, the time parsing, the number check
  and the question loop against a local stand-in API (no key needed).

---

## 9 November 2026: FED health (FED3 controller 2.0) in the Feeding (FED3) view

FED3 controller 2.0 with firmware PCCtrl-2.0 records when a FED had problems.
The app now reads all of it and shows it:

- **New view: Feeding view → FED health.** One timeline per animal (or all
  animals stacked) with lanes for *Logging* (green), *Pellets*, *Jam*
  (orange = clearing a jam, red = JAMMED: no pellet after 100 motor turns,
  so no food could be delivered), *USB* (disconnected), *Pokes* (beam
  blocked > 30 s), *SD card* (error) and *Events* (✕ restart with its cause,
  ◆ email alert, ● "problem fixed" email, ▼ dispense aborted). Hover gives
  exact times; the ruler measures any period. Below: a per-animal summary
  (jams, jam time, longest jam, JAMMED, disconnects and minutes, restarts by
  cause, blocked pokes, SD errors, email alerts) and a downloadable list of
  every problem.
- **Photometry above, food below** gets a *FED status* lane under the food
  panel, and jam / JAMMED / disconnect periods are shaded on the signal and
  food panels; restarts are dashed red lines. **One graph** shows the same
  bands plus restart / alert markers. A note under the summary line lists the
  FED's problems in the window shown.
- **All animals** table gains jam, JAMMED, disconnect, restart and alert columns.
- **AI chat**: new `get_fed_health` tool; `get_fed_events` accepts
  `kind="health"`; the data summary tells the AI about each FED's problems so
  it does not read a jam as the animal not eating.

Reading fixes for controller 2.0 files:

- FED status rows (`JamClearing`, `JamCleared`, `Jammed`, `FeedAborted`,
  `LeftBlocked`/`RightBlocked`, `LeftUnblocked`/`RightUnblocked`, `SDError`,
  `SDRecovered`, `Restart_<cause>`) are their own kind, **never counted as
  pokes** (the old rule "event contains Left/Right = poke" would have counted
  `LeftBlocked`).
- **USB disconnects are cut out of the FED coverage** (nothing reached the PC
  then), so they show as "FED not logging" and are excluded from rates and
  from the random times of the permutation test.
- Rows with `PC_Timestamp = NaN` (the first seconds after a FED restart,
  before the PC re-sends its clock) were skipped; they are now kept and timed
  by `PC_Received`.
- `FED_REBOOT`, `FED_ERROR` and `TTL_PULSE` lines in `_pc_events.csv` are no
  longer reported as damaged lines.
- `alerts_log.csv` (written by the email-alert program into each session
  folder) is read; alerts appear on the timelines.
- `FED003_m10_COM5_data.csv` (the controller adds the port when two FEDs share
  a number and ID) is read as animal m10.

Older FED files without any of this still read exactly as before.

---

## 6 November 2026: raw signal and recording time in the Feeding (FED3) view

- **Signal** now also offers the raw channels: **Raw 465 + 405** (both raw
  traces, 465 on the left axis and 405 on the right), and 465 raw, 405 raw,
  465 filtered, ΔF, fitted 405 and F0 on their own. dF/F stays the default.
  In *One graph* the eating rate moves to a third axis when both raw channels
  are shown. *Aligned to eating* aligns the 465 raw channel and checks 405 as
  the control.
- **Time axis**: *Clock + recording time* (default) labels every tick with the
  wall-clock time and, underneath in grey, the time into the recording
  (`time_sec`). *Clock time* or *Recording time* show only one of them.
- **Hover** on any graph gives the clock time (0.1 s) and the time into the
  recording for that point, at the top of the hover box.
- A **times box** above the graphs gives when the recording started and ended
  (clock and recording time), the part shown when a visual crop is set, and
  each stretch of FED logging in both clocks.
- The per-event table in *Aligned to eating* has a **recording time** column.

---

## 16 October 2026: FED3 feeding data on the photometry clock

Sidebar → **FED3 feeding data**: upload the zipped `FED3_data` folder from the
FED3 controller (or its `*_data.csv`, `*_pc_events.csv`, `session_info.json`
files). Then **Display → Feeding (FED3)**. Recordings are matched to animals by
the ID in their names (`m10_fasted_feds-…` → `m10`). Change the match in
*Recording ↔ animal* if a name doesn't carry the ID.

| View | What it shows |
|---|---|
| **Photometry above, food below** | dF/F or z on top; pellets per bin (bars) and cumulative food in grams underneath, on one clock axis |
| **One graph: signal + eating** | every pellet as a dot ON the trace at the moment it was taken, plus eating rate (pellets/h) on a second axis |
| **Aligned to eating** | the signal around meal onsets or every pellet: mean ± SEM, every event as a heatmap, a test against random times, a 405 control, and a per-event table (CSV) |
| **All animals** | cumulative food of every animal together, and a summary table |

Every graph has the 📏 ruler: it counts the **pellets and grams eaten between
its two points**. The ▲▼ Peaks tool also works here.

**How the data are read** (`fed3.py`):

- **Event times** use each FED row's `PC_Timestamp`. That is the PC
  wall-clock time computed on the FED at the moment of the event, the same
  clock as the photometry `clock_time`.
- **Intake** is counted from Pellet *events*, not `Pellet_Count`, which
  restarts with every SD file and every session.
- **Animals** are identified by the ID in the file name, not the FED device
  number (three FEDs all report "FED000").
- **Periods with no FED logging** (e.g. 13:40–19:36 on 15 Oct) are shaded
  grey and treated as *unknown*, not as zero intake. Random comparison times
  are only drawn from logged periods.
- **Test sessions:** sessions whose name starts with `test` are left out by
  default.
- **Two FEDs with the same animal ID:** this is flagged. In `longi`, COM10 and
  COM16 were both labelled m16; they wrote into the same files and one
  `pc_events` line was cut off. COM10 logged no events, so m16's data are
  intact. Fix it at source by giving every FED a distinct ID.

**Aligned to eating, the numbers:**

- Response − baseline is computed per event. The defaults follow Douglass et
  al. 2025: −100…−50 s vs 0…50 s for meals, and −40…−20 s vs 0…20 s for single
  pellets.
- That mean is compared with the same statistic at 2,000 sets of random times
  when the FED was logging, away from real events, giving a permutation p.
- **405 control:** the same test on the 405 channel (drift removed, z-scored).
  - If 405 moves the **same** way at eating, movement, chewing or blood flow
    may explain the response.
  - If it moves the **opposite** way (m11), interpret with care.
- A **meal** is pellets less than 60 s apart, at least 2 pellets (both
  adjustable).

`python test_fed3.py` covers reading (counter resets, duplicate rows,
damaged lines, zip safety, coverage) and the analysis (bins, meals, rates,
aligned matrices, permutation test on signals with and without a response).

---

## 15 October 2026 (b): side-by-side graphs, peaks, time ruler, memory

**Why the hosted app crashed.** Streamlit Community Cloud gives an app at
most 2.7 GB of memory, shared by everyone using it at that moment. The
previous version:

- built **all five graphs** for every recording on every click (`st.tabs`
  renders every tab), with every sample of every trace;
- kept every uploaded file in server memory;
- built the full CSV and ZIP downloads on every click, even if nobody
  pressed the download button;
- converted the channels to 64-bit copies during analysis, and held the
  whole raw file in RAM.

| One 24 h recording (m10, 20 Hz) | Before | After |
|---|---|---|
| Data sent to the browser | 81 MB | **4.5 MB** |
| Time to first graph | 78 s | **17 s** |
| Server memory afterwards | 516 MB | **~400 MB** |
| Analysis peak, 48 h at 130 Hz (360 MB file) | 1,526 MB | **1,005 MB** |

What changed: graphs are thinned before they are drawn, which keeps each
stretch's first, last, highest and lowest point, so every visible peak and
trough survives. Only the view you pick is built. Uploads go straight to disk.
Downloads are built only when clicked. The reader memory-maps the file, and the
analysis stays in 32-bit floats (results identical to within 2×10⁻⁷).
*Graph display → Graph detail* sets how many points are drawn.
Calculations, peak values and downloads always use every sample.

**Display: two options at the top.**

1. **One recording at a time.** The same views as before (Overview, Raw
   channels, Main dFF, Z-score sliding mean, Z-score range analysis, …),
   chosen with a row of buttons. Only the chosen view is built.
2. **Side-by-side graphs.** 2–6 graphs, 1–3 per row. Each graph has its own
   recording and graph type: dF/F, z-score, z running mean, ΔF, raw 465/405,
   filtered 465, fitted 405 or F0. Options:
   - **Elapsed** or **Clock time** axis; clock time lines recordings up by
     time of day.
   - **Same time window in every graph**, a slider in hours or in clock time.
   - **Same y-scale for the same graph type.**

**▲▼ Peaks** (dF/F and z-score graphs, every side-by-side graph, the lick
graph):
- Marks the current **ceiling** (highest point) and **floor** (lowest point).
- Lists the top 5/10/20 peaks and troughs as distinct events, with elapsed
  and clock time. *Min. gap between events* stops one broad transient from
  filling the list.
- Tick **Remove** on any row to blank that event. It is blanked from where
  the trace leaves its median to where it returns, capped at ± N s. The
  ceiling or floor then moves to the next one, and the y-axis can refit to
  what is left.
- **Fix y floor** and **Fix y ceiling** work independently.
- **Restore all removed** undoes every removal.
- All of this is display-only: it never changes data, z-scores or downloads.

**📏 Ruler** (every graph):
- Turn it on, then click two points on the graph. With the default hover you
  don't need to hit the line exactly; the click takes the time under the
  cursor.
- Shows both times (elapsed and wall clock), the time between them (h:m:s,
  s, min, h), and the mean, min and max of the signal in between.
- A third click starts a new measurement.
- Timing resolution is the spacing of the drawn points; narrow the visual
  crop window, or raise *Graph detail*, for finer timing.

Both tools run inside `st.fragment`, so clicking a graph reruns only that
graph, not the whole app. They use Streamlit's own Plotly click events and
need no extra package. (`streamlit-plotly-events`, which another proposal
used, has not been updated since 2021.)

`python test_graph_tools.py` tests thinning, peak ranking, removal and time
formatting.

---

## 15 October 2026: PC-timestamped `.ppd` files

**Symptom.** A recording made with the modified acquisition program that
writes PC timestamps showed **twice its real duration** (47:51:36 for a
23:55:48 file), a sawtooth instead of a trace, a negative 405 slope with
R² = 0.000, and about 2% "clipping".

**Cause.** That program stores each sample as the usual 4 data words
(8 bytes) **followed by an 8-byte PC timestamp**, 16 bytes in all; the
header says so (`"pc_timestamps": true, "bytes_per_sample": 16`). Every
standard reader assumes 8 bytes, including this app's previous version and the
official pyPhotometry importer. It took each timestamp for two more samples of
light. Nothing in the file was damaged.

**Fix.** `photometry_core.read_ppd` reads the layout from the header, and
detects it from the data if an unlabelled file turns up. It also recovers
files whose last sample was cut off mid-write. On `m10_fasted-2026-10-14`:

| | Before | After |
|---|---|---|
| Duration | 47:51:36 | **23:55:48** |
| 405→465 slope | −0.738, clamped to 0 | **+2.66** |
| Fit R² | 0.000 | **0.892** |
| Clipping | 2.09% | **0%** |
| Start time | none | **2026-10-14 10:23:00.423** (UTC−5) |

**Wall-clock time is kept.** Every processed CSV now has `clock_unix` and
`clock_time` columns. Hovering any trace shows its clock time, and a line under
the summary cards gives the start and end. Files without PC timestamps get
`clock_time` from the header `date_time`. A lick CSV with clock timestamps
(e.g. LIQ HD `pc_clock`) is now **shifted onto the photometry clock**. Before,
it was laid over the photometry as if both had started at the same instant.

**Which clock?** Each PC timestamp is the moment the PC *received* a sample
(jitter about 3 ms). The stamps come from the Windows performance counter,
anchored to the wall clock once at the start. On m10 they gained **2.38 s over
the day** relative to the board's sample counter. pyPhotometry writes
`end_time` from the Windows wall clock when the file closes. That time is
**0.30 s after** the last sample on the sample clock, but **2.08 s before** the
last PC stamp, which is impossible unless the stamps drifted. So by default:

- **Time axis = board sample clock, anchored to the PC clock at the first
  sample.** This matches the wall clock that FED3 `PC_Timestamp` and LIQ HD
  `pc_clock` use.
- The PC stamps are used for the start time, to **detect lost samples** (a
  forward jump in PC time that the sample counter does not show; the time axis
  then includes the gap), and for the cross-check above. All of it is reported
  under *Processing notes*.
- *Processing method → Time axis* switches to following the stamps instead.

**Recovering files for other software.** `python3 convert_ppd.py file.ppd`
writes `file_standard.ppd` (a standard 8-byte file that any reader opens
correctly, checked against the official pyPhotometry importer), plus
`file_pc_timestamps.csv.gz` (every raw stamp) and `file_clock_report.json`. The
standard file keeps the PC start time in its header, so this app still shows
clock times for it. The original file is never modified.
`python3 check_ppd.py file.ppd` reports the layout, the clock checks and a
verdict for any file.

Also fixed: a file truncated mid-frame used to "fall back" to the other frame
layout whenever that divided the data, which silently misread it. The declared
layout is now kept and only the incomplete frame is dropped.

`test_core.py` sections 19–23 cover all of this, including the real m10 file
when it is in the folder.

---

## October 2026 update: calculations now follow Douglass et al. 2025

Default pipeline = STAR Methods of Douglass et al. (2025) *Cell Metabolism*
37:708-722, with unstated details taken from pyPhotometry (Akam & Walton 2019),
which the paper cites.

| Fix | Before | After |
|---|---|---|
| Negative 405 slope | Accepted. On M16 the slope was -17.8, which subtracted the real signal and amplified 405 noise | Constrained to >= 0 with a warning (toggle in sidebar) |
| F0 edge handling | 0.001 Hz filter held the first sample (F0 = 1.47 V on M16) | Mirror padding; F0 = 1.79 V (correct) |
| F0 decimation | Point sampling (aliasing) | Block averaging |
| 405 fit | IRLS default | OLS ("linear best fit", as in the paper); IRLS optional |
| Median / filter order | 1 s / order 3 | 5 samples / order 2 (pyPhotometry) |
| dF/F label | Ratio shown as "%" | True percent |
| Time axis | Hours only | s / min / h automatically |
| Export rate | Always 1 Hz | Auto: full rate for short files |
| Diagnostics | None | Slope, R^2, F0, warnings above every recording |

New sidebar section **Processing method (formulas)** exposes every setting,
plus an alternative pyPhotometry pipeline (double-exponential bleaching
correction). `.ppd` runs from the app skip the unused matplotlib PNGs.

`python test_core.py` runs 18 test groups, including OLS = scipy linregress,
the negative-slope guard, F0 edges, filter equivalence, and a check on the M16
recording if it is present.

---

## Earlier changes (kept for reference)

## File layout

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `ana.py` | Batch `.ppd` command-line pipeline (called by `app.py`) |
| `photometry_core.py` | **All maths.** Single source of truth, including `.ppd` reading and the clock model |
| `convert_ppd.py` | PC-timestamped `.ppd` → standard `.ppd` + timestamps (for other software) |
| `check_ppd.py` | Diagnose any `.ppd`: layout, clock, duration, verdict |
| `graph_tools.py` | Side-by-side graphs, peaks/troughs, time ruler, graph thinning |
| `fed3.py` | Reads FED3 controller output; intake, meals, event alignment, permutation test |
| `fed_view.py` | The "Feeding (FED3)" view |
| `ai_chat.py` | The "Ask the data" AI chat: data tools, free providers, answer check |
| `group_view.py` | The "Group analysis" view (events, signal check) |
| `signal_check.py` | Event response grades and sliding-mean recommendation |
| `plexon.py` | Plexon PMPS CSV and event-file import |
| `group_analysis.py` | Group computations (alignment, normalisation, group statistics, FED averaging, meal patterns, group meal response) |
| `interpret.py` | Fixed rules for how far a result can be trusted (405 control, fit R², n) |
| `run_local.command` / `.bat` / `.sh` | Start the app on your own computer |
| `lickometer.py` | Lick ingestion, bout detection, peri-event alignment |
| `theme.py` | Styling and Plotly defaults |
| `.streamlit/config.toml` | Base theme |
| `test_core.py` | Validation suite (`python test_core.py`) |
| `METHODS_EXPLAINED.md` | Full math + plain-language explanation (shown in app) |

---

## What changed, and why it matters

### 1. `.ppd` reading was wrong for some file types

The old `read_ppd` always reshaped the data block into
`n_analog_signals + n_digital_signals` = 4 columns.

Per the [pyPhotometry spec](https://pyphotometry.readthedocs.io/en/latest/user-guide/importing-data/),
each 2-byte word holds a 15-bit analog sample (top bits) and one digital sample
(bottom bit), but the **frame width depends on acquisition mode**:

| File type | Words per frame | Layout |
|---|---|---|
| Pulsed, pyPhotometry **v1.1+** | 4 | ch1 LED-on, ch1 LED-off, ch2 LED-on, ch2 LED-off |
| Continuous mode, **or any pulsed file before v1.1** | 2 | ch1, ch2 (already dark-subtracted on-board) |

A fixed width of 4 is correct only for the first row. On a 2-word file it
interleaves two consecutive timepoints. Measured against synthetic files with
known ground truth (`test_core.py`, section 3):

- signal vs isosbestic correlation became **r = 1.0000** — the same quantity
  computed twice — where the true correlation was **−0.16**
- the sample count **halved**, so a 48 h recording read as 24 h

If all your files are v1.1+ pulsed, the old code was right *by coincidence* and
your existing results stand. If any are continuous-mode or pre-v1.1, results
from those files were meaningless. `photometry_core.read_ppd` now selects the
layout from the header `mode` and `version` fields, with a fallback if the
declared layout does not divide the data.

Two further fixes in the same function:

- **Header keys.** The spec names them `n_analog_channels` / `n_digital_channels`.
  The old code read `n_analog_signals` / `n_digital_signals`, which are the keys
  of the dictionary *returned* by `import_ppd`, not the keys *in the file header*.
  On a spec-compliant file this raises `KeyError`. Both spellings are now accepted.
- **`volts_per_division` indexing.** `vpd[min(i, len(vpd)-1)]` mapped the four
  columns to scale factors `[0, 1, 1, 1]`. The correct mapping is `[0, 0, 1, 1]` —
  both words of channel 1 share channel 1's scale factor. Column 1 (the 465 dark
  baseline) was being scaled with channel 2's value. Harmless when the two values
  are identical, wrong whenever they are not.

### 2. The `.ppd` and `.csv` routes disagreed

`.ppd` files went through `ana.py`; `.csv` files through `app.py`. They used:

| | `ana.py` (`.ppd`) | `app.py` (`.csv`) |
|---|---|---|
| Low-pass | 10 Hz | 1 Hz |
| Motion correction | global linear fit | 60 s rolling regression |
| F0 | 0.001 Hz low-pass of 465 | 10th percentile of **405** |
| dF/F units | ratio | percent |

The same animal gave different answers depending on which file you uploaded.
Everything now routes through `photometry_core.process_photometry`.

### 3. Three calculation errors in the CSV path

**F0 was taken from the isosbestic channel.**

```python
f0 = np.nanpercentile(uv_raw, 10)   # uv_raw is the 405 channel
dff = 100.0 * delta_f / f0
```

F0 is baseline fluorescence of the *signal*. Dividing by a percentile of the raw
405 trace divides by a different physical quantity on a different scale. On the
test dataset this inflated reported dF/F by **1.7×** (27% vs 16%). F0 is now
derived from the 465 channel, with selectable method (slow low-pass, rolling
percentile, session percentile, or median).

**The fit was computed on filtered traces but applied to raw ones.**

```python
uv_fit = slope * uv_raw + intercept   # slope came from uv_filt/sig_filt
delta_f = sig_raw - uv_fit
```

This reinjected all the high-frequency noise the filter had just removed —
**1.7× more noise** than intended. deltaF is now computed entirely from filtered
traces.

**Isosbestic fitting used OLS.** Real calcium transients are genuine 465-only
divergences from the control channel. OLS treats them as error and pulls the fit
toward them, subtracting part of the real signal away. The default is now IRLS
(Huber, tuning constant 1.345), following Keevers & Jean-Richard-dit-Bressel
(2025) *Neurophotonics* 12:025003, which found IRLS superior to OLS for exactly
this step. OLS remains selectable via `fit_method`.

### 4. Performance and numerical stability

- **Median filter.** `scipy.signal.medfilt` is O(n·k) and zero-pads its edges.
  On a 48 h recording at 130 Hz with a 1 s kernel that is ~3×10⁹ operations, and
  it corrupts the first and last half-kernel of the trace. Replaced with
  `scipy.ndimage.median_filter` (rolling histogram, edge reflection): **0.05 s
  for 2 h of data**.
- **The 0.001 Hz F0 filter.** A 3rd-order Butterworth designed that close to DC
  at full sampling rate sits pathologically near the unit circle and loses
  precision. `lowpass` now decimates, filters, and interpolates back when the
  normalised cutoff drops below 1e-3: numerically stable and **0.37 s for 6 h**.

### 5. z-scoring

The app z-scored over the whole session everywhere. That is reasonable for
describing the shape of one long trace, but it forces every session to mean 0 and
SD 1 *by construction*, so values are not comparable across sessions or animals,
and a session containing large transients inflates its own denominator.

`photometry_core.zscore` now supports three modes:

| Mode | Centre / spread from | Use for |
|---|---|---|
| `session` | whole recording | describing one long trace (previous behaviour, still the default) |
| `baseline` | a defined baseline epoch | **event-locked analysis** — units become "SDs from this animal's own resting state" |
| `robust` | median and 1.4826·MAD | when transients or artefacts would inflate the SD |

The lickometer peri-event analysis uses `baseline` by default.

> **Note on paper-matching.** These corrections are grounded in the pyPhotometry
> binary spec and the Keevers & Jean-Richard-dit-Bressel (2025) methods paper,
> both verified directly. Searches for the specific Lowell-lab and Knight-lab
> methods sections returned general methodology papers rather than the exact
> papers intended. If you identify the specific references, the parameters in
> `photometry_core.DEFAULTS` can be checked line by line against them.

### 6. Cropping with time re-zero (new)

Sidebar → **Crop recording and re-zero time**.

Crop a 48 h recording at `24:00:00` and what was hour 24 becomes `00:00:00`,
hour 25 becomes hour 1, and so on.

- The offset subtracted is **exactly the requested boundary**, not the timestamp
  of the first surviving sample. If acquisition starts a fraction of a second
  after the boundary, using the first sample would shift the axis by that
  fraction; using the boundary makes "crop at 24 h" land on a clean zero.
- The original timeline is preserved in `original_time_sec`.
- Event annotations and lick times shift with the crop.
- Downloads match what is on screen.
- **Recompute z-score on the cropped window** (default on): after cropping, the
  kept window *is* the recording, so its z-score should describe that window.
  Turn it off to keep whole-session statistics — appropriate when comparing a
  segment against statistics defined over the full session.

This is distinct from the pre-existing **Visual crop window**, which only changes
what is drawn and leaves the data untouched. Both are available.

### 7. Lickometer section (new)

Collapsed by default; opens from the sidebar. Photometry workflow is unchanged
for anyone not recording licks.

**Input:** a pyPhotometry digital input (`digital_1` / `digital_2`), or an
uploaded CSV (one timestamp per lick, or a time column plus a 0/1 state column).
The digital input shares the photometry clock, so no alignment step is needed.

**Analysis:** debounce → bout detection (configurable inter-bout gap and minimum
licks per bout) → lick raster and rate aligned under dF/F → peri-bout-onset
heatmap with mean ± SEM → CSV exports of bouts, lick times, and the peri-event
matrix.

**One subtlety worth knowing about.** Photometry exports at 1 Hz, but mice lick
at 6–10 Hz. A downsampled binary digital column collapses an entire ~30-lick bout
into a single rising edge. During development this produced **17 licks and 0
bouts** where the truth was 750 licks and 25 bouts.

Two fixes:

1. `ana.py` writes exact rising-edge times at the **full acquisition rate** to
   `event_times_digital_N.csv`, before any downsampling. The app prefers these.
2. Downsampling no longer averages digital columns — averaging a TTL turns a lick
   into a fraction and destroys the edge. It now counts edges per bin into
   `digital_N_pulse_count`, so lick counts survive intact.

If the app ever has to fall back to approximate timing, it says so in the UI
rather than letting you trust it silently.

Validated end-to-end against a synthetic 3 h recording with 750 licks in 25
bouts: **750/750 licks recovered, 25 bouts, 30.0 licks/bout, 7.15 Hz within-bout
rate**, peri-bout baseline 0.000 → **+5.00 SD** post-onset.

### 7b. Lick CSVs: any layout, auto-detected (new)

`lickometer.load_licks_csv()` works out the layout itself. It reads:

| Layout | Example |
|---|---|
| LIQ HD raw export | `record_type,pc_clock,elapsed_s,device_ms,channel,...` |
| One timestamp per lick | `lick_time` in s, ms, min, or clock times |
| Time + 0/1 state column(s) | one column per bottle |
| Time + per-bin lick counts | hourly or per-minute totals |

Multi-bottle files are split automatically, by a `channel`/`bottle` column or by
one state column per bottle. Files with an index column, extra metadata columns,
or unsorted rows are handled.

**Why this needed more than a column picker.** A file can offer several time
columns that disagree, and choosing wrongly does not raise an error — it
silently produces a nonsense recording. The LIQ HD export that prompted this
contains both `pc_clock` and `elapsed_s`, and `elapsed_s` is corrupt: across the
recording the clock advances 23.4 h while `elapsed_s` advances 82,343 h. Read
with `elapsed_s` the file becomes a 9-year recording at essentially zero licks
per hour.

So candidate time columns are cross-checked against each other. A wall clock is
trusted over a free-running counter, because a counter can drift, wrap or be
reset by firmware and a clock cannot, and the disagreement is reported in the UI
rather than resolved silently. Metadata columns (`peak`, `dc`, `duration_ms`,
`split`) are excluded outright so they can never be mistaken for a time axis.

Units are inferred from whether the resulting **duration** is physically
plausible, not from the typical gap between licks. Gap-based inference fails on
a sensor that double-counts contacts: gaps of a few ms read as a file in minutes,
and every timestamp gets multiplied by sixty.

Times stay absolute. Re-basing to the first lick would shift the whole raster by
however long the animal took to start drinking, quietly misaligning it against
the photometry. Only a wall-clock column is re-based, to the first timestamp,
since its epoch carries no meaning.

Two sanity checks run on load and surface as warnings: an implausibly low
licks-per-hour (usually the wrong time column), and a median inter-lick interval
faster than a mouse can lick (usually a sensor double-counting).

**Plotting.** `plot_licks`, `plot_licks_with_signal` and `plot_peri_event` build
the figures, so the same picture can be made from a script. Two details matter at
24 h scale: the raster is decimated above ~40k ticks (the rate trace below always
uses every lick, so nothing quantitative is lost), and bouts are shaded with one
NaN-separated filled trace rather than one layout shape each — 1,035 `add_vrect`
calls took minutes and left the browser crawling; the single trace draws in
0.13 s.

**Lick-only analysis.** The lickometer section used to live inside the
per-recording layout, so uploading a lick CSV with no `.ppd` or `.csv` beside it
produced an empty page. A lick file alone now gets its own section with the
raster, per-bottle summary, bouts and CSV downloads.

### 8. Appearance

The red-on-black multiselect chips came from three stacked `<style>` blocks
fighting each other with blanket `!important` rules. Two did the damage:

```css
section[data-testid="stSidebar"] *:not(svg):not(path) { color: #111827 !important; }
div[data-baseweb="select"] div { background-color: #ffffff !important; }
```

The first repainted every descendant in the sidebar, including chip text meant to
be light-on-coloured. The second matched *every* nested div inside a select — not
just the outer control — so tag chips, their remove buttons and the clear button
all lost their styling.

Replaced with `.streamlit/config.toml` for base theming (so Streamlit styles its
own widgets correctly) plus one scoped stylesheet in `theme.py` that sets the
chips explicitly and uses no universal selectors. Also: colour-blind-safe trace
palette (Okabe–Ito derived), consistent Plotly styling, and removal of three
duplicate function definitions (`finish_fig`, `make_overview_figure`,
`make_raw_independent_figure` were each defined twice — Python kept the second,
so the first copies were dead code).

---

## Validation

```bash
python test_core.py
```

Covers `.ppd` reading in both frame layouts, demonstration of the old reader's
failure mode, crop/re-zero arithmetic, low-cutoff filter stability, median filter
speed and edge behaviour, IRLS vs OLS slope recovery, all three z-score modes,
and a full pipeline run. All tests pass.

`python test_lick.py` covers lick CSV auto-detection: the real LIQ HD file, all
four layouts, unit inference, multi-bottle splitting, debounce, malformed files,
backward compatibility with the previous API, and the plotting helpers.

**Testing was against synthetic files with known ground truth, not real
recordings.** Before trusting any published number, re-run one file you know well
and compare. Expect dF/F magnitudes to be **smaller** now that F0 is correct —
that change is the fix working, not a regression.
