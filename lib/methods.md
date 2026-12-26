# How this app turns light into neuron activity

This page explains every calculation the app performs, in two layers: the exact
math, and a plain-language version ("**In plain words**") that a high-school
student could follow.

**Primary reference.** Douglass AM, Kucukdereli H, Madara JC, ... Lowell BB
(2025). *Acute and circadian feedforward regulation of agouti-related peptide
hunger neurons.* Cell Metabolism 37:708–722. doi:10.1016/j.cmet.2024.11.009
(STAR Methods → "Fiber photometry recording analysis").

**Secondary reference** (cited by the paper as ref. 30, used for details the
paper does not state): Akam T & Walton ME (2019). *pyPhotometry: open source
Python based hardware and software for fiber photometry data acquisition.*
Sci Rep 9:3521, and the official pyPhotometry code (`tools/data_import.py`).

---

## The big picture

**In plain words.** A virus makes the neurons produce GCaMP, a protein that glows
brighter when the neuron is active (active neurons let calcium in, and calcium
makes GCaMP glow). An optic fiber shines blue light (465 nm) in and carries the
green glow back out to a light detector. The brighter the glow, the more active
the neurons.

The problem: the glow also changes for boring reasons. The mouse moves and the
cable bends, blood flow changes, and the dye slowly fades over hours
(photobleaching). So the fiber also shines violet light (405 nm). At 405 nm,
GCaMP's glow barely depends on calcium, so the 405 signal records the boring
changes only. We use it to subtract them out.

The pipeline, in order:

| Step | What it does | Formula |
|---|---|---|
| 0 | Read file, remove room light | $S = S_{on} - S_{off}$ |
| 1 | Median filter (remove spikes) | median of 5 neighbours |
| 2 | Low-pass filter (remove fast noise) | 10 Hz Butterworth, zero-phase |
| 3 | Fit 405 to 465 (motion model) | $\hat{U}(t) = a\,U(t) + b$ |
| 4 | Remove motion | $\Delta F = S - \hat{U}$ |
| 5 | Baseline | $F_0 =$ 0.001 Hz low-pass of $S$ |
| 6 | Normalise | $\Delta F/F_0$ |
| 7 | Standardise | $z = (x - \bar{x}) / s$ |
| 8 | Long-term trend | 30-min running mean |

Notation used below: $S(t)$ is the 465 nm signal, $U(t)$ is the 405 nm control
("UV"), $t$ is time, $f_s$ is the sampling rate (typically 20 Hz).

---

## Step 0. Reading the `.ppd` file

pyPhotometry saves a short text header (JSON) and then a long stream of
16-bit numbers. Each 16-bit number packs two things:

$$\text{word} = 2 \times \text{analog} + \text{digital}$$

The top 15 bits are the light reading; the bottom bit is the digital input
(e.g. a lickometer). The app separates them with bit operations:
`analog = word >> 1`, `digital = word & 1`.

Readings become volts by multiplying by `volts_per_division` from the header.

In pulsed mode (`2EX_1EM_pulsed`), each time point
stores **four** numbers: 465 with LED on, 465 with LED off, 405 with LED on, 405
with LED off. The LED-off reading measures stray light, so

$$S = S_{\text{LED on}} - S_{\text{LED off}}, \qquad U = U_{\text{LED on}} - U_{\text{LED off}}$$

This is exactly what the paper describes ("subtracting the baseline signal
before LED illumination reduced the effects of ambient light") and what the
official pyPhotometry importer does. The app also flags **clipping**: any
sample above 98% of the detector's maximum, using the same rule as the
official importer.

**In plain words.** Before each flash the machine measures how dark the room is.
Subtracting that is like weighing an empty cup first, so you only count the
water.

### Files with PC timestamps

The modified acquisition program writes an 8-byte PC timestamp (a float64,
seconds since 1970 UTC) after each sample's four words, so a sample is
16 bytes, not 8. The header declares this (`"pc_timestamps": true`,
`"bytes_per_sample": 16`). The app reads it from the header. A reader that
does not know about it takes each timestamp for two extra samples, which
doubles the duration and turns the trace into a sawtooth.

### The time axis and the clock

Sample $k$ is placed at

$$t_k = \frac{k}{f_s}, \qquad \text{clock}_k = T_0 + t_k$$

where $T_0$ is the PC clock time of the first sample.

$T_0$ comes from the per-sample timestamps. A timestamp is when the PC
*received* a sample (acquisition time plus a USB delay that is never
negative). So the recording is cut into 30-second blocks, and the
5th-percentile of $\text{stamp}_k - k/f_s$ in each block is taken as the
lower envelope. A straight line through those blocks gives $T_0$ (its
intercept) and the drift between the two clocks (its slope).

Why $k/f_s$ and not the stamps themselves: the stamps come from the Windows
performance counter, anchored once at the start, and they can run at a
slightly different rate from the Windows wall clock. In m10 they gained 2.38 s
in 24 h (27.6 ppm). pyPhotometry writes `end_time` from the wall clock when
the file closes. $k/f_s$ puts the last sample 0.30 s before it (the time
taken to stop); the stamps put it 2.08 s after it, which cannot happen. So the
board's sample clock, anchored to the wall clock at the start, is the better
match for other devices that log wall-clock time (FED3 `PC_Timestamp`, LIQ HD
`pc_clock`). The sidebar can switch to the stamps
($t_k$ = fitted stamp − $T_0$).

**Which clock the graphs use.** The paragraph above describes the older acquisition build, whose stamps came
from the Windows performance counter. The current recorder stamps every sample with the Windows system clock
itself (the header says `"source": "system_clock"`), the same clock FED3 writes. For those files the time axis
follows the fitted stamps by default, so photometry and FED3 share one clock; for the older files it stays on
$k/f_s$. The sidebar (**Time axis for PC-timestamped .ppd files**) overrides either choice.

**Events labelled in the recorder** carry both a sample number and a clock time. On a PC-clock time axis they are
placed by their clock time, which keeps them on the sample they were pressed at when data was lost or the two
clocks drift; otherwise by their sample number.

**Lost samples.** If samples are lost, the PC sees time pass that the sample
counter does not. The block lower envelope then steps up and stays up. Steps
over 0.2 s are located to the exact sample, and the time axis jumps by the
step. A step *down* can only be the PC clock being set back, so it is ignored.

**In plain words.** The photometry box counts its own ticks very evenly, 20 per
second. The PC writes down when each tick arrived, but its handwriting is a
little shaky and its watch runs slightly fast. So we read the PC's note for
the *first* tick to know when the recording started, then count ticks from
there. We also check the PC's notes to make sure no ticks went missing.

---

## Step 1. Median filter

Each point is replaced by the median (middle value) of itself and its
neighbours, using a window of $k = 5$ samples:

$$\tilde{S}(t_i) = \operatorname{median}\{S(t_{i-2}), \dots, S(t_{i+2})\}$$

The paper says data were "median-filtered" but gives no window size. 5 samples
is the pyPhotometry convention. At 20 Hz that is 0.25 s, short enough not to
blunt GCaMP6s transients. (The previous code used a 1-second window.)

**In plain words.** If one reading suddenly jumps because of an electrical glitch,
its four neighbours outvote it. Unlike an average, the median ignores a single
crazy value completely.

---

## Step 2. Low-pass filter (10 Hz)

A Butterworth filter keeps slow changes and removes fast ones. Its gain at
frequency $f$ is

$$|H(f)|^2 = \frac{1}{1 + (f / f_c)^{2n}}$$

with cutoff $f_c = 10$ Hz and order $n = 2$ (pyPhotometry's order; the paper
does not state one). The filter is run forwards and then backwards
(`filtfilt`), which cancels the time delay a one-way filter would cause, so
peaks are not shifted.

**Important for 20 Hz data.** The highest frequency a signal sampled at $f_s$
can contain is the Nyquist frequency, $f_s / 2$. At 20 Hz that is 10 Hz. So a
10 Hz low-pass on 20 Hz data has nothing to remove: it is the identity. The
app skips it and tells you so in "Processing notes". This is not a bug. The
paper's recordings were also 20 Hz.

**In plain words.** If you take 20 photos per second, you cannot see anything
flickering faster than 10 times per second. So a filter that removes "faster
than 10 per second" has no work to do.

---

### Recordings faster than 20 Hz

After the 10 Hz low-pass, recordings sampled faster than 20 Hz are averaged in whole blocks down to about 20 to
26 Hz for the analysis (130 Hz: blocks of 5 samples = 26 Hz). The 10 Hz filter has already removed everything
such a rate cannot hold. Each averaged value is stamped with the middle of its block.

---

## Step 3. Motion correction: fitting 405 onto 465

The paper: *"Motion correction was performed by finding a linear best fit to
the 405 nm signal and subtracting this from the 465 nm signal."*

We look for numbers $a$ (slope) and $b$ (intercept) that make the scaled 405
match the 465 as closely as possible:

$$\hat{U}(t) = a\,U(t) + b$$

"As closely as possible" means minimising the sum of squared differences
(ordinary least squares, OLS):

$$(a, b) = \arg\min_{a,b} \sum_t \big[S(t) - a\,U(t) - b\big]^2$$

Setting the derivatives to zero gives the closed-form answer:

$$a = \frac{\operatorname{cov}(U, S)}{\operatorname{var}(U)}, \qquad b = \bar{S} - a\,\bar{U}$$

The app reports the quality of the fit as $R^2$, the fraction of the 465
variance explained by the fitted 405:

$$R^2 = 1 - \frac{\sum_t [S(t) - \hat{U}(t)]^2}{\sum_t [S(t) - \bar{S}]^2}$$

The app's OLS is checked against `scipy.stats.linregress` in
`tests/test_crosscheck.py` and agrees to 9 decimal places.

### Why a negative slope is rejected

Movement, cable bending and blood-flow changes alter how much light gets
through the fiber at **both** wavelengths **in the same direction**. Therefore a
genuine motion artefact always produces a **positive** slope $a$.

A negative slope means the regression found that 465 goes up when 405 goes
down. That is not motion. It happens when 465 contains a large real change
and 405 drifts slightly the other way. GCaMP is not perfectly
calcium-insensitive at exactly 405 nm (its true isosbestic point is a few nm
higher), so when calcium rises, the 405 glow dips a little. The regression
then multiplies that tiny noisy dip by a large negative number to "explain"
the real rise, and subtracting it deletes the biology and injects amplified
405 noise.

With **"Reject negative 405 slopes"** on (the default), the app applies the
constraint $a \ge 0$. The least-squares solution under that constraint, when
the unconstrained slope is negative, is

$$a = 0, \qquad b = \bar{S}$$

so nothing except a constant is subtracted, and a warning is displayed. Turn
the option off to get the literal unconstrained fit.

**In plain words.** The 405 light is the "bump detector". When the mouse bumps
its cable, both colours dim together, so we measure how much the 465 dims for
each unit the 405 dims and subtract that. If the math says "465 gets brighter
whenever 405 gets dimmer", that is not a bump: bumps make both dimmer. It is
real brain activity, and we must not subtract it.

---

## Step 4. ΔF (the motion-corrected signal)

$$\Delta F(t) = S(t) - \hat{U}(t)$$

in volts. Both terms use the filtered traces. (An earlier version of the CSV
route subtracted from the *unfiltered* trace, putting the noise back in.)

**In plain words.** What is left after removing the bump-related part is the
part that comes from the neurons.

---

## Step 5. F0, the baseline

The paper: *"F0 is the low-pass filtered 465 nm signal (0.001 Hz cutoff) of the
whole recording session."*

$$F_0(t) = \text{LowPass}_{0.001\,\text{Hz}}\big[S(t)\big]$$

0.001 Hz is one cycle every 1000 s ≈ 16.7 minutes. F0 therefore keeps only
changes slower than about a quarter of an hour, which over multi-day
recordings is mainly photobleaching.

Two numerical details matter.

**Edge padding.** A forward-backward filter needs data beyond each end of the
trace. The standard scipy padding is a handful of samples, under a second.
Against a 16-minute filter, that left the filter "holding" the first value of
the recording, so F0 equalled the first sample. The app now mirror-pads each
end by three filter periods ($3 / f_c$ = 50 minutes of mirrored data). The
result converges to what an ideal low-pass returns.

**Very low cutoffs.** Designing a 0.001 Hz filter directly at 20 Hz is
numerically fragile. The app first averages blocks of samples (block averaging
is itself a low-pass filter, so nothing fast leaks into the baseline), filters
the shorter series, then interpolates back.

**Short recordings.** If a recording is shorter than one filter period
(< 16.7 min), the 0.001 Hz component is simply the average, so
$F_0 \approx \bar{S}$. The app warns you.

**In plain words.** F0 is "how bright it normally is". We find it by blurring the
recording so heavily that only the very slow trend survives, like looking at
a mountain range from far away: you see the overall slope, not the rocks.

---

## Step 6. ΔF/F0 (percent change)

$$\frac{\Delta F}{F_0}(t) = \frac{S(t) - \hat{U}(t)}{F_0(t)}$$

Stored as a ratio in the `_dFF` column (0.05 = 5%) and as percent in
`_dFF_percent` (×100). The graphs show percent.

**In plain words.** A 0.1-volt rise is big if normal brightness is 0.5 V (+20%)
and small if it is 5 V (+2%). Dividing by F0 turns volts into "percent brighter
than normal", so mice with more or less virus, or different fibers, can be
compared fairly.

---

## Step 7. Z-score

$$z(t) = \frac{x(t) - \bar{x}}{s_x}, \qquad x = \frac{\Delta F}{F_0}$$

where $\bar{x}$ is the session mean and $s_x$ the session standard deviation
($s_x = \sqrt{\tfrac{1}{N-1}\sum (x - \bar{x})^2}$). By construction, every
session has mean 0 and SD 1.

Optional modes (sidebar, lickometer) use a baseline window or the robust
version $z = (x - \text{median}) / (1.4826 \cdot \text{MAD})$, which is not
inflated by a few huge transients.

**In plain words.** z = 2 means "two typical wiggles above this mouse's average
today". It puts every recording on the same ruler.

---

## Step 8. Long-term traces (30-minute running mean)

For day-long recordings the paper plots a 30-minute running average:

$$\bar{z}_{30}(t) = \frac{1}{N_w}\sum_{|t_j - t| \le 15\,\text{min}} z(t_j)$$

The window is set in time (not sample count), so it is correct even with gaps.
Change it in **Processing method → Long-term running average** or in the
z-score tab.

**In plain words.** Like a weather report giving the weekly average temperature
instead of every minute's reading: it shows the trend (e.g. a daily rhythm)
and hides the jitter.

---

## Event-aligned measures from the paper

For feeding bouts the paper compares the mean z-score from 40 to 20 s before
bout start with the mean from 0 to 20 s after (for meals: 100–50 s before vs
0–50 s after):

$$\Delta z = \overline{z}_{\text{after}} - \overline{z}_{\text{before}}$$

(The methods write it as before − after but report decreases as negative
numbers, e.g. −0.21 for bouts and −0.75 for meals, so read it as
after − before.) The **Z-score range analysis** tab gives the mean z in any
windows you define, from which this difference can be taken.

---

## Alternative pipeline: pyPhotometry (Akam & Walton)

Selectable in **Processing method → Pipeline**. Instead of a low-pass baseline,
it fits a double-exponential bleaching curve to each channel:

$$B(t) = c + A_{fast}\,e^{-t/\tau_{fast}} + A_{slow}\,e^{-t/\tau_{slow}}$$

(fitted on 1-Hz averages, $60 \le \tau_{fast} \le 600$ s,
$600 \le \tau_{slow} \le 36000$ s, as in the official code). Then

$$S_{bc} = S - B_S, \quad U_{bc} = U - B_U, \quad \text{motion} = a\,U_{bc} + b$$

$$\Delta F = S_{bc} - \text{motion}, \qquad \frac{\Delta F}{F_0} = \frac{\Delta F}{B_S}$$

Fitting on bleach-corrected traces stops slow bleaching trends from dominating
the 405 regression. If the exponential fit fails to converge, the app falls
back to the Douglass pipeline and says so.

---

## Alternative pipeline: Robust (2025)

Selectable in **Processing method → Pipeline**. It answers two weaknesses of the default: a least-squares fit is
pulled by real activity, and a control that moves against the signal should not be subtracted at all.

1. **Fit.** The control is fitted to the signal with iteratively reweighted least squares and Tukey's bisquare
   weights, $w = (1 - u^2)^2$ for $|u| < 1$ and 0 beyond, $u = \text{residual} / (1.4 \cdot 1.4826 \cdot \text{MAD})$
   (Keevers & Jean-Richard-dit-Bressel 2025). Samples far from the line, which is where real activity sits, get
   no weight. With a **reference period**, the line is fitted on that period only and applied to the whole
   recording.
2. **Is the control usable?** Both channels are reduced to their fast part (1-s means minus a 60-s running
   median) and correlated. The control is **not** subtracted when the fitted slope is negative, when the fitted
   control is not positive, or when that correlation is below −0.10 (the control then carries an inverted copy
   of the signal). **Use the control channel: Always / Never** overrides the automatic choice.
3. **Too steep a fit.** If the free slope is more than 3 times the plain ratio of the two channels, the control is
   scaled in proportion instead ($\hat{U} = k\,U$, $k$ = median of $S / U$), because such a slope means a
   lasting change in the signal was being fitted as bleaching.
4. **dF/F.** With the control: $\Delta F / F = (S - \hat{U}) / \hat{U}$. Without it: the control's own bleaching
   curve (a double exponential fitted to its 1-s means) is scaled to the signal and used as the baseline,
   $\Delta F / F = (S - B) / B$. If the control's fast changes still go with the signal's ($r > 0.30$), that fast
   part alone is fitted and removed first.

Every one of these decisions is written under **Processing notes** for the recording it was made for.

---

## Comparing groups and time ranges

* **Two groups.** Welch's t-test and Mann-Whitney U treat the groups as different animals. When the same animals
  are in both groups (same names; at least 3, and at least half of the smaller group), a paired t-test and the
  Wilcoxon signed-rank test on each animal's difference are given as well. For the same mice measured in two
  states, report the paired ones.
* **Average of a time range (Z-score ranges).** The average is taken from the z-score itself inside the range.
  The 30-minute sliding mean is not used for it: each of its points also holds the 15 minutes before and after,
  so its average over a range mixes in time outside the range. On real recordings that made a change between two
  adjoining 30-minute ranges look 20 to 45 % smaller than it was. Min, max and range describe the trace chosen.

---

## Changing the method after the analysis has run

Any change under **Processing method** updates the loaded recordings at once. With the original files loaded,
the whole analysis is re-run. Without them (an analysis opened from a `.pyphot` file saved without the
originals), the saved 1-sample-per-second 465 and 405 signals are re-processed instead. They are averages of the
full-rate samples, so no median filter is applied, and the z-score is put on the same footing as the full-rate
original:

$$z = \frac{x - \bar{x}}{k\,s_{1\,s}}, \qquad k = \frac{s_{full}}{s_{1\,s}} \text{ of the previous result}$$

On test recordings this matched a full re-run to r ≥ 0.9998, with z-scores within 0.015 SD on average. A
message under the Run button says how far the signal moved (correlation with the previous dF/F, and the mean
change of the z-score).

**Why the methods often look alike.** All three divide by a slow baseline and subtract the 405 fit only when it
is valid. When the 405 fit is negative or the control moves against the signal (common in long recordings),
none of them subtracts it, so they start from the same 465 signal and differ only in the slow baseline
(bleaching). z-scoring, a 30-minute mean, and event-aligned graphs (each event minus its own pre-event mean) all
remove most of that difference.

## Saved analysis files

A `.pyphot` file stores each recording once at 1 sample per second. Columns that are exact copies or exact
rescalings of another (dF/F in %, ΔF/F0, z-score, hours, Unix time) are rebuilt when the file is opened; clock
text is stored as numbers; signals as 32-bit floats (7 significant digits, error below 10⁻⁵ SD); time stamps as
whole microseconds. This makes files about 7× smaller than before. API keys and passwords are never saved.

---

## Custom baseline: what changes and what does not

Re-normalising to a baseline stretch $B$ instead of the whole recording $W$ is a straight-line rescale:

$$z_B = \frac{s_W}{s_B}\, z_W + \frac{\bar{x}_W - \bar{x}_B}{s_B}$$

The shape of the trace never changes. Only the zero moves (to the baseline mean) and, for z, the unit is
stretched by $s_W / s_B$. A quiet baseline (small $s_B$) therefore makes every z value larger without any change
in the signal. For dF/F the custom baseline is almost a pure shift: $(1 + x)/(1 + \bar{x}_B) - 1 \approx x - \bar{x}_B$.

To compare animals or days, use % change, or the baseline-centred z, $(x - \bar{x}_B)/s_W$: zero at the baseline,
but in the same unit as the whole-recording z-score.

---

## Checklist when you look at a new recording

1. **Slope a.** Should be positive. A clamped slope means the fit could not find
   a motion artefact; check the raw traces by eye.
2. **R².** High R² means much of 465 was explained by 405 (lots of motion was
   removed). Very low R² means little was removed, which is fine for a still
   animal.
3. **Clipping warning.** If present, lower the LED current; clipped data cannot
   be corrected.
4. **Duration warning.** Under ~17 min, F0 is just the mean.
5. **Raw channels tab.** Always look at the raw data. No pipeline replaces your
   eyes.

---

## Glossary

- **465 nm / 405 nm**: blue and violet excitation light. 465 reports calcium; 405 is the control.
- **Isosbestic point**: the wavelength at which GCaMP glows equally with or without calcium (~410–415 nm). 405 nm is close but not exact.
- **Nyquist frequency**: half the sampling rate; the fastest change the data can represent.
- **Low-pass filter**: keeps slow changes, removes fast ones.
- **Zero-phase filter**: run forwards and backwards so events aren't delayed.
- **OLS**: ordinary least squares, the standard "line of best fit".
- **R²**: fraction of variation explained by the fit (0 to 1).
- **Photobleaching**: dye slowly losing brightness under light exposure.
- **Z-score**: distance from the average, measured in standard deviations.

## Statistical safeguards (December 2026 revision)

These rules were added after a methods review; each was checked on synthetic data with a known answer
(`tests/validate_methods.py`).

* **Peaks and dips are never tested against 0.** The largest value of pure noise is about +2 baseline SDs, so a
  one-group test of "peak z" against 0 is significant in every data set. The app reports **peak z above baseline
  noise** = the peak in the response window minus the same extreme found in an equally long stretch at the end of
  the baseline (about 0 when nothing happened), and offers the one-group test only for that measure and for means.
* **Daily rhythm (cosinor).** Fitted to the un-folded hourly series with a straight-line drift term:
  y = M + b·t + A·cos(2π(ZT − φ)/24). The F-test compares it with drift alone and uses an effective sample size
  n(1 − r₁)/(1 + r₁), r₁ = lag-1 autocorrelation of the residuals (Bartlett 1946). **p is given only for recordings
  of 2 days or more**: one day cannot separate a rhythm from slow drift. The same fit on the 405 channel is the
  negative control. Peak times are compared with circular statistics (circular mean, Rayleigh test, permutation
  test of the difference of circular means; Batschelet 1981).
* **Meal responses.** The change after a meal is compared with the change expected from the signal's state just
  before it (level in the baseline window, drift into it, drift from it to the event), learnt by regression from
  moments without eating, and the p-value comes from shifting the whole meal series in time (keeps meal
  clustering). The unadjusted random-times test is still shown for comparison.
* **Lasting changes.** A change that lasts (fast then refeed, pup removal) and coincides with bleaching is partly
  removed by any whole-recording fit of the control (a true ±30 % step read as −20 % / +15 %). Set **Control fit:
  reference period** to the time before the change; the fit from that period is applied to the whole recording
  (−29.6 % / +29.6 % in the same test). If the two channels bleach at different rates, a slow residual drift remains
  and no method can separate it from a lasting change within one recording; a no-manipulation control recording
  shows its size.
* **The default pipeline is unchanged (Douglass et al. 2025).** Its ordinary least-squares fit can be pulled by real
  activity (Keevers & Jean-Richard-dit-Bressel 2025), and its F0 follows the signal, so for lasting changes use the
  Robust pipeline with a reference period.
* **Main period of a fluctuation** is reported only when its spectral peak stands above the recording's own smooth
  background spectrum (quadratic fit in log-log; peak-to-background ratio tested as the largest of m exponential
  variables, m = frequencies searched; cf. Torrence & Compo 1998). The untested highest point is listed separately.
* **Default baseline** in the group view skips the first 30 min of long recordings (fast bleaching, handling).
* **Meals.** The 300 s rule in Douglass et al. 2025 was defined on BioDAQ feeding bouts, not FED3 pellets; the
  default now needs at least 2 pellets so that a single pellet is not a meal.
* **Multiple looks.** Holm covers only the pairwise tests within one measure. The compare panel counts how many
  measure/view combinations were examined and shows the Bonferroni threshold for that number.
* **Windows and selection.** Choose windows before looking at the response, and do not report the response that was
  used to select the animals (Kriegeskorte et al. 2009).
* **Sensor.** The sensor type is stored with the analysis; for GRAB / dLight sensors 405 nm is not isosbestic and a
  warning is shown when the control is subtracted.
