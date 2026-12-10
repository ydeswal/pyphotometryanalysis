"""Known-answer checks of the analysis methods on synthetic data (no effect unless stated).
Run:  python tests/validate_methods.py [n_experiments]
Each line prints the false-positive rate (should be about 5 %) or the recovered value (should match the truth)."""
import sys
from pathlib import Path

import numpy as np
from scipy import stats as ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import baseline as bl  # noqa: E402
import fed3  # noqa: E402
import fluctuation as fl  # noqa: E402
import longitudinal as lg  # noqa: E402
import photometry_core as pc  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
R = {}


def ou(n, tau, rng, sd=1.0):
    """Slow random drift (Ornstein-Uhlenbeck, time constant tau samples)."""
    a = np.exp(-1.0 / tau)
    e = rng.normal(0, sd * np.sqrt(1 - a * a), n)
    x = np.empty(n)
    x[0] = rng.normal(0, sd)
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def rate(ps):
    ps = np.asarray(ps, float)
    ps = ps[np.isfinite(ps)]
    return 100.0 * np.mean(ps < 0.05) if ps.size else float("nan")


def t1_peak():
    """8 animals, pure noise, 'Peak (up)' of each tested against 0."""
    old, new, zs, ex = [], [], [], []
    for k in range(N):
        rng = np.random.default_rng(k)
        a, b = [], []
        for _ in range(8):
            t = np.arange(0, 1200.0, 1.0)
            y = rng.normal(0, 1, t.size) + ou(t.size, 30, rng)
            r = bl.measure_response(t, y, 0, 600, 600, 1200, "up", 2.0)
            a.append(r["peak_z"])
            b.append(r["peak_z_excess"])
        old.append(ss.ttest_1samp(a, 0).pvalue)
        new.append(ss.ttest_1samp(b, 0).pvalue)
        zs.append(np.mean(a))
        ex.append(np.mean(b))
    R["1 peak vs 0, noise only: mean peak z"] = (np.mean(zs), np.mean(ex))
    R["1 peak vs 0, noise only: % significant"] = (rate(old), rate(new))
    # power: a real +3 SD bump must still be found
    new = []
    for k in range(N):
        rng = np.random.default_rng(k)
        b = []
        for _ in range(8):
            t = np.arange(0, 1200.0, 1.0)
            y = rng.normal(0, 1, t.size) + ou(t.size, 30, rng) + 3.0 * np.exp(-0.5 * ((t - 700) / 30) ** 2)
            b.append(bl.measure_response(t, y, 0, 600, 600, 1200, "up", 2.0)["peak_z_excess"])
        new.append(ss.ttest_1samp(b, 0).pvalue)
    R["1 real +3 SD bump: % detected (power)"] = (float("nan"), rate(new))


def t2_cosinor():
    def run(make, hours):
        old, new = [], []
        for k in range(N):
            rng = np.random.default_rng(k)
            t = np.arange(0, hours * 3600.0, 60.0)
            y = make(t, rng)
            cs = "2026-01-01 09:00:00"
            means, _ = lg.hourly_profile(t, y, __import__("pandas").Timestamp(cs), 7.0)
            old.append(lg.cosinor(np.arange(24) + 0.5, means)["p"])
            new.append(lg.cosinor_series(*lg.hourly_series(t, y, cs, 7.0))["p"])
        return rate(old), rate(new), 100.0 * np.mean(np.isfinite(new))
    drift = lambda t, rng: ou(t.size, 600, rng) + rng.normal(0, 0.3, t.size)
    bleach = lambda t, rng: 3 * np.exp(-t / (8 * 3600.0)) + rng.normal(0, 1, t.size)
    white = lambda t, rng: rng.normal(0, 1, t.size)
    rhythm = lambda t, rng: np.cos(2 * np.pi * t / 86400.0) + 0.5 * ou(t.size, 300, rng) + rng.normal(0, .3, t.size)
    for name, f in (("random drift", drift), ("leftover bleaching", bleach), ("white noise", white)):
        o, n, tested = run(f, 24)
        R[f"2 cosinor, 24 h, {name}: % significant"] = (o, n if tested else "not tested (1 cycle)")
        o, n, _ = run(f, 72)
        R[f"2 cosinor, 72 h, {name}: % significant"] = (o, n)
    o, n, _ = run(rhythm, 72)
    R["2 cosinor, 72 h, REAL rhythm + drift: % detected"] = (o, n)


def t3_meals():
    def run(place):
        old, new = [], []
        for k in range(N):
            rng = np.random.default_rng(k)
            t = np.arange(0, 20 * 3600.0, 1.0)
            y = ou(t.size, 600, rng) + rng.normal(0, 0.5, t.size)
            ev = place(t, y, rng)
            r = fed3.permutation_test(t, y, ev, (-100, -50), (0, 50), n_perm=1000, seed=k)
            old.append(r["p_unmatched"])
            new.append(r["p"])
        return rate(old), rate(new)

    def random_ev(t, y, rng):
        return np.sort(rng.uniform(600, t[-1] - 600, 40))

    def trail(y, n):   # mean of the n samples BEFORE each moment (the animal cannot see the future)
        c = np.r_[0.0, np.cumsum(y)]
        out = np.full(y.size, np.nan)
        out[n:] = (c[n:-1] - c[:-n - 1]) / n
        return out

    def pick(score, t, rng):
        c = np.flatnonzero(score > np.nanquantile(score, 0.85))
        c = c[(c > 900) & (c < t.size - 600)]
        return np.sort(t[rng.choice(c, 40, replace=False)])

    def high_ev(t, y, rng):   # eats when the signal has been high for the last minute; no response
        return pick(trail(y, 60), t, rng)

    def rising_ev(t, y, rng):  # eats when the signal has been rising over the last 3 minutes; no response
        return pick(trail(y, 60) - np.r_[np.full(120, np.nan), trail(y, 60)[:-120]], t, rng)
    R["3 meals at random times: % significant"] = run(random_ev)
    R["3 meals when signal is HIGH, no response: % significant"] = run(high_ev)
    R["3 meals when signal is RISING, no response: % significant"] = run(rising_ev)
    old, new = [], []
    for k in range(N):   # power: a true drop of 0.5 SD after each meal
        rng = np.random.default_rng(k)
        t = np.arange(0, 20 * 3600.0, 1.0)
        y = ou(t.size, 600, rng) + rng.normal(0, 0.5, t.size)
        ev = random_ev(t, y, rng)
        for e in ev:
            m = (t >= e) & (t < e + 120)
            y[m] -= 0.5
        r = fed3.permutation_test(t, y, ev, (-100, -50), (0, 50), n_perm=1000, seed=k)
        old.append(r["p_unmatched"])
        new.append(r["p"])
    R["3 REAL -0.5 SD response after meals: % detected"] = (rate(old), rate(new))


def t4_step():
    fs = 20.0
    t = np.arange(0, 3 * 3600.0, 1 / fs)
    for step in (-0.30, +0.30):
        row = []
        for cfg in ({"pipeline": "douglass2025"}, {"pipeline": "robust2025"},
                    {"pipeline": "robust2025", "fit_window_sec": (0, 5400)}):
            rng = np.random.default_rng(0)
            b405 = 1.0 * (0.25 * np.exp(-t / 1500.0) + 0.75 * np.exp(-t / 40000.0))
            b465 = 2.0 * (0.25 * np.exp(-t / 1500.0) + 0.75 * np.exp(-t / 40000.0))
            art = 0.01 * ou(t.size, 40, rng)
            act = 0.03 * np.abs(ou(t.size, 200, rng))
            s = b465 * (1 + act + step * (t > 5400)) * (1 + art) + rng.normal(0, 0.004, t.size)
            c = b405 * (1 + art) + rng.normal(0, 0.004, t.size)
            r = pc.process_photometry(s, c, fs, dict(cfg, dff_units="percent"), analysis_hz=1.0)
            d = r["dFF"]
            tt = np.arange(d.size) / r["fs"]
            row.append(float(np.nanmean(d[(tt > 6000) & (tt < 10000)]) - np.nanmean(d[(tt > 1800) & (tt < 5400)])))
        R[f"4 true {100 * step:+.0f} % step at 90 min: measured % (Douglass | Robust with reference period)"] = \
            (row[0], row[2])
        R[f"4 true {100 * step:+.0f} % step at 90 min: Robust WITHOUT a reference period"] = (float("nan"), row[1])


def t5_period():
    def run(make):
        old, new = [], []
        for k in range(N):
            rng = np.random.default_rng(k)
            n = int(24 * 3600 / 30)
            y = make(n, rng)
            sp = fl.spectrum(y, 30.0, np.ones(n, bool))
            old.append(sp["peak_period_h"])
            new.append(sp["dominant_period_h"])
        new = np.array(new)
        return float(np.nanmedian(old)), 100.0 * np.mean(np.isfinite(new)), float(np.nanmedian(new)) \
            if np.isfinite(new).any() else float("nan")
    drift = lambda n, rng: ou(n, 400, rng) + rng.normal(0, 0.3, n)
    walk = lambda n, rng: np.cumsum(rng.normal(0, 0.05, n)) + rng.normal(0, 0.3, n)
    white = lambda n, rng: rng.normal(0, 1, n)
    sine = lambda n, rng: 0.7 * np.sin(2 * np.pi * np.arange(n) * 30 / 7200.0) + ou(n, 400, rng) + rng.normal(0, .3, n)
    for name, f in (("random drift", drift), ("random walk", walk), ("white noise", white)):
        o, pct, _ = run(f)
        R[f"5 main period, {name}: (old: median 'period' h, new: % of recordings given a period)"] = (o, pct)
    o, pct, med = run(sine)
    R["5 REAL 2.0 h rhythm + drift: (old median h, new % detected)"] = (o, pct)
    R["5 REAL 2.0 h rhythm + drift: new median period h"] = (float("nan"), med)


if __name__ == "__main__":
    for f in (t1_peak, t2_cosinor, t3_meals, t4_step, t5_period):
        f()
    print(f"{'check':86s} {'before':>10s} {'after':>22s}")
    for k, (a, b) in R.items():
        fa = f"{a:10.2f}" if isinstance(a, float) else f"{a!s:>10s}"
        fb = f"{b:22.2f}" if isinstance(b, float) else f"{b!s:>22s}"
        print(f"{k:86s} {fa} {fb}")
