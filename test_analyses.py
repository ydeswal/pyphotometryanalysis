"""Hand-checked values for the v14 analyses: response vs a chosen baseline (incl. a dip before a peak), tau,
lights transitions, cosinor, hourly ZT profile, event-aligned average, group statistics."""
import numpy as np
import pandas as pd

import baseline as bl
import group_analysis as ga
import longitudinal as lg

fails = []


def check(name, cond, extra=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra else ""))
    if not cond:
        fails.append(name)


rng = np.random.default_rng(0)
print("=== baseline = the dip before a peak ===")
t = np.arange(0, 1200, 0.1)
y = 0.2 * rng.standard_normal(t.size)
y[(t >= 300) & (t < 400)] -= 3.0                                     # dip
y += np.where(t >= 400, 6.0 * np.exp(-np.clip(t - 400, 0, None) / 60.0), 0.0)   # peak, decays (tau 60 s)
r_dip = bl.measure_response(t, y, 300, 400, 400, 700, "up", 0.0)
r_pre = bl.measure_response(t, y, 0, 300, 400, 700, "up", 0.0)
check("peak against the dip: about (6 + 3) / 0.2 SD", 38 < r_dip["peak_z"] < 52, f"{r_dip['peak_z']:.1f}")
check("peak against the quiet period: about 6 / 0.2 SD", 25 < r_pre["peak_z"] < 36, f"{r_pre['peak_z']:.1f}")
check("peak at the start of the response window", r_pre["peak_time_s"] < 2)
t2 = np.arange(0, 1200, 0.1)
y2 = np.where(t2 >= 400, 5.0 * (1 - np.exp(-(t2 - 400) / 50.0)), 0.0) + 0.01 * rng.standard_normal(t2.size)
r2 = bl.measure_response(t2, y2, 100, 400, 400, 1000, "up", 0.0)
check("tau of a rise with time constant 50 s = 50 s (63 % of the way to the peak)", abs(r2["tau_s"] - 50) < 2,
      f"{r2['tau_s']:.1f}")

print("\n=== lights transitions ===")
cs = pd.Timestamp("2026-11-17 08:00")
tt = np.arange(0, 3 * 86400, 30.0)
hod = (8 + tt / 3600) % 24
d = np.where((hod >= 10) & (hod < 22), 10.0, 0.0) + 0.5 * rng.standard_normal(tt.size)
tr = bl.light_transitions(cs, 0, tt[-1], 10.0)
check("lights off at 10 AM found each day", [round(x / 3600, 3) for x in tr] == [2.0, 26.0, 50.0], str(tr))
R = bl.transition_responses(tt, d, tr, 1800, 3600, 1800, "pct")
ch = [r["change, first 30 min"] for r in R["rows"]]
check("change = (1 + 0.10)/(1 + 0) - 1 = +10 % each day", np.allclose(ch, 10.0, atol=0.3), str(np.round(ch, 2)))
Rz = bl.transition_responses(tt, d, tr, 1800, 3600, 1800, "z")
check("same in baseline SDs: 10 / (that day's baseline SD)",
      np.allclose([r["change, first 30 min"] * r["baseline SD dF/F (%)"] for r in Rz["rows"]], 10, atol=0.3))

print("\n=== cosinor and ZT profile ===")
h = np.arange(0, 48, 0.25)
v = 2 + 1.5 * np.cos(2 * np.pi * (h - 7.0) / 24)
c = lg.cosinor(h, v)
check("cosinor recovers mesor 2, amplitude 1.5, acrophase 7", abs(c["mesor"] - 2) < 1e-9 and
      abs(c["amplitude"] - 1.5) < 1e-9 and abs(c["acrophase"] - 7) < 1e-9 and c["r2"] > 0.999999)
t3 = np.arange(0, 2 * 86400, 60.0)
cs3 = pd.Timestamp("2026-11-17 22:00")
y3 = ((22 + t3 / 3600) % 24).astype(int).astype(float)          # value = clock hour
m3, n3 = lg.hourly_profile(t3, y3, cs3, 22.0)
check("ZT 0 = lights on (22:00), ZT 12 = 10:00", m3[0] == 22 and m3[2] == 0 and m3[12] == 10, str(m3[:3]))

print("\n=== event-aligned average ===")
t4 = np.arange(0, 4000, 0.5)
y4 = np.zeros(t4.size)
on = np.array([1000.0, 2000.0, 3000.0])
for o in on:
    y4 -= 2.0 * ((t4 >= o) & (t4 < o + 100))
r4 = lg.event_response(t4, y4, on, 300, 300, (-200, 0), (-100, -50), (0, 50))
check("three events, change -2", r4["n"] == 3 and abs(r4["delta"] + 2) < 1e-9, f"{r4['delta']}")
p = np.array([10, 20, 100, 105, 400.0])
m = {"pellets": p, "events": []}
check("isolated pellets: none in the previous 45 s", list(lg.event_onsets(m, "Isolated pellets", isolation_s=45)) ==
      [10.0, 100.0, 400.0])

print("\n=== group statistics ===")
tab = pd.DataFrame({"group": ["A"] * 4 + ["B"] * 4, "animal": ["a", "a", "b", "c", "d", "e", "f", "g"],
                    "recording": list("12345678"), "x": [1, 3, 2, 4, 6, 7, 8, 9]})
dd = ga.per_animal_values(tab, "x")
check("recordings of one animal averaged first (a = mean(1, 3) = 2)",
      dd.loc[dd["unit"] == "a", "x"].iat[0] == 2 and len(dd) == 7)
summ, tests = ga.compare_groups_values(dd, "x")
from scipy import stats as ss
check("Welch's t-test matches scipy", abs(tests[0]["p"] - ss.ttest_ind([2, 2, 4], [6, 7, 8, 9], equal_var=False).pvalue)
      < 1e-12)

print("\n" + "=" * 60)
print("RESULT: " + ("ALL TESTS PASSED" if not fails else f"{len(fails)} FAILURES: " + ", ".join(fails)))
raise SystemExit(1 if fails else 0)
