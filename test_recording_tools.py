"""Combining and cutting processed recordings: positions, gaps, overlaps, shifts, z."""
import numpy as np
import pandas as pd

import graph_tools as gt
import recording_tools as rt

fails = []


def check(name, cond, extra=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra else ""))
    if not cond:
        fails.append(name)


def rec(name, start, hours, level=0.0, fs=1.0, seed=0):
    t = np.arange(0, hours * 3600, 1 / fs)
    rng = np.random.default_rng(seed)
    d = level + rng.standard_normal(t.size)
    clk = pd.Timestamp(start) + pd.to_timedelta(t, unit="s")
    df = pd.DataFrame({"time_sec": t, "clock_time": clk.strftime("%Y-%m-%d %H:%M:%S.%f").str.slice(0, 23),
                       "clock_unix": pd.Timestamp(start).value / 1e9 + t,
                       "ARC_dFF_percent": d, "ARC_dFF": d / 100, "ARC_z_dFF": (d - d.mean()) / d.std(),
                       "ARC_dFF_30min_mean": d})
    return {"name": name, "df": df, "settings": {"start_clock_local": str(pd.Timestamp(start))}}


a = rec("m1_day1", "2026-11-12 10:00:00", 2.0, 0.0)
b = rec("m1_day2", "2026-11-13 10:00:00", 2.0, 5.0, seed=1)

print("=== no offset: real time stamps kept ===")
res, rep = rt.combine([b, a], "ARC", z_mode="combined", name="m1_both")
df = res["df"]
check("parts in clock order", rep["order"] == ["m1_day1", "m1_day2"])
check("gap = 22 h, left empty", len(rep["gaps"]) == 1 and abs(rep["gaps"][0]["gap_s"] - (22 * 3600 + 1)) < 2,
      str(rep["gaps"]))
check("day 2 starts 24 h after day 1", abs(df.loc[df["source_recording"] == "m1_day2", "time_sec"].iloc[0] - 86400) < 1e-6)
check("clock times kept", df.loc[df["source_recording"] == "m1_day2", "clock_time"].iloc[0].startswith("2026-11-13 10:00:00"))
check("one empty row between the days", df["ARC_dFF_percent"].isna().sum() == 1)
check("clock start of the combined = day 1 start", gt.clock_start_of(df) == pd.Timestamp("2026-11-12 10:00:00"))
z = df["ARC_z_dFF"].to_numpy(float)
check("z recomputed over the combined recording (mean 0, SD 1)", abs(np.nanmean(z)) < 1e-9 and abs(np.nanstd(z) - 1) < 1e-9)
check("day 2 z is higher (its dF/F level is 5 higher)",
      np.nanmean(df.loc[df["source_recording"] == "m1_day2", "ARC_z_dFF"]) > 0.5)
check("dF/F of each part unchanged", np.allclose(df.loc[df["source_recording"] == "m1_day1", "ARC_dFF_percent"],
                                                 a["df"]["ARC_dFF_percent"]))
check("clock_unix continues", abs(df["clock_unix"].iloc[-1] - (b["df"]["clock_unix"].iloc[-1])) < 1e-3)
res_k, _ = rt.combine([a, b], "ARC", z_mode="keep")
check("'keep' leaves each part's own z", np.allclose(res_k["df"].loc[res_k["df"]["source_recording"] == "m1_day1",
                                                                     "ARC_z_dFF"], a["df"]["ARC_z_dFF"]))

print("\n=== offset: shift day 2 back by 22 h ===")
res2, rep2 = rt.combine([a, b], "ARC", shifts={"m1_day2": -22 * 3600}, name="shifted")
d2 = res2["df"]
check("day 2 now right after day 1", abs(d2.loc[d2["source_recording"] == "m1_day2", "time_sec"].iloc[0] - 7200) < 1e-6)
check("its clock times moved with it", d2.loc[d2["source_recording"] == "m1_day2", "clock_time"].iloc[0]
      .startswith("2026-11-12 12:00:00"))
check("shift recorded", res2["settings"]["combined_shifts_s"]["m1_day2"] == -79200)

print("\n=== overlap ===")
c = rec("m1_late", "2026-11-12 11:30:00", 1.0, 0.0, seed=2)
res3, rep3 = rt.combine([a, c], "ARC")
check("overlap of 30 min reported and the earlier part kept", len(rep3["overlaps"]) == 1 and
      abs(rep3["overlaps"][0]["overlap_s"] - 1799) < 2 and rep3["overlaps"][0]["samples_dropped"] == 1800,
      str(rep3["overlaps"]))
check("time strictly increasing", np.all(np.diff(res3["df"]["time_sec"].to_numpy(float)) > 0))

print("\n=== three days ===")
d = rec("m1_day3", "2026-11-14 10:00:00", 2.0, 1.0, seed=3)
res4, rep4 = rt.combine([a, b, d], "ARC")
check("three parts, two gaps", rep4["order"] == ["m1_day1", "m1_day2", "m1_day3"] and len(rep4["gaps"]) == 2)

print("\n=== cut ===")
x = rt.cut(a, "ARC", 1800, 3600, "cut", "m1_cut")
dx = x["df"]
check("starts at 0, 30 min long", dx["time_sec"].iloc[0] == 0 and abs(dx["time_sec"].iloc[-1] - 1800) < 1e-9)
check("keeps real clock time", gt.clock_start_of(dx) == pd.Timestamp("2026-11-12 10:30:00"))
check("z recomputed within the cut", abs(dx["ARC_z_dFF"].mean()) < 1e-9)
check("dF/F values unchanged", np.allclose(dx["ARC_dFF_percent"].to_numpy(),
                                           a["df"]["ARC_dFF_percent"].to_numpy()[1800:3601]))
xk = rt.cut(a, "ARC", 1800, 3600, "keep")
check("'keep' z equals the original", np.allclose(xk["df"]["ARC_z_dFF"], a["df"]["ARC_z_dFF"].to_numpy()[1800:3601]))

print("\n" + "=" * 60)
print("RESULT: " + ("ALL TESTS PASSED" if not fails else f"{len(fails)} FAILURES: " + ", ".join(fails)))
raise SystemExit(1 if fails else 0)
