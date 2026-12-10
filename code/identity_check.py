"""Phase 2 (results/PREREGISTRATION_phase2.md, section 0): the new options core.FINGER, run_grasp.TARGET and
tune_vis.RUN_KW keep the current behaviour by default. Reruns 5 existing rows. Each is rerun with the run function of
the script that produced it, in a fresh worker (spawn, as in the experiment scripts), and compared with the original
row column by column, as the CSV writer formats it.
Compared: every column the current code writes except wall_s (the run's wall time). The column `placed` of the older
files is no longer written (README, code evolution).

  python3 identity_check.py       about 1 min, writes ../results/identity_check/comparison.txt
  python3 identity_check.py --out ../results/identity_check_phase3     Phase 3 (results/PREREGISTRATION_phase3.md)
"""
import argparse
import csv
import io
import os
import multiprocessing as mp
import tune_vis as TV                     # sets the thread counts, MUJOCO_GL and the working directory
import delta
import fresh
import rule
import sweep

OUT = "../results/identity_check"
# source, run function, which rows: the first in file order with a grasp trigger recorded after the blind-time fix
ROWS = [("rule/rule.csv", rule.run_rule, lambda r: r["config"] == "V1 IMM" and r["case"].startswith("turn")),
        ("rule/rule.csv", rule.run_rule, lambda r: r["config"] == "baseline CV" and r["case"].startswith("free")
         and "_s0.0_" not in r["case"]),
        ("delta/delta.csv", delta.run_delta, lambda r: r["kf"] == "cv" and float(r["h"]) == 0.06),
        ("sweep/sweep.csv", sweep.run_sweep, lambda r: r["kf"] == "imm" and float(r["h"]) == 0.10),
        ("fresh/fresh.csv", fresh.run_fresh, lambda r: r["method"] == "V1" and r["case"].startswith("line_s0.0_"))]
SHOW = ["ok", "success", "retries", "blind", "e_trig", "t_grasp"]


def label(case):
    """The case label of tune_vis.run_one."""
    if case[0] in ("free", "line"):
        return f"{case[0]}_s{case[1]}_x{case[2]}_y{case[3]}_n{case[4][0]},{case[4][1]}"
    _, cx, cy, rad, speed, start, sign = case
    return f"turn_c{cx},{cy}_r{rad}_s{speed}_a{start}_{sign}"


def task(src, r):
    cases = {label(c): c for c in (fresh.CASES if src.startswith("fresh") else TV.HELD_CASES)}
    c, s = cases[r["case"]], int(r["seed"])
    if src.startswith("rule"):
        return r["config"], c, s
    if src.startswith("fresh"):
        return r["method"], c, s
    return (r["kf"], float(r["h"])), c, s


def formatted(fields, rec):
    """rec as tune_vis.append_csv writes it (csv.DictWriter), read back as text."""
    f = io.StringIO()
    csv.DictWriter(f, fields).writerow(rec)
    return dict(zip(fields, next(csv.reader(io.StringIO(f.getvalue())))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT, help="output folder")
    OUT = ap.parse_args().out
    os.makedirs(OUT, exist_ok=True)
    ctx, jobs = mp.get_context("spawn"), []
    for src, fn, keep in ROWS:
        with open(f"../results/{src}", newline="") as f:
            rd = csv.DictReader(f)
            r = next(r for r in rd if keep(r) and r["e_trig"] and float(r["blind"]) >= 0.04)
            fields = rd.fieldnames
        pool = ctx.Pool(1, initializer=TV.init_worker, initargs=(False,))
        jobs.append((src, fields, r, pool, pool.apply_async(fn, (task(src, r),))))
    lines, same = ["identity check: 5 existing rows rerun with every new option at its default", ""], 0
    for src, fields, r, pool, job in jobs:
        new = formatted(fields, job.get())
        pool.close()
        cols = [k for k in fields if k not in ("wall_s", "placed")]
        diff = [k for k in cols if new[k] != r[k]]
        same += not diff
        key = ", ".join(f"{k} {r[k]}" for k in fields[:fields.index("seed")])
        lines += [f"{src}  {key}  case {r['case']}  seed {r['seed']}",
                  f"  {len(cols)} columns compared: " + ("all identical" if not diff else "DIFFERENT: " + ", ".join(diff)),
                  "  " + "  ".join(f"{k} {r[k]} | {new[k]}" for k in SHOW) + f"   (original | rerun; wall_s {r['wall_s']} | {new['wall_s']})"]
    lines += ["", f"{same} of {len(jobs)} rows identical in every compared column"]
    text = "\n".join(lines)
    with open(f"{OUT}/comparison.txt", "w") as f:
        f.write(text + "\n")
    print(text)
