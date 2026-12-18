"""Paper figures from the result CSVs and results/paper_numbers.txt. Run from code/:
  python3 paper_figs.py ../results ../figures              the four figures of the first draft, as before
  python3 paper_figs.py ../results ../figures paper        the IEEE Access figures paper_fig1 ... paper_fig8 (~1 min)
  python3 paper_figs.py ../results ../figures NAME ...     only the named figures (the function names below)
First draft:
  fig_motions   clean grasps per ball motion: baseline, V1, near never-blind, oracle (final.csv)
  fig_ablation  visibility cost x filter (ablation.csv, REOBSERVE on)
  fig_delta     success vs estimate error at the trigger, 80 vs 70 mm opening (sweep.csv, delta.csv)
  fig_effect    V1 - baseline per motion and acceleration group, paper and fresh cases (final.csv, fresh.csv; the rows come
                from paper_numbers.effect_rows)
IEEE Access: 3.5 or 7.16 in wide, all text 8.5 pt (still >= 8 pt when scaled to the template's 85.29 mm column), Okabe-Ito
colours, no titles. The numbers are computed with the functions of paper_numbers.py or read from results/paper_numbers.txt:
  paper_fig1    the scene and the overhead camera frame at the grasp trigger: one simulated run (MuJoCo), no numbers
  paper_fig2    the three line-of-sight costs: a sketch and their weight vs the distance to the ball (fast_mppi.py, tuning_vmc/)
  paper_fig3    clean grasps, Wilson 95% CIs: (a) final set per motion: baseline, V1, VMC-like (Phase 3 + Phase 4 runs), ungated,
                never-blind, oracle; (b) fresh set per Phase 4 group: baseline, V1, VMC-like, never-blind, oracle
                (final.csv, fresh.csv, vmc.csv, phase4.csv; redrawn after Phase 4, 2026-12-18)
  paper_fig4    blind_rule of rule_fig.py with the success model C in panel b (rule.csv; model C fitted as in paper_numbers.py)
  paper_fig5    Phase 2 Exp. 1: first-attempt success vs finger tolerance, observed and predicted (delta_matched.csv; 10 mm:
                sweep.csv at the heights and seeds of Exp. 1); model C calibration by error bin (delta.csv, fresh.csv, vmc.csv)
  paper_fig6    Exp. 2, filter x MPPI target model (mechanism.csv, rule.csv); e_v0 and e_trig - e_p0 per controller,
                accelerating balls, exploratory (the Phase 3 runs of paper_numbers.p3_runs)
  paper_fig7    gain over the baseline per motion group: V1 (paper_numbers.effect_rows) and VMC-like (p3_runs), paper and
                fresh cases, case-level 95% bootstrap CIs
  paper_fig8    the 69 preregistered checks as printed in paper_numbers.txt: predicted, pre-run, observed, verdict, Holm"""
import sys
import re
import functools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch, Circle, Rectangle, Polygon
import paper_numbers as PN                               # the rows, as in results/paper_numbers.txt
import rule_model as RM

INK, INK2, GRID, BLUE, ORANGE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230", "#9a9a9a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
LABEL = {"accelerating, pooled": "accelerating, pooled (a > 0.025 m/s$^2$)", "turntable": "turntable (a > 0.025 m/s$^2$)",
         "rolling friction, a > 0.025": "rolling friction (a > 0.025 m/s$^2$)",
         "rolling friction, 0 < a <= 0.025": "rolling friction (0 < a $\\leq$ 0.025 m/s$^2$)",
         "varying speed, |a| <= 0.031": "varying speed (|a| $\\leq$ 0.031 m/s$^2$)", "constant speed": "constant speed (a = 0)",
         "static ball": "static ball (a = 0)"}
# IEEE Access figures: Okabe-Ito colours; one colour per method, filter and verdict in every figure
C = {"baseline": "#7a7a7a", "V1": "#E69F00", "VMC-like": "#0072B2", "ungated": "#CC79A7", "never-blind": "#c8c8c8",
     "oracle": "#ededed", "CV": "#D55E00", "IMM": "#009E73", "model": "#56B4E9", "met": "#0072B2", "not met": "#D55E00",
     "different": INK, "inconclusive": "#7a7a7a"}
PAPER = {"font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
         "legend.fontsize": 8.5, "legend.title_fontsize": 8.5, "legend.frameon": False, "legend.handlelength": 1.6,
         "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
         "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42}


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def save(fig, out, name):
    fig.savefig(f"{out}/{name}.png", dpi=300)
    fig.savefig(f"{out}/{name}.pdf", dpi=300, metadata={"CreationDate": None})  # no date: the same bytes on every run; dpi for images
    plt.close(fig)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- first draft
def fig_motions(src, out):
    F = pd.read_csv(f"{src}/final/final.csv")
    mot = {"constant speed": lambda c: c.str.match(r"line_s\d"), "varying speed": lambda c: c.str.startswith("line_svarying"),
           "rolling friction": lambda c: c.str.startswith("free"), "turntable": lambda c: c.str.startswith("turn")}
    meth = [("baseline", GREY, "baseline (DBPF-style)"), ("V1", BLUE, "V1 (visibility cost)"),
            ("never-blind", "#b9b9b9", "near never-blind camera"), ("oracle", "#d9d9d9", "oracle (true state)")]
    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    w = 0.2
    for j, (m, c, lab) in enumerate(meth):
        for i, (name, sel) in enumerate(mot.items()):
            g = F[(F.method == m) & sel(F.case)]
            k, n = int(g.ok.sum()), len(g)
            lo, hi = wilson(k, n)
            x = i + (j - 1.5) * w
            ax.bar(x, k / n, w * 0.9, color=c, label=lab if i == 0 else None, edgecolor="white", lw=0.5)
            ax.plot([x, x], [lo, hi], color=INK2, lw=0.8)
    ax.set_xticks(range(4), [f"{k}\n({int(mot[k](F[F.method == 'baseline'].case).sum())} runs)" for k in mot])
    ax.set(ylim=(0, 1.05), ylabel="clean grasps (ok)")
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    style(ax)
    save(fig, out, "fig_motions")


def fig_ablation(src, out):
    A = pd.read_csv(f"{src}/ablation/ablation.csv")
    fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
    for v, c, lab in (("-", GREY, "without visibility cost"), ("V", BLUE, "with visibility cost")):
        ys = [A[A.config == f"{v} {f} R"].ok.mean() for f in ("-", "I")]
        ax.plot([0, 1], ys, color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2)
        ax.text(-0.06, ys[0] + (-0.012 if v == "V" else 0.012), f"{100 * ys[0]:.0f}%", ha="right", va="center", color=INK, fontsize=8)
        ax.text(1.06, ys[1], f"{100 * ys[1]:.0f}%", ha="left", va="center", color=INK, fontsize=8)
        ax.text(1.0, ys[1] + (0.03 if v == "V" else -0.075), lab, ha="right", color=INK, fontsize=8)
    ax.set_xticks([0, 1], ["CV filter", "IMM filter"])
    ax.set(xlim=(-0.35, 1.35), ylim=(0.3, 0.75), ylabel="clean grasps (ok), 185 runs each")
    style(ax)
    save(fig, out, "fig_ablation")


def fig_delta(src, out):
    S, Dl = pd.read_csv(f"{src}/sweep/sweep.csv"), pd.read_csv(f"{src}/delta/delta.csv")
    S = S[S.h.isin(Dl.h.unique()) & S.seed.isin(Dl.seed.unique())]
    bins = [0, 2.5, 5, 7.5, 10, 12.5, 15, 20]
    fig, ax = plt.subplots(figsize=(3.6, 3.0), constrained_layout=True)
    for X, c, lab, d in ((S, GREY, "80 mm opening", 10), (Dl, BLUE, "70 mm opening", 5)):
        g = X.groupby(pd.cut(X.e_trig * 1e3, bins), observed=True).ok
        x = [(i.left + i.right) / 2 for i in g.mean().index]
        lo, hi = wilson(g.sum().values, g.size().values)
        ax.fill_between(x, lo, hi, color=c, alpha=0.15, lw=0)
        ax.plot(x, g.mean().values, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.2)
        ax.axvline(d, color=c, ls="--", lw=1)
        ax.text(d + 0.3, 0.06 if d == 5 else 0.14, rf"$\delta$ = {d} mm", color=INK, fontsize=7.5)
    ax.text(12.5, 0.62, "80 mm", color=INK, fontsize=8)
    ax.text(2.2, 0.58, "70 mm", color=INK, fontsize=8)
    ax.set(xlim=(0, 18), ylim=(0, 1), xlabel="estimate error at the trigger [mm] (bin centre)", ylabel="clean grasps (ok)")
    style(ax)
    save(fig, out, "fig_delta")


def fig_effect(src, out):
    COLOR = {"acc": BLUE, "low": ORANGE, "zero": GREY}
    rows = [(f"{LABEL[r['group']]}, {r['set']}, {r['n']} cases", r["mean"], r["lo"], r["hi"], COLOR[r["kind"]]) for r in PN.effect_rows(src)]
    n_fresh = sum(r[0].split(", ")[-2] == "fresh" for r in rows)
    fig, ax = plt.subplots(figsize=(7.2, 0.3 * len(rows) + 0.9), constrained_layout=True)
    for i, (name, m, lo, hi, c) in enumerate(rows[::-1]):
        ax.plot([100 * lo, 100 * hi], [i, i], color=c, lw=2)
        ax.plot(100 * m, i, "o", color=c, ms=7 if "pooled" in name else 5.5, mec="white", mew=1.2)
        ax.text(max(100 * hi, 0) + 1.5, i, f"{100 * m:+.1f} pts", va="center", color=INK, fontsize=7.5)
    ax.axhline(n_fresh - 0.5, color=INK2, lw=0.6, ls=":")                  # fresh cases below, paper cases above
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]], fontsize=7.5)
    ax.set(xlim=(-55, 100), xlabel="V1 minus baseline, clean grasps [percentage points]\ncase-level 95% bootstrap CI")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    save(fig, out, "fig_effect")


# ---------------------------------------------------------------- IEEE Access
@functools.lru_cache(None)
def fits(src):
    """As paper_numbers.main: success model C fitted on rule.csv (4 camera configurations) + sweep.csv at delta 10 mm; the
    error growth per filter of rule.csv (natural occlusion, gr) and of sweep.csv (gs)."""
    rule = pd.read_csv(f"{src}/rule/rule.csv")
    R, S = PN.prep(rule[rule.config != "oracle"]), PN.prep(pd.read_csv(f"{src}/sweep/sweep.csv"))
    fit = pd.concat([R, S])
    gr, gs = ({kf: RM.growth(X[X.kf == kf]) for kf in ("CV", "IMM")} for X in (R, S))
    return RM.fit_success(fit.e, fit.ok1, 10.0, "C"), gr, gs


@functools.lru_cache(None)
def p3(src):
    """The Phase 3 test runs per set and method with the columns of paper_numbers.runs (as its Phase 3 sections)."""
    par, gr, _ = fits(src)
    return PN.p3_runs(src, par, gr["IMM"])


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def tag(ax, s):
    ax.set_title(s, loc="left", pad=3)


def ci_bar(ax, x, e, lo, hi, color, **kw):
    """Point e at x with its 95% CI [lo, hi] as a vertical bar."""
    ax.errorbar(x, e, [[e - lo], [hi - e]], color=color, capsize=2, lw=1, zorder=3, **{"fmt": "o", "ms": 4.5, "mew": 0.6, "mec": "white", **kw})


def paper_fig1(src, out):
    """One run without a result CSV: the baseline (DBPF-style) with the IMM filter, ball at 0.05 m/s from x = -0.15 m
    (run_grasp.py --speed 0.05 --kf imm --seed 3), rendered at the grasp trigger, the end of the blind phase. (a) the scene
    without floor reflections; the line of sight to the overhead camera is dotted below the first surface the camera meets
    on it (inside the hand and wrist) and leaves through the top edge (the camera, 3 m up, does not fit at a readable
    scale). (b) the camera frame at its 480 x 480 px and an 8x zoom by pixel repetition; every image is embedded at 300 ppi
    without resampling."""
    import os
    os.environ.setdefault("MUJOCO_GL", "egl")                     # as tune_vis.py; the authors' shell may set glfw
    import mujoco
    import run_grasp as RG
    import vision as VI
    sim = RG.GraspSim(mode=0.05, n=(1.0, 0.0))
    sim.reset(RG.C.Q_HOME, ball_x0=-0.15, ball_y0=RG.C.LANE_Y)
    cam = VI.Vision(sim.m, 3, kf="imm")
    gc = RG.GraspController(sim, cam, seed=3, approach="dbpf")
    seen = 0.0
    for _ in range(900):                                          # 18 s, as run_grasp.run
        gc.step()
        seen = cam.last["t"] if cam.last and cam.last["accepted"] else seen
        if gc.state == "GRASP":
            break
    t, ball = gc.log["t"][-1], sim.d.qpos[sim.ball_q:sim.ball_q + 3].copy()
    print(f"paper_fig1: grasp triggered in the control step that starts at t = {t:.2f} s; last accepted frame {seen:.2f} s "
          f"(blind {t - seen:.2f} s)")
    state = (sim.d.time, sim.d.qpos.copy(), sim.d.qvel.copy())    # (a) and (b) are rendered from this one simulation state
    DPI, (FW, FH) = 300, (7.16, 2.5)                              # layout in whole pixels at 300 dpi: images are not resampled
    (Wa, Ha), Z, K = (1056, 672), 8, 60                           # (a) render size; (b) inset: K x K camera pixels, Z x each
    sim.m.vis.global_.offwidth, sim.m.vis.global_.offheight = Wa, Ha
    r = mujoco.Renderer(sim.m, Ha, Wa)
    view = mujoco.MjvCamera()
    view.lookat[:], view.distance, view.azimuth, view.elevation = ball + [0.1, -0.08, 0.2], 1.0, 145, -20
    r.update_scene(sim.d, camera=view)
    r.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0         # no mirror image of the arm in the floor
    scene = r.render()
    r.enable_depth_rendering()
    depth = r.render()
    cam = mujoco.mjv_averageCamera(r.scene.camera[0], r.scene.camera[1])
    r.close()
    # line of sight, top of the ball -> overhead camera: dotted below the first surface the camera meets on it (inside the arm),
    # solid above it where it is in front of the rendered depth
    p0, p1 = ball + [0, 0, RG.C.R_BALL], sim.d.cam_xpos[sim.m.camera("overhead").id].copy()
    hit = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(sim.m, sim.d, p1, (p0 - p1) / np.linalg.norm(p0 - p1), np.array([1, 1, 1, 0, 0, 0], np.uint8), 1, -1, hit)
    zb = p1[2] + dist * (p0 - p1)[2] / np.linalg.norm(p0 - p1)       # height of the first surface (geom groups 0-2, as rendered)
    print(f"paper_fig1: the camera's line of sight to the top of the ball first meets {sim.m.body(sim.m.geom_bodyid[hit[0]]).name} "
          f"at z = {zb:.3f} m")
    pos, fw, up = (np.array(x, float) for x in (cam.pos, cam.forward, cam.up))
    P = np.linspace(p0, p1, 6001)
    d = P - pos
    z, ty = d @ fw, cam.frustum_top / cam.frustum_near
    col, row = Wa / 2 * (1 + d @ np.cross(fw, up) / z / (ty * Wa / Ha)), Ha / 2 * (1 - d @ up / z / ty)
    inside = (row >= 0) & (row < Ha) & (col >= 0) & (col < Wa)
    vis = inside.copy()
    vis[inside] = z[inside] <= depth[row[inside].astype(int), col[inside].astype(int)] + 0.004
    vis &= P[:, 2] > zb
    blocked = inside & (P[:, 2] <= zb)
    assert sim.d.time == state[0] and np.array_equal(sim.d.qpos, state[1]) and np.array_equal(sim.d.qvel, state[2])
    print(f"paper_fig1: (a) and (b) show the same time step, the end of that control step: t = {sim.d.time:.3f} s, physics step "
          f"{round(sim.d.time / sim.m.opt.timestep)} (timestep {sim.m.opt.timestep * 1e3:g} ms); ball {np.round(ball, 3)}")
    r = mujoco.Renderer(sim.m, VI.ROWS, VI.W)                     # the overhead camera, at its resolution
    r.update_scene(sim.d, camera="overhead")
    frame = r.render()
    r.close()
    u, v = VI.project(ball[:2])
    print(f"paper_fig1: red pixels in the camera image {int(VI.red_mask(frame).sum())}, expected for the ball "
          f"{VI.expected_area(u, v):.0f}")
    fig = plt.figure(figsize=(FW, FH))
    box = lambda x, y, w, h: fig.add_axes([x / (FW * DPI), y / (FH * DPI), w / (FW * DPI), h / (FH * DPI)])
    a = box(6, 15, Wa, Ha)
    a.imshow(scene, interpolation="none")
    for on, ls in ((blocked, (0, (1.2, 1.6))), (vis, "-")):
        runs = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        for i, j in zip(runs[::2], runs[1::2]):
            a.plot(col[i:j], row[i:j], color=C["V1"], lw=1.6, ls=ls, solid_capstyle="butt", dash_capstyle="round")
    bb = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9)
    k = np.flatnonzero(vis)
    k = k[np.argmin(np.abs(row[k] - 0.2 * Ha))]
    a.text(col[k] + 14, row[k], "line of sight to the\noverhead camera (3 m up)", va="center", bbox=bb)
    k = np.flatnonzero(blocked)
    k = k[np.argmin(np.abs(row[k] - 0.6 * Ha))]
    a.text(col[k] + 90, row[k], "dotted: inside the\nhand and wrist", va="center", bbox=bb)
    a.set(xlim=(0, Wa), ylim=(Ha, 0))
    n = VI.W                                                      # (b) the full frame and, to its right, the inset; labels
    x0, y0 = 1140, 15 + Ha - 42 - n                               # above them, the ball label below the inset
    f, g = box(x0, y0, n, n), box(x0 + n + 36, y0, K * Z, K * Z)
    f.imshow(frame, interpolation="none")
    u0, v0 = int(round(u)) - K // 2, int(round(v)) - K // 2 + 2
    g.imshow(np.repeat(np.repeat(frame[v0:v0 + K, u0:u0 + K], Z, 0), Z, 1), interpolation="none")   # nearest neighbour, x Z
    zoom = lambda x, y: ((x - u0) * Z + (Z - 1) / 2, (y - v0) * Z + (Z - 1) / 2)   # frame pixel -> inset pixel
    f.add_patch(Rectangle((u0 - 0.5, v0 - 0.5), K, K, fill=False, ec=INK, lw=0.8))
    for yy in (v0 - 0.5, v0 + K - 0.5):
        f.annotate("", zoom(u0 - 0.5, yy), (u0 + K - 0.5, yy), xycoords=g.transData, textcoords=f.transData,
                   arrowprops=dict(arrowstyle="-", lw=0.5, color=INK, shrinkA=0, shrinkB=0))
    c, rb = zoom(u, v), Z * VI.F * RG.C.R_BALL / (VI.CAM_H - RG.C.R_BALL)
    g.add_patch(Circle(c, rb, fill=False, ec=C["CV"], lw=1.2, ls=(0, (3, 2))))
    g.annotate("true ball position:\nhidden, frame rejected\n(< 85% visible)", (c[0], c[1] + rb), (K * Z / 2, K * Z + 10),
               ha="center", va="top", arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=2, shrinkB=0))
    xw = sim.d.xpos[sim.m.body("link7").id]                       # joint-7 axis; the top of the wrist is at z = zb
    g.annotate("wrist", zoom(*VI.project(xw[:2] * (VI.CAM_H - RG.C.R_BALL) / (VI.CAM_H - zb))), (10, 10), va="top", bbox=bb,
               arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkA=0, shrinkB=4))
    f.text(n / 2, -8, f"full frame, {VI.W} × {VI.ROWS} px", ha="center", va="bottom")
    g.text(K * Z / 2, -8, f"zoom × {Z}, pixels repeated", ha="center", va="bottom")
    for ax in (a, f, g):
        ax.set_xticks([])
        ax.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    for s in (*f.spines.values(), *g.spines.values()):
        s.set(visible=True, lw=0.8, color=INK)
    for x, s in ((6, "(a)"), (x0, "(b)")):
        fig.text(x / (FW * DPI), (15 + Ha + 10) / (FH * DPI), s, va="bottom")
    save(fig, out, "paper_fig1")


def paper_fig2(src, out):
    """(a) sketch, side view: the line of sight from the overhead camera to the top of the ball, the margin around it and
    collision spheres of the hand; (b) weight of each term vs the distance to the ball ||e||, which is the TCP height h on
    a vertical approach: ungated (final.py: gate 1 at every height), V1 (gate from 0 at h_in 0.06 m to 1 at h_out 0.12 m,
    fast_mppi.py), VMC-like (weight on the squared damper slack w (||e|| / 0.1 m)^gamma, eq. 17 of VMC, gamma of
    tuning_vmc/best_params.json). Each curve is relative to its own weight constant: shapes only."""
    import json
    gam = json.load(open(f"{src}/tuning_vmc/best_params.json"))["params"]["vmc_gamma"]
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 4.6), layout="constrained", gridspec_kw=dict(height_ratios=[1.1, 1]))
    top = (-0.045, 0.36)                                          # the camera is 3 m up; the line leans slightly
    p0 = np.array([0.0, 0.06])
    u = (np.array(top) - p0) / np.hypot(*(np.array(top) - p0))
    nrm = np.array([-u[1], u[0]])
    m = 0.03 + 0.01                                               # ball radius + margin m_vis
    a.add_patch(Polygon([p0 + m * nrm, np.array(top) + m * nrm, np.array(top) - m * nrm, p0 - m * nrm], fc=GRID, ec="none"))
    a.plot([p0[0], top[0]], [p0[1], top[1]], color=INK, lw=1.2)
    a.add_patch(Circle((0, 0.03), 0.03, fc=C["CV"], ec="none"))
    a.axhline(0, color=INK2, lw=0.8)
    for x0 in (0.035, 0.095):                                     # two fingers and the palm, with collision spheres
        a.add_patch(Rectangle((x0, 0.15), 0.016, 0.06, fc="#d9d9d9", ec=INK, lw=0.6))
    a.add_patch(Rectangle((0.025, 0.21), 0.096, 0.035, fc="#d9d9d9", ec=INK, lw=0.6))
    sph = [(0.043, 0.165), (0.043, 0.195), (0.103, 0.165), (0.103, 0.195), (0.045, 0.228), (0.1, 0.228)]
    for c in sph:
        a.add_patch(Circle(c, 0.012, fill=False, ec=INK, lw=0.6, ls=":"))
    q = np.array(sph[0])
    foot = p0 + np.dot(q - p0, u) * u
    a.annotate("", foot, q, arrowprops=dict(arrowstyle="<->", lw=0.8, color=INK, shrinkA=0, shrinkB=0))
    a.text(*(0.5 * (q + foot) + [0.002, -0.016]), "$d$", ha="center")
    a.annotate("", (0.155, 0.15), (0.155, 0.03), arrowprops=dict(arrowstyle="<->", lw=0.8, color=INK, shrinkA=0, shrinkB=0))
    a.text(0.162, 0.09, "$h$", va="center")
    a.text(top[0] + 0.012, top[1] - 0.008, "to the camera (3 m up)", va="top")
    a.text(-0.075, 0.2, "line of sight\nand margin", ha="right", va="center")
    a.text(0.04, 0.03, "ball", va="center")
    a.text(0.128, 0.2, "hand", va="center")
    a.set(xlim=(-0.21, 0.2), ylim=(-0.005, 0.37), aspect="equal")
    a.axis("off")
    h = np.linspace(0, 0.3, 301)
    b.plot(h, np.clip((h - 0.06) / 0.06, 0, 1), color=C["V1"], lw=1.5)
    b.plot(h, np.ones_like(h), color=C["ungated"], lw=1.5, ls=(0, (4, 3)))
    b.plot(h, (h / 0.1) ** gam, color=C["VMC-like"], lw=1.5)
    b.text(0.3, 1.05, "ungated: hinge in $d$,\nweight 1", color=C["ungated"], ha="right", va="bottom",
           multialignment="left")                             # two lines, ending at the axis end: clear of the VMC-like curve
    b.text(0.1, 0.45, "V1: hinge in $d$ × height gate", color=C["V1"], va="center")
    b.text(0.17, 1.95, f"VMC-like: weight on\ndamper slack² ∝\n($\\|e\\|$ / 0.1 m)$^{{{gam:.2f}}}$", color=C["VMC-like"], va="center")
    b.set(xlim=(0, 0.3), ylim=(0, 2.6), xlabel="distance to the ball $\\|e\\|$ [m]\n(= TCP height on a vertical approach)",
          ylabel="weight (each curve\nscaled separately)")
    grid(b)
    tag(a, "(a)")
    tag(b, "(b)")
    save(fig, out, "paper_fig2")


def paper_fig3(src, out):
    """Redrawn after Phase 4 (2026-12-18): (a) the final set per motion, where VMC-like now has all four motions (Phase 3
    and Phase 4 runs); (b) the fresh set per Phase 4 group, with the never-blind camera and the oracle of Phase 4."""
    R, NC = PN.fig3_p4_rates(src)                                 # (set, group, arm): ok, runs, Wilson 95% CI, as paper_numbers.txt
    fig, axs = plt.subplots(2, 1, figsize=(7.16, 4.9), layout="constrained")
    w = 0.135
    fresh_label = {"accelerating, pooled": "accelerating", "constant speed": "constant speed", "static": "static",
                   "rolling low": "rolling friction,\n$0 < a \\leq 0.0247$ m/s$^2$"}
    panels = (("final", [n for n, _ in PN.MOTIONS], [m for m, _ in PN.FIG3_ARMS], "(a) final set: 74 cases, seeds 3–7"),
              ("fresh", list(PN.P4_FIG3_GROUPS), list(PN.P4_METHODS), "(b) fresh set: 136 cases, seeds 3–4"))
    for ax, (s, grps, arms, title) in zip(axs, panels):
        for i, grp in enumerate(grps):
            for j, m in enumerate(arms):
                x = i + (j - (len(arms) - 1) / 2) * w
                k, n, lo, hi = R[s, grp, m]
                ax.bar(x, 100 * k / n, w * 0.88, color=C[m], edgecolor=INK, lw=0.4)
                ax.plot([x, x], [100 * lo, 100 * hi], color=INK, lw=0.8)
                if k == 0:
                    ax.text(x, 100 * hi + 1.5, "0", ha="center", va="bottom")
        ax.set_xticks(range(len(grps)), [f"{fresh_label.get(g, g) if s == 'fresh' else g}\n{NC[s, g]} cases, "
                                         f"{R[s, g, 'baseline'][1]} runs" for g in grps])
        ax.set(xlim=(-0.5, len(grps) - 0.5), ylim=(0, 105), yticks=range(0, 101, 20), ylabel="clean grasps [%]")
        tag(ax, title)
        grid(ax)
    fig.legend(handles=[Patch(fc=C[m], ec=INK, lw=0.4, label=m) for m, _ in PN.FIG3_ARMS], ncol=6, loc="outside upper center",
               frameon=False)
    save(fig, out, "paper_fig3")


def paper_fig4(src, out):
    D = pd.read_csv(f"{src}/rule/rule.csv")
    A, Bn = PN.fig4_bins(src)                                     # the bins as printed in paper_numbers.txt
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 2.8), layout="constrained")
    T = np.linspace(0.2, 1.5, 131)
    for kf, xy in (("CV", (0.95, 27)), ("IMM", (1.05, 4))):
        a.fill_between(A[kf].t, A[kf].q25, A[kf].q75, color=C[kf], alpha=0.2, lw=0)
        a.plot(A[kf].t, A[kf].q50, color=C[kf], lw=1.5, marker="o", ms=4, mec="white", mew=0.8)
        a.text(*xy, kf, color=C[kf])
        r = D[D.config.str.endswith(kf)]                                  # the runs of rule_model.limit (as rule/summary.txt)
        a.plot(T, RM.median_curve(RM.growth(r), T), color=C[kf], lw=1, ls="--")
        t, lo, hi = RM.limit(r, 10.0)
        a.errorbar(t, 10, xerr=[[t - lo], [hi - t]], fmt="D", color=C[kf], ms=4.5, mec="white", mew=0.6, capsize=2.5, lw=1, zorder=5)
        a.text(lo - 0.015, 8.6 if kf == "CV" else 11.6, f"{t:.2f} s", ha="right", va="center", color=C[kf])
    a.axhline(10, color=INK2, ls=":", lw=0.8)
    a.text(0.105, 10.7, r"$\delta$ = 10 mm", color=INK2, va="bottom")
    a.set(xlim=(0.1, 1.5), ylim=(0, 40), xlabel="blind time before the grasp $T_b$ [s] (bin median)", ylabel="estimate error at the trigger [mm]")
    b.plot(Bn.e, 100 * Bn.ok1, color=INK, lw=1.5, marker="o", ms=4, mec="white", mew=0.8, label="observed, per error bin")
    E = np.geomspace(1, 120, 241)
    b.plot(E, 100 * RM.p_success(E, 10.0, fits(src)[0]), color=C["model"], lw=1.5, label=r"model C, $\delta$ = 10 mm")
    b.axvline(10, color=INK2, ls=":", lw=0.8)
    b.set(xscale="log", xlim=(1, 120), ylim=(0, 100), xlabel="estimate error at the trigger [mm]", ylabel="first-attempt success [%]")
    b.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    b.minorticks_off()
    b.legend(loc="lower left")
    for ax, s in ((a, "(a)"), (b, "(b)")):
        grid(ax)
        tag(ax, s)
    save(fig, out, "paper_fig4")


def paper_fig5(src, out):
    par, gr, gs = fits(src)
    rd = lambda f: pd.read_csv(f"{src}/{f}")
    DM, S, V = rd("delta_matched/delta_matched.csv"), PN.sweep_at_exp1(src), rd("vmc/vmc.csv")   # S: 80 mm, Exp. 1 heights/seeds
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 3.1), layout="constrained", width_ratios=[1, 1.1])
    D = np.array([5, 7.5, 10, 12.5])
    a.axvspan(9.3, 10.7, color=GRID, lw=0)
    a.text(10, 2, "fit data", ha="center", va="bottom", color=INK2)
    for kf, dx in (("CV", -0.15), ("IMM", 0.15)):
        pred = []
        for d in D:
            X = S[S.kf == kf.lower()] if d == 10 else DM[(DM.opening == 60 + 2 * d) & (DM.kf == kf.lower())]
            T = PN.runs(X, gs[kf], d, par)
            T = T[T.t]
            e, lo, hi = PN.rate(T)
            pred.append(T.p.mean())
            ci_bar(a, d + dx, 100 * e, 100 * lo, 100 * hi, C[kf])
        a.plot(D + dx, 100 * np.array(pred), color=C[kf], ls="--", lw=1, marker="D", ms=4, mfc="white", zorder=4)
        a.text(D[-1] + 0.45, 100 * pred[-1], kf, color=C[kf], va="center")
    a.legend(handles=[Line2D([], [], color=INK, marker="o", ms=4.5, lw=1, label="observed, 95% CI"),
                      Line2D([], [], color=INK, marker="D", ms=4, mfc="white", ls="--", lw=1, label="frozen rule")], loc="lower left", handlelength=1.5)
    a.secondary_xaxis("top", functions=(lambda d: 60 + 2 * d, lambda o: (o - 60) / 2)).set(xticks=[70, 75, 80, 85], xlabel="opening [mm]")
    a.set(xticks=D, xticklabels=["5", "7.5", "10", "12.5"], xlim=(3.8, 13.9), ylim=(0, 100), xlabel=r"finger tolerance $\delta$ [mm]",
          ylabel="first-attempt success [%]")
    b.plot([0, 100], [0, 100], color=INK2, lw=0.8, ls=":")
    sets = (("delta test (finger\nmodel unmatched),\n$\\delta$ = 5 mm", PN.prep(rd("delta/delta.csv")), 5.0, "o", INK, True),
            ("fresh cases,\n$\\delta$ = 10 mm", PN.prep(rd("fresh/fresh.csv")), 10.0, "s", C["baseline"], True),
            ("VMC-like, paper\n(exploratory)", PN.prep(V[(V.set == "paper") & V.blind.notna()]), 10.0, "^", C["VMC-like"], False),
            ("VMC-like, fresh\n(exploratory)", PN.prep(V[(V.set == "fresh") & V.blind.notna()]), 10.0, "D", C["VMC-like"], False))
    AREA = 0.35                                                   # marker area [pt^2] per run in the bin
    for lab, X, d, mk, col, filled in sets:
        t = pd.DataFrame({"o": X.ok1.values, "p": RM.p_success(X.e, d, par)}).groupby(pd.cut(X.e.values, PN.E_BINS), observed=True)
        t = t.agg(n=("o", "size"), o=("o", "mean"), p=("p", "mean"))
        b.scatter(100 * t.p, 100 * t.o, s=AREA * t.n, marker=mk, fc=col if filled else "none", ec="white" if filled else col,
                  lw=0.5 if filled else 0.9, zorder=3)
    sizes = tuple(Line2D([], [], ls="none", marker="o", ms=np.sqrt(AREA * k), mfc="none", mec=INK, mew=0.7) for k in (10, 100, 250))
    b.legend(handles=[Line2D([], [], ls="none", marker=mk, ms=5, mfc=col if f else "none", mec=col, label=lab) for lab, _, _, mk, col, f in sets]
             + [sizes], labels=[s[0] for s in sets] + ["marker area ∝\nruns per bin\n(10, 100, 250)"],
             handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)}, loc="center left", bbox_to_anchor=(1.0, 0.5),
             handletextpad=0.5, labelspacing=0.9, handlelength=3.2)
    b.set(xlim=(-3, 103), ylim=(-3, 103), aspect="equal", xlabel="predicted by model C [%]\n(mean in the error bin)",
          ylabel="observed first-attempt success [%]")
    for ax, s in ((a, "(a)"), (b, "(b)")):
        grid(ax)
        tag(ax, s)
    save(fig, out, "paper_fig5")


def paper_fig6(src, out):
    par, gr, _ = fits(src)
    Mc, rule = pd.read_csv(f"{src}/mechanism/mechanism.csv"), pd.read_csv(f"{src}/rule/rule.csv")
    cell = {("CV", "CV"): rule[rule.config == "V1 CV"], ("CV", "IMM"): Mc[Mc.cell == "F CV, M IMM"],
            ("IMM", "CV"): Mc[Mc.cell == "F IMM, M CV"], ("IMM", "IMM"): rule[rule.config == "V1 IMM"]}
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 2.7), layout="constrained")
    for m, dx in (("CV", -0.07), ("IMM", 0.07)):                  # m: motion model of the MPPI target; x: filter of the estimate
        y = []
        for i, f in enumerate(("CV", "IMM")):
            T = PN.runs(cell[f, m], gr[f], 10.0, par)
            e, lo, hi = PN.rate(T[T.t])
            y.append(100 * e)
            ci_bar(a, i + dx, 100 * e, 100 * lo, 100 * hi, C[m])
        a.plot(np.arange(2) + dx, y, color=C[m], lw=1, label=m)
    a.set(xticks=[0, 1], xticklabels=["CV", "IMM"], xlim=(-0.4, 1.4), ylim=(20, 100), xlabel="filter of the estimate",
          ylabel="first-attempt success [%]")
    a.legend(title="MPPI target model", loc="upper left")
    A, acc = p3(src), PN.P3_GROUPS["accelerating, pooled"]
    for ax, f, lab in ((b, lambda Y: 1e3 * Y.e_v0, "$e_{v0}$ at the blind-phase start [mm/s]"),
                       (c, lambda Y: 1e3 * (Y.e_trig - Y.e_p0), "growth while blind, $e_{trig} - e_{p0}$ [mm]")):
        for s, dx, mk in (("paper", -0.12, "o"), ("fresh", 0.12, "s")):
            for i, m in enumerate(("baseline", "V1", "VMC-like")):
                Z = A[s][m][A[s][m].t & A[s][m].g.isin(acc)]
                v = pd.DataFrame({"case": Z.case, "v": f(Z)})
                bs = RM.case_boot(v, lambda W: W.v.median())
                ci_bar(ax, i + dx, v.v.median(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), C[m], fmt=mk,
                       mfc=C[m] if s == "paper" else "white", mec=C[m], mew=0.9)
        ax.set(xticks=range(3), xticklabels=["baseline", "V1", "VMC-like"], xlim=(-0.5, 2.5), ylabel=lab)
        ax.text(0.97, 0.97, "exploratory", transform=ax.transAxes, ha="right", va="top", style="italic", color=INK2)
    b.set_ylim(0, 10)
    b.legend(handles=[Line2D([], [], color=INK, marker="o", ls="none", ms=4.5, label="paper cases"),
                      Line2D([], [], color=INK, marker="s", mfc="white", ls="none", ms=4.5, label="fresh cases")], loc="lower left")
    c.set_yscale("log")
    c.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    c.minorticks_off()
    c.set_ylim(0.5, 20)
    for ax, s in ((a, "(a)"), (b, "(b)"), (c, "(c)")):
        grid(ax)
        tag(ax, s)
    save(fig, out, "paper_fig6")


def paper_fig7(src, out):
    D = {m: {(r["set"], r["group"]): r for r in rows} for m, rows in (("V1", PN.effect_rows(src)), ("VMC-like", PN.vmc_effect_rows(p3(src))))}
    rows = []
    for s in ("paper", "fresh"):
        rows += [(f"{s} cases", None)] + [(LABEL[name].replace("$^2$", "²").replace("$\\leq$", "≤"), (s, name)) for name, _, _ in PN.EFFECT_GROUPS
                                          if (s, name) in D["V1"] or (s, name) in D["VMC-like"]]
    y = np.arange(len(rows))[::-1]
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 0.17 * len(rows) + 0.75), sharey=True, layout="constrained")
    for ax, m in zip(axs, ("V1", "VMC-like")):
        for yi, (lab, k) in zip(y, rows):
            r = D[m].get(k) if k else None
            if k and r is None:
                ax.text(5, yi, "not run", va="center", style="italic", color=INK2)
            elif r:
                ax.plot([100 * r["lo"], 100 * r["hi"]], [yi, yi], color=C[m], lw=1.5)
                ax.plot(100 * r["mean"], yi, "o", color=C[m], ms=5.5 if "pooled" in k[1] else 4.5, mec="white", mew=0.6)
                ax.text(104, yi, f"{100 * r['mean']:+.1f} ({r['n']})".replace("-", "−"), va="center")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set(xlim=(-65, 100), xticks=range(-50, 101, 50), xlabel=f"{m} − baseline, clean grasps [points]")
        ax.tick_params(axis="y", length=0)
        grid(ax, "x")
    axs[0].set_yticks(y, [r[0] for r in rows])
    for t, (lab, k) in zip(axs[0].get_yticklabels(), rows):
        t.set_fontweight("normal" if k else "bold")
    axs[0].set_ylim(-0.6, len(rows) - 0.4)
    save(fig, out, "paper_fig7")


NUM, ID = r"[+-]?\d+(?:\.\d+)?", r"1[abc] (?:CV|IMM) \d+|\d\.\d+|[AB]\d+"


def checks(src):
    """The 69 preregistered checks as printed in results/paper_numbers.txt, tables 'Phase 2: every primary check' (48) and
    'Phase 3: every check' (A and B 12, C 9), with the verdict at family-wise 5% of the two Holm tables (58 checks)."""
    T = open(f"{src}/paper_numbers.txt").read()
    body = lambda title: T.split("\n" + title, 1)[1].split("=" * 118)[1]
    row = re.compile(rf"^  ({ID}) +(.+?) +(< 0|<= 0|> 0|all|{NUM}) +(-|{NUM}) +({NUM}) +(?:\[({NUM}), ({NUM})\]|-) +(?:-|{NUM})  "
                     r"(met|NOT MET)", re.M)
    eq = re.compile(rf"^  (C\d) +(.+?) +({NUM}) +\[({NUM}), ({NUM})\] +\[({NUM}), ({NUM})\]  (\w+)$", re.M)
    holm = re.compile(rf"^  ({ID}) .* (?:met|NOT MET) -> (met|NOT MET)$", re.M)
    num = lambda v: float(v) if v else np.nan
    K = [dict(id=m[1], what=m[2], pred=m[3], pre=m[4], est=float(m[5]), lo=num(m[6]), hi=num(m[7]), verdict=m[8].lower())
         for t in ("Phase 2: every primary check", "Phase 3: every check") for m in row.finditer(body(t))]
    K += [dict(id=m[1], what=m[2], pred=None, pre="-", est=float(m[3]), l90=float(m[4]), h90=float(m[5]), lo=float(m[6]), hi=float(m[7]),
               verdict=m[8]) for m in eq.finditer(body("Phase 3: every check"))]
    H = {m[1]: m[2] == "met" for t in ("Robustness: logistic GEE", "Phase 3, reported: Holm") for m in holm.finditer(body(t))}
    assert len(K) == 69 and len(H) == 58, (len(K), len(H))
    return [dict(c, holm=H.get(c["id"])) for c in K]


def paper_fig8(src, out):
    K = checks(src)
    part = lambda i: ("rate" if i[:2] == "1a" or i in ("2.1", "2.2") else i[:2] if i[:2] in ("1b", "1c") else i[0] if i[0] in "56BC"
                      else ("A1" if int(i[1:]) <= 5 else "A6") if i[0] == "A" else "pts")
    PANEL = {"rate": ("first-attempt success [%]", 100, (0, 100)), "1b": ("Brier score, rule − constant guess", 1, (-0.05, 0.03)),
             "1c": ("blind-time limit [s]", 1, (0, 1.8)), "6": ("never-blind runs: blind time [s]", 1, (0, 0.15)),
             "pts": ("difference [points]", 1, (-40, 100)), "5": ("change vs nominal,\nor gain [points]", 1, (-40, 100)),
             "A1": ("VMC-like − baseline [points],\nfirst attempt", 1, (-40, 100)),
             "A6": ("VMC-like − V1 [points],\nfirst attempt", 1, (-40, 100)),
             "B": ("VMC-like − baseline [points],\nclean grasps", 1, (-40, 100)),
             "C": ("VMC-like − V1 [points],\nclean grasps", 1, (-40, 100))}
    P2 = {"2.1": "F CV, M IMM", "2.2": "F IMM, M CV", "2.3": "main effect of F", "2.4": "main effect of M", "2.5": "F × M",
          "3.1": "static: threshold", "3.2": "static: rule", "3.3": "a ≤ 0.025: threshold", "3.4": "a ≤ 0.025: rule",
          "3.5": "a > 0.025: threshold", "3.6": "a > 0.025: rule", "4.1": "refresh: baseline", "4.2": "refresh: V1",
          "4.3": "refresh: gain", "4.4": "refresh: $\\delta$ 5 mm", "6.1": "reruns identical", "6.2": "all new ≥ 40 ms",
          "6.3": "median of 355 runs"}
    GRP = {"accelerating": "accel.", "rolling a > 0.0247": "rolling", "constant speed": "constant"}
    MARK = {"met": "o", "not met": "s", "different": "o", "inconclusive": "o"}

    def label(c):
        i = c["id"]
        if i[0] == "1":
            kf, o = i[3:].split()
            t = f"{kf}, $\\delta$ {(int(o) - 60) / 2:g} mm"
        elif i[0] == "5":
            k = int(i[2:]) - 1
            t = f"{('calibration', 'latency 80 ms', 'camera 15 Hz', 'camera 2.5 m')[k // 3]}: {('baseline', 'V1', 'gain')[k % 3]}"
        elif i[0] in "ABC":
            s, g = c["what"].split(":")[0].split(", ")
            t = f"{s}, {GRP.get(g, g)}"
        else:
            t = P2[i]
        return f"{i[:2] if i[0] == '1' else i}  {t}" + (" †" if c["holm"] is False else "")

    fig = plt.figure(figsize=(7.16, 8.2), layout="constrained")
    for sub, keys in zip(fig.subfigures(1, 2, wspace=0.03), (("rate", "1b", "1c", "6", "pts"), ("5", "A1", "A6", "B", "C"))):
        R = {k: [c for c in K if part(c["id"]) == k] for k in keys}
        for ax, k in zip(sub.subplots(len(keys), 1, gridspec_kw=dict(height_ratios=[len(R[k]) for k in keys])), keys):
            xlabel, sc, xlim = PANEL[k]
            y = np.arange(len(R[k]))[::-1]
            if k == "C":
                ax.axvspan(-10, 10, color=GRID, lw=0)
            if k in ("1b", "pts", "5", "A1", "A6", "B", "C"):
                ax.axvline(0, color=INK2, lw=0.6)
            for yi, c in zip(y, R[k]):
                col = C[c["verdict"]]
                if c["id"] == "6.1":                              # no estimate with a CI: the count of identical reruns
                    n = re.search(r"the (\d+) reruns", c["what"])[1]
                    ax.text(np.mean(xlim), yi, f"{c['est']:g} of {n} identical", ha="center", va="center", color=col)
                else:
                    if not np.isnan(c["lo"]):
                        ax.plot([sc * c["lo"], sc * c["hi"]], [yi, yi], color=col, lw=1.1)
                    if k == "C":
                        ax.plot([c["l90"], c["h90"]], [yi, yi], color=col, lw=3, solid_capstyle="butt")
                        ax.text(c["hi"] + 3, yi, c["verdict"], va="center", color=col)
                    ax.plot(sc * c["est"], yi, MARK[c["verdict"]], color=col, ms=4.5, mec="white", mew=0.5, zorder=3)
                p = c["pred"]
                mk = dict(mfc="white", mec=INK, mew=0.8, zorder=4)
                if p in ("< 0", "<= 0", "> 0"):                   # a predicted sign, at 0
                    ax.plot(0, yi, "<" if "<" in p else ">", ms=4.5, **mk)
                elif p == "all" and c["id"] == "6.2":             # every new blind time >= 0.040 s
                    ax.plot(float(re.search(r">= ([\d.]+)", c["what"])[1]), yi, ">", ms=4.5, **mk)
                elif p not in (None, "all"):
                    ax.plot(sc * float(p), yi, "D", ms=4, **mk)
                if c["pre"] != "-":
                    ax.plot(sc * float(c["pre"]), yi, "x", color=INK2, ms=4, mew=0.8, zorder=5)
            ax.set_yticks(y, [label(c) for c in R[k]])
            ax.tick_params(axis="y", length=0)
            ax.set(xlim=xlim, ylim=(-0.6, len(y) - 0.4), xlabel=xlabel)
            grid(ax, "x")
    fig.legend(handles=[Line2D([], [], color=C["met"], marker="o", ms=4.5, lw=1.1, label="observed, 95% CI: met"),
                        Line2D([], [], color=C["not met"], marker="s", ms=4.5, lw=1.1, label="observed: not met"),
                        Line2D([], [], color=INK, marker="D", ms=4, mfc="white", ls="none", label="predicted value"),
                        Line2D([], [], color=INK, marker=">", ms=4.5, mfc="white", ls="none", label="predicted sign"),
                        Line2D([], [], color=INK2, marker="x", ms=4, ls="none", label="pre-run number"),
                        Line2D([], [], ls="none", label="† not met after Holm"),
                        Line2D([], [], color=INK, lw=3, label="C: 90% CI"), Patch(fc=GRID, label="C: ±10 points")],
               loc="outside upper center", ncol=4)
    save(fig, out, "paper_fig8")


FIGS = {f.__name__: f for f in (fig_motions, fig_ablation, fig_delta, fig_effect, paper_fig1, paper_fig2, paper_fig3, paper_fig4,
                                paper_fig5, paper_fig6, paper_fig7, paper_fig8)}

if __name__ == "__main__":
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__)
        sys.exit(0)
    if len(sys.argv) < 3 or any(n not in FIGS and n != "paper" for n in sys.argv[3:]):
        sys.exit(__doc__)
    src, out = sys.argv[1], sys.argv[2]
    names = [m for n in sys.argv[3:] or ["fig_motions", "fig_ablation", "fig_delta", "fig_effect"]
             for m in ([k for k in FIGS if k.startswith("paper_")] if n == "paper" else [n])]
    for n in names:
        with plt.rc_context(PAPER if n.startswith("paper_") else {}):
            FIGS[n](src, out)
    print("done")
