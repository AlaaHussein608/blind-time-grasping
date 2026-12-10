"""Phase 5 on top of Phases 0-4 (core.py + fast_mppi.py, unchanged): reach, grasp, lift.

  python3 run_grasp.py                                    static ball at (0, 0.5), with viewer
  python3 run_grasp.py --speed 0.02                       ball rolling along +x from (-0.15, 0.5) at 0.02 m/s
  python3 run_grasp.py --x0 0.5 --y0 -0.2 --nx 0 --ny 1 --speed 0.03
                                                          start point (x0, y0), direction (nx, ny), speed
  python3 run_grasp.py --no-viewer                        headless, report only
  python3 run_grasp.py --speed 0.02 --jitter 0.3 --latency 0.04 --drop 0.05      camera model (vision.py defaults)

The controller measures only: joint encoders (q, qd), the gripper width (finger encoders) and the overhead camera
through vision.Vision (detection, Kalman filter, latency, frame loss). The true ball state is used only to move the
ball (world) and to score the run.

States (plan Steps 5.1-5.6):
  TRACK     MPPI to the grasp point, v_ref = v_ball                               (direct approach)
  APPROACH  once |p_TCP - p_grasp| < d_thr = 0.10 m: v_ref = v_ball + alpha_v N_z  (Steps 5.1-5.2)
  GRASP     trigger |p_TCP - p_grasp| < 1 cm and |v_TCP - v_ball| < 0.02 m/s     (Step 5.3; paper R + 1 cm)
            close, keep following the ball with v_ref = v_ball, wait 0.2 s        (Step 5.4)
            gripper width = ball diameter (+-W_TOL) -> release the velocity override (Steps 5.3, 5.5)
            otherwise reopen, retries += 1 and go to REOBSERVE
  REOBSERVE MPPI as TRACK with the target shifted up H_REOBS and aside D_REOBS (toward the base axis) until the
            camera has accepted N_REOBS new frames (the hand occluded the ball), then TRACK
  LIFT      segment 1: up 0.2 m                                                   (Step 5.6)
            LIFT runs without MPPI: goal q1 for the end point = the collision-free candidate closest in time to q0
            among the exact IK solutions (current hand orientation) and the local position-only IK (arc about the base
            axis); RRT-Connect (OMPL) in joint space from the current command q0 to q1, collision check in MuJoCo (arm,
            floor, ball in the hand, obstacles inflated by MARGIN), vertices reduced; a quintic per waypoint pair (rest
            at the waypoints), duration from the joint velocity and acceleration limits, times T_MARGIN. Then DONE.
  RETURN    ball lost in TRACK/APPROACH (no IK for it, moving away, beyond R_REACH): open, up 0.2 m
            (RETURN_UP, as LIFT), then quintic to the home posture (RETURN), DONE
Approach variants (GraspController approach=): "dbpf" default; "vis" adds the MPPI line-of-sight cost (W_VIS) so the
hand keeps out of the camera ray to the ball; "vis2" = "vis" with tight visibility radii (visual meshes) and the same
visibility term (GAMMA_VIS) in the posture selector; "vmc" = "vis" with the VMC-like line-of-sight term of Phase 3
(results/PREREGISTRATION_phase3.md) in place of the gated one, weight W_VIS (its parameters: the MPPI factory).
Success = the ball stays in the hand during the lift and is >= 10 cm up at its end (Phase 7 SR).
"""

import argparse
import copy
import time
from fast_mppi import MPPI                      # first: it sets 4 CPU threads before numpy loads
import numpy as np
import vision
import mujoco
import core as C
import frantik as fk
from ompl import base as ob, geometric as og, util as ou

ou.setLogLevel(ou.LOG_NONE)

# Grasp contact physics (elliptic friction cone, impratio 100) is set in panda.xml.
if C.MODEL.opt.cone != mujoco.mjtCone.mjCONE_ELLIPTIC or C.MODEL.opt.impratio < 100:
    print("warning: panda.xml lacks cone='elliptic' impratio='100'; the ball will slip out of the hand")

W_VIS = 50.0                                    # "vis": line-of-sight weight
D_THR = 0.10                                    # Step 5.1
TRIG_POS, TRIG_VEL = 0.01, 0.02                 # Step 5.3 (paper: R + 1 cm; 1 cm keeps the fingers at the ball's equator)
T_CLOSE = 0.2                                   # Step 5.4
W_TOL = 0.005                                   # grasp confirmed if |width - 2 R_BALL| < W_TOL after T_CLOSE; libfranka Gripper::grasp default epsilon 0.005 m
LIFT_H = 0.20                                   # Step 5.6
HELD_TOL = 0.02                                 # ball centre within 2 cm of the TCP = in the hand
T_MARGIN = 1.5                                  # segment duration = T_MARGIN x the shortest one within the limits
H_REOBS, D_REOBS, N_REOBS = 0.15, 0.15, 3       # REOBSERVE: up (m), sideways (m), accepted camera frames needed
REOBS = True                                    # False (ablation): after a missed grasp reopen and go straight to TRACK
TARGET = None                                   # motion model of the MPPI target: None = the camera filter's (IMM: with its
                                                # acceleration, CV: straight line); "cv": straight line; "imm": with the
                                                # acceleration of an IMM on the same frames (mechanism.py)
R_REACH = 0.72                                  # beyond this the ball is out of reach (measured top-down reach 0.75 m)
N_IK, LAM = 40, 0.01                            # local IK (arc about the base axis): steps, damping
IK_TOL = 5e-3                                   # goal IK: max TCP error [m]
MARGIN = 0.01                                   # carry: clearance to obstacles [m]
RES, T_PLAN = 0.01, 1.0                         # OMPL: validity-check step [rad] (checked states < 2 RES apart), solve limit [s]


# ================================================================ simulation
class GraspSim(C.Sim):
    """core.Sim with the ball rolling along any direction n = (nx, ny) of the floor, and finger-ball contacts
    (intended) separated from every other robot-ball contact."""

    def __init__(self, *a, n=(1.0, 0.0), ball=None, **k):
        self.ball = ball                                                # None | ("free", mu_r) | ("circle", cx, cy, omega)
        self.n = np.array([n[0], n[1], 0.0]) / np.hypot(n[0], n[1])
        super().__init__(*a, **k)
        self.lf, self.rf = self.m.body("left_finger").id, self.m.body("right_finger").id
        self.phase = "TRACK"

    def reset(self, q0=C.Q_HOME, ball_x0=C.LANE_X0, ball_y0=C.LANE_Y, **k):
        super().reset(q0, ball_x0=ball_x0, **k)
        self.d.qpos[self.ball_q + 1] = ball_y0
        m, g1, g2 = self.m, self.m.pair_geom1, self.m.pair_geom2             # C.MODEL is shared between runs: set the pair every time
        i = np.flatnonzero((g1 == self.ball_geom) & (g2 == self.floor_geom) | (g1 == self.floor_geom) & (g2 == self.ball_geom))[0]
        m.pair_dim[i] = 6 if self.ball and self.ball[0] == "free" else 1
        if self.ball and self.ball[0] == "free":
            m.pair_friction[i] = [1, 1, 0.005, self.ball[1] * C.R_BALL, self.ball[1] * C.R_BALL]
            speed = 0.0 if self.mode == "static" else self.mode
            self.d.qvel[self.ball_v:self.ball_v + 3] = speed * self.n
            self.d.qvel[self.ball_v + 3:self.ball_v + 6] = speed / C.R_BALL * np.array([-self.n[1], self.n[0], 0.0])
        self._drive_ball()
        mujoco.mj_forward(self.m, self.d)
        self.phase = "TRACK"
        self.log = {"self": 0, "ground": 0, "ball_finger": 0, "ball_other": 0, "ball_before_trigger": 0}

    def _drive_ball(self):
        if self.grasped or (self.ball and self.ball[0] == "free"):
            return
        if self.ball:
            _, cx, cy, om = self.ball
            p = self.d.qpos[self.ball_q:self.ball_q + 2]
            self.d.qvel[self.ball_v:self.ball_v + 3] = om * np.array([cy - p[1], p[0] - cx, 0.0])
            self.d.qvel[self.ball_v + 3:self.ball_v + 6] = 0.0
            return
        self.d.qvel[self.ball_v:self.ball_v + 3] = C.speed_profile(self.d.time + self.t_phase, self.mode) * self.n
        self.d.qvel[self.ball_v + 3:self.ball_v + 6] = 0.0

    def _ball_partner(self, c):
        return self.m.geom_bodyid[c.geom1 if c.geom2 == self.ball_geom else c.geom2]

    def _log_contacts(self):
        if not self.robot_geom[self.d.contact.geom].any():    # nothing touches the robot (the usual case)
            return
        for c in self.d.contact[:self.d.ncon]:
            r1, r2 = self.robot_geom[c.geom1], self.robot_geom[c.geom2]
            if r1 and r2:
                self.log["self"] += 1
            elif (r1 or r2) and self.floor_geom in (c.geom1, c.geom2):
                self.log["ground"] += 1
            elif (r1 or r2) and self.ball_geom in (c.geom1, c.geom2):
                if self.phase in ("TRACK", "APPROACH", "REOBSERVE"):
                    self.log["ball_before_trigger"] += 1
                key = "ball_finger" if self._ball_partner(c) in (self.lf, self.rf) else "ball_other"
                self.log[key] += 1

    def gripper_width(self):
        """Finger encoders of the Franka Hand."""
        return self.d.qpos[7] + self.d.qpos[8]

    def ball_truth(self):
        """Ground truth, evaluation only (never used by the controller)."""
        return self.d.qpos[self.ball_q:self.ball_q + 3].copy()


# ================================================================ trajectories
def quintic(t, seg):
    """Joint-space segment seg = (t0, t1, q0, v0, q1): quintic from (q0, v0) at t0 to q1 at rest at t1, zero
    acceleration at both ends; holds q1 after t1. Returns the command (q_d, qd_d) at time t."""
    t0, t1, q0, v0, q1 = seg
    D = t1 - t0
    s = np.clip((t - t0) / D, 0.0, 1.0)
    h, dh = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, 30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4        # 0 -> 1
    g, dg = s - 6 * s ** 3 + 8 * s ** 4 - 3 * s ** 5, 1 - 18 * s ** 2 + 32 * s ** 3 - 15 * s ** 4   # initial velocity
    return q0 + (q1 - q0) * h + v0 * D * g, (q1 - q0) * dh / D + v0 * dg


def duration(q0, q1):
    """Shortest quintic q0 -> q1 within the joint limits, times T_MARGIN. A quintic over T peaks at
    qd = 1.875 |q1 - q0| / T (mid-way) and qdd = 5.77 |q1 - q0| / T^2; the slowest joint sets T."""
    dq = np.abs(q1 - q0)
    T_vel = np.max(1.875 * dq / C.DQ_LIM)
    T_acc = np.max(np.sqrt(5.7735 * dq / C.DDQ_LIM))
    return max(T_MARGIN * max(T_vel, T_acc), C.T_CTRL)


# ================================================================ controller
class GraspController:
    def __init__(self, sim, vision, seed=0, approach="dbpf"):
        self.sim = sim
        self.approach = approach
        self.vis = sim.camera = vision
        self.tgt = C.Target(gamma=C.GAMMA_VIS if approach == "vis2" else 0.0)
        self.ctrl = MPPI(seed=seed, vis_tight=approach == "vis2", **({"vmc": True} if approach == "vmc" else {}))
        self.mk = copy.deepcopy(sim.m)                                 # collision model: obstacles inflated by MARGIN
        self.obst = ~sim.robot_geom & (np.arange(sim.m.ngeom) != sim.ball_geom) & (np.arange(sim.m.ngeom) != sim.floor_geom)
        self.mk.geom_margin[self.obst] = MARGIN
        self.dk = mujoco.MjData(self.mk)
        self.jacp = np.zeros((3, sim.m.nv))
        self.gripper = C.GRIPPER_OPEN
        self.c_prev = (C.Q_HOME.copy(), np.zeros(7))
        self.c_cur = (C.Q_HOME.copy(), np.zeros(7))
        self.p0 = self.p_up = self.segs = self.p_goal = self.t_end = self.held = None
        self.plan_time = []                                            # per _plan: ik, ompl, simplify [s], n_wp
        self.ball_ok = np.isin(sim.m.geom_bodyid, [sim.lf, sim.rf, sim.hand_id])   # ball may touch the hand
        self.ball_ok[sim.floor_geom] = True
        self.retries = 0
        self.events = []
        self.p_est = np.array([0.0, 0.0, C.R_BALL])                    # latest camera estimate of the ball
        self.last_frame, self.frames = None, []                        # camera frames captured (loss / detection statistics)
        self.log = {k: [] for k in ("t", "state", "p_tcp", "p_ball", "p_est", "v_est", "v_true", "p_ref", "dv", "tilt", "solve")}
        self.p_home = self._tcp()[0]                                   # sim was reset at Q_HOME
        self._set("TRACK", 0.0)

    def _set(self, state, t):
        self.state, self.t_state = state, t
        self.sim.phase = state
        self.events.append((t, state))

    def _tcp(self):
        """Exact TCP pose and velocity at the current state (scratch data, no 1 ms lag)."""
        m, d = self.sim.m, self.dk
        d.qpos[:] = self.sim.d.qpos
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        R = d.xmat[self.sim.hand_id].reshape(3, 3)
        p = d.xpos[self.sim.hand_id] + R[:, 2] * C.TCP_OFF
        mujoco.mj_jac(m, d, self.jacp, None, p, self.sim.hand_id)
        self.tilt = np.arccos(np.clip(-R[2, 2], -1.0, 1.0))           # angle of the hand axis from vertical
        return p, self.jacp[:, :7] @ self.sim.d.qvel[:7]

    # ------------------------------------------------------------ carrying (LIFT): no MPPI
    def _ik(self, q, p_goal):
        """Joint configuration q1 with the TCP at p_goal, on the arm's own IK branch: position-only differential
        IK (damped least squares) walking from the TCP at q to p_goal in N_IK steps along an arc about the base axis
        (radius, angle and height interpolated), so the path never crosses the axis (balls behind the robot)."""
        m, d = self.sim.m, self.dk

        def tcp(q):
            d.qpos[:7] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.xmat[self.sim.hand_id].reshape(3, 3)
            p = d.xpos[self.sim.hand_id] + R[:, 2] * C.TCP_OFF
            mujoco.mj_jac(m, d, self.jacp, None, p, self.sim.hand_id)
            return p, self.jacp[:, :7]

        p0 = tcp(q)[0]
        r0, r1 = np.hypot(p0[0], p0[1]), np.hypot(p_goal[0], p_goal[1])
        a0 = np.arctan2(p0[1], p0[0])
        da = (np.arctan2(p_goal[1], p_goal[0]) - a0 + np.pi) % (2 * np.pi) - np.pi     # shorter way round
        for s in np.linspace(0.0, 1.0, N_IK + 1)[1:]:
            r, a = r0 + s * (r1 - r0), a0 + s * da
            target = np.array([r * np.cos(a), r * np.sin(a), p0[2] + s * (p_goal[2] - p0[2])])
            p, J = tcp(q)
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + LAM ** 2 * np.eye(3), target - p), C.Q_MIN, C.Q_MAX)
        return q                                                    # clipped every step: the other joints take over

    def _hand(self, q):
        """Hand position and orientation for the arm at q (scratch data)."""
        d = self.dk
        d.qpos[:7] = q
        mujoco.mj_kinematics(self.sim.m, d)
        return d.xpos[self.sim.hand_id].copy(), d.xmat[self.sim.hand_id].reshape(3, 3).copy()

    def _tcp_at(self, q):
        p, R = self._hand(q)
        return p + R[:, 2] * C.TCP_OFF

    def _valid(self, q):
        """Collision-free arm at q: no robot-robot or robot-floor penetration, no robot or ball within MARGIN of an
        obstacle, and no ball contact except with the hand (the ball is in the hand while carrying) and the floor."""
        sim, d = self.sim, self.dk
        d.qpos[:9] = sim.d.qpos[:9]                                    # arm and fingers as in the sim
        d.qpos[:7] = q
        if self.held is not None:
            p, R = self._hand(q)
            d.qpos[sim.ball_q:sim.ball_q + 3] = p + R @ self.held
        else:
            d.qpos[sim.ball_q:sim.ball_q + 3] = self.p_est
        mujoco.mj_kinematics(self.mk, d)
        mujoco.mj_collision(self.mk, d)
        g = d.contact.geom[:d.ncon]
        g = g[(d.contact.dist[:d.ncon] < 0) | self.obst[g].any(1)]      # within MARGIN of an obstacle counts
        ball = (g == sim.ball_geom).any(1)
        other = np.where(g[ball, 0] == sim.ball_geom, g[ball, 1], g[ball, 0])
        return not (sim.robot_geom[g[~ball]].any() or (~self.ball_ok[other]).any())

    def _goal(self, q0, p_goal):
        """Exact IK goal: all solutions of the end pose (p_goal, current hand orientation) over the q7 grid; the valid
        one with the smallest max_j |q_j - q0_j| / DQ_LIM_j."""
        Q = []
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self._hand(q0)[1], p_goal
        for q7 in C.Q7_GRID:
            Q.append(fk.cc_ik(T, q7, q0))
            Q.extend(fk.ik(T, q7, q0))
        Q.append(self._ik(q0, p_goal))                                # local position-only IK (old method)
        Q = np.array(Q)
        Q = Q[np.isfinite(Q).all(1) & (Q >= C.Q_MIN).all(1) & (Q <= C.Q_MAX).all(1) & (Q[:, 1] != 0.0)]
        for i in np.argsort(np.max(np.abs(Q - q0) / C.DQ_LIM, axis=1)):
            if np.linalg.norm(self._tcp_at(Q[i]) - p_goal) < IK_TOL and self._valid(Q[i]):
                return Q[i]
        raise RuntimeError("no IK goal")

    def _path(self, q0, q1):
        """RRT-Connect q0 -> q1 in joint space, simplified; list of waypoints (q0 ... q1)."""
        space = ob.RealVectorStateSpace(7)
        bounds = ob.RealVectorBounds(7)
        for j in range(7):
            bounds.setLow(j, C.Q_MIN[j]); bounds.setHigh(j, C.Q_MAX[j])
        space.setBounds(bounds)
        ss = og.SimpleSetup(space)
        ss.setStateValidityChecker(lambda s: self._valid(np.array([s[j] for j in range(7)])))
        ss.getSpaceInformation().setStateValidityCheckingResolution(RES / space.getMaximumExtent())
        ss.setPlanner(og.RRTConnect(ss.getSpaceInformation()))
        a, b = space.allocState(), space.allocState()
        for j in range(7):
            a[j], b[j] = q0[j], q1[j]
        ss.setStartAndGoalStates(a, b)
        t0 = time.perf_counter()
        if not ss.solve(T_PLAN):
            raise RuntimeError("no OMPL path" if self._valid(q0) else "invalid start state")
        t1 = time.perf_counter()
        og.PathSimplifier(ss.getSpaceInformation()).reduceVertices(ss.getSolutionPath())
        self.plan_time[-1].update(ompl=t1 - t0, simplify=time.perf_counter() - t1)
        path = ss.getSolutionPath()
        return [np.array([path.getState(i)[j] for j in range(7)]) for i in range(path.getStateCount())]

    def _plan(self, t, p_goal, q1=None):
        """Segments from the committed command c_cur = (q0, qd0) (the state at t + T_CTRL) to q1 = IK(p_goal) (or the
        given q1): RRT-Connect waypoints, one quintic per waypoint pair (first from (q0, qd0), then from rest)."""
        q0, qd0 = self.c_cur
        self.held = None
        if self.state == "LIFT":                                       # ball in the hand: pose in the hand frame
            self.held = np.array([0.0, 0.0, C.TCP_OFF])                # ball centre assumed at the TCP, between the fingertips
        self.mk.geom_margin[self.obst] = MARGIN
        if not self._valid(q0):                                        # start already within MARGIN: plan without it
            self.mk.geom_margin[self.obst] = 0.0
        w0 = time.perf_counter()
        if q1 is None:
            q1 = self._goal(q0, p_goal)
        self.plan_time.append({"ik": time.perf_counter() - w0})
        ou.RNG.setSeed(0)
        wp = self._path(q0, q1)
        self.plan_time[-1]["n_wp"] = len(wp)
        self.segs, t0, v0 = [], t + C.T_CTRL, qd0
        for a, b in zip(wp[:-1], wp[1:]):
            self.segs.append((t0, t0 + duration(a, b), a.copy(), v0, b))
            t0, v0 = self.segs[-1][1], np.zeros(7)
        self.t_end, self.p_goal = t0, p_goal

    # ------------------------------------------------------------ state machine
    def _transitions(self, t, p_tcp, v_tcp, p_ball, v_ball):
        s, sim = self.state, self.sim
        dist = np.linalg.norm(p_tcp - np.array([p_ball[0], p_ball[1], C.R_BALL]))
        dv = np.linalg.norm(v_tcp - v_ball)
        # ball lost: no IK for it (selector reset), moving away from the base and beyond reach
        lost = (s in ("TRACK", "APPROACH", "REOBSERVE") and self.tgt.q_star is not None and self.tgt.selector.q_star is None
                and p_ball[:2] @ v_ball[:2] > 0 and np.hypot(p_ball[0], p_ball[1]) > R_REACH)
        if lost:
            self.gripper = C.GRIPPER_OPEN
            self._set("RETURN_UP", t)
            self._plan(t, p_tcp + np.array([0.0, 0.0, LIFT_H]))            # up
        elif s == "RETURN_UP" and t >= self.t_end - 1e-9:
            self._set("RETURN", t)
            self._plan(t, self.p_home, C.Q_HOME)                           # home posture
        elif s == "RETURN" and t >= self.t_end - 1e-9:
            self._set("DONE", t)
        elif s == "TRACK" and dist < D_THR:
            self._set("APPROACH", t)
        elif s == "APPROACH" and dist < TRIG_POS and dv < TRIG_VEL:
            self.gripper = C.GRIPPER_CLOSED
            self._set("GRASP", t)
        elif s == "GRASP" and t - self.t_state >= T_CLOSE - 1e-9:
            if abs(sim.gripper_width() - 2 * C.R_BALL) < W_TOL:
                sim.release_ball()
                sim.camera = None                                          # ball in the hand: the camera is no longer used
                self.p0 = p_tcp.copy()
                self.p_up = self.p0 + np.array([0.0, 0.0, LIFT_H])
                self._set("LIFT", t)
                self._plan(t, self.p_up)                                   # up
            else:
                self.gripper = C.GRIPPER_OPEN
                self.retries += 1
                self.n_seen = sum(f["accepted"] for f in self.frames)
                self._set("REOBSERVE" if REOBS else "TRACK", t)
        elif s == "REOBSERVE" and sum(f["accepted"] for f in self.frames) - self.n_seen >= N_REOBS:
            self._set("TRACK", t)
        elif s == "LIFT" and t >= self.t_end - 1e-9:
            self._set("DONE", t)
        return dv

    def _target_acc(self, t, est):
        """Ball acceleration for the MPPI target model (TARGET), None for a straight line."""
        if TARGET == "cv":
            return None
        if TARGET == "imm" and len(est) == 4:                           # CV camera filter: the IMM on the same frames
            est = self.vis.estimate2(t)
            if est is None:
                return None
        return np.array([est[4], est[5], 0.0]) if len(est) == 6 else None

    def step(self):
        sim, ctrl, tgt = self.sim, self.ctrl, self.tgt
        t, q, qd = sim.robot_state()
        p_tcp, v_tcp = self._tcp()
        self.vis.deliver(t)
        est = self.vis.estimate(t)
        dv = np.nan
        p_ball = v_ball = np.full(3, np.nan)
        if est is not None:                                              # else the camera filter is not ready yet: wait
            p_ball, v_ball = np.array([est[0], est[1], C.R_BALL]), np.array([est[2], est[3], 0.0])
            self.p_est = p_ball
            if self.state in ("TRACK", "APPROACH", "GRASP", "REOBSERVE"):
                tgt.update(t, q, p_ball, v_ball, self._target_acc(t, est))
            dv = self._transitions(t, p_tcp, v_tcp, p_ball, v_ball)

        if self.tgt.q_star is None:                                      # ball not reachable yet: wait
            p_ref = p_tcp
            c_next = (self.c_cur[0], np.zeros(7))
        elif self.state in ("TRACK", "APPROACH", "GRASP", "REOBSERVE"):  # MPPI
            alpha = C.ALPHA_V if self.state == "APPROACH" else 0.0
            v_ref = v_ball + alpha * tgt.R_g[:, 2]
            p_tar = tgt.horizon(ctrl.H)
            ctrl.w_vis = W_VIS if self.approach in ("vis", "vis2", "vmc") and self.state in ("TRACK", "APPROACH", "REOBSERVE") else 0.0
            if self.state == "REOBSERVE":
                u = -p_ball[:2] / np.linalg.norm(p_ball[:2])
                p_tar = p_tar + H_REOBS * np.array([0.0, 0.0, 1.0]) + D_REOBS * np.append(u, 0.0)
            p_ref = p_tar[0]
            w0 = time.perf_counter()
            c_next = ctrl.solve(self.c_cur[0], self.c_cur[1], p_tar, tgt.R_g, v_ref, tgt.q_star)
            self.log["solve"].append(time.perf_counter() - w0)
        else:                                                            # LIFT ... DONE: planned segment
            p_ref = self.p_goal
            tc = t + 2 * C.T_CTRL                                        # command for t + 2 T_CTRL
            c_next = quintic(tc, next((g for g in self.segs if tc < g[1]), self.segs[-1]))
        p_true = sim.ball_truth()                                        # evaluation only
        if sim.ball:
            v_true = sim.d.qvel[sim.ball_v:sim.ball_v + 3].copy()
        else:
            v_true = C.speed_profile(t + sim.t_phase, sim.mode) * sim.n if not sim.grasped else np.full(3, np.nan)
        sim.advance(self.c_prev, self.c_cur, gripper=self.gripper)
        self.c_prev, self.c_cur = self.c_cur, c_next
        if self.vis.last is not self.last_frame:                         # at most one frame per control period
            self.last_frame = self.vis.last
            self.frames.append(self.last_frame)

        L = self.log                                                   # ball and TCP at the same instant t
        L["t"].append(t); L["state"].append(self.state); L["p_tcp"].append(p_tcp)
        L["p_ball"].append(p_true); L["p_est"].append(p_ball); L["v_est"].append(v_ball)
        L["v_true"].append(v_true); L["p_ref"].append(p_ref); L["dv"].append(dv); L["tilt"].append(self.tilt)
        return p_ref


# ================================================================ evaluation
def evaluate(gc):
    st = np.array(gc.log["state"])
    t, pb, pt = (np.array(gc.log[k]) for k in ("t", "p_ball", "p_tcp"))
    pe, ve, vt = (np.array(gc.log[k]) for k in ("p_est", "v_est", "v_true"))
    track = np.isin(st, ["TRACK", "APPROACH"]) & ~np.isnan(pe[:, 0])
    gap = np.linalg.norm(pb - pt, axis=1)
    lift = st == "LIFT"
    success = bool(lift.any() and np.all(gap[lift] < HELD_TOL) and pb[lift][-1, 2] > C.R_BALL + 0.10)
    grasp = st == "GRASP"
    t_done = gc.events[-1][0] if lift.any() and gc.state == "DONE" else np.nan   # end of the lift
    return {"success": success,
            "drift_max": np.linalg.norm((pb - pt)[lift] - (pb - pt)[lift][0], axis=1).max() if lift.any() else np.nan,
            "tilt_max": np.degrees(np.array(gc.log["tilt"])[lift].max()) if lift.any() else np.nan,
            "t_success": t_done if success else np.nan,
            "t_lift": t_done - [e for e, n in gc.events if n == "LIFT"][-1] if lift.any() else np.nan,
            "dv_grasp_max": np.array(gc.log["dv"])[grasp].max() if grasp.any() else np.nan,
            "gap_lift_max": gap[lift].max() if lift.any() else np.nan,
            "e_trig": np.linalg.norm((pe - pb)[np.argmax(grasp)]) if grasp.any() else np.nan,
            "e_pos": np.sqrt(np.mean(np.sum((pe - pb)[track] ** 2, axis=1))) if track.any() else np.nan,
            "e_vel": np.sqrt(np.mean(np.sum((ve - vt)[track] ** 2, axis=1))) if track.any() else np.nan,
            "ball_final": gc.sim.ball_truth()}


def report(gc, sim, speed, x0, y0, n, seed, res):
    s = np.array(gc.log["solve"]) * 1e3
    clean = sim.log["self"] + sim.log["ground"] + sim.log["ball_other"] + sim.log["ball_before_trigger"] == 0
    v_txt = "6-10 cm/s sine" if speed == "varying" else f"{speed} m/s"
    print(f"\nball {'static' if speed == 0 else f'{v_txt} along ({n[0]:+.2f}, {n[1]:+.2f})'},  "
          f"start ({x0:+.2f}, {y0:+.2f}) m,  seed {seed}")
    print("states: " + "  ->  ".join(f"{st} {tt:.2f}s" for tt, st in gc.events))
    print(f"lift {res['t_lift']:.2f} s")
    print(f"grasp retries {gc.retries};  |v_TCP - v_ball| while closing: max {res['dv_grasp_max'] * 1e3:.1f} mm/s")
    print(f"ball-TCP gap during the lift: max {res['gap_lift_max'] * 1e3:.1f} mm  (in hand if < {HELD_TOL * 1e3:.0f} mm);  "
          f"ball drift in the hand during the lift: max {res['drift_max'] * 1e3:.1f} mm;  hand tilt: max {res['tilt_max']:.1f} deg")
    print("SUCCESS (in the hand through the lift, >= 10 cm up): "
          + (f"YES, t = {res['t_success']:.2f} s" if res["success"] else "NO"))
    print(f"ball at the end {np.round(res['ball_final'], 3)}")
    print(f"contacts: self {sim.log['self']}, ground {sim.log['ground']}, robot-ball other than fingers "
          f"{sim.log['ball_other']}, robot-ball before the trigger {sim.log['ball_before_trigger']}  "
          f"-> {'no collisions' if clean else 'COLLISION'}   (finger-ball, intended: {sim.log['ball_finger']})")
    f = gc.frames
    print(f"vision: {len(f)} frames, lost {np.mean([x['lost'] for x in f]):.1%}, ball detected in "
          f"{np.mean([x['accepted'] for x in f if not x['lost']]):.1%} of the delivered ones;  estimate error at the trigger "
          f"{res['e_trig'] * 1e3:.1f} mm;  TRACK/APPROACH RMS: position {res['e_pos'] * 1e3:.1f} mm, velocity {res['e_vel'] * 1e3:.1f} mm/s")
    print(f"MPPI wall time mean {s.mean():.1f} ms, p95 {np.percentile(s, 95):.1f} ms")


def run(speed=0.0, x0=None, y0=C.LANE_Y, n=(1.0, 0.0), duration=18.0, seed=0, viewer=False, verbose=True,
        jitter=vision.JITTER_PX, latency=vision.LATENCY, drop=vision.DROP, ball=None, calib=None, kf="cv", approach="dbpf", xray=None):
    mode = "static" if speed == 0.0 else speed                          # speed "varying": core.V0 + A_SPEED sin(2 pi t / T_SPEED)
    x0 = x0 if x0 is not None else (0.0 if speed == 0.0 else -0.15)
    sim = GraspSim(mode=mode, n=n, ball=ball)
    sim.reset(C.Q_HOME, ball_x0=x0, ball_y0=y0)
    cam = vision.Oracle(sim) if kf == "oracle" else vision.Vision(sim.m, seed, jitter, latency, drop, calib=calib, kf=kf, xray=xray,
                                                                kf2="imm" if TARGET == "imm" and kf == "cv" else None)
    gc = GraspController(sim, cam, seed=seed, approach=approach)
    n_steps = int(round(duration / C.T_CTRL))
    finished = lambda: gc.state == "DONE"

    if viewer:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(sim.m, sim.d) as v:
            v.cam.lookat[:] = [0.2, 0.3, 0.15]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.7, 135, -25
            v.user_scn.ngeom = 2
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = 1                  # draw the overhead camera (3 m up)
            shown = None
            for _ in range(n_steps):
                if not v.is_running() or finished():
                    break
                w0 = time.time()
                p_ref = gc.step()
                if gc.state != shown:
                    print(f"t = {gc.log['t'][-1]:5.2f} s   {gc.state}")
                    shown = gc.state
                mujoco.mjv_initGeom(v.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE, [0.006, 0, 0],
                                    p_ref, np.eye(3).flatten(), np.array([0.1, 0.9, 0.2, 0.8]))
                mujoco.mjv_initGeom(v.user_scn.geoms[1], mujoco.mjtGeom.mjGEOM_SPHERE, [0.006, 0, 0],
                                    gc.p_est, np.eye(3).flatten(), np.array([0.2, 0.3, 0.9, 0.8]))
                v.sync()
                time.sleep(max(0.0, C.T_CTRL - (time.time() - w0)))       # real-time pacing, display only
            res = evaluate(gc)
            report(gc, sim, speed, x0, y0, sim.n, seed, res)
            while v.is_running():
                v.sync()
                time.sleep(0.05)
    else:
        for _ in range(n_steps):
            if finished():
                break
            gc.step()
        res = evaluate(gc)
        if verbose:
            report(gc, sim, speed, x0, y0, sim.n, seed, res)
    return res, gc, sim


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.0, help="ball speed [m/s], 0 = static")
    ap.add_argument("--x0", type=float, default=None, help="ball start x [m] (default 0.0 static, -0.15 moving)")
    ap.add_argument("--y0", type=float, default=C.LANE_Y, help="ball start y [m]")
    ap.add_argument("--nx", type=float, default=1.0, help="direction of the ball motion, x component")
    ap.add_argument("--ny", type=float, default=0.0, help="direction of the ball motion, y component")
    ap.add_argument("--duration", type=float, default=18.0, help="max simulated seconds")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jitter", type=float, default=vision.JITTER_PX, help="camera pixel-centroid noise [px]")
    ap.add_argument("--latency", type=float, default=vision.LATENCY, help="capture -> estimate delay [s]")
    ap.add_argument("--drop", type=float, default=vision.DROP, help="fraction of lost camera frames")
    ap.add_argument("--varying", action="store_true", help="speed 6-10 cm/s sine (core.speed_profile 'varying'), --speed ignored")
    ap.add_argument("--mu-r", type=float, default=None, help="free rolling ball with rolling friction coefficient mu_r")
    ap.add_argument("--circle", type=float, nargs=3, metavar=("CX", "CY", "OMEGA"), help="ball on a circle about (CX, CY), angular speed OMEGA [rad/s], from (x0, y0)")
    ap.add_argument("--calib-seed", type=int, default=None, help="random camera calibration error drawn with this seed")
    ap.add_argument("--kf", choices=("cv", "ctra", "imm", "oracle"), default="cv", help="camera filter: constant velocity / constant turn rate and acceleration / IMM of both / true state")
    ap.add_argument("--approach", choices=("dbpf", "vis", "vis2"), default="dbpf")
    ap.add_argument("--no-viewer", action="store_true")
    a = ap.parse_args()
    ball = ("free", a.mu_r) if a.mu_r is not None else (("circle", *a.circle) if a.circle else None)
    calib = None if a.calib_seed is None else vision.draw_calib(np.random.default_rng(a.calib_seed))
    run("varying" if a.varying else a.speed, a.x0, a.y0, (a.nx, a.ny), a.duration, a.seed, viewer=not a.no_viewer, jitter=a.jitter, latency=a.latency, drop=a.drop,
        ball=ball, calib=calib, kf=a.kf, approach=a.approach)
