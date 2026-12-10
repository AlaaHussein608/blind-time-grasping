"""Dynamic ball grasping: Phases 0-3 and the low-level servo, ready for MPPI (Phase 4).
The ball reaches the controller only through vision.Vision (overhead camera); Sim exposes the joint encoders only.

  Phase 0  scene, ball override, speed profiles, lockstep simulation, contact logging, collision spheres
  Phase 1  target propagation across the horizon
  Phase 2  grasp pose
  Phase 3  TAM posture selection (q*), scored with the batched forward kinematics (PandaFK, also used by mppi.py)
  Servo    cubic Hermite interpolation to 1 kHz + u = q_d + (kv/kp) qd_d  (Steps 4.11-4.13)

All frames: TCP = hand origin + 0.1034 m along hand z (He & Liu / frantik EE frame).
"""

import numpy as np
import mujoco
import frantik as fk

# ---------------------------------------------------------------- constants
XML = "panda_ball.xml"

R_BALL = 0.03
LANE_Y = 0.50
LANE_X0, LANE_X1 = -0.35, 0.35
V0, A_SPEED, T_SPEED = 0.08, 0.02, 4.0          # Step 0.7

DT_PHYS = 0.001                                 # Step 0.2
T_CTRL = 0.02                                   # MPPI period = horizon step dt = modelled latency
T_SELECT = 1.0 / 30.0                           # state read, grasp pose, q* sweep
N_SUB = int(round(T_CTRL / DT_PHYS))

TCP_OFF = 0.1034
ALPHA_V = 0.06                                  # approach speed along N_z [m/s]

DQ_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])
DDQ_MAX = np.array([15.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])
LIMIT_SCALE = 0.9                               # margin kept by real-robot controllers (libfranka)
DQ_LIM, DDQ_LIM = LIMIT_SCALE * DQ_MAX, LIMIT_SCALE * DDQ_MAX

EPS_ENV_TIP = 0.002                             # ground margin, fingertips: 3x the servo error, fits r = 0.02 balls
EPS_ENV = 0.02                                  # ground margin, all other spheres

Q_HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
GRIPPER_OPEN, GRIPPER_CLOSED = 255.0, 0.0
FINGER = 0.04                                   # finger opening [m per finger] the simulation starts at and the controller
                                                # models (MPPI, posture selector); delta_matched.py: the commanded opening

MODEL = mujoco.MjModel.from_xml_path(XML)
Q_MIN = MODEL.jnt_range[:7, 0].copy()
Q_MAX = MODEL.jnt_range[:7, 1].copy()
KV_OVER_KP = MODEL.actuator_biasprm[:7, 2] / MODEL.actuator_biasprm[:7, 1]
CTRL_LO = MODEL.actuator_ctrlrange[:7, 0].copy()
CTRL_HI = MODEL.actuator_ctrlrange[:7, 1].copy()
CAM = MODEL.cam_pos[MODEL.camera("overhead").id].copy()   # fixed overhead camera (on the world body)
GAMMA_VIS = 1.0                                 # posture selector: weight of the visibility term ("vis2")


# ================================================================ Phase 0
def speed_profile(t, mode="varying"):
    if mode == "varying":
        return V0 + A_SPEED * np.sin(2 * np.pi * t / T_SPEED)
    if mode == "static":
        return 0.0
    return float(mode)                          # constant modes: 0.06, 0.08, 0.10


def collision_spheres(m=MODEL):
    """Collision-sphere model from the cs_* sites (Step 0.5).
    Returns body ids, local offsets (N,3), radii (N,), ground mask (no link0/link1), fingertip mask."""
    ids = [i for i in range(m.nsite) if m.site(i).name.startswith("cs_")]
    body = m.site_bodyid[ids].copy()
    offset = m.site_pos[ids].copy()
    radius = m.site_size[ids, 0].copy()
    names = [m.site(i).name for i in ids]
    fixed = {m.body("link0").id, m.body("link1").id}
    ground = np.array([b not in fixed for b in body])
    tip = np.array(["finger" in n for n in names])
    return body, offset, radius, ground, tip


def visibility_radii(m=MODEL, pct=90):
    """Tight radii for the visibility cost. Every vertex of the visual meshes (geom_group 2) of a body goes to the
    nearest collision-sphere centre of that body; radius = pct-th percentile / maximum of the assigned distances.
    r_pct is capped at the collision radius (a fingertip sphere cannot cover its finger mesh: the percentile would
    be 2.7x larger than the collision sphere). Returns (r_pct, r_max), one per collision sphere."""
    body, offset, r_col = collision_spheres(m)[:3]
    r_pct, r_max = np.zeros(len(body)), np.zeros(len(body))
    for b in np.unique(body):
        V = []
        for g in np.flatnonzero((m.geom_bodyid == b) & (m.geom_group == 2) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH)):
            a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
            V.append(m.mesh_vert[a:a + n] @ _quat2mat(m.geom_quat[g]).T + m.geom_pos[g])
        V = np.vstack(V)
        idx = np.flatnonzero(body == b)
        D = np.linalg.norm(V[:, None] - offset[idx][None], axis=2)
        near = D.argmin(1)
        for j, i in enumerate(idx):
            d = D[near == j, j]
            r_pct[i], r_max[i] = np.percentile(d, pct), d.max()
    return np.minimum(r_pct, r_col), r_max


def sphere_centers(d, body, offset):
    """World centres c = p_link + R_link o for one configuration (after mj_kinematics)."""
    R = d.xmat[body].reshape(-1, 3, 3)
    return d.xpos[body] + np.einsum("nij,nj->ni", R, offset)


def hermite(q0, v0, q1, v1, T, s):
    """Cubic Hermite from (q0, v0) to (q1, v1) over T, evaluated at s in [0, T]. Returns q_d, qd_d."""
    tau = s / T
    t2, t3 = tau * tau, tau * tau * tau
    q = (2 * t3 - 3 * t2 + 1) * q0 + (t3 - 2 * t2 + tau) * T * v0 + (-2 * t3 + 3 * t2) * q1 + (t3 - t2) * T * v1
    qd = ((6 * t2 - 6 * tau) * q0 + (-6 * t2 + 6 * tau) * q1) / T + (3 * t2 - 4 * tau + 1) * v0 + (3 * t2 - 2 * tau) * v1
    return q, qd


def servo_command(q_d, qd_d):
    """Steps 4.12-4.13: pre-shaped position command, clipped to ctrlrange."""
    return np.clip(q_d + KV_OVER_KP * qd_d, CTRL_LO, CTRL_HI)


class Sim:
    """Lockstep simulation (Section 2.2). The physics advances only through advance()."""

    def __init__(self, m=MODEL, mode="varying"):
        self.m, self.d = m, mujoco.MjData(m)
        self.mode = mode
        self.ball_q = m.jnt_qposadr[m.joint("ball_free").id]
        self.ball_v = m.jnt_dofadr[m.joint("ball_free").id]
        self.ball_geom = m.geom("ball_geom").id
        self.floor_geom = m.geom("floor").id
        root = m.body("link0").id
        self.robot_geom = np.array([m.body_rootid[m.geom_bodyid[g]] == root for g in range(m.ngeom)])
        self.hand_id = m.body("hand").id
        self.grasped = False
        self.log = None
        self.camera = None                       # vision.Vision, ticked on world time

    def reset(self, q0=Q_HOME, ball_x0=LANE_X0, t_phase=0.0):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:7] = q0
        self.d.qpos[7:9] = FINGER
        self.d.qpos[self.ball_q:self.ball_q + 7] = [ball_x0, LANE_Y, R_BALL, 1, 0, 0, 0]
        self.d.ctrl[:7] = q0
        self.d.ctrl[7] = GRIPPER_OPEN
        self.t_phase = t_phase                   # start phase of the speed profile
        self.grasped = False
        self._drive_ball()
        mujoco.mj_forward(self.m, self.d)
        self.log = {"self": 0, "ground": 0, "ball": 0}

    def _drive_ball(self):
        if self.grasped:
            return
        v = speed_profile(self.d.time + self.t_phase, self.mode)
        self.d.qvel[self.ball_v:self.ball_v + 3] = [v, 0.0, 0.0]
        self.d.qvel[self.ball_v + 3:self.ball_v + 6] = 0.0

    def robot_state(self):
        """Joint encoders: time, q, qd."""
        d = self.d
        return d.time, d.qpos[:7].copy(), d.qvel[:7].copy()

    def tcp(self):
        R = self.d.xmat[self.hand_id].reshape(3, 3)
        return self.d.xpos[self.hand_id] + R[:, 2] * TCP_OFF, R

    def _log_contacts(self):
        """Called after every 1 ms step: the counters are contact-steps, i.e. contact duration in ms."""
        if not self.robot_geom[self.d.contact.geom].any():    # nothing touches the robot (the usual case)
            return
        for c in self.d.contact[:self.d.ncon]:
            g1, g2 = c.geom1, c.geom2
            r1, r2 = self.robot_geom[g1], self.robot_geom[g2]
            if r1 and r2:
                self.log["self"] += 1
            elif (r1 or r2) and self.floor_geom in (g1, g2):
                self.log["ground"] += 1
            elif (r1 or r2) and self.ball_geom in (g1, g2):
                self.log["ball"] += 1

    def advance(self, cmd_from, cmd_to, gripper=None):
        """One control period: Hermite from cmd_from=(q, qd) to cmd_to=(q, qd) at 1 kHz."""
        if gripper is not None:
            self.d.ctrl[7] = gripper
        for k in range(N_SUB):
            q_d, qd_d = hermite(cmd_from[0], cmd_from[1], cmd_to[0], cmd_to[1], T_CTRL, (k + 1) * DT_PHYS)
            self.d.ctrl[:7] = servo_command(q_d, qd_d)
            self._drive_ball()
            mujoco.mj_step(self.m, self.d)
            self._log_contacts()
            if self.camera is not None:
                self.camera.tick(self.d)

    def release_ball(self):
        """Step 5.5: stop the velocity override once the ball is grasped."""
        self.grasped = True


# ================================================================ Phase 1
def propagate_target(p_ball, v_ball, H, dt=T_CTRL, delay=T_CTRL, a_ball=None):
    """Step 1.2: target position at horizon steps t = 0..H, r(t) = v (t dt + delay).
    a_ball given -> constant-acceleration ablation (Step 1.4). Height fixed at the ball radius."""
    tau = np.arange(H + 1) * dt + delay
    if a_ball is not None:
        av = a_ball[:2] @ v_ball[:2]
        if av < -0.9 * np.linalg.norm(a_ball[:2]) * np.linalg.norm(v_ball[:2]):   # decelerating to rest (vision.STOP_COS): stops at tau_stop
            tau = np.minimum(tau, -av / (a_ball[:2] @ a_ball[:2]))
    r = np.outer(tau, v_ball)
    if a_ball is not None:
        r += 0.5 * np.outer(tau ** 2, a_ball)
    p = p_ball + r
    p[:, 2] = R_BALL
    return p


def reference_velocity(v_ball, R_g, alpha_v=ALPHA_V):
    """Eq. 14: v_ref = v_ball + alpha_v N_z, with N_z the approach axis of the target."""
    return v_ball + alpha_v * R_g[:, 2]


# ================================================================ Phase 2
def grasp_orientation(v_ball):
    """TCP frame: x against the ball XY velocity, z down, y = closing axis (perpendicular to motion).
    x against the velocity keeps q7 inside its limits along the lane."""
    v_xy = np.array([v_ball[0], v_ball[1], 0.0])
    v_speed = np.linalg.norm(v_xy)
    tcp_x = -(v_xy / v_speed) if v_speed > 1e-3 else np.array([-1.0, 0.0, 0.0])
    tcp_z = np.array([0.0, 0.0, -1.0])
    tcp_y = np.cross(tcp_z, tcp_x)
    tcp_y /= np.linalg.norm(tcp_y)
    return np.column_stack([tcp_x, tcp_y, tcp_z])


def compute_grasp_pose(p_ball, v_ball, ball_radius=R_BALL):
    T = np.eye(4)
    T[:3, :3] = grasp_orientation(v_ball)
    T[:3, 3] = [p_ball[0], p_ball[1], ball_radius]
    return T


# ================================================================ batched forward kinematics
def _quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class PandaFK:
    """Forward kinematics for N configurations at once, built from the MuJoCo model (same numbers).
    Layout: R[b, k] = column k of body b's rotation, shape (N,3); p[b] = body origin, shape (N,3).
    Bodies: link1..link7, hand, left_finger, right_finger (fingers fixed at FINGER)."""

    ARM = ["link1", "link2", "link3", "link4", "link5", "link6", "link7"]

    def __init__(self, m=MODEL):
        self.pos = [m.body_pos[m.body(b).id].copy() for b in self.ARM]
        self.rot = [_quat2mat(m.body_quat[m.body(b).id]) for b in self.ARM]
        self.hand_pos = m.body_pos[m.body("hand").id].copy()
        self.hand_rot = _quat2mat(m.body_quat[m.body("hand").id])
        fl, fr = m.body("left_finger").id, m.body("right_finger").id
        Rl, Rr = _quat2mat(m.body_quat[fl]), _quat2mat(m.body_quat[fr])
        self.fing = [(m.body_pos[fl] + Rl @ [0, FINGER, 0], Rl),     # slide joints along local y
                     (m.body_pos[fr] + Rr @ [0, FINGER, 0], Rr)]
        self.body_ids = [m.body(b).id for b in self.ARM + ["hand", "left_finger", "right_finger"]]

    @staticmethod
    def _mul(cols, M):
        """cols = columns of a rotation (3 x (N,3)); returns the columns of (rotation @ M)."""
        return [cols[0] * M[0, k] + cols[1] * M[1, k] + cols[2] * M[2, k] for k in range(3)]

    @staticmethod
    def _apply(cols, v):
        return cols[0] * v[0] + cols[1] * v[1] + cols[2] * v[2]

    def __call__(self, q):
        """q (N,7) -> R (10,3,N,3), p (10,N,3)."""
        N = q.shape[0]
        c, s = np.cos(q), np.sin(q)
        R = np.empty((10, 3, N, 3))
        p = np.empty((10, N, 3))
        cols = [np.tile(e, (N, 1)) for e in np.eye(3)]
        pp = np.zeros((N, 3))
        for i in range(7):
            p[i] = pp + self._apply(cols, self.pos[i])
            A = self._mul(cols, self.rot[i])
            ci, si = c[:, i, None], s[:, i, None]
            cols = [A[0] * ci + A[1] * si, A[1] * ci - A[0] * si, A[2]]      # * Rz(q_i)
            R[i, 0], R[i, 1], R[i, 2] = cols
            pp = p[i]
        p[7] = pp + self._apply(cols, self.hand_pos)
        hand = self._mul(cols, self.hand_rot)
        R[7, 0], R[7, 1], R[7, 2] = hand
        for j, (fp, fR) in enumerate(self.fing):
            p[8 + j] = p[7] + self._apply(hand, fp)
            R[8 + j, 0], R[8 + j, 1], R[8 + j, 2] = self._mul(hand, fR)
        return R, p

    @staticmethod
    def tcp(R, p):
        """TCP position (N,3) and rotation columns R[7] (3,N,3)."""
        return p[7] + R[7, 2] * TCP_OFF, R[7]

    @staticmethod
    def tcp_velocity(R, p, qd):
        """J_v(q) qd = sum_i qd_i z_i x (p_tcp - p_i); joint i sits at the origin of link i, axis local z."""
        p_tcp = p[7] + R[7, 2] * TCP_OFF
        v = np.zeros_like(p_tcp)
        for i in range(7):
            v += qd[:, i, None] * np.cross(R[i, 2], p_tcp - p[i])
        return v

    @staticmethod
    def sphere_z(R, p, body, offset):
        """World z of sphere centres (N,S): c_z = p_z + (R o)_z, R o = sum_k o_k * column_k."""
        Rz = R[:, :, :, 2][body]                                  # (S,3,N) z-components of the columns
        return (p[body, :, 2] + np.einsum("skn,sk->sn", Rz, offset)).T


# ================================================================ Phase 3
Q7_GRID = np.linspace(Q_MIN[6], Q_MAX[6], 62)[1:-1]     # 60 points, open interval (solver rejects bounds)
LOCAL_OFFSETS = np.linspace(-0.1, 0.1, 21)               # fine search around current q7
SIG6_MIN = 0.05                                          # min singular value of J(joints 1-6)


class PostureSelector:
    def __init__(self, m=MODEL, beta=0.1, eps=0.05, gamma=0.0, cam=CAM):
        self.m, self.d = m, mujoco.MjData(m)
        self.hand_id = m.body("hand").id
        self.ball_geom = m.geom("ball_geom").id
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self.fk = PandaFK(m)                                            # batched FK for scoring candidates
        self.beta, self.eps = beta, eps
        self.gamma, self.cam = gamma, cam                               # visibility term: weight, camera position
        body, self.v_off, _, _, _ = collision_spheres(m)
        arm = np.isin(body, [m.body(b).id for b in PandaFK.ARM])        # links 1-7 only
        idx = {b: i for i, b in enumerate(self.fk.body_ids)}
        self.v_body, self.v_off, self.v_r = np.array([idx[b] for b in body[arm]]), self.v_off[arm], visibility_radii()[0][arm]
        self.q_star = None

    def reset(self):
        self.q_star = None

    @staticmethod
    def _valid(q):
        return (q is not None and np.all(np.isfinite(q)) and
                np.all(q >= Q_MIN) and np.all(q <= Q_MAX) and q[1] != 0.0)

    def _fk(self, q):
        self.d.qpos[:7] = q
        self.d.qpos[7:9] = FINGER
        mujoco.mj_kinematics(self.m, self.d)

    def _tcp_pose(self):
        R = self.d.xmat[self.hand_id].reshape(3, 3)
        return self.d.xpos[self.hand_id] + R[:, 2] * TCP_OFF, R

    def _tam(self, n):
        mujoco.mj_comPos(self.m, self.d)
        p_tcp, _ = self._tcp_pose()
        mujoco.mj_jac(self.m, self.d, self.jacp, self.jacr, p_tcp, self.hand_id)
        J6 = np.vstack([self.jacp[:, :6], self.jacr[:, :6]])           # q7 fixed: joints 1-6
        if np.linalg.eigvalsh(J6 @ J6.T)[0] < SIG6_MIN ** 2:            # near the IK fold
            return -np.inf
        J_v = self.jacp[:, :7]
        A = J_v @ J_v.T
        w = np.linalg.eigvalsh(A)                                       # ascending: w = sigma^2
        return np.sqrt(w[0] / w[2]) * np.sqrt(n @ A @ n)

    def _in_collision(self, q):
        self._fk(q)
        mujoco.mj_collision(self.m, self.d)
        for c in self.d.contact[:self.d.ncon]:
            if c.dist < 0 and self.ball_geom not in (c.geom1, c.geom2):
                return True
        return False

    def _score(self, q, q0, n):
        self._fk(q)
        return self._tam(n) - self.beta * np.max(np.abs(q - q0) / DQ_MAX)

    def tam(self, q, n):
        self._fk(q)
        return self._tam(n)

    def frame_error(self, T, q):
        self._fk(q)
        p, R = self._tcp_pose()
        dR = R.T @ T[:3, :3]
        ang = np.arccos(np.clip((np.trace(dR) - 1) / 2, -1.0, 1.0))
        return np.linalg.norm(p - T[:3, 3]), ang

    def _scores(self, Q, q0, n):
        """_score for many candidates at once (same value), from the batched FK: for revolute joint i with
        world axis z_i at p_i, J_v[:, i] = z_i x (p_tcp - p_i) and J_w[:, i] = z_i."""
        R, p = self.fk(Q)
        p_tcp, _ = self.fk.tcp(R, p)
        z = R[:7, 2]                                                                     # (7,N,3) joint axes
        J_v = np.cross(z, p_tcp[None] - p[:7]).transpose(1, 2, 0)                        # (N,3,7)
        J_w = z.transpose(1, 2, 0)
        J6 = np.concatenate([J_v[:, :, :6], J_w[:, :, :6]], axis=1)                      # q7 fixed: joints 1-6
        fold = np.linalg.eigvalsh(J6 @ J6.transpose(0, 2, 1))[:, 0] < SIG6_MIN ** 2      # near the IK fold
        A = J_v @ J_v.transpose(0, 2, 1)
        w = np.linalg.eigvalsh(A)                                                        # ascending: w = sigma^2
        tam = np.sqrt(np.maximum(w[:, 0], 0.0) / w[:, 2]) * np.sqrt(np.einsum("i,nij,j->n", n, A, n))
        score = np.where(fold, -np.inf, tam) - self.beta * np.max(np.abs(Q - q0) / DQ_MAX, axis=1)
        return score - self.gamma * self._vis(R, p) if self.gamma else score

    def _vis(self, R, p, m_vis=0.01):
        """Sum over the arm-link visibility spheres of the penetration into the camera -> top-of-ball segment."""
        c = p[self.v_body] + np.einsum("sk,skni->sni", self.v_off, R[self.v_body]) - self.cam     # (S,N,3), camera frame
        a = self.ball + [0.0, 0.0, R_BALL] - self.cam
        u = np.clip(c @ a / (a @ a), 0.0, 1.0)
        d = np.linalg.norm(c - u[..., None] * a, axis=2)
        return np.maximum(0.0, self.v_r[:, None] + R_BALL + m_vis - d).sum(axis=0)

    def _best(self, cands, q0, n):
        Q = np.array([q for q in cands if q is not None])
        if not len(Q):
            return None, -np.inf
        Q = Q[np.isfinite(Q).all(1) & (Q >= Q_MIN).all(1) & (Q <= Q_MAX).all(1) & (Q[:, 1] != 0.0)]  # _valid
        if not len(Q):
            return None, -np.inf
        s = self._scores(Q, q0, n)
        for i in np.argsort(-s):
            if s[i] > -np.inf and not self._in_collision(Q[i]):
                return Q[i], s[i]
        return None, -np.inf

    def _local(self, T, q_ref, q0, n):
        return self._best((fk.cc_ik(T, q7, q_ref) for q7 in q_ref[6] + LOCAL_OFFSETS), q0, n)

    def __call__(self, T, q0, n):
        self.ball = T[:3, 3]
        if self.q_star is None:                                          # first lock-on: all branches
            q, _ = self._best((q for q7 in Q7_GRID for q in fk.ik(T, q7, q0)), q0, n)
            if q is None:
                return None, False
            self.q_star, _ = self._local(T, q, q0, n)
            return self.q_star, True

        q_loc, s_loc = self._local(T, self.q_star, q0, n)                # fine, around current q7
        q_glb, s_glb = self._best((fk.cc_ik(T, q7, self.q_star) for q7 in Q7_GRID), q0, n)
        if q_loc is None and q_glb is None:
            self.reset()
            return self(T, q0, n)
        if q_loc is None or s_glb > s_loc + self.eps * abs(s_loc):       # hysteresis
            self.q_star = q_glb
        else:
            self.q_star = q_loc
        return self.q_star, True


# ================================================================ perception step (30 Hz)
class Target:
    """Everything the controller needs from Phases 1-3, refreshed at 30 Hz."""

    def __init__(self, m=MODEL, gamma=0.0):
        self.selector = PostureSelector(m, gamma=gamma)
        self.reset()

    def reset(self):
        self.selector.reset()
        self.p_ball = self.v_ball = self.a_ball = self.R_g = self.v_ref = self.q_star = None
        self.t_last = -np.inf

    def update(self, t, q_now, p_ball, v_ball, a_ball=None, force=False):
        if not force and t - self.t_last < T_SELECT - 1e-9:
            return False
        self.t_last = t
        self.p_ball, self.v_ball, self.a_ball = p_ball.copy(), v_ball.copy(), a_ball
        T_g = compute_grasp_pose(p_ball + v_ball * T_CTRL, v_ball)   # q* for the ball at t + T_CTRL (Eq. 5), the
        self.R_g = T_g[:3, :3]                                          # time of the first MPPI target
        self.v_ref = reference_velocity(v_ball, self.R_g)
        n = self.v_ref / np.linalg.norm(self.v_ref)
        q, ok = self.selector(T_g, q_now, n)
        if ok:
            self.q_star = q
        return ok

    def horizon(self, H, dt=T_CTRL, delay=T_CTRL):
        """Target positions over the horizon (H+1, 3); orientation R_g is constant."""
        return propagate_target(self.p_ball, self.v_ball, H, dt, delay, self.a_ball)
