"""Overhead camera -> red-ball detection -> constant-velocity Kalman filter, for the panda_ball scene."""

import os
os.environ.setdefault("MUJOCO_GL", "glfw")
import time
import numpy as np
import mujoco
from core import TCP_OFF

CAM_H, FOVY = 3.0, 49.0                         # overhead camera height [m], vertical field of view [deg]
W = ROWS = 480
FPS = 30
JITTER_PX = 0.3                                 # pixel-centroid noise of a real camera
R_BALL = 0.03
MIN_AREA = 0.85                                 # min pixel count / expected area (from detection_grid.py: unoccluded min 0.883 - 0.03)
SIGMA = 1.8e-3                                 # KF measurement std [m]: plane RMS 0.62 mm per axis + 0.3 px jitter (1.69 mm)
Q_ACC = 1e-4                                    # KF white-noise acceleration intensity [m^2/s^3], from test_vision.py replay grid
V_STD = 0.02                                    # KF ready when its velocity std is below this [m/s]; 0.02 (vision/ uses 0.01): chosen in development (seeds 0-2: fewer failed grasps and unwanted contacts than 0.01)
LATENCY = 0.04                                  # capture -> estimate available [s]
DROP, BURST = 0.05, 3                           # long-run fraction of lost frames, mean loss-burst length [frames]
CALIB_T, CALIB_YAW, CALIB_SCALE = 1.5e-3, np.radians(0.2), 1e-3   # camera calibration error: std of translation per axis [m], yaw [rad], scale
A0_STD = 0.2                                    # CTRA initial acceleration std [m/s^2]
QA = 1e-4                                       # CTRAKF tangential-jerk intensity [m^2/s^5]
QW = 1e-3                                       # CTRAKF turn-acceleration intensity [rad^2/s^3]
W0_STD = 1.0                                    # CTRAKF initial turn-rate std [rad/s]
P_SW = 0.001                                    # IMM model-switch probability per update
STOP_COS = 0.9                                  # the ball comes to rest only if a points against v (within 26 deg)
ROI_PX = 24                                     # half-size of the detection window around the predicted pixel

F =(ROWS / 2) / np.tan(np.radians(FOVY) / 2)
CX, CY = (W - 1) / 2, (ROWS - 1) / 2


def back_project(u, v):
    """Pixel -> world xy on the plane z = R_BALL, camera at (0, 0, CAM_H) looking straight down."""
    return np.array([(u - CX) / F, -(v - CY) / F]) * (CAM_H - R_BALL)


def draw_calib(rng):
    """One random calibration error (tx, ty, yaw, s)."""
    return rng.normal(0, CALIB_T), rng.normal(0, CALIB_T), rng.normal(0, CALIB_YAW), rng.normal(0, CALIB_SCALE)


def project(xy):
    """World xy on the plane z = R_BALL -> pixel (inverse of back_project)."""
    return xy[0] / (CAM_H - R_BALL) * F + CX, -xy[1] / (CAM_H - R_BALL) * F + CY


def expected_area(u, v):
    a, b = (u - CX) / F, (v - CY) / F
    return np.pi * (F * R_BALL / (CAM_H - R_BALL)) ** 2 * np.sqrt(1 + a * a + b * b)


def accepted(n, u, v, min_area=MIN_AREA):
    return n >= min_area * expected_area(u, v)


def red_mask(img):
    r, g, b = (img[..., k].astype(np.int16) for k in range(3))
    return (r > g + 40) & (r > b + 40)


class Camera:
    def __init__(self, model, jitter=JITTER_PX):
        self.r = mujoco.Renderer(model, ROWS, W)
        self.jitter = jitter
        self.min_area = MIN_AREA
        self.window = False                     # last capture served by the window search

    def capture(self, data, center=None):
        """Render, find the red pixels (first in a window around center = (u, v) if given). Returns (uv or None, n, render ms)."""
        t0 = time.perf_counter()
        self.r.update_scene(data, camera="overhead")
        img = self.r.render()
        ms = 1e3 * (time.perf_counter() - t0)
        self.window = False
        if center is not None:
            uc, vc = (int(np.clip(round(c), 0, W - 1)) for c in center)
            u0, v0 = max(uc - ROI_PX, 0), max(vc - ROI_PX, 0)
            m = red_mask(img[v0:vc + ROI_PX + 1, u0:uc + ROI_PX + 1])
            if m.any() and not (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()):
                v, u = np.nonzero(m)
                self.window = True
                return ((u + u0).mean(), (v + v0).mean()), len(u), ms
        v, u = np.nonzero(red_mask(img))
        return ((u.mean(), v.mean()) if len(u) else None), len(u), ms


class CVKF:
    """Constant-velocity Kalman filter. x and y are independent and identical: state X (2, 2) = rows (position, velocity),
    columns (x, y), one shared 2x2 covariance P. White-noise acceleration."""

    def __init__(self, q=Q_ACC, sigma=SIGMA):
        self.q, self.sigma = q, sigma
        self.ready, self.init, self.first = False, False, None

    def update(self, t, xy):
        if xy is None:
            return
        R = self.sigma ** 2
        if not self.init:
            if self.first is None:
                self.first = (t, xy)
                return
            t1, z1 = self.first
            dt = t - t1
            self.X = np.array([xy, (xy - z1) / dt])
            self.P = np.array([[R, R / dt], [R / dt, 2 * R / dt ** 2]])
            self.t, self.init = t, True
            return
        dt = t - self.t
        F = np.array([[1, dt], [0, 1]])
        X, P = F @ self.X, F @ self.P @ F.T + self.q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        K = P[:, 0] / (P[0, 0] + R)
        self.X = X + np.outer(K, xy - X[0])
        self.P = P - np.outer(K, P[0])
        self.t = t
        self.ready = self.ready or np.sqrt(self.P[1, 1]) < V_STD

    def forecast(self, t):
        return np.r_[self.X[0] + (t - self.t) * self.X[1], self.X[1]]

    def pos_std(self):
        return np.sqrt(self.P[0, 0])


def ctra_step(x, dt, stop=False):
    """CTRA state (px, py, s, th, a, w): speed s along heading th, tangential accel a, turn rate w. stop: the ball rests at s = 0."""
    px, py, s, th, a, w = x
    if stop and s * a < 0 and abs(a * dt) > abs(s):
        dt = -s / a
    h = dt / 8
    for _ in range(8):                          # RK2 substeps
        sm, thm = s + 0.5 * a * h, th + 0.5 * w * h
        px += sm * np.cos(thm) * h
        py += sm * np.sin(thm) * h
        s += a * h
        th += w * h
    return np.array([px, py, s, th, a, w])


class CTRAKF:
    """Constant turn rate and acceleration EKF, state (px, py, s, th, a, w). White-noise tangential jerk and turn acceleration."""

    def __init__(self, sigma=SIGMA):
        self.sigma = sigma
        self.ready, self.init, self.first = False, False, None

    def update(self, t, xy):
        if xy is None:
            return
        R = self.sigma ** 2
        if not self.init:
            if self.first is None:
                self.first = (t, xy)
                return
            t1, z1 = self.first
            dt = t - t1
            v = (xy - z1) / dt
            sv = np.sqrt(2 * R) / dt
            self.X = np.array([xy[0], xy[1], np.linalg.norm(v), np.arctan2(v[1], v[0]), 0.0, 0.0])
            self.P = np.diag([R, R, sv ** 2, (sv / max(np.linalg.norm(v), sv)) ** 2, A0_STD ** 2, W0_STD ** 2])
            self.t, self.init = t, True
            return
        dt = t - self.t
        Xp = ctra_step(self.X, dt)
        J = np.zeros((6, 6))
        for j in range(6):
            d = np.zeros(6)
            d[j] = 1e-6
            J[:, j] = (ctra_step(self.X + d, dt) - Xp) / 1e-6
        Q = np.zeros((6, 6))
        Q[4, 4], Q[5, 5] = QA * dt, QW * dt
        Q[2, 2], Q[2, 4], Q[4, 2] = QA * dt ** 3 / 3, QA * dt ** 2 / 2, QA * dt ** 2 / 2
        Q[3, 3], Q[3, 5], Q[5, 3] = QW * dt ** 3 / 3, QW * dt ** 2 / 2, QW * dt ** 2 / 2
        P = J @ self.P @ J.T + Q
        K = P[:, :2] @ np.linalg.inv(P[:2, :2] + R * np.eye(2))
        self.X = Xp + K @ (xy - Xp[:2])
        self.P = P - K @ P[:2]
        self.t = t
        self.ready = self.ready or np.sqrt(self.P[2, 2]) < V_STD

    def forecast(self, t):
        """[p, v, a] at t; the ball stops (v = a = 0) once decelerating to rest."""
        tau = t - self.t
        px, py, s, th, a, w = ctra_step(self.X, tau, True)
        if self.X[2] * self.X[4] < 0 and abs(self.X[4] * tau) > abs(self.X[2]):
            return np.r_[px, py, 0.0, 0.0, 0.0, 0.0]
        c, sn = np.cos(th), np.sin(th)
        return np.r_[px, py, s * c, s * sn, a * c - s * w * sn, a * sn + s * w * c]

    def pos_std(self):
        return np.sqrt(self.P[0, 0])


class IMMKF:
    """IMM of a constant-velocity model (a = w = 0, white acceleration) and a CTRA model, both on the CTRA state."""

    def __init__(self, sigma=SIGMA):
        self.sigma = sigma
        self.ready, self.init, self.first = False, False, None
        self.PI = np.array([[1 - P_SW, P_SW], [P_SW, 1 - P_SW]])

    def update(self, t, xy):
        if xy is None:
            return
        R = self.sigma ** 2
        if not self.init:
            if self.first is None:
                self.first = (t, xy)
                return
            t1, z1 = self.first
            dt = t - t1
            v = (xy - z1) / dt
            sv = np.sqrt(2 * R) / dt
            X = np.array([xy[0], xy[1], np.linalg.norm(v), np.arctan2(v[1], v[0]), 0.0, 0.0])
            P = np.diag([R, R, sv ** 2, (sv / max(np.linalg.norm(v), sv)) ** 2, A0_STD ** 2, W0_STD ** 2])
            P0 = P.copy()
            P0[4:, :] = P0[:, 4:] = 0
            self.X, self.P, self.mu = [X.copy(), X], [P0, P], np.array([0.5, 0.5])
            self.t, self.init = t, True
            return
        dt = t - self.t
        c = self.PI.T @ self.mu
        L = np.zeros(2)
        Xn, Pn = [], []
        for j in range(2):
            w = self.PI[:, j] * self.mu / c[j]
            dth = np.array([(Xi[3] - self.X[j][3] + np.pi) % (2 * np.pi) - np.pi for Xi in self.X])
            X0 = sum(w[i] * self.X[i] for i in range(2))
            X0[3] = self.X[j][3] + w @ dth
            P0 = np.zeros((6, 6))
            for i in range(2):
                d = self.X[i] - X0
                d[3] = (d[3] + np.pi) % (2 * np.pi) - np.pi
                P0 += w[i] * (self.P[i] + np.outer(d, d))
            if j == 0:
                X0[4:] = 0
                P0[4:, :] = P0[:, 4:] = 0
            Xp = ctra_step(X0, dt)
            J = np.zeros((6, 6))
            for k in range(6):
                d = np.zeros(6)
                d[k] = 1e-6
                J[:, k] = (ctra_step(X0 + d, dt) - Xp) / 1e-6
            Q = np.zeros((6, 6))
            if j == 0:
                Q[2, 2], Q[3, 3] = Q_ACC * dt, Q_ACC * dt / max(abs(Xp[2]), 0.05) ** 2
            else:
                Q[4, 4], Q[5, 5] = QA * dt, QW * dt
                Q[2, 2], Q[2, 4], Q[4, 2] = QA * dt ** 3 / 3, QA * dt ** 2 / 2, QA * dt ** 2 / 2
                Q[3, 3], Q[3, 5], Q[5, 3] = QW * dt ** 3 / 3, QW * dt ** 2 / 2, QW * dt ** 2 / 2
            P = J @ P0 @ J.T + Q
            S = P[:2, :2] + R * np.eye(2)
            nu = xy - Xp[:2]
            K = P[:, :2] @ np.linalg.inv(S)
            L[j] = -0.5 * nu @ np.linalg.solve(S, nu) - np.log(2 * np.pi * np.sqrt(np.linalg.det(S)))   # log-likelihood
            Xn.append(Xp + K @ nu)
            Pn.append(P - K @ P[:2])
        self.X, self.P, self.t = Xn, Pn, t
        w = np.exp(L - L.max()) * c                         # in log space: no 0/0 when both likelihoods underflow
        self.mu = w / w.sum()
        self.ready = self.ready or sum(self.mu[j] * self.P[j][2, 2] for j in range(2)) < V_STD ** 2

    def forecast(self, t):
        """Mixture of the two models' [p, v, a] at t (CTRAKF.forecast each)."""
        tau = t - self.t
        out = np.zeros(6)
        for j in range(2):
            X = self.X[j]
            px, py, s, th, a, w = ctra_step(X, tau, True)
            if X[2] * X[4] < 0 and abs(X[4] * tau) > abs(X[2]):
                f = np.r_[px, py, 0.0, 0.0, 0.0, 0.0]
            else:
                c, sn = np.cos(th), np.sin(th)
                f = np.r_[px, py, s * c, s * sn, a * c - s * w * sn, a * sn + s * w * c]
            out += self.mu[j] * f
        return out

    def pos_std(self):
        return np.sqrt(sum(self.mu[j] * self.P[j][0, 0] for j in range(2)))


class Vision:
    """Camera link + filter: Gilbert burst loss, latency, window search. model=None replays recorded frames (no renderer)."""

    def __init__(self, model=None, seed=0, jitter=JITTER_PX, latency=LATENCY, drop=DROP, burst=BURST, q=Q_ACC,
                 sigma=SIGMA, min_area=MIN_AREA, calib=None, kf="cv", xray=None, kf2=None):
        self.model = model
        self.xray = xray                        # see-through camera, blind once the TCP is below this height above the ball [m]
        if xray is not None:
            self.ball_q, self.hand = model.jnt_qposadr[model.joint("ball_free").id], model.body("hand").id
        self.cam = None if model is None else Camera(model, jitter)
        make = {"cv": lambda: CVKF(q, sigma), "ctra": lambda: CTRAKF(sigma=sigma), "imm": lambda: IMMKF(sigma=sigma)}
        self.kf = make[kf]()
        self.kf2 = make[kf2]() if kf2 else None   # second filter on the same frames (run_grasp.TARGET "imm" with a CV filter)
        self.calib = calib
        self.rng = np.random.default_rng(seed)
        self.jitter, self.latency, self.min_area = jitter, latency, min_area
        self.r = 1 / burst                      # P(leave a loss burst)
        self.p = drop * self.r / (1 - drop)     # P(enter one)
        self.lost, self.queue, self.t_next, self.uv = False, [], 0.0, None
        self.last = None
        self.scratch = None if model is None else mujoco.MjData(model)   # renders here: the sim's MjData is never touched

    def frame(self, t, uv, n):
        """One captured frame: noise-free centroid uv (or None), pixel count n."""
        self.lost = self.rng.random() < (1 - self.r if self.lost else self.p)
        xy, A0 = None, np.nan
        if not self.lost and n > 0:
            u, v = uv[0] + self.rng.normal(0, self.jitter), uv[1] + self.rng.normal(0, self.jitter)
            A0 = expected_area(u, v)
            if accepted(n, u, v, self.min_area):
                xy, self.uv = back_project(u, v), (u, v)
                if self.calib is not None:
                    tx, ty, yaw, s = self.calib
                    xy = (1 + s) * np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ xy + (tx, ty)
        if not self.lost:
            self.queue.append((t + self.latency, t, xy))
        self.last = dict(t=t, n=n, A0=A0, xy=xy, lost=self.lost, accepted=xy is not None)

    def deliver(self, now):
        while self.queue and self.queue[0][0] <= now:
            _, t, xy = self.queue.pop(0)
            self.kf.update(t, xy)
            if self.kf2 is not None:
                self.kf2.update(t, xy)

    def tick(self, data):
        """Once per physics step."""
        self.deliver(data.time)
        if data.time >= self.t_next:
            self.t_next += 1 / FPS
            self.scratch.qpos[:] = data.qpos
            mujoco.mj_kinematics(self.model, self.scratch)
            mujoco.mj_camlight(self.model, self.scratch)
            if self.xray is None:
                center = project(self.kf.forecast(data.time)[:2]) if self.kf.ready else self.uv
                uv, n, ms = self.cam.capture(self.scratch, center)
            else:                               # true ball pixel, full area; nothing once the TCP is low (blind-time sweep)
                b = self.scratch.qpos[self.ball_q:self.ball_q + 3]
                z_tcp = self.scratch.xpos[self.hand][2] + self.scratch.xmat[self.hand][8] * TCP_OFF
                uv, ms = project(b[:2]), 0.0
                n = expected_area(*uv) if z_tcp - b[2] > self.xray else 0
            self.frame(data.time, uv, n)
            self.last.update(ms=ms, window=self.cam.window)
            self.deliver(data.time)

    def estimate(self, t):
        return self.kf.forecast(t) if self.kf.ready else None

    def estimate2(self, t):
        return self.kf2.forecast(t) if self.kf2.ready else None


class Oracle:
    """The true ball state (position, velocity, acceleration) instead of the camera: perception upper bound."""
    last = None

    def __init__(self, sim):
        self.sim = sim

    def tick(self, data):
        pass

    def deliver(self, now):
        pass

    def estimate(self, t):
        s = self.sim
        p, v = s.d.qpos[s.ball_q:s.ball_q + 2].copy(), s.d.qvel[s.ball_v:s.ball_v + 2].copy()
        if s.ball and s.ball[0] == "circle":                    # centripetal
            a = -s.ball[3] ** 2 * (p - np.array(s.ball[1:3]))
        elif s.ball and np.linalg.norm(v) > 1e-3:               # rolling friction, a = 5/7 mu_r g
            a = -5 / 7 * s.ball[1] * 9.81 * v / np.linalg.norm(v)
        else:
            a = np.zeros(2)
        return np.r_[p, v, a]
