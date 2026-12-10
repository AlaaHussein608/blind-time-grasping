"""MPPI of mppi.py with the rollout and the cost compiled by numba, parallel over the K samples; the
self-collision network stays in numpy. Same parameters, noise and update as mppi.MPPI: same commands (largest
difference 1.9e-14 on the ThinkPad P50), solve p99 8.2 ms instead of 23.9 ms (4 threads).

Uses 4 CPU threads. More (the default, 8 with hyper-threading on 4 cores) makes numpy's BLAS and numba
compete: p99 54 ms. Set here before numpy loads, so import this module before numpy:

  from fast_mppi import MPPI
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "4"                                          # always 4 threads

import numpy as np
import numba as nb
import core as C
import mppi


@nb.njit(parallel=True, cache=True)
def rollout_cost(q0, qd0, U, dt, ddq, dq, qmin, qmax, pos, rot, hpos, hrot, fpos, frot, tcp_off,
                 sb, so, sr, se, p_tar, R_tar, v_ref, q_star, a1, a2, l1, l2, l3, w_qd, w_env, w_lim, Q, cam, w_vis, m_vis, h_in, h_out, r_ball, vr,
                 vmc, vmc_gamma, zeta, d_s, d_i, gap0):
    """mppi.MPPI._rollout + _cost without the self-collision term. U (K,H,7) is clipped in place, Q (K,H,7)
    receives the rollout states; returns the cost of every state (K,H). vmc: the VMC-like line-of-sight term
    (results/PREREGISTRATION_phase3.md) in place of the gated one; gap0: the sphere gaps at the current configuration."""
    K, H = U.shape[0], U.shape[1]
    c = np.empty((K, H))
    for k in nb.prange(K):
        q = q0.copy()
        qd = qd0.copy()
        gap_prev = gap0.copy()
        R = np.empty((10, 3, 3))
        p = np.empty((10, 3))
        A = np.empty((3, 3))
        pt = np.empty(3)
        for t in range(H):
            # rollout, hard qdd and qd limits (Eqs. 7-9)
            for j in range(7):
                lo = max(-ddq[j], (-dq[j] - qd[j]) / dt)
                hi = min(ddq[j], (dq[j] - qd[j]) / dt)
                u = min(max(U[k, t, j], lo), hi)
                U[k, t, j] = u
                q[j] = q[j] + qd[j] * dt + 0.5 * u * dt * dt
                qd[j] = qd[j] + u * dt
                Q[k, t, j] = q[j]
            # forward kinematics (PandaFK): R[b] rotation of body b, p[b] its origin
            Rp = np.eye(3)
            pp = np.zeros(3)
            for i in range(7):
                for r in range(3):
                    p[i, r] = pp[r] + Rp[r, 0] * pos[i, 0] + Rp[r, 1] * pos[i, 1] + Rp[r, 2] * pos[i, 2]
                    for m in range(3):
                        A[r, m] = Rp[r, 0] * rot[i, 0, m] + Rp[r, 1] * rot[i, 1, m] + Rp[r, 2] * rot[i, 2, m]
                ci, si = np.cos(q[i]), np.sin(q[i])
                for r in range(3):
                    R[i, r, 0] = A[r, 0] * ci + A[r, 1] * si
                    R[i, r, 1] = A[r, 1] * ci - A[r, 0] * si
                    R[i, r, 2] = A[r, 2]
                Rp = R[i]
                pp = p[i]
            for r in range(3):
                p[7, r] = pp[r] + Rp[r, 0] * hpos[0] + Rp[r, 1] * hpos[1] + Rp[r, 2] * hpos[2]
                for m in range(3):
                    R[7, r, m] = Rp[r, 0] * hrot[0, m] + Rp[r, 1] * hrot[1, m] + Rp[r, 2] * hrot[2, m]
            for f in range(2):
                for r in range(3):
                    p[8 + f, r] = p[7, r] + R[7, r, 0] * fpos[f, 0] + R[7, r, 1] * fpos[f, 1] + R[7, r, 2] * fpos[f, 2]
                    for m in range(3):
                        R[8 + f, r, m] = R[7, r, 0] * frot[f, 0, m] + R[7, r, 1] * frot[f, 1, m] + R[7, r, 2] * frot[f, 2, m]
            # pose, Eq. 12
            tr = 0.0
            for m in range(3):
                for r in range(3):
                    tr += R[7, r, m] * R_tar[r, m]
            f_rot = a1 * np.sqrt(max(0.0, 6.0 - 2.0 * tr))
            for r in range(3):
                pt[r] = p[7, r] + R[7, r, 2] * tcp_off
            fp = 0.0
            for m in range(3):
                e = 0.0
                for r in range(3):
                    e += (pt[r] - p_tar[t, r]) * R_tar[r, m]
                fp += (e * a2[m]) ** 2
            f_pos = np.sqrt(fp)
            # velocity matching, Eq. 15: J_v qd = sum_i qd_i z_i x (p_tcp - p_i)
            v0 = v1 = v2 = 0.0
            for i in range(7):
                zx, zy, zz = R[i, 0, 2], R[i, 1, 2], R[i, 2, 2]
                dx, dy, dz = pt[0] - p[i, 0], pt[1] - p[i, 1], pt[2] - p[i, 2]
                v0 += qd[i] * (zy * dz - zz * dy)
                v1 += qd[i] * (zz * dx - zx * dz)
                v2 += qd[i] * (zx * dy - zy * dx)
            f_vel = abs(v0 - v_ref[0]) + abs(v1 - v_ref[1]) + abs(v2 - v_ref[2])
            # posture, damping, joint limits
            f_post = 0.0
            f_qd = 0.0
            lim = 0.0
            for j in range(7):
                f_post += (q[j] - q_star[j]) ** 2
                f_qd += qd[j] ** 2
                lim += max(0.0, q[j] - qmax[j]) + max(0.0, qmin[j] - q[j])
            # ground, d = c_z - r
            env = 0.0
            for s in range(sb.shape[0]):
                b = sb[s]
                cz = p[b, 2] + R[b, 2, 0] * so[s, 0] + R[b, 2, 1] * so[s, 1] + R[b, 2, 2] * so[s, 2]
                env += max(0.0, se[s] - (cz - sr[s]))
            c[k, t] = (l1 * (f_rot + f_pos) + l2 * f_vel + l3 * f_post + w_qd * f_qd
                       + w_env * env + w_lim * lim)
            if w_vis > 0.0 and not vmc:                           # line of sight cam -> top of the ball, gated by the TCP height
                g = min(max((pt[2] - p_tar[t, 2] - h_in) / (h_out - h_in), 0.0), 1.0)
                ax, ay, az = p_tar[t, 0] - cam[0], p_tar[t, 1] - cam[1], p_tar[t, 2] + r_ball - cam[2]
                aa = ax * ax + ay * ay + az * az
                vis = 0.0
                for s in range(sb.shape[0]):
                    b = sb[s]
                    sx = p[b, 0] + R[b, 0, 0] * so[s, 0] + R[b, 0, 1] * so[s, 1] + R[b, 0, 2] * so[s, 2] - cam[0]
                    sy = p[b, 1] + R[b, 1, 0] * so[s, 0] + R[b, 1, 1] * so[s, 1] + R[b, 1, 2] * so[s, 2] - cam[1]
                    sz = p[b, 2] + R[b, 2, 0] * so[s, 0] + R[b, 2, 1] * so[s, 1] + R[b, 2, 2] * so[s, 2] - cam[2]
                    u = min(max((sx * ax + sy * ay + sz * az) / aa, 0.0), 1.0)
                    d = np.sqrt((sx - u * ax) ** 2 + (sy - u * ay) ** 2 + (sz - u * az) ** 2)
                    vis += max(0.0, vr[s] + r_ball + m_vis - d)
                c[k, t] += w_vis * g * vis
            if w_vis > 0.0 and vmc:                               # VMC-like term (He et al. 2022, eqs. 7-12 and 17)
                ax, ay, az = p_tar[t, 0] - cam[0], p_tar[t, 1] - cam[1], p_tar[t, 2] + r_ball - cam[2]
                aa = ax * ax + ay * ay + az * az
                eps = 0.0                                         # smallest slack meeting the damper of every sphere
                for s in range(sb.shape[0]):
                    b = sb[s]
                    sx = p[b, 0] + R[b, 0, 0] * so[s, 0] + R[b, 0, 1] * so[s, 1] + R[b, 0, 2] * so[s, 2] - cam[0]
                    sy = p[b, 1] + R[b, 1, 0] * so[s, 0] + R[b, 1, 1] * so[s, 1] + R[b, 1, 2] * so[s, 2] - cam[1]
                    sz = p[b, 2] + R[b, 2, 0] * so[s, 0] + R[b, 2, 1] * so[s, 1] + R[b, 2, 2] * so[s, 2] - cam[2]
                    u = min(max((sx * ax + sy * ay + sz * az) / aa, 0.0), 1.0)
                    gap = np.sqrt((sx - u * ax) ** 2 + (sy - u * ay) ** 2 + (sz - u * az) ** 2) - vr[s]   # eq. 7
                    if gap < d_i:                                 # approach speed (eq. 8) above the damper bound (11, 12)
                        eps = max(eps, (gap_prev[s] - gap) / dt - zeta * (gap - d_s) / (d_i - d_s))
                    gap_prev[s] = gap
                ex, ey, ez = pt[0] - p_tar[t, 0], pt[1] - p_tar[t, 1], pt[2] - p_tar[t, 2]
                lam = w_vis * (np.sqrt(ex * ex + ey * ey + ez * ez) / 0.1) ** vmc_gamma   # eq. 17, w_vis = alpha 0.1^gamma
                c[k, t] += 0.5 * lam * eps * eps                  # the slack term of eq. 4a
    return c


class MPPI(mppi.MPPI):
    """mppi.MPPI (same constructor and parameters) with solve() on the compiled kernel."""

    def __init__(self, **kw):
        super().__init__(**kw)
        f = self.fk
        self._kin = (np.array(f.pos), np.array(f.rot), f.hand_pos, f.hand_rot,
                     np.array([fp for fp, _ in f.fing]), np.array([fR for _, fR in f.fing]), C.TCP_OFF)
        self._sph = (self.sph_body.astype(np.int64), self.sph_off, self.sph_r, self.sph_eps)
        z = np.zeros(7)                                           # compile now, not in the first control step
        self.cam = np.array(C.MODEL.cam_pos[C.MODEL.camera("overhead").id])   # world position (camera on the world body)
        self._costs(z, z, np.zeros((1, self.H, 7)), np.zeros((self.H, 3)), np.eye(3), np.zeros(3), z)

    def _costs(self, q0, qd0, U, p_tar, R_tar, v_ref, q_star, gap0=None):
        """Kernel call with fixed argument types (one compiled version). Returns costs (K,H), states (K,H,7).
        gap0: the sphere gaps of the VMC-like term at the current configuration (None: the term is off)."""
        a = lambda x: np.ascontiguousarray(x, dtype=np.float64)
        Q = np.empty(U.shape)
        c = rollout_cost(a(q0), a(qd0), U, float(self.dt), C.DDQ_LIM, C.DQ_LIM, C.Q_MIN, C.Q_MAX,
                         *self._kin, *self._sph, a(p_tar), a(R_tar), a(v_ref), a(q_star), float(self.a1),
                         a(self.a2), float(self.l1), float(self.l2), float(self.l3), float(self.w_qd),
                         float(self.w_env), float(self.w_lim), Q, self.cam, float(self.w_vis), float(self.m_vis),
                         float(self.h_in), float(self.h_out), C.R_BALL, a(self.vis_r),
                         bool(self.vmc), float(self.vmc_gamma), float(self.zeta), float(self.d_s), float(self.d_i),
                         a(np.zeros(len(self.vis_r)) if gap0 is None else gap0))
        return c, Q

    def _gap0(self, q0, p_ball):
        """Gaps of the spheres to the line of sight (camera -> top of the ball at p_ball) at configuration q0: the
        step before the rollout's first, for the approach speed of the VMC-like term."""
        R, p = self.fk(np.asarray(q0, float)[None])
        cen = p[self.sph_body, 0] + np.einsum("skj,sk->sj", R[self.sph_body, :, 0], self.sph_off)
        a = np.array([p_ball[0], p_ball[1], p_ball[2] + C.R_BALL]) - self.cam
        s = cen - self.cam
        u = np.clip(s @ a / (a @ a), 0.0, 1.0)
        return np.linalg.norm(s - u[:, None] * a, axis=1) - self.vis_r

    def solve(self, q0, qd0, p_tar, R_tar, v_ref, q_star):
        if q_star is None:
            raise ValueError("q_star is None: no posture for the target (ball out of reach?)")
        K, H = self.K, self.H
        noise = np.einsum("hk,nkj->nhj", self.interp, self.rng.normal(0.0, self.sigma, (K, self.knots, 7)))
        noise[0] = 0.0                                            # keep the warm-start sequence itself
        U = self.U[None] + noise
        gap0 = self._gap0(q0, p_tar[0]) if self.vmc and self.w_vis > 0.0 else None
        c, Q = self._costs(q0, qd0, U, p_tar[1:H + 1], R_tar, v_ref, q_star, gap0)
        if self.selfcol is not None:
            sub = slice(0, H, self.self_every)
            d_hat = self.selfcol(Q[:, sub].reshape(-1, 7)).reshape(K, -1)
            c[:, sub] += self.w_self * np.maximum(0.0, self.selfcol.eps_self - d_hat)
        cost = c.sum(axis=1)
        w = np.exp(-(cost - cost.min()) / self.lam)
        w /= w.sum()
        self.U = np.einsum("k,kht->ht", w, U)
        u0 = self.U[0]
        q1 = q0 + qd0 * self.dt + 0.5 * u0 * self.dt ** 2
        qd1 = qd0 + u0 * self.dt
        self.U = np.vstack([self.U[1:], self.U[-1:]])            # shift for the warm start (Step 4.10)
        self.last = {"cost_min": cost.min(), "ess": 1.0 / np.sum(w ** 2)}
        return q1, qd1
