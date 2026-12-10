import numpy as np
import core as C
from selfcol import SelfCollisionNet


# ================================================================ MPPI
class MPPI:
    # constants from tune_mppi.py (Optuna TPE, trial 139); before: K=300, H=25, lam=0.3, sigma=0.35, knots=5,
    # l2=0.5, l3=1, a1=1.0, a2=(10, 10, 5), w_qd=0.3
    def __init__(self, K=400, H=30, dt=C.T_CTRL, lam=0.655, sigma=0.482, knots=3,
                 l1=1.0, l2=0.7519, l3=0.5097, a1=0.3476, a2=(12.27, 16.53, 6.478),
                 w_qd=0.0704, w_env=1e4, w_self=1e4, w_lim=1e3, selfcol="selfcol_net.npz", self_every=2, seed=0, w_vis=0.0, m_vis=0.01, h_in=0.06, h_out=0.12, vis_tight=False,
                 vmc=False, vmc_gamma=3.0, zeta=1.0, d_s=0.05, d_i=0.30):
        self.K, self.H, self.dt = K, H, dt
        self.lam, self.sigma = lam, sigma
        self.l1, self.l2, self.l3 = l1, l2, l3
        self.a1, self.a2 = a1, np.asarray(a2, float)             # a2 per target-frame axis (x, y, approach z)
        self.w_qd, self.w_env, self.w_self, self.w_lim = w_qd, w_env, w_self, w_lim
        self.w_vis, self.m_vis, self.h_in, self.h_out = w_vis, m_vis, h_in, h_out   # line-of-sight cost (fast_mppi only)
        # Phase 3 (results/PREREGISTRATION_phase3.md): vmc = the VMC-like line-of-sight term in place of the gated one,
        # weight w_vis (alpha 0.1^gamma), exponent vmc_gamma, damper gain zeta, stopping and influence distances d_s, d_i
        self.vmc, self.vmc_gamma, self.zeta, self.d_s, self.d_i = vmc, vmc_gamma, zeta, d_s, d_i
        tk = np.linspace(0, H - 1, knots)
        self.interp = np.array([np.interp(np.arange(H), tk, e) for e in np.eye(knots)]).T   # (H, knots)
        self.knots = knots
        self.fk = C.PandaFK()
        body, offset, radius, ground, tip = C.collision_spheres()
        idx = {b: i for i, b in enumerate(self.fk.body_ids)}
        self.sph_body = np.array([idx[b] for b in body[ground]])
        self.sph_off = offset[ground]
        self.sph_r = radius[ground]
        self.sph_eps = np.where(tip[ground], C.EPS_ENV_TIP, C.EPS_ENV)
        self.vis_r = C.visibility_radii()[0][ground] if vis_tight else self.sph_r     # radii of the line-of-sight cost
        self.selfcol = SelfCollisionNet(selfcol) if selfcol else None    # None: no self-collision term
        self.self_every = self_every                             # check self-collision every n-th horizon step
        self.rng = np.random.default_rng(seed)
        self.U = np.zeros((H, 7))
        self.last = {}

    def reset(self):
        self.U[:] = 0.0

    def _rollout(self, q0, qd0, U):
        """U (K,H,7) -> clipped U, q (K,H,7), qd (K,H,7) for states 1..H."""
        K, H = U.shape[:2]
        q = np.empty((K, H, 7))
        qd = np.empty((K, H, 7))
        qc, qdc = np.broadcast_to(q0, (K, 7)), np.broadcast_to(qd0, (K, 7))
        dt = self.dt
        for t in range(H):
            lo = np.maximum(-C.DDQ_LIM, (-C.DQ_LIM - qdc) / dt)  # qdd limit and velocity limit, hard
            hi = np.minimum(C.DDQ_LIM, (C.DQ_LIM - qdc) / dt)
            u = np.clip(U[:, t], lo, hi)
            U[:, t] = u
            qc = qc + qdc * dt + 0.5 * u * dt * dt
            qdc = qdc + u * dt
            q[:, t], qd[:, t] = qc, qdc
        return U, q, qd

    def _cost(self, q, qd, p_tar, R_tar, v_ref, q_star):
        K, H = q.shape[:2]
        qf, qdf = q.reshape(-1, 7), qd.reshape(-1, 7)
        R, p = self.fk(qf)
        p_tcp, R_tcp = self.fk.tcp(R, p)
        # pose, Eq. 12: |a1 (I - Rb^T Ra)|_F + |a2 Rb^T (da - db)|
        # for rotations |I - M|_F^2 = 6 - 2 tr(M), tr(Rb^T Ra) = sum_k b_k . a_k (columns)
        tr = sum(R_tcp[k] @ R_tar[:, k] for k in range(3))
        f_rot = self.a1 * np.sqrt(np.maximum(0.0, 6.0 - 2.0 * tr))
        e = (p_tcp.reshape(K, H, 3) - p_tar[None]).reshape(-1, 3) @ R_tar
        f_pos = np.linalg.norm(e * self.a2, axis=1)
        # velocity matching, Eq. 15 (translational part)
        v_tcp = self.fk.tcp_velocity(R, p, qdf)
        f_vel = np.abs(v_tcp - v_ref).sum(axis=1)
        # posture preference (Step 4.3) and joint-velocity damping
        f_post = np.sum((qf - q_star) ** 2, axis=1)
        f_qd = np.sum(qdf ** 2, axis=1)
        # penalties: ground d = c_z - r (all spheres except link0/link1) and joint position limits; the
        # self-collision penalty (Eq. 17) is added below, on every self_every-th state of the horizon
        cz = self.fk.sphere_z(R, p, self.sph_body, self.sph_off)
        viol_env = np.maximum(0.0, self.sph_eps - (cz - self.sph_r)).sum(axis=1)
        viol_lim = (np.maximum(0.0, qf - C.Q_MAX) + np.maximum(0.0, C.Q_MIN - qf)).sum(axis=1)
        c = (self.l1 * (f_rot + f_pos) + self.l2 * f_vel + self.l3 * f_post + self.w_qd * f_qd
             + self.w_env * viol_env + self.w_lim * viol_lim).reshape(K, H)
        if self.selfcol is not None:
            sub = slice(0, H, self.self_every)                   # one batched forward pass (Step 4.17)
            d_hat = self.selfcol(q[:, sub].reshape(-1, 7)).reshape(K, -1)
            c[:, sub] += self.w_self * np.maximum(0.0, self.selfcol.eps_self - d_hat)
        return c.sum(axis=1)

    def solve(self, q0, qd0, p_tar, R_tar, v_ref, q_star):
        """One MPPI iteration from the committed state (q0, qd0) (Steps 4.5-4.10).
        p_tar (H+1,3) from Target.horizon (index 0 = start state), R_tar (3,3), v_ref (3,), q_star (7,).
        Returns the next committed state (q1, qd1)."""
        K, H = self.K, self.H
        noise = np.einsum("hk,nkj->nhj", self.interp, self.rng.normal(0.0, self.sigma, (K, self.knots, 7)))
        noise[0] = 0.0                                            # keep the warm-start sequence itself
        U, q, qd = self._rollout(q0, qd0, self.U[None] + noise)
        cost = self._cost(q, qd, p_tar[1:H + 1], R_tar, v_ref, q_star)
        w = np.exp(-(cost - cost.min()) / self.lam)
        w /= w.sum()
        self.U = np.einsum("k,kht->ht", w, U)
        u0 = self.U[0]
        q1 = q0 + qd0 * self.dt + 0.5 * u0 * self.dt ** 2
        qd1 = qd0 + u0 * self.dt
        self.U = np.vstack([self.U[1:], self.U[-1:]])            # shift for the warm start (Step 4.10)
        self.last = {"cost_min": cost.min(), "ess": 1.0 / np.sum(w ** 2)}
        return q1, qd1
