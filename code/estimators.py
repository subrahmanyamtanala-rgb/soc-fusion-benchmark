"""State estimators: Coulomb counting, 1RC-ECM EKF, Kalman fusion and the proposed
conformal-weighted, Huber-robust, bias-augmented moving horizon estimator (CP-MHE).

Sign convention: current I > 0 charges the cell.  SoC in [0, 1], capacity Q in Ah, dt in s.
"""
import os
import numpy as np
from numba import njit
from scipy.interpolate import BSpline

Q_AH = float(os.environ.get('SOC_QAH', '2.9'))   # rated capacity; 3.0 for the LG HG2 cell
DT = 1.0
G = DT / (3600.0 * Q_AH)

# ----------------------------------------------------------------------------- OCV basis
_K = 3
_inner = np.linspace(-0.05, 1.05, 9)
_KNOTS = np.r_[[_inner[0]] * _K, _inner, [_inner[-1]] * _K]
_NB = len(_KNOTS) - _K - 1
S_GRID = np.linspace(-0.05, 1.05, 2201)


def ocv_basis(s, deriv=0):
    s = np.clip(np.atleast_1d(s), -0.0499, 1.0499)
    B = np.empty((len(s), _NB))
    for j in range(_NB):
        c = np.zeros(_NB)
        c[j] = 1
        sp = BSpline(_KNOTS, c, _K, extrapolate=False)
        B[:, j] = sp.derivative(deriv)(s) if deriv else sp(s)
    return np.nan_to_num(B)


B_GRID = ocv_basis(S_GRID)
DB_GRID = ocv_basis(S_GRID, 1)


@njit(cache=True)
def _filt(I, a):
    v = np.zeros_like(I)
    for k in range(1, len(I)):
        v[k] = a * v[k - 1] + (1 - a) * I[k - 1]
    return v


def identify_ecm(recs, taus=(10, 20, 40, 80, 160, 320), mask=None):
    """Least-squares 1RC ECM on one set of recordings with known SoC:
    V = OCV(s) + R0 I + R1 * lowpass_tau(I)   (OCV as a cubic B-spline in s)."""
    best = None
    for tau in taus:
        a = np.exp(-DT / tau)
        A, y = [], []
        for r in recs:
            st = slice(None, None, 2) if mask is None else np.where(mask[r['id']])[0][::2]
            A.append(np.column_stack([ocv_basis(r['soc'][st]), r['I'][st], _filt(r['I'], a)[st]]))
            y.append(r['V'][st])
        A, y = np.vstack(A), np.concatenate(y)
        th, *_ = np.linalg.lstsq(A, y, rcond=None)
        rmse = np.sqrt(np.mean((A @ th - y) ** 2))
        if best is None or rmse < best['rmse']:
            best = dict(tau=float(tau), c=th[:_NB], R0=th[_NB], R1=th[_NB + 1], rmse=rmse,
                        Tm=float(np.mean(np.concatenate([r['T'] for r in recs]))))
    return best


class ECMTable:
    """ECM parameters interpolated linearly in measured cell temperature."""

    def __init__(self, params):
        p = sorted(params, key=lambda d: d['Tm'])
        self.T = np.array([d['Tm'] for d in p])
        self.c = np.array([d['c'] for d in p])
        self.R0 = np.array([d['R0'] for d in p])
        self.R1 = np.array([d['R1'] for d in p])
        self.tau = np.array([d['tau'] for d in p], float)

    def series(self, T):
        T = np.clip(T, self.T[0], self.T[-1])
        i = np.clip(np.searchsorted(self.T, T) - 1, 0, len(self.T) - 2)
        w = ((T - self.T[i]) / (self.T[i + 1] - self.T[i]))
        lerp = lambda x: (1 - w)[:, None] * x[i] + w[:, None] * x[i + 1] if x.ndim == 2 \
            else (1 - w) * x[i] + w * x[i + 1]
        return lerp(self.c), lerp(self.R0), lerp(self.R1), lerp(self.tau)


# ----------------------------------------------------------------------------- estimators
def coulomb(I, s0):
    return s0 + np.cumsum(np.r_[0, I[:-1]]) * G


@njit(cache=True)
def _ekf(V, I, C, R0, R1, TAU, Bg, dBg, s0, q_s, q_v, r_v, p0s, p0v):
    n = len(V)
    s, v1 = s0, 0.0
    P = np.array([[p0s, 0.0], [0.0, p0v]])
    out = np.empty(n)
    ng = Bg.shape[0]
    for k in range(n):
        if k > 0:
            a = np.exp(-1.0 / TAU[k - 1])
            s = s + G * I[k - 1]
            v1 = a * v1 + R1[k - 1] * (1 - a) * I[k - 1]
            P[0, 0] += q_s
            P[0, 1] *= a
            P[1, 0] *= a
            P[1, 1] = a * a * P[1, 1] + q_v
        j = int(round((min(max(s, -0.05), 1.05) + 0.05) / 1.1 * (ng - 1)))
        ocv = 0.0
        docv = 0.0
        for m in range(Bg.shape[1]):
            ocv += Bg[j, m] * C[k, m]
            docv += dBg[j, m] * C[k, m]
        h = ocv + R0[k] * I[k] + v1
        H0, H1 = docv, 1.0
        PH0 = P[0, 0] * H0 + P[0, 1] * H1
        PH1 = P[1, 0] * H0 + P[1, 1] * H1
        S = H0 * PH0 + H1 * PH1 + r_v
        K0, K1 = PH0 / S, PH1 / S
        e = V[k] - h
        s += K0 * e
        v1 += K1 * e
        s = min(max(s, 0.0), 1.05)
        P00 = P[0, 0] - K0 * PH0
        P01 = P[0, 1] - K0 * PH1
        P10 = P[1, 0] - K1 * PH0
        P11 = P[1, 1] - K1 * PH1
        P[0, 0], P[0, 1], P[1, 0], P[1, 1] = P00, P01, P10, P11
        out[k] = s
    return out


def ekf_ecm(V, I, T, table, s0, q_s=1e-10, q_v=1e-6, r_v=1e-4, P0=(0.04, 1e-4)):
    C, R0, R1, TAU = table.series(T)
    return _ekf(V, I, C, R0, R1, TAU, B_GRID, DB_GRID, s0, q_s, q_v, r_v, P0[0], P0[1])


@njit(cache=True)
def _ocv(s, Ck, Bg, dBg):
    ng = Bg.shape[0]
    j = int(round((min(max(s, -0.05), 1.05) + 0.05) / 1.1 * (ng - 1)))
    o = 0.0
    d = 0.0
    for m in range(Bg.shape[1]):
        o += Bg[j, m] * Ck[m]
        d += dBg[j, m] * Ck[m]
    return o, d



S_MAX = 1.05   # internal SoC bound; reported SoC is clipped to [0, 1] outside the filters


@njit(cache=True)
def _clamp_decorrelate(x, P):
    """Clamp SoC to [0, S_MAX]; when the bound is active, remove the SoC cross-covariances so
    that the clamp cannot drive the other states (e.g. the current offset) through correlation."""
    if x[0] > S_MAX or x[0] < 0.0:
        x[0] = min(max(x[0], 0.0), S_MAX)
        for i in range(1, x.shape[0]):
            P[0, i] = 0.0
            P[i, 0] = 0.0
    return x, P


@njit(cache=True)
def _aug_predict(x, P, Ik, a, R1k, q):
    # x = [s, v1, b];  true current = I_meas - b
    ie = Ik - x[2]
    xn = np.array([x[0] + G * ie, a * x[1] + R1k * (1 - a) * ie, x[2]])
    Fm = np.array([[1.0, 0.0, -G], [0.0, a, -R1k * (1 - a)], [0.0, 0.0, 1.0]])
    Pn = Fm @ P @ Fm.T
    for i in range(3):
        Pn[i, i] += q[i]
    return xn, Pn


@njit(cache=True)
def _scalar_update(x, P, H, e, R):
    PH = P @ H
    S = H @ PH + R
    K = PH / S
    x = x + K * e
    P = P - np.outer(K, PH)
    return x, P


@njit(cache=True)
def ekf_aug(V, I, C, R0, R1, TAU, Bg, dBg, y, sig, s0, use_ml, est_bias,
            q_s, q_v, q_b, r_v, p0s, p0v, p0b):
    """Augmented ECM-EKF, x = [s, v1, b].  Measurements: terminal voltage (always) and,
    if use_ml, the regressor's SoC pseudo-measurement y with std sig[k]."""
    n = len(V)
    x = np.array([s0, 0.0, 0.0])
    P = np.diag(np.array([p0s, p0v, p0b if est_bias else 0.0]))
    q = np.array([q_s, q_v, q_b if est_bias else 0.0])
    out = np.empty(n)
    bo = np.empty(n)
    for k in range(n):
        if k > 0:
            a = np.exp(-1.0 / TAU[k - 1])
            x, P = _aug_predict(x, P, I[k - 1], a, R1[k - 1], q)
        o, d = _ocv(x[0], C[k], Bg, dBg)
        h = o + R0[k] * (I[k] - x[2]) + x[1]
        H = np.array([d, 1.0, -R0[k] if est_bias else 0.0])
        x, P = _scalar_update(x, P, H, V[k] - h, r_v)
        if use_ml:
            H2 = np.array([1.0, 0.0, 0.0])
            x, P = _scalar_update(x, P, H2, y[k] - x[0], sig[k] ** 2)
        x, P = _clamp_decorrelate(x, P)
        out[k] = x[0]
        bo[k] = x[2]
    return out, bo


@njit(cache=True)
def ekf_aug_adapt(V, I, C, R0, R1, TAU, Bg, dBg, y, sig, s0,
                  q_s, q_v, q_b, r_v, p0s, p0v, p0b, lam, amax):
    """Hybrid EKF (x = [s, v1, b]; voltage + ML pseudo-measurement) with label-free,
    innovation-based covariance matching on BOTH measurement channels (Mehra-type).

    For channel c with nominal variance R_c,k the excess innovation ratio
        rho_c = EMA_lam[(e_c^2 - H P^- H') / R_c,k]
    is tracked (e_c: innovation, P^-: prior covariance), and the variance actually used
    is a_c R_c,k with a_c = clip(rho_c, 1, amax), from the previous step (causal).
    A channel whose residuals exceed its stated variance -- an ECM that is wrong at this
    temperature, or a regressor that is biased on an aged cell -- is thereby down-weighted
    relative to the other.  No reference SoC is used.
    Returns SoC, offset estimate and the two inflation factors."""
    n = len(V)
    x = np.array([s0, 0.0, 0.0])
    P = np.diag(np.array([p0s, p0v, p0b]))
    q = np.array([q_s, q_v, q_b])
    out = np.empty(n)
    bo = np.empty(n)
    av_o = np.empty(n)
    ay_o = np.empty(n)
    rv_, ry_ = 1.0, 1.0
    av, ay = 1.0, 1.0
    for k in range(n):
        if k > 0:
            a = np.exp(-1.0 / TAU[k - 1])
            x, P = _aug_predict(x, P, I[k - 1], a, R1[k - 1], q)
        o, d = _ocv(x[0], C[k], Bg, dBg)
        h = o + R0[k] * (I[k] - x[2]) + x[1]
        H = np.array([d, 1.0, -R0[k]])
        e = V[k] - h
        hph = H @ P @ H
        rv_ = (1 - lam) * rv_ + lam * (e * e - hph) / r_v
        x, P = _scalar_update(x, P, H, e, r_v * av)
        H2 = np.array([1.0, 0.0, 0.0])
        e2 = y[k] - x[0]
        ry_ = (1 - lam) * ry_ + lam * (e2 * e2 - P[0, 0]) / sig[k] ** 2
        x, P = _scalar_update(x, P, H2, e2, sig[k] ** 2 * ay)
        x, P = _clamp_decorrelate(x, P)
        av = min(max(rv_, 1.0), amax)
        ay = min(max(ry_, 1.0), amax)
        out[k] = x[0]
        bo[k] = x[2]
        av_o[k] = av
        ay_o[k] = ay
    return out, bo, av_o, ay_o


@njit(cache=True)
def mhe_aug(V, I, C, R0, R1, TAU, Bg, dBg, y, sig, s0, q_s, q_v, q_b, r_v,
            p0s, p0v, p0b, N, huber, n_gn):
    """Proposed CP-MHE: physics (ECM voltage) + conformal-weighted ML pseudo-measurement
    + current-offset state, solved over a sliding window of N+1 samples.

        min  ||x_k0 - xbar||^2_{Pbar^-1}
           + sum_j ||x_{j+1} - f(x_j, I_j)||^2_{Q^-1}
           + sum_j (V_j - h(x_j, I_j))^2 / r_v
           + sum_j rho_Huber((y_j - s_j) / sig_j)
        s.t. 0 <= s_j <= 1
    Gauss-Newton on the stacked window (IRLS weights for the Huber term, box by projection).
    The arrival prior (xbar, Pbar) comes from an EKF that runs N steps behind the window
    (filtering arrival cost), so no measurement is counted twice.
    """
    n = len(V)
    nx = 3
    out = np.empty(n)
    bo = np.empty(n)
    q = np.array([q_s, q_v, q_b])
    qi = 1.0 / q
    # lagged EKF providing x_{k0|k0-1}, P_{k0|k0-1}
    xl = np.array([s0, 0.0, 0.0])
    Pl = np.diag(np.array([p0s, p0v, p0b]))
    zprev = np.zeros(nx * (N + 1))
    mprev = 0
    for k in range(n):
        k0 = max(0, k - N)
        m = k - k0 + 1
        nv = nx * m
        # warm start: previous solution shifted, new tail predicted
        z = np.zeros(nv)
        if mprev == 0:
            z[0:3] = xl
        else:
            shift = 1 if (k0 > 0 and mprev == N + 1) else 0
            for j in range(m - 1):
                for i in range(nx):
                    z[nx * j + i] = zprev[nx * (j + shift) + i]
            jl = m - 2
            a = np.exp(-1.0 / TAU[k - 1])
            ie = I[k - 1] - z[nx * jl + 2]
            z[nx * (m - 1)] = z[nx * jl] + G * ie
            z[nx * (m - 1) + 1] = a * z[nx * jl + 1] + R1[k - 1] * (1 - a) * ie
            z[nx * (m - 1) + 2] = z[nx * jl + 2]
        Pinv = np.linalg.inv(Pl)
        w = np.ones(m)
        for it in range(n_gn):
            Hn = np.zeros((nv, nv))
            g = np.zeros(nv)
            # arrival cost
            r0 = z[0:3] - xl
            Hn[0:3, 0:3] += Pinv
            g[0:3] -= Pinv @ r0
            # process residuals r = x_{j+1} - f(x_j)
            for j in range(m - 1):
                kk = k0 + j
                a = np.exp(-1.0 / TAU[kk])
                ie = I[kk] - z[nx * j + 2]
                fx = np.array([z[nx * j] + G * ie, a * z[nx * j + 1] + R1[kk] * (1 - a) * ie,
                               z[nx * j + 2]])
                Fm = np.array([[1.0, 0.0, -G], [0.0, a, -R1[kk] * (1 - a)], [0.0, 0.0, 1.0]])
                r = z[nx * (j + 1):nx * (j + 2)] - fx
                # J = [-F, I]
                ia, ib = nx * j, nx * (j + 1)
                FtQ = Fm.T * qi  # (F^T Q^-1)
                Hn[ia:ia + 3, ia:ia + 3] += FtQ @ Fm
                Hn[ib:ib + 3, ib:ib + 3] += np.diag(qi)
                Hn[ia:ia + 3, ib:ib + 3] -= FtQ
                Hn[ib:ib + 3, ia:ia + 3] -= FtQ.T
                g[ia:ia + 3] += FtQ @ r
                g[ib:ib + 3] -= qi * r
            # measurements
            for j in range(m):
                kk = k0 + j
                s_, v1_, b_ = z[nx * j], z[nx * j + 1], z[nx * j + 2]
                o, d = _ocv(s_, C[kk], Bg, dBg)
                rv = V[kk] - (o + R0[kk] * (I[kk] - b_) + v1_)
                Hm = np.array([d, 1.0, -R0[kk]])
                ia = nx * j
                Hn[ia:ia + 3, ia:ia + 3] += np.outer(Hm, Hm) / r_v
                g[ia:ia + 3] += Hm * rv / r_v
                ry = y[kk] - s_
                rn = abs(ry) / sig[kk]
                w[j] = 1.0 if rn <= huber else huber / rn
                wy = w[j] / sig[kk] ** 2
                Hn[ia, ia] += wy
                g[ia] += wy * ry
            dz = np.linalg.solve(Hn, g)
            z = z + dz
            for j in range(m):
                z[nx * j] = min(max(z[nx * j], 0.0), S_MAX)
        out[k] = z[nv - 3]
        bo[k] = z[nv - 1]
        zprev[:nv] = z
        mprev = m
        if k >= N:
            # advance the lagged EKF by one step: update with data at k0, predict to k0+1
            o, d = _ocv(xl[0], C[k0], Bg, dBg)
            h = o + R0[k0] * (I[k0] - xl[2]) + xl[1]
            xl, Pl = _scalar_update(xl, Pl, np.array([d, 1.0, -R0[k0]]), V[k0] - h, r_v)
            xl, Pl = _scalar_update(xl, Pl, np.array([1.0, 0.0, 0.0]), y[k0] - xl[0],
                                    sig[k0] ** 2 / max(w[0], 1e-6))
            xl, Pl = _clamp_decorrelate(xl, Pl)
            a = np.exp(-1.0 / TAU[k0])
            xl, Pl = _aug_predict(xl, Pl, I[k0], a, R1[k0], q)
    return out, bo


def aug_series(table, T):
    return table.series(T)


@njit(cache=True)
def kf_fusion(I, y, sig, s0, q_s, q_b, p0s, p0b, est_bias):
    """Linear KF on x = [s, b]; b is an additive current-sensor offset (I_meas = I + b)."""
    n = len(I)
    s, b = s0, 0.0
    P00, P01, P11 = p0s, 0.0, (p0b if est_bias else 0.0)
    out = np.empty(n)
    bo = np.empty(n)
    gb = G if est_bias else 0.0
    qb = q_b if est_bias else 0.0
    for k in range(n):
        if k > 0:
            s = s + G * I[k - 1] - gb * b
            # F = [[1, -gb], [0, 1]]
            n00 = P00 - 2 * gb * P01 + gb * gb * P11 + q_s
            n01 = P01 - gb * P11
            n11 = P11 + qb
            P00, P01, P11 = n00, n01, n11
        S = P00 + sig[k] ** 2
        K0, K1 = P00 / S, P01 / S
        e = y[k] - s
        s += K0 * e
        b += K1 * e
        P00, P01, P11 = P00 - K0 * P00, P01 - K0 * P01, P11 - K1 * P01
        out[k] = s
        bo[k] = b
    return out, bo


@njit(cache=True)
def cp_mhe(I, y, sig, s0, q_s, q_b, N, huber, p0s, p0b, n_irls):
    """Conformal-weighted, Huber-robust moving horizon estimator on x = [s, b].

    Window j = k0..k (k0 = max(0, k-N)).  Decision variables x_{k0..k}.
        J = ||x_k0 - xbar||^2_{Pbar^-1} + sum ||x_{j+1} - F x_j - g I_j||^2_{Q^-1}
            + sum w_j (y_j - s_j)^2 / sig_j^2
    w_j are Huber IRLS weights (threshold `huber` on the normalised residual).
    Box 0 <= s <= 1 enforced by projection.  The arrival prior is propagated by a
    Kalman filter update with the first window measurement (standard MHE practice).
    Solved through the normal equations (2m x 2m, m <= N+1).
    """
    n = len(I)
    out = np.empty(n)
    bo = np.empty(n)
    xbar = np.array([s0, 0.0])
    Pb = np.array([[p0s, 0.0], [0.0, p0b]])
    F = np.array([[1.0, -G], [0.0, 1.0]])
    qi = np.array([1.0 / q_s, 1.0 / q_b])
    for k in range(n):
        k0 = max(0, k - N)
        m = k - k0 + 1
        nv = 2 * m
        w = np.ones(m)
        z = np.zeros(nv)
        for it in range(n_irls):
            Hn = np.zeros((nv, nv))
            g = np.zeros(nv)
            Pi = np.linalg.inv(Pb)
            Hn[0:2, 0:2] += Pi
            g[0:2] += Pi @ xbar
            for j in range(m - 1):
                # residual r = x_{j+1} - F x_j - u_j,  u = [G I, 0]
                u0 = G * I[k0 + j]
                # Jacobian blocks: d r / d x_{j+1} = I, d r / d x_j = -F
                for a in range(2):
                    for bb in range(2):
                        # (I)^T Qi (I)
                        if a == bb:
                            Hn[2 * (j + 1) + a, 2 * (j + 1) + bb] += qi[a]
                        # (-F)^T Qi (-F)
                        acc = 0.0
                        for c in range(2):
                            acc += F[c, a] * qi[c] * F[c, bb]
                        Hn[2 * j + a, 2 * j + bb] += acc
                        # cross terms  I^T Qi (-F) and transpose
                        Hn[2 * (j + 1) + a, 2 * j + bb] -= qi[a] * F[a, bb]
                        Hn[2 * j + bb, 2 * (j + 1) + a] -= qi[a] * F[a, bb]
                g[2 * (j + 1)] += qi[0] * u0
                for bb in range(2):
                    g[2 * j + bb] -= F[0, bb] * qi[0] * u0
            for j in range(m):
                wj = w[j] / sig[k0 + j] ** 2
                Hn[2 * j, 2 * j] += wj
                g[2 * j] += wj * y[k0 + j]
            z = np.linalg.solve(Hn, g)
            for j in range(m):
                r = (y[k0 + j] - z[2 * j]) / sig[k0 + j]
                ar = abs(r)
                w[j] = 1.0 if ar <= huber else huber / ar
        for j in range(m):
            z[2 * j] = min(max(z[2 * j], 0.0), 1.0)
        out[k] = z[nv - 2]
        bo[k] = z[nv - 1]
        if k >= N:
            # propagate the arrival prior one step (KF with the first-window measurement)
            Pp = F @ Pb @ F.T
            Pp[0, 0] += q_s
            Pp[1, 1] += q_b
            Rj = sig[k0] ** 2 / max(w[0], 1e-6)
            S = Pp[0, 0] + Rj
            K0, K1 = Pp[0, 0] / S, Pp[1, 0] / S
            P00 = Pp[0, 0] - K0 * Pp[0, 0]
            P01 = Pp[0, 1] - K0 * Pp[0, 1]
            P11 = Pp[1, 1] - K1 * Pp[0, 1]
            Pb[0, 0], Pb[0, 1], Pb[1, 0], Pb[1, 1] = P00, P01, P01, P11
            xbar[0] = z[2]
            xbar[1] = z[3]
    return out, bo
