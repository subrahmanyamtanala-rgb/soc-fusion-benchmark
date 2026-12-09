"""Causal multi-domain feature extraction for SoC estimation (1 Hz BMS signals).

Every feature uses only past and present samples of voltage V [V], current I [A]
(positive = charge) and cell surface temperature T [degC].  No feature uses elapsed
time or charge throughput since the start of a test (these leak the SoC label;
see leaky_features()).
"""
import numpy as np
from numba import njit
from numpy.lib.stride_tricks import sliding_window_view


def causal_mean(x, w):
    c = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(idx - w, 0)
    return (c[idx] - c[lo]) / (idx - lo)


def causal_std(x, w):
    m = causal_mean(x, w)
    m2 = causal_mean(x * x, w)
    return np.sqrt(np.maximum(m2 - m * m, 0.0))


@njit(cache=True)
def rls_arx(V, I, lam=0.999, p0=1e3):
    """Online RLS for the discrete 1RC ECM:  V_k = a V_{k-1} + b0 I_k + b1 I_{k-1} + c.
    Returns per-step a, b0, b1, c (parameters available at step k use data up to k)."""
    n = V.shape[0]
    th = np.array([0.95, 0.02, -0.019, 0.05 * V[0]])
    P = np.eye(4) * p0
    out = np.zeros((n, 4))
    out[0] = th
    for k in range(1, n):
        phi = np.array([V[k - 1], I[k], I[k - 1], 1.0])
        Pphi = P @ phi
        g = Pphi / (lam + phi @ Pphi)
        e = V[k] - phi @ th
        th = th + g * e
        P = (P - np.outer(g, Pphi)) / lam
        # keep the pole physically meaningful
        if th[0] > 0.9995:
            th[0] = 0.9995
        if th[0] < 0.5:
            th[0] = 0.5
        out[k] = th
    return out


def ecm_physics_features(V, I):
    th = rls_arx(V.astype(np.float64), I.astype(np.float64))
    a, b0, b1, c = th.T
    R0 = b0
    R1 = (b1 + a * b0) / (1.0 - a)
    tau = -1.0 / np.log(a)
    ocv = c / (1.0 - a)
    ocv = np.clip(ocv, 2.0, 4.5)
    R0s = np.clip(R0, -0.2, 0.5)
    v_ir = V - R0s * I  # IR-compensated voltage (OCV + polarisation)
    return dict(ecm_R0=R0s, ecm_R1=np.clip(R1, -0.5, 1.0), ecm_tau=np.clip(tau, 0, 2000),
                ecm_ocv=ocv, v_ir=v_ir, v_pol=V - ocv)


def spectral_features(x, w=64, fs=1.0, name='V'):
    """Band powers of the last w samples (Hann window, causal, padded at start)."""
    xp = np.concatenate([np.full(w - 1, x[0]), x])
    S = sliding_window_view(xp, w)
    S = S - S.mean(axis=1, keepdims=True)
    F = np.abs(np.fft.rfft(S * np.hanning(w), axis=1)) ** 2
    f = np.fft.rfftfreq(w, 1 / fs)
    lo = (f > 0) & (f < 0.05)
    mid = (f >= 0.05) & (f < 0.2)
    hi = f >= 0.2
    eps = 1e-12
    out = {f'{name}_pw_lo': np.log10(F[:, lo].sum(1) + eps),
           f'{name}_pw_mid': np.log10(F[:, mid].sum(1) + eps),
           f'{name}_pw_hi': np.log10(F[:, hi].sum(1) + eps)}
    return out, F, f


def make_features(V, I, T):
    feats = {'V': V, 'I': I, 'T': T}
    for w in (10, 60, 300):
        feats[f'V_m{w}'] = causal_mean(V, w)
        feats[f'I_m{w}'] = causal_mean(I, w)
    for w in (30, 120):
        feats[f'V_s{w}'] = causal_std(V, w)
        feats[f'I_s{w}'] = causal_std(I, w)
    feats['P_m60'] = causal_mean(V * I, 60)
    feats['dV'] = np.diff(V, prepend=V[0])
    feats['dI'] = np.diff(I, prepend=I[0])
    feats['dT60'] = T - np.concatenate([np.full(60, T[0]), T])[:len(T)]
    feats['V_min300'] = _rolling_min(V, 300)
    feats.update(ecm_physics_features(V, I))
    # long-window variants (examined in the design study; not in the main pool,
    # leave-profile-out CV was worse with them, see subset_size_cv_extended.csv)
    for w in (900, 1800):
        feats[f'V_m{w}'] = causal_mean(V, w)
        feats[f'I_m{w}'] = causal_mean(I, w)
    for w in (60, 300, 900):
        feats[f'v_ir_m{w}'] = causal_mean(feats['v_ir'], w)
    feats['T_m300'] = causal_mean(T, 300)
    sv, FV, f = spectral_features(V, name='V')
    si, FI, _ = spectral_features(I, name='I')
    feats.update(sv)
    feats.update(si)
    band = (f >= 0.05) & (f < 0.2)
    # dynamic impedance magnitude in the 0.05-0.2 Hz band (sqrt of power ratio)
    feats['Zmid'] = np.sqrt((FV[:, band].sum(1) + 1e-12) / (FI[:, band].sum(1) + 1e-6))
    feats['Zmid'] = np.clip(feats['Zmid'], 0, 1.0)
    return feats


def _rolling_min(x, w):
    xp = np.concatenate([np.full(w - 1, x[0]), x])
    return sliding_window_view(xp, w).min(axis=1)


def leaky_features(t, I):
    """Features that leak the label: elapsed time and Ah drawn since test start.
    Used ONLY to demonstrate leakage; never in the proposed estimator."""
    return {'t_elapsed': t - t[0], 'Ah_cum': np.cumsum(I) / 3600.0}


FEATURE_GROUPS = {
    'time': ['V', 'I', 'T', 'V_m10', 'I_m10', 'V_m60', 'I_m60', 'V_m300', 'I_m300',
             'V_s30', 'I_s30', 'V_s120', 'I_s120', 'P_m60', 'dV', 'dI', 'dT60', 'V_min300'],
    'physics': ['ecm_R0', 'ecm_R1', 'ecm_tau', 'ecm_ocv', 'v_ir', 'v_pol'],
    'frequency': ['V_pw_lo', 'V_pw_mid', 'V_pw_hi', 'I_pw_lo', 'I_pw_mid', 'I_pw_hi', 'Zmid'],
}
ALL_FEATURES = sum(FEATURE_GROUPS.values(), [])
EXTENDED_FEATURES = ['V_m900', 'I_m900', 'V_m1800', 'I_m1800', 'T_m300',
                     'v_ir_m60', 'v_ir_m300', 'v_ir_m900']
