"""
kme_engine.py - Unified AC hysteresis model for single-domain magnetic nanoparticles.

Physics: Carrey, Mehdaoui & Respaud, J. Appl. Phys. 109, 083921 (2011) ("Carrey").
Structure: the group's "Guidelines for the Unified AC Hysteresis Loop Model".

THE ONE EQUATION (guideline Part 1 = Carrey Eq. 17)
  For each easy-axis angle psi, n = p_A - p_B (population difference of the two wells):
      dn/dt = [ n_eq(t) - n(t) ] / tau_eff(t)
      1/tau_eff = nu_AB + nu_BA,     n_eq = (nu_BA - nu_AB) / (nu_AB + nu_BA)
      nu_AB = nu0 exp(-dE_A/kT),  nu_BA = nu0 exp(-dE_B/kT),  nu0 = 1/(2 tau0)  (Carrey Eqs. 15-16, 20)
  dE_A, dE_B are the exact Stoner-Wohlfarth barriers out of each well for
      E(phi) = K V sin^2(phi) - mu0 Ms V H cos(phi + psi)                     (Carrey Eq. 3)
  (for psi = 0 they reduce to the guideline's K V (1 -+ h)^2).
  M = Ms * sum_psi w(psi) [p_A cos(angle_A) + p_B cos(angle_B)]  over random 3D axes  (Carrey Eqs. 6, 18)

  This is the guideline's equation with two corrections:
   - tau_eff uses BOTH barriers (forward and back), not one;
   - n_eq comes from the same two barriers (it saturates, tanh-like), instead of
     m_eq = thermal_alignment * H/30 mT, which grows without limit (3x at 90 mT).
  The measured 30 mT heating curve is used for Tc and beta, and as a CHECK via
  field_heating_curve(), not as m_eq.

  One model covers all regimes: lossless line (blocked, small field), LRT ellipse
  (xi << 1), thermally assisted open loop, Stoner-Wohlfarth major loop.
  Validity: barrier of several kT (sigma = KV/kT > ~3); flagged otherwise.

Options: log-normal spread of K (K_spread), mean-field interactions (alpha: H_eff = H + alpha M),
aligned or random axes. check_physics.py reproduces Carrey's limits; guideline_check.py runs
the guideline's verification test.

All internal units are SI: Ms [A/m], K [J/m^3], H [A/m], T [K], f [Hz], d [m].
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

MU0 = 4e-7 * np.pi
KB = 1.380649e-23


# --------------------------------------------------------------------------
# Particle description
# --------------------------------------------------------------------------
@dataclass
class Particle:
    Ms_mass: float          # saturation magnetisation [A m^2/kg] (= emu/g)
    density: float          # [kg/m^3] of the magnetic material
    K_eff: float            # effective uniaxial anisotropy [J/m^3]
    d_nm: float             # particle diameter [nm]
    tau0: float = 5e-11     # Neel attempt time tau0 [s], Carrey convention: tau0 = 1/(2 nu0),
                            # nu0 = 1e10 Hz in Carrey 2011 -> 5e-11 s (guideline suggested ~1e-9)

    @property
    def Ms(self) -> float:                      # volume magnetisation [A/m]
        return self.Ms_mass * self.density

    @property
    def V(self) -> float:                       # particle volume [m^3]
        return np.pi / 6 * (self.d_nm * 1e-9) ** 3

    @property
    def HK(self) -> float:                      # anisotropy field [A/m]
        return 2 * self.K_eff / (MU0 * self.Ms)

    def sigma(self, T: float) -> float:         # barrier / thermal energy at H=0
        return self.K_eff * self.V / (KB * T)


# --------------------------------------------------------------------------
# Energy landscape: wells and barriers for many easy-axis angles at one field
# --------------------------------------------------------------------------
_NGRID = 720
_PHI = np.linspace(-np.pi, np.pi, _NGRID, endpoint=False)   # angle from easy axis
_DPHI = _PHI[1] - _PHI[0]
_HALF_A = np.abs(_PHI) < np.pi / 2                            # well A: along +easy axis


def _landscape(p: Particle, H: float, psi: np.ndarray):
    """For field H and easy-axis angles psi (shape [n]) return, per angle:
    existsA, existsB (bool), mA, mB (cos of moment-field angle in each well),
    dEA, dEB (barrier to leave each well, J)."""
    KV = p.K_eff * p.V
    Z = MU0 * p.Ms * p.V * H
    E = KV * np.sin(_PHI)[None, :] ** 2 - Z * np.cos(_PHI[None, :] + psi[:, None])

    left, right = np.roll(E, 1, axis=1), np.roll(E, -1, axis=1)
    is_min = (E <= left) & (E <= right)
    is_max = (E >= left) & (E >= right)

    n = len(psi)
    rows = np.arange(n)
    out = {}
    for name, mask in (("A", _HALF_A), ("B", ~_HALF_A)):
        Eh = np.where(mask[None, :] & is_min, E, np.inf)
        idx = np.argmin(Eh, axis=1)
        exists = np.isfinite(Eh[rows, idx])
        out["exists" + name] = exists
        # parabolic refinement of the minimum (removes grid steps at small fields)
        e0, em, ep = E[rows, idx], E[rows, (idx - 1) % _NGRID], E[rows, (idx + 1) % _NGRID]
        den = em - 2 * e0 + ep
        delta = np.where(den > 0, 0.5 * (em - ep) / np.where(den > 0, den, 1), 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        out["E" + name] = e0 - 0.25 * (em - ep) * delta
        out["m" + name] = np.cos(_PHI[idx] + delta * _DPHI + psi)

    Emax = np.where(is_max, E, np.inf)
    # saddle = lower of the two maxima (only meaningful when both wells exist)
    Esad = np.min(Emax, axis=1)
    out["dEA"] = np.maximum(Esad - out["EA"], 0.0)
    out["dEB"] = np.maximum(Esad - out["EB"], 0.0)
    return out


def _orientation_quadrature(n: int):
    """Random 3D easy axes: uniform in cos(psi) on [0,1] (symmetry). Gauss-Legendre."""
    x, w = np.polynomial.legendre.leggauss(n)
    c = 0.5 * (x + 1)                 # cos(psi) in (0,1)
    return np.arccos(c), 0.5 * w      # weights sum to 1


# --------------------------------------------------------------------------
# Dynamic loop
# --------------------------------------------------------------------------
@dataclass
class LoopResult:
    H: np.ndarray            # [A/m]  last cycle
    M: np.ndarray            # [A/m]  last cycle
    area: float              # loop area mu0 * |closed integral M dH|  [J/m^3]
    SAR: float               # [W/g] of magnetic material
    sigma: float             # K V / kB T
    xi: float                # mu0 Ms V Hmax / kB T
    h: float                 # Hmax / HK
    warnings: list = field(default_factory=list)
    cycles: int = 0          # cycles run to reach steady state

    @property
    def H_mT(self):
        return MU0 * self.H * 1e3

    def M_mass(self, density):
        return self.M / density


def _orientations(orientation: str, n_angles: int):
    if orientation == "aligned":
        return np.array([0.0]), np.array([1.0])
    return _orientation_quadrature(n_angles)


def _rates(L, nu0, kT):
    """Guideline form of Carrey Eq. 17:  dn/dt = (n_eq - n) / tau_eff  with
    n = p_A - p_B,  1/tau_eff = nu_AB + nu_BA,  n_eq = (nu_BA - nu_AB)/(nu_AB + nu_BA).
    Where only one well exists, n_eq = +-1 and the moment is forced into it."""
    both = L["existsA"] & L["existsB"]
    kAB = nu0 * np.exp(-L["dEA"] / kT)
    kBA = nu0 * np.exp(-L["dEB"] / kT)
    k = kAB + kBA
    neq = np.where(both, (kBA - kAB) / np.where(k > 0, k, 1), np.where(L["existsA"], 1.0, -1.0))
    return both, k, neq


def _moment(L, n, w, Ms):
    pA = 0.5 * (1 + n)
    mA = np.where(L["existsA"], L["mA"], 0.0)
    mB = np.where(L["existsB"], L["mB"], 0.0)
    return Ms * np.sum(w * (pA * mA + (1 - pA) * mB))


def _loop_many_sizes(p: Particle, scales: np.ndarray, Hmax_mT: float, f: float, T: float,
                     n_steps: int, n_cycles: int, n_angles: int, orientation: str, tol: float,
                     H_bias_mT: float = 0.0):
    """Same scheme as simulate_loop (alpha = 0) for many particle VOLUMES at once.
    With K fixed, H_K is the same for every size, so the energy landscape (well positions,
    which wells exist) is shared and each barrier just scales with volume: dE_i = dE_ref * V_i/V_ref.
    All sizes then run as one array -> 200 sizes cost about as much as one.
    scales: V_i / V_ref, equal weights (volume-weighted quantiles). Returns H, M (per unit volume)."""
    Hmax = Hmax_mT * 1e-3 / MU0
    psi, w = _orientations(orientation, n_angles)
    dt = 1.0 / (n_steps * f)
    t = np.arange(n_steps) * dt
    Ht = Hmax * np.sin(2 * np.pi * f * t)
    Hb = H_bias_mT * 1e-3 / MU0
    Hm = Hmax * np.sin(2 * np.pi * f * (t + dt / 2)) + Hb
    kT = KB * T
    nu0 = 1.0 / (2.0 * p.tau0)
    sc = np.asarray(scales, float)[:, None]                       # [nd, 1]

    def rates(L):
        both = L["existsA"] & L["existsB"]
        kAB = nu0 * np.exp(-sc * L["dEA"][None, :] / kT)
        kBA = nu0 * np.exp(-sc * L["dEB"][None, :] / kT)
        k_ = kAB + kBA
        neq = np.where(both, (kBA - kAB) / np.where(k_ > 0, k_, 1), np.where(L["existsA"], 1.0, -1.0))
        return np.broadcast_to(both, k_.shape), k_, neq

    Ls = [_landscape(p, H + Hb, psi) for H in Ht]
    Rn = [rates(L) for L in Ls]
    Lm = [_landscape(p, H, psi) for H in Hm]
    n = np.zeros((len(sc), len(psi)))
    M = np.zeros(n_steps)
    mAB = [(np.where(L["existsA"], L["mA"], 0.0), np.where(L["existsB"], L["mB"], 0.0)) for L in Ls]
    for cyc in range(1, n_cycles + 1):
        n0 = n.copy()
        for j in range(n_steps):
            mA, mB = mAB[j]
            pA = 0.5 * (1 + n)
            M[j] = p.Ms * np.mean(np.sum(w * (pA * mA + (1 - pA) * mB), axis=1))
            bm, km, nem = rates(Lm[j])
            j1 = (j + 1) % n_steps
            two = bm & Rn[j][0] & Rn[j1][0]
            x = km * dt
            E = np.exp(-x)
            phi1 = np.where(x > 1e-8, -np.expm1(-x) / np.where(x > 1e-8, x, 1), 1 - x / 2)
            a, b = Rn[j][2], Rn[j1][2]
            lin = b + (n - a) * E - (b - a) * phi1
            const = nem + (n - nem) * E
            n = np.where(two, lin, np.where(bm, const, nem))
        if cyc >= 2 and np.max(np.abs(n - n0)) < tol:
            break
    return Ht, M, cyc


def simulate_loop(p: Particle, Hmax_mT: float, f: float, T: float = 300.0,
                  n_steps: int = 1000, n_cycles: int = 100, n_angles: int = 24,
                  K_spread: float = 0.0, n_K: int = 21, orientation: str = "random",
                  alpha: float = 0.0, tol: float = 1e-4, d_spread: float = 0.0,
                  Hint_spread_mT: float = 0.0, n_int: int = 9, H_bias_mT: float = 0.0,
                  n_d: int = 201) -> LoopResult:
    """Steady-state dynamic M(H) loop for mu0*H(t) = Hmax_mT * sin(2 pi f t).

    orientation : "random" (3D random easy axes, powder) or "aligned" (psi = 0).
    Hint_spread_mT : interactions as a static RANDOM local field (Preisach picture): each particle
                  feels H(t) + h_i, with h_i Gaussian, standard deviation Hint_spread_mT, mean 0.
                  Averaged over n_int quantiles. Gives the gradual, Rayleigh-like opening of minor
                  loops seen in dense powders. (alpha is the mean part, this is the random part.)
    H_bias_mT   : constant extra field on every particle (used internally for Hint_spread_mT).
    n_d         : number of sizes used for d_spread (default 201). Minor-loop losses come from a
                  narrow band of sizes (tau is exponential in d^3), so fewer sizes make the loss
                  jump around by up to 10x. With alpha = 0 all sizes run together, so this is cheap.
    d_spread    : width s of a log-normal NUMBER distribution of diameters (median = p.d_nm,
                  i.e. what TEM gives; typical 0.15-0.35). The main physical reason why real
                  powders switch gradually instead of all at one field.
    K_spread    : width s of a log-normal distribution of K_eff (median = p.K_eff);
                  0 = identical particles. Averaged over n_K equal-weight quantiles (minor loops need n_K >= ~15:
                  their loss comes from the soft tail of the distribution).
    alpha       : mean-field interaction, each particle feels H + alpha*M (0 = none).
    n_cycles    : maximum number of cycles; stops when the cycle has converged (tol).

    Integration: the rate equation is solved exactly over each time step with the
    relaxation rate taken at the step midpoint and n_eq varying linearly across the
    step. This keeps the correct phase lag even when tau_eff << time step (fast,
    nearly reversible particles), and is stable when tau_eff spans 20+ decades."""
    if Hint_spread_mT > 0:
        from scipy.stats import norm
        z = norm.ppf((np.arange(n_int) + 0.5) / n_int)
        parts = [simulate_loop(p, Hmax_mT, f, T, n_steps, n_cycles, n_angles, K_spread, n_K, orientation,
                               alpha, tol, d_spread, 0.0, n_int, H_bias_mT + Hint_spread_mT * zi) for zi in z]
        M = np.mean([r.M for r in parts], axis=0)
        H = parts[0].H
        area = MU0 * abs(np.trapezoid(np.append(M, M[0]), np.append(H, H[0])))
        w = list(dict.fromkeys(x for r in parts for x in r.warnings))
        r0 = parts[n_int // 2]
        return LoopResult(H, M, area, area * f / p.density / 1000.0, r0.sigma, r0.xi, r0.h, w,
                          max(r.cycles for r in parts))
    if K_spread > 0 or d_spread > 0:
        # Mixture of particle types. Each type's M is per unit volume of magnetic material,
        # so types are weighted by their VOLUME (= mass) fraction.
        from scipy.stats import norm
        nk = n_K if K_spread > 0 else 1
        nd = n_d if d_spread > 0 else 1
        if d_spread > 0 and alpha == 0.0:
            # fast path: all sizes at once for each K value
            zk = norm.ppf((np.arange(nk) + 0.5) / nk) if nk > 1 else np.zeros(1)
            zd = norm.ppf((np.arange(nd) + 0.5) / nd)
            d_vol_median = p.d_nm * np.exp(3 * d_spread ** 2)
            scales = np.exp(3 * d_spread * zd)                 # V_i / V(d_vol_median)
            Ms_, cyc_ = [], 0
            for a_ in zk:
                pi = Particle(p.Ms_mass, p.density, p.K_eff * np.exp(K_spread * a_), d_vol_median, p.tau0)
                H, Mi, c_ = _loop_many_sizes(pi, scales, Hmax_mT, f, T, n_steps, n_cycles, n_angles,
                                             orientation, tol, H_bias_mT)
                Ms_.append(Mi); cyc_ = max(cyc_, c_)
            M = np.mean(Ms_, axis=0)
            area = MU0 * abs(np.trapezoid(np.append(M, M[0]), np.append(H, H[0])))
            kT = KB * T
            xi = MU0 * p.Ms * p.V * H.max() / kT
            w = []
            if p.sigma(T) * np.exp(-6 * d_spread) < 3:
                w.append("Some of the smallest sizes in the distribution have KV/kT < 3 (two-level model is approximate for them).")
            return LoopResult(H, M, area, area * f / p.density / 1000.0, p.sigma(T), xi, H.max() / p.HK, w, cyc_)
        if K_spread > 0 and d_spread > 0:
            nd = max(5, int(round(np.sqrt(n_K) * 2)))   # slow path (alpha != 0): coarse, approximate
            nk = nd
        zk = norm.ppf((np.arange(nk) + 0.5) / nk) if nk > 1 else np.zeros(1)
        zd = norm.ppf((np.arange(nd) + 0.5) / nd) if nd > 1 else np.zeros(1)
        # d_spread: log-normal NUMBER distribution of diameters (median p.d_nm, as from TEM).
        # Its volume-weighted distribution is log-normal with median d*exp(3 s^2): sample that
        # with equal weights.
        d_vol_median = p.d_nm * np.exp(3 * d_spread ** 2)
        parts = []
        for a_ in zk:
            for b_ in zd:
                pi = Particle(p.Ms_mass, p.density, p.K_eff * np.exp(K_spread * a_),
                              d_vol_median * np.exp(d_spread * b_) if d_spread > 0 else p.d_nm, p.tau0)
                parts.append(simulate_loop(pi, Hmax_mT, f, T, n_steps, n_cycles, n_angles,
                                           orientation=orientation, alpha=alpha, tol=tol,
                                           H_bias_mT=H_bias_mT))
        M = np.mean([r.M for r in parts], axis=0)
        H = parts[0].H
        area = MU0 * abs(np.trapezoid(np.append(M, M[0]), np.append(H, H[0])))
        kT = KB * T
        xi = MU0 * p.Ms * p.V * H.max() / kT
        w = list(dict.fromkeys(x for r in parts for x in r.warnings))
        return LoopResult(H, M, area, area * f / p.density / 1000.0, p.sigma(T), xi, H.max() / p.HK, w,
                          max(r.cycles for r in parts))
    Hmax = Hmax_mT * 1e-3 / MU0
    psi, w = _orientations(orientation, n_angles)
    dt = 1.0 / (n_steps * f)
    t = np.arange(n_steps) * dt
    Ht = Hmax * np.sin(2 * np.pi * f * t)                       # applied field (what is reported)
    Hb = H_bias_mT * 1e-3 / MU0                                 # local static bias (interactions)
    Hm = Hmax * np.sin(2 * np.pi * f * (t + dt / 2)) + Hb
    kT = KB * T
    nu0 = 1.0 / (2.0 * p.tau0)          # Carrey 2011 Eq. (20)
    n = np.zeros(len(psi))              # start demagnetised (Carrey: p1 = p2 = 0.5)
    M = np.zeros(n_steps)

    if alpha == 0.0:
        # field is periodic -> precompute the landscape once
        Ls = [_landscape(p, H + Hb, psi) for H in Ht]
        R = [_rates(L, nu0, kT) for L in Ls]
        steps = []
        for j, H in enumerate(Hm):
            bm, km, nem = _rates(_landscape(p, H, psi), nu0, kT)
            j1 = (j + 1) % n_steps
            two = bm & R[j][0] & R[j1][0]
            x = km * dt
            E = np.exp(-x)
            phi1 = np.where(x > 1e-8, -np.expm1(-x) / np.where(x > 1e-8, x, 1), 1 - x / 2)
            steps.append((two, bm, nem, R[j][2], R[j1][2], E, phi1))
        for cyc in range(1, n_cycles + 1):
            n0 = n.copy()
            for j in range(n_steps):
                M[j] = _moment(Ls[j], n, w, p.Ms)
                two, bm, nem, a, b, E, phi1 = steps[j]
                lin = b + (n - a) * E - (b - a) * phi1     # exact for linear n_eq
                const = nem + (n - nem) * E                # a well appears/vanishes in the step
                n = np.where(two, lin, np.where(bm, const, nem))
            if cyc >= 2 and np.max(np.abs(n - n0)) < tol:
                break
    else:
        # mean-field interaction: H_eff = H + alpha*M. Solved implicitly at every step
        # (bisection on M), so strong feedback cannot make the explicit scheme oscillate.
        def advance(j, n, Mx):
            bm, km, nem = _rates(_landscape(p, Hm[j] + alpha * Mx, psi), nu0, kT)
            n1 = np.where(bm, nem + (n - nem) * np.exp(-km * dt), nem)
            j1 = (j + 1) % n_steps
            return n1, _moment(_landscape(p, Ht[j1] + Hb + alpha * Mx, psi), n1, w, p.Ms)

        Mcur = _moment(_landscape(p, Ht[0] + Hb, psi), n, w, p.Ms)
        for cyc in range(1, n_cycles + 1):
            n0 = n.copy()
            for j in range(n_steps):
                M[j] = Mcur
                d = 0.02 * p.Ms                    # try a narrow bracket around the last M
                lo, hi = max(Mcur - d, -p.Ms), min(Mcur + d, p.Ms)
                if not (advance(j, n, lo)[1] >= lo and advance(j, n, hi)[1] <= hi):
                    lo, hi = -p.Ms, p.Ms
                for _ in range(int(np.ceil(np.log2((hi - lo) / (2e-4 * p.Ms))))):
                    mid = 0.5 * (lo + hi)
                    if advance(j, n, mid)[1] > mid:
                        lo = mid
                    else:
                        hi = mid
                n, Mcur = advance(j, n, 0.5 * (lo + hi))
            if cyc >= 3 and np.max(np.abs(n - n0)) < tol:
                break

    Hc_ = np.append(Ht, Ht[0])
    Mc_ = np.append(M, M[0])
    area = MU0 * abs(np.trapezoid(Mc_, Hc_))
    SAR = area * f / p.density / 1000.0          # W/g

    sig = p.sigma(T)
    xi = MU0 * p.Ms * p.V * Hmax / kT
    h = Hmax / p.HK
    warns = []
    if sig < 3:
        warns.append(f"Low barrier: KV/kBT = {sig:.1f} < 3. Two-level hopping is "
                     "unreliable here; check with stochastic LLG.")
    if p.d_nm > 40:
        warns.append("d > ~40 nm: CoNi particles may no longer be single-domain (vortex states).")
    return LoopResult(Ht, M, area, SAR, sig, xi, h, warns, cyc)


# --------------------------------------------------------------------------
# Linear response theory (low-field limit) for comparison
# --------------------------------------------------------------------------
def lrt_area(p: Particle, Hmax_mT: float, f: float, T: float = 300.0,
             orientation: str = "random") -> float:
    """LRT loop area [J/m^3]: A = pi mu0 chi'' Hmax^2, chi'' = chi0 wt/(1+(wt)^2),
    tau = tau0 exp(sigma). chi0 from Carrey Eq. 10 (random) or Eq. 11 (aligned)."""
    H0 = Hmax_mT * 1e-3 / MU0
    chi0 = MU0 * p.Ms ** 2 * p.V / (3 * KB * T) * (3 if orientation == "aligned" else 1)
    wt = 2 * np.pi * f * p.tau0 * np.exp(min(p.sigma(T), 700))
    return np.pi * MU0 * chi0 * wt / (1 + wt ** 2) * H0 ** 2


def lrt_SAR(p: Particle, Hmax_mT: float, f: float, T: float = 300.0) -> float:
    """LRT power [W/g], random axes, Neel relaxation only (powder: no Brownian)."""
    return lrt_area(p, Hmax_mT, f, T) * f / p.density / 1000.0


def kappa(p: Particle, Hmax_mT: float, f: float, T: float = 300.0) -> float:
    """Usov / Carrey sweep-rate parameter, Carrey 2011 Eq. 23."""
    Hmax = Hmax_mT * 1e-3 / MU0
    kT = KB * T
    return kT / (p.K_eff * p.V) * np.log(kT / (4 * MU0 * Hmax * p.Ms * p.V * f * p.tau0))


def Hc_carrey_mT(p: Particle, Hmax_mT: float, f: float, T: float = 300.0,
                 orientation: str = "random") -> float:
    """Analytical coercivity: Carrey Eq. 22 (aligned) / Eq. 24 (random, b=1, n=0.8).
    Valid for kappa < ~0.5 and Hmax well above the switching field."""
    k = kappa(p, Hmax_mT, f, T)
    if not 0 < k < 1:
        return 0.0
    BK = MU0 * p.HK * 1e3
    return BK * (1 - np.sqrt(k)) if orientation == "aligned" else 0.48 * BK * (1 - k ** 0.8)


def loop_regime(r: "LoopResult") -> str:
    """Plain-language label for a simulated loop."""
    Hm = np.max(np.abs(r.H))
    Mm = np.max(np.abs(r.M))
    if Mm == 0 or r.area < 0.01 * 4 * MU0 * Hm * Mm:
        return "lossless (closed line, no heat)"
    c = np.fft.rfft(r.M)
    if abs(c[3]) < 0.05 * abs(c[1]):
        # true LRT ellipse only if the Zeeman energy is small (xi < 1); otherwise it is a
        # thin minor loop in which only a few well-oriented particles switch
        return "ellipse (linear response)" if r.xi < 1 else "near-elliptical minor loop"
    nums = loop_numbers(r.H_mT, r.M)
    if nums["Mr"] > 0.8 * Mm and r.area > 0.6 * 4 * MU0 * Hm * Mm * 0.5:
        return "saturated major loop"
    return "open non-linear loop"


def simulate_loop_solve_ivp(p: Particle, Hmax_mT: float, f: float, T: float = 300.0,
                            orientation: str = "aligned", n_angles: int = 8, n_cycles: int = 4,
                            n_out: int = 400, method: str = "LSODA") -> LoopResult:
    """Cross-check: the same rate equation integrated with scipy.integrate.solve_ivp
    (as in the guideline). Slower; use only to verify simulate_loop."""
    from scipy.integrate import solve_ivp
    psi, w = _orientations(orientation, n_angles)
    Hmax = Hmax_mT * 1e-3 / MU0
    nu0, kT, om = 1 / (2 * p.tau0), KB * T, 2 * np.pi * f
    fast = 1e4 * om                              # pull into the only remaining well

    def rhs(t, n):
        both, k, neq = _rates(_landscape(p, Hmax * np.sin(om * t), psi), nu0, kT)
        return np.where(both, k, fast) * (neq - n)

    Tp = 1 / f
    t_eval = (n_cycles - 1) * Tp + np.arange(n_out) * Tp / n_out
    sol = solve_ivp(rhs, (0, n_cycles * Tp), np.zeros(len(psi)), method=method,
                    t_eval=t_eval, rtol=1e-7, atol=1e-9, max_step=Tp / 2000)
    H = Hmax * np.sin(om * sol.t)
    M = np.array([_moment(_landscape(p, Hh, psi), n, w, p.Ms) for Hh, n in zip(H, sol.y.T)])
    area = MU0 * abs(np.trapezoid(np.append(M, M[0]), np.append(H, H[0])))
    return LoopResult(H, M, area, area * f / p.density / 1000, p.sigma(T),
                      MU0 * p.Ms * p.V * Hmax / kT, Hmax / p.HK, [], n_cycles)


# --------------------------------------------------------------------------
# Temperature dependence
# --------------------------------------------------------------------------
def Ms_bloch(Ms0: float, T: float, Tc: float, T0: float = 300.0) -> float:
    """Ms(T) scaled from the room-temperature value with a Bloch-type law."""
    g = lambda TT: max(1 - (TT / Tc) ** 1.5, 0.0)
    return Ms0 * g(T) / g(T0)


def K_callen(K0: float, Ms_T: float, Ms_T0: float, n: float = 3.0) -> float:
    """Callen-Callen: K(T) = K(T0) * (Ms(T)/Ms(T0))^n ; n = 3 for uniaxial."""
    return K0 * (Ms_T / Ms_T0) ** n


def fit_Tc_beta(T_K, M, T_min_K):
    """Professor's guideline: fit M(T) = A (1 - T/Tc)^beta to the high-T tail (T > T_min).
    Returns (A, Tc, beta)."""
    from scipy.optimize import curve_fit
    T_K, M = np.asarray(T_K, float), np.asarray(M, float)
    sel = (T_K > T_min_K) & (M > 0)
    f = lambda T, A, Tc, b: A * np.clip(1 - T / Tc, 1e-12, None) ** b
    p0 = (M[sel].max() * 2, T_K[sel].max() * 1.02, 0.4)
    (A, Tc, b), _ = curve_fit(f, T_K[sel], M[sel], p0=p0, maxfev=20000)
    return A, Tc, b


def Ms_powerlaw(Ms_RT, T, Tc, beta, T0=300.0):
    """Guideline form: Ms(T) = Ms_RT [(1 - T/Tc)/(1 - T0/Tc)]^beta."""
    return Ms_RT * (max(1 - T / Tc, 0.0) / (1 - T0 / Tc)) ** beta


def particle_at_T(p: Particle, T: float, Tc: float = None, T0: float = 300.0,
                  MsT_table: tuple = None, n: float = 3.0, beta: float = None) -> Particle:
    """Return a copy of p with Ms and K moved to temperature T.
    MsT_table = (T_array [K], Ms_array [any units]) from your M(T) data;
    beta given -> guideline power law with Tc; else Bloch-type law with Tc.
    n = gamma in K ~ Ms^gamma (3 uniaxial single-ion, up to 10 cubic; guideline: 3-10)."""
    if beta is not None:
        ratio = Ms_powerlaw(1.0, T, Tc, beta, T0)
    elif MsT_table is not None:
        TT, MM = MsT_table
        ratio = np.interp(T, TT, MM) / np.interp(T0, TT, MM)
    else:
        ratio = Ms_bloch(1.0, T, Tc, T0)
    Ms_new = p.Ms_mass * ratio
    K_new = K_callen(p.K_eff, ratio, 1.0, n)
    return Particle(Ms_new, p.density, K_new, p.d_nm, p.tau0)


def field_heating_curve(p_RT: Particle, T_list, B_mT: float = 30.0, Tc: float = None,
                        beta: float = None, gamma: float = 3.0, T0: float = 300.0,
                        rate_K_per_s: float = 10 / 60, start: str = "zfc",
                        n_angles: int = 24, MsT_table: tuple = None) -> np.ndarray:
    """Model prediction of the measured field-heating curve M(T) in a constant field
    B_mT while heating at rate_K_per_s (default 10 K/min). Returns M / Ms(T0).
    Use it to CHECK the model against the group's 30 mT heating curve (Hopkinson
    peak, fall towards Tc), instead of feeding that curve in as m_eq.
    start: 'zfc' = demagnetised at the first temperature, 'fc' = in equilibrium."""
    psi, w = _orientation_quadrature(n_angles)
    T_list = np.asarray(T_list, float)
    n, out = None, []
    for i, T in enumerate(T_list):
        p = particle_at_T(p_RT, T, Tc, T0, MsT_table, gamma, beta)
        both, k, neq = _rates(_landscape(p, B_mT * 1e-3 / MU0, psi), 1 / (2 * p.tau0), KB * T)
        if n is None:
            n = np.zeros(len(psi)) if start == "zfc" else neq
        dt = (T - T_list[i - 1]) / rate_K_per_s if i else 0.0
        n = np.where(both, neq + (n - neq) * np.exp(-k * dt), neq)
        out.append(_moment(_landscape(p, B_mT * 1e-3 / MU0, psi), n, w, p.Ms) / p_RT.Ms)
    return np.array(out)


# --------------------------------------------------------------------------
# VSM analysis: Ms and K_eff from a quasi-static loop
# --------------------------------------------------------------------------
def loop_numbers(H_mT: np.ndarray, M: np.ndarray) -> dict:
    """Hc [mT], Mr, Ms (mean of |M| in top 10% of field) from a full loop."""
    H_mT, M = np.asarray(H_mT, float), np.asarray(M, float)
    sign_change = np.where(np.diff(np.sign(M)) != 0)[0]
    Hc_list = []
    for i in sign_change:
        h1, h2, m1, m2 = H_mT[i], H_mT[i + 1], M[i], M[i + 1]
        if m2 != m1:
            Hc_list.append(h1 - m1 * (h2 - h1) / (m2 - m1))
    zero = np.where(np.diff(np.sign(H_mT)) != 0)[0]
    Mr_list = []
    for i in zero:
        h1, h2, m1, m2 = H_mT[i], H_mT[i + 1], M[i], M[i + 1]
        if h2 != h1:
            Mr_list.append(m1 - h1 * (m2 - m1) / (h2 - h1))
    top = np.abs(H_mT) > 0.9 * np.max(np.abs(H_mT))
    return {
        "Hc_mT": float(np.mean(np.abs(Hc_list))) if Hc_list else np.nan,
        "Mr": float(np.mean(np.abs(Mr_list))) if Mr_list else np.nan,
        "Ms_top": float(np.mean(np.abs(M[top]))),
    }


def law_of_approach(H_mT, M, H_min_frac: float = 0.5) -> dict:
    """Fit |M| = Ms (1 - b/H^2) + chi_hf H at high field (random uniaxial particles).
    Returns Ms (same units as M), H_K [mT] from b = (4/15)(K/mu0 Ms)^2 = H_K^2/15.
    Only meaningful for BLOCKED particles (Mr/Ms ~ 0.5); for superparamagnetic
    particles the approach is Langevin-like and this K is meaningless."""
    H_mT, M = np.abs(np.asarray(H_mT, float)), np.abs(np.asarray(M, float))
    sel = H_mT > H_min_frac * H_mT.max()
    H, Y = H_mT[sel], M[sel]
    A = np.column_stack([np.ones_like(H), 1 / H ** 2, H])
    (Ms, c1, chi), *_ = np.linalg.lstsq(A, Y, rcond=None)
    b = -c1 / Ms if Ms != 0 else np.nan
    HK = np.sqrt(15 * b) if b > 0 else np.nan
    return {"Ms": Ms, "b_mT2": b, "HK_mT": HK, "chi_hf": chi}


def K_from_HK(HK_mT: float, Ms_mass: float, density: float) -> float:
    """K = mu0 Ms HK / 2, with mu0*HK given in mT."""
    return (HK_mT * 1e-3) * Ms_mass * density / 2


def K_from_Hc(Hc_mT: float, Ms_mass: float, density: float, d_nm: float,
              T: float = 300.0, t_meas: float = 100.0, tau0: float = 5e-11,
              Hmax_mT: float = 1000.0) -> dict:
    """K_eff from coercivity of randomly oriented uniaxial particles.
       T = 0:     Hc = 0.48 HK
       thermal:   Hc = 0.48 HK (1 - kappa^0.8),
                  kappa = kBT/(KV) * ln( kBT / (4 mu0 Hmax Ms V f tau0) )   (Carrey 2011)
       t_meas = duration of one VSM loop [s]  ->  f = 1/t_meas."""
    Ms = Ms_mass * density
    V = np.pi / 6 * (d_nm * 1e-9) ** 3
    K_T0 = (Hc_mT * 1e-3) * Ms / 0.96
    f = 1.0 / t_meas
    Hmax = Hmax_mT * 1e-3 / MU0
    kT = KB * T
    L = np.log(kT / (4 * MU0 * Hmax * Ms * V * f * tau0))

    def g(K):
        kappa = kT / (K * V) * L
        if kappa >= 1 or kappa <= 0:
            return -Hc_mT
        HK_mT = 2 * K / Ms * 1e3
        return 0.48 * HK_mT * (1 - kappa ** 0.8) - Hc_mT

    K_th = np.nan
    try:
        lo = kT * L / V * 1.0001
        K_th = brentq(g, lo, 1e8)
    except Exception:
        pass
    return {"K_T0": K_T0, "K_thermal": K_th}


def estimate_K_spread(H_mT, M, Ms_mass, density, d_nm, T=300.0, t_meas=100.0,
                      tau0=5e-11, spreads=(0.0, 0.25, 0.5, 0.75, 1.0, 1.3)):
    """Estimate the K_eff spread from the shape of a quasi-static VSM loop.
    Shape measure: on the descending branch, the field width between M = +Mr/2 and
    M = -Mr/2, divided by Hc (steep = similar particles, gentle = mixed particles).
    For each trial spread the median K is set so the model's Hc matches the data, and
    the spread whose model width matches the measured width is returned.
    Returns dict(spread, K_median, width_data, table)."""
    H_mT, M = np.asarray(H_mT, float), np.asarray(M, float)

    def width(Hs, Ms_):
        n = len(Hs); i0 = int(np.argmax(Hs)); idx = [(i0 + j) % n for j in range(n)]
        Hd, Md = Hs[idx], Ms_[idx]
        Hd, Md = Hd[: int(np.argmin(Hd)) + 1], Md[: int(np.argmin(Hd)) + 1]   # descending branch
        nums = loop_numbers(Hs, Ms_); mr, hc = nums["Mr"], nums["Hc_mT"]
        def h_at(m):
            j = np.where(np.diff(np.sign(Md - m)) != 0)[0]
            if not len(j): return np.nan
            j = j[0]; return Hd[j] + (m - Md[j]) * (Hd[j + 1] - Hd[j]) / (Md[j + 1] - Md[j])
        return abs(h_at(mr / 2) - h_at(-mr / 2)) / hc, hc

    w_data, hc_data = width(H_mT, M)
    Hmax = float(np.max(np.abs(H_mT)))
    table = []
    for s in spreads:
        def hc_err(lk):
            r = simulate_loop(Particle(Ms_mass, density, np.exp(lk), d_nm, tau0), Hmax, 1 / t_meas, T,
                              n_steps=600, n_angles=12, K_spread=s, n_K=15)
            return loop_numbers(r.H_mT, r.M)["Hc_mT"] - hc_data
        try:
            K_hi = 0.9 * (Hmax * 1e-3) * Ms_mass * density / 2      # keep H_K below Hmax (major loop)
            lk = brentq(hc_err, np.log(1e2), np.log(K_hi), xtol=0.03)
        except Exception:
            continue
        r = simulate_loop(Particle(Ms_mass, density, np.exp(lk), d_nm, tau0), Hmax, 1 / t_meas, T,
                          n_steps=600, n_angles=12, K_spread=s, n_K=15)
        table.append((s, np.exp(lk), width(r.H_mT, r.M)[0]))
    tab = np.array(table)
    order = np.argsort(tab[:, 2])
    s_best = float(np.interp(w_data, tab[order, 2], tab[order, 0]))
    K_best = float(np.exp(np.interp(s_best, tab[:, 0], np.log(tab[:, 1]))))
    return {"spread": s_best, "K_median": K_best, "width_data": w_data, "table": tab}
