# Unified AC hysteresis loop model (CoNi nanoparticles)

One rate equation that gives the dynamic M(H) loop, and so the heat per cycle, of
single-domain magnetic nanoparticles in an AC field, at any field amplitude and
temperature. Physics from Carrey, Mehdaoui & Respaud, *J. Appl. Phys.* 109, 083921
(2011); structure from the group's *Guidelines for the Unified AC Hysteresis Loop Model*.

## Files

| File | What it is |
|---|---|
| `kme_engine.py` | The model. `simulate_loop()` is the engine; the rest are helpers (temperature scaling, Tc/β fit, VSM analysis, LRT, Carrey's formulas, field-heating curve) |
| `app.py` | Streamlit app: `streamlit run app.py` |
| `check_physics.py` | Five checks against Carrey 2011 → `physics_checks.txt` |
| `guideline_check.py` | The guideline's 30 mT / 90 mT test, area vs temperature, regime map → `guideline_check.txt`, `fig1-3*.png` |
| `validate.py`, `test5_*.py` | Earlier literature tests (Fe nanocubes, Gyergyek 2020, Almind 2021) |

Install: `pip install -r requirements.txt` (numpy, scipy, pandas, plotly, streamlit, matplotlib).

## The equation

For every easy-axis angle ψ, with n = p_A − p_B the population difference of the two wells:

    dn/dt = [n_eq(t) − n(t)] / τ_eff(t)                    (the guideline's equation)
    1/τ_eff = ν_AB + ν_BA,   n_eq = (ν_BA − ν_AB)/(ν_AB + ν_BA)
    ν_AB = ν0 exp(−ΔE_A/kT),  ν_BA = ν0 exp(−ΔE_B/kT),  ν0 = 1/(2τ0)

This is exactly Carrey's two-well master equation (Eq. 17) rewritten in the guideline's
form. ΔE_A and ΔE_B are the exact Stoner–Wohlfarth barriers for E = KV sin²φ − μ0MsVH cos(φ−ψ)
at every instant and every angle; for ψ = 0 they reduce to the guideline's KV(1 ∓ h)².
M is projected on the field and averaged over random 3D easy axes (sin ψ weighting).

### What differs from the guideline, and why

| Guideline | Here | Why |
|---|---|---|
| τ_eff = τ0 exp(ΔE/kT), one barrier | τ_eff from both barriers | Moments hop both ways; the guideline does not say which barrier to use, and only the two-rate form (Carrey Eq. 17) gives both τ_eff and n_eq consistently |
| m_eq = thermal_alignment × H/30 mT | n_eq from the same two barriers | Linear scaling gives m_eq = 3× the 30 mT value at 90 mT, past saturation. The two-barrier n_eq saturates by itself (tanh-like, Carrey Eq. 9) |
| Heating curve fed in as m_eq | Heating curve gives Tc, β (guideline fit kept) and is a **check** via `field_heating_curve()` | M at 30 mT in a powder is not Ms and not an equilibrium value; it mixes Ms(T), K(T) and unblocking |
| (1 − \|h\|)² at all angles | exact barrier at each angle | The (1−h)² form is only right for ψ = 0 |
| M_angle × cos θ projection | cosine of the actual moment angle in each well | The moment tilts away from the easy axis in a field |
| solve_ivp | exact step-wise solution (same equation); solve_ivp kept as a cross-check | τ_eff spans 20+ decades in one cycle; the two agree to 0.01% (check 5) |

Kept from the guideline: Tc/β tail fit, Ms(T) power law anchored at room temperature,
K(T) = K_RT (Ms/Ms_RT)^γ, H_K = 2K/μ0Ms, random-orientation integral, τ0 = 1e-9 s default.

## Is the physics right? (`physics_checks.txt`)

1. **Stoner–Wohlfarth limit:** aligned Hc/H_K = 0.995 (paper 1), area 7.96 K (paper 8);
   random Hc/H_K = 0.482 (0.48), Mr/Ms = 0.500 (0.5), area 1.98 K (paper's approximate formula 1.92).
2. **Thermal coercivity:** within 2% of Carrey Eqs. 22/24 for κ ≤ 0.36; drifts to 12–15% at κ = 0.6, where the paper says the formulas stop working.
3. **Linear response:** loop area = LRT to within 0.1% (aligned) and 1.5% (random) across 12 decades of ωτ.
4. **Equilibrium:** slow field gives M/Ms = tanh(ξ) exactly.
5. **Solver:** same areas as scipy `solve_ivp` (LSODA) to 0.01%.

## What the guideline check shows (`guideline_check.txt`, fig1–3)

Placeholder CoNi inputs (replace with your VSM values): Ms = 100 A·m²/kg, K = 3×10⁴ J/m³,
Tc = 850 °C, β = 0.4, γ = 3, τ0 = 1e-9 s, 300 kHz.

* **90 mT → open, distorted loop:** passes.
* **30 mT → smooth tilted ellipse at 25 nm:** does *not* happen as an LRT ellipse. ξ = 52 at 30 mT
  (LRT needs ξ ≪ 1) and τ_eff changes by ~10²² within one cycle, so the guideline's "τ_eff virtually
  constant at 30 mT" does not hold for 25 nm CoNi. Depending on K, the 30 mT loop is either open
  (K = 3×10⁴) or a closed, lossless line (K ≥ 3.5×10⁴). A thin, near-elliptical loop appears only in a
  narrow window, e.g. K = 5×10⁴ with a 0.3 spread. A true LRT ellipse at 30 mT needs particles
  smaller than ~7 nm, and those give almost no heat at 300 kHz.
* **Area vs temperature is non-monotonic** at 30 mT: it rises as K(T) falls (more particles can switch),
  peaks (~100–250 °C with γ = 3), and falls to zero towards Tc. With γ = 1 the loss stays high up to
  ~700 °C, closer to what Almind et al. measured, so γ matters a lot and should be fitted, not assumed.

## Options and their limits

* `K_spread`: log-normal spread of K. Small (minor) loops get their heat from the soft tail, so use
  `n_K` ≥ 15 (default 21); with the earlier default of 5–7 the 30 mT heat could be off by up to 20×.
  Remaining sampling noise about ±5%.
* `alpha`: mean-field interactions, H_eff = H + αM (solved implicitly; ~30× slower). Realistic |α| is
  of order 0.01–0.1; fit it to a measured loop or take it from a Henkel plot.
* Below KV/kT ≈ 3 (near Tc, or small particles) the two-well picture is only qualitative.
* Above ~40 nm CoNi may not be single-domain.
