# Unified AC hysteresis loop model (CoNi nanoparticles)

One rate equation that gives the dynamic M(H) loop, and so the heat per cycle, of
single-domain magnetic nanoparticles in an AC field, at any field amplitude and
temperature. Physics from Carrey, Mehdaoui & Respaud, *J. Appl. Phys.* 109, 083921
(2011); structure from the group's *Guidelines for the Unified AC Hysteresis Loop Model*.

## How to use this model (the simple version)

### What the model does, in one picture

Each nanoparticle is a tiny compass needle sitting in one of **two valleys** (pointing "up" or
"down" along its easy axis). A **hill** separates the valleys. The AC field tilts the landscape back
and forth thousands of times a second. Heat (temperature) shakes the needle so it can hop over the hill.

* If the needle hops **late**, the magnetisation lags behind the field. On a plot of M against H this
  makes a **loop**, and **the area inside the loop is the heat** given off each cycle.
* If it never hops, M just follows H back and forth on one line: **no area, no heat** (lossless).

The model counts, at every moment, how many needles are in each valley, using one equation
(your professor's): *the population moves towards where it wants to be (n_eq) at a speed set by
how high the hill is (τ_eff)*. Hill height comes from K (anisotropy), the particle size and the field.

### The inputs (left sidebar)

| Input | Simple meaning | Where you get it |
|---|---|---|
| **Ms** | How strong each needle is | VSM loop: magnetisation at high field, per gram of **metal** (not of sample) |
| **Density** | kg per m³ of the metal | Book value (CoNi ≈ 8850) |
| **K_eff** | How tall the hill is per unit volume ("hardness") | Tab 1, from the VSM coercivity |
| **Diameter** | Particle size | TEM or XRD |
| **τ₀** | How often the needle "tries" to hop | Leave at 5e-11 s (Carrey). Guideline says 1e-9; results change only a little |
| **Tc** | Temperature where magnetism disappears | Your heating curve (tab 4 fits it) |
| **Spread of K** | Are all particles the same (0) or a mix (0.3 to 1)? | Tab 1 "Estimate spread", or try 0.3 to 0.5 |
| **Spread of diameter** | Are all particles the same size (0) or a range (TEM usually 0.15 to 0.35; your 15 Dec magnetite fit needed 0.67)? | Your TEM size histogram |

**Why the spreads matter:** with identical particles every needle flips at the same field (about the coercive field), so the loop jumps from a flat line to a full loop between roughly 15 and 25 mT. Real powders are a mix, so they start flipping a few at a time and the loop opens gradually. Keep the K spread above 0 (default 0.4) unless you have a reason not to.
| **α** | Do neighbours push or pull? (0 = ignore) | Leave 0 unless fitting a measured loop. Slow |

The preset values are **placeholders**. Replace them with your own sample's numbers.

**Nothing runs until you ask.** Change the sidebar values, press **Apply**, then press **Run** in the tab you want. Only that tab calculates. Results you have already run are remembered, so going back to earlier settings is instant. If you change inputs after a run, the tab tells you to press Run again.

### Tab by tab

**0 · How to use**: this page.

**1 · VSM → Ms, K**: *"Tell me about my particles."*
Upload a VSM loop (two columns: field, magnetisation). You get Hc, Mr/Ms and Ms, and three
estimates of K. Click **Use Ms and this K_eff** to send them to the sidebar.
* Mr/Ms near 0.5 means the particles are blocked, and K from coercivity is trustworthy.
* Mr/Ms near 0 means the VSM can give you Ms but **not** K. Get K by matching an AC loop in tab 2 instead.

**2 · AC loops**: *"Show me the loop at these fields."*
Type field amplitudes (e.g. `10, 30, 60, 90`), frequency and temperature. Each line is one loop.
* **Bigger area = more heat.** The table gives SAR (W/g) and a plain-language **loop shape**:
  *lossless*, *ellipse*, *near-elliptical*, *open loop*, *saturated*.
* **ξ** (xi) tells you whether the simple theory (LRT) is allowed: ξ much less than 1 means yes.
  At ξ > 1 trust the KME column, not the LRT column.
* **KV/kBT** is hill height divided by shaking strength. Below 3 the model is only rough (a warning appears).
* Upload a measured AC loop to overlay it. If it doesn't match, change K, the spread or α.

**3 · SAR vs field**: *"How does heating grow as I turn up the field?"*
Solid line = this model. Dashed line = the simple theory (LRT). They agree only at very small fields.
Where the dashed line shoots up, LRT has broken down. Use the solid line.

**4 · Temperature**: *"What happens when the reactor heats up?"*
Choose frequency, field and the highest temperature. The model shrinks Ms and K as T rises and
recomputes the heat at each temperature.
* **γ** controls how fast K falls with temperature. It is **not known for CoNi**. Try 1, 2 and 3 and
  see how much the answer changes; that spread is your uncertainty.
* Upload your **heating curve** (T in °C, M). The app fits Tc and β to the high-T tail (guideline Part 2)
  and draws the model's own heating curve on top of yours. If the two shapes agree, the temperature
  part of the model is working.
* The grey shaded zone (KV/kBT < 3) is where the model is only qualitative.

### A first session, step by step

1. Sidebar: choose the **CoNi** preset, set your particle **diameter**.
2. Tab 1: upload your room-temperature VSM loop, then **Use Ms and this K_eff**.
3. Tab 2: type `30, 90` and look at the loop shapes and SAR.
4. Tab 4: upload the 30 mT heating curve, read off Tc and β, and compare the two heating curves.
5. If you have a measured AC loop, overlay it in tab 2 and adjust the spread until they match.

### Running it yourself

`pip install -r requirements.txt`, then `streamlit run app.py`.
`python check_physics.py` re-runs the five checks against Carrey's paper.
`python guideline_check.py` re-runs the guideline's 30 mT / 90 mT test and the temperature figures.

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
K(T) = K_RT (Ms/Ms_RT)^γ, H_K = 2K/μ0Ms, random-orientation integral. τ0 is an input: the app
starts at Carrey's 5e-11 s; the guideline's 1e-9 s is used in `guideline_check.py`.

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

## Line-then-sudden-loop (supervisor's comment, 23 Dec)

With identical particles the model switches almost all at once: for 20 nm CoNi (K = 3×10⁴ J/m³) the
loss is ~0 up to 15 mT and jumps to a full loop by 25 mT. The threshold is the coercive field:
μ0H_K = 2K/Ms = 67 mT, 0.48 H_K = 32 mT without temperature, 24 mT with thermal activation at
300 kHz (Carrey Eq. 24). Thermal switching is in the model (it lowers 32 → 24 mT and smooths the
jump over ~10 mT), but with KV/kT = 30 it is too weak to make the change gradual. A real powder
switches gradually because its particles have a spread of switching fields: K (shape, strain,
surface) and size. `threshold_check.py` / `fig4_threshold.png` compare identical particles, a K
spread of 0.5 and a size spread of 0.3 at 5, 10, 20, 30 and 90 mT. With the K spread the loss rises
smoothly (0.045, 0.26, 1.2, 2.3, 5.7 J/kg). (The size-spread row of that figure was computed with too
few sizes and is not reliable; see `d_spread` below.) Interactions (α) would broaden it further.

## Test on real data: 15 Dec RF-resin-coated HTMD magnetite (`htmd_test/`)

`htmd_test/fit_htmd.py` fits K, median diameter, size spread and the magnetic mass fraction to
3 of the 18 reference-fill loops (300 kHz at 4, 12, 24 kA/m), with Ms = 80 A·m²/kg, ρ = 5170 kg/m³,
τ0 = 5e-11 s fixed. Result: K = 1.58e4 J/m³, number-median d = 20.6 nm, size spread 0.67, magnetic
fraction 0.35. It then predicts the other 15 loops (fig6_size_spread_fit_predict.png, fit_log3.txt):
most areas within ~20 %, and the measured near-independence of frequency is reproduced. Weakest:
233 kHz at 4 and 8 kA/m (model 0.59 and 2.59 mJ/kg vs measured 0.24 and 1.45). Identical particles
(fig5_v1_identical_size.png) failed completely below 16 kA/m. Caveats: the spread is broader than
typical TEM, and 0.35 is a low magnetic fraction; a TEM histogram would test both. The app has
this as the preset "Magnetite, fitted to 15 Dec AC loops".

## Options and their limits

* `K_spread`: log-normal spread of K. Small (minor) loops get their heat from the soft tail, so use
  `n_K` ≥ 15 (default 21); with the earlier default of 5–7 the 30 mT heat could be off by up to 20×.
  Remaining sampling noise about ±5%. The app uses n_K = 31 (AC tab) and 21 (SAR, temperature tabs).
* `d_spread`: log-normal size spread (number distribution; volume-weighted median d·exp(3s²)).
  Averaged over `n_d` = 201 sizes. With 13–41 sizes the minor-loop loss jumped by up to 10×,
  because τ is exponential in d³ and the heat comes from a narrow band of sizes. With K fixed, H_K
  is the same for every size, so all sizes share one energy landscape and run as one array:
  201 sizes cost about as much as one (not with α ≠ 0, which falls back to a coarse slow path).
* `alpha`: mean-field interactions, H_eff = H + αM (solved implicitly; ~30× slower). Realistic |α| is
  of order 0.01–0.1; fit it to a measured loop or take it from a Henkel plot.
* Below KV/kT ≈ 3 (near Tc, or small particles) the two-well picture is only qualitative.
* Above ~40 nm CoNi may not be single-domain.
