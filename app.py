"""
app.py - Streamlit interface for the unified AC hysteresis (KME) model.
Run:  streamlit run app.py
"""
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import kme_engine as k

# Plain-language guide shown in tab 0 (same text as the "How to use" section of README.md)
HOW_TO_USE = r"""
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
| **Spread of diameter** | Are all particles the same size (0) or a range (0.15 to 0.35)? | Your TEM size histogram |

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
"""

st.set_page_config(page_title="AC hysteresis model", layout="wide")
st.title("Unified AC hysteresis model (KME)")
st.caption("Single-domain particles, effective uniaxial K, random easy axes (powder). "
           "After Carrey et al., J. Appl. Phys. 109, 083921 (2011).")

# --------------------------------------------------------------------------
# Material database (PLACEHOLDERS - replace with your own VSM values)
# --------------------------------------------------------------------------
PRESETS = {
    #            Ms [Am2/kg], rho [kg/m3], K_eff [J/m3], Tc [K]
    "Magnetite (Fe3O4)": (80.0, 5170.0, 1.3e4, 858.0),
    "CoNi (50:50)":      (100.0, 8850.0, 3.0e4, 1123.0),   # K from Almind 2021 Hc; Tc = 850 C
    "Cobalt":            (160.0, 8900.0, 1.0e5, 1388.0),
    "Nickel":            (55.0, 8900.0, 5.0e3, 627.0),
    "Iron":              (210.0, 7870.0, 4.8e4, 1043.0),
    # NOT a placeholder: fitted to AJ's 15 Dec AC loops (RF-resin-coated HTMD magnetite,
    # htmd_test/fit_htmd.py). Also sets diameter 20.6 nm (number median), K spread 0, size spread 0.67.
    # The fit found only 35 % of the measured mass is magnetic: model M is per kg of magnetite.
    "Magnetite, fitted to 15 Dec AC loops": (80.0, 5170.0, 1.58e4, 858.0,
                                              dict(d=20.6, s=0.0, ds=0.67, tau0=5e-11)),
}

if "params" not in st.session_state:
    Ms, rho, K, Tc = PRESETS["CoNi (50:50)"][:4]
    st.session_state.params = dict(Ms=Ms, rho=rho, K=K, Tc=Tc, d=25.0, tau0=5e-11, s=0.4, ds=0.0)
P = st.session_state.params


def read_table(upload):
    """Read a 2+ column text/CSV file; returns numeric DataFrame."""
    raw = upload.getvalue().decode("utf-8", errors="ignore")
    df = pd.read_csv(io.StringIO(raw), sep=None, engine="python", comment="#")
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna()
    return df


H_TO_MT = {"mT": 1.0, "T": 1e3, "Oe": 0.1, "kA/m": 4e-7 * np.pi * 1e6, "A/m": 4e-7 * np.pi * 1e3}

# --------------------------------------------------------------------------
# Cached calculations: the same inputs are never computed twice
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=2000)
def loop_cached(pt, B, f, T, s, alpha, n_steps=600, n_K=31, ds=0.0):
    """pt = (Ms, rho, K, d, tau0). Returns plain data so Streamlit can cache it."""
    part_ = k.Particle(*pt)
    r = k.simulate_loop(part_, B, f, T, n_steps=n_steps, n_angles=16, K_spread=s, n_K=n_K, alpha=alpha,
                        d_spread=ds)
    return dict(H_mT=r.H_mT, M=r.M, SAR=r.SAR, regime=k.loop_regime(r), h=r.h, xi=r.xi,
                sigma=r.sigma, warnings=list(r.warnings))


def ptuple(p):
    return (float(p.Ms_mass), float(p.density), float(p.K_eff), float(p.d_nm), float(p.tau0))


def stale_note(key, now):
    """Tell the user when the inputs changed since the last Run of this tab."""
    if key in st.session_state and st.session_state[key] != now:
        st.info("Inputs have changed since this result was calculated. Press **Run** to update it.")


# --------------------------------------------------------------------------
# Sidebar: particle parameters
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Particle")
    preset = st.selectbox("Load preset (literature placeholders, plus your fitted magnetite)",
                          ["—"] + list(PRESETS))
    if preset != "—" and st.button("Apply preset"):
        Ms, rho, K, Tc = PRESETS[preset][:4]
        P.update(Ms=Ms, rho=rho, K=K, Tc=Tc)
        if len(PRESETS[preset]) > 4:
            P.update(PRESETS[preset][4])
        st.rerun()
    P.setdefault("s", 0.4)
    P.setdefault("ds", 0.0)
    P.setdefault("alpha", 0.0)
    with st.form("particle_form"):
        st.caption("Change as many values as you like, then press **Apply**. Nothing is calculated "
                   "until you press **Run** in a tab.")
        Ms_ = st.number_input("Ms  [A·m²/kg = emu/g]", value=float(P["Ms"]), min_value=0.1)
        rho_ = st.number_input("Density  [kg/m³]", value=float(P["rho"]), min_value=100.0)
        K_ = st.number_input("K_eff  [J/m³]", value=float(P["K"]), min_value=1.0, format="%.4g")
        d_ = st.number_input("Diameter  [nm]", value=float(P["d"]), min_value=1.0)
        tau0_ = st.number_input("τ₀  [s] (Carrey: 5e-11, guideline: 1e-9)", value=float(P["tau0"]), format="%.1e")
        Tc_ = st.number_input("Curie temperature Tc  [K]  (°C + 273)", value=float(P["Tc"]),
                              help="In KELVIN. 850 °C = 1123 K.")
        s_ = st.slider("Spread of K_eff (log-normal width)", 0.0, 1.2, float(P["s"]), 0.05,
                       help="0 = identical particles: then the loop jumps from a closed line to a full loop at one "
                            "field (≈ coercive field). Real powders: ~0.3-1, which makes the change gradual. "
                            "Estimate it from a VSM loop in tab 1. Above 0 every calculation takes ~20-30x longer.")
        ds_ = st.slider("Spread of diameter (log-normal width, TEM)", 0.0, 0.8, float(P["ds"]), 0.05,
                        help="0 = all particles the same size. Typical TEM size distributions: 0.15-0.35 "
                             "(the 15 Dec magnetite fit needed 0.67). Diameter above is then the median "
                             "(number) size. Averaged over 201 sizes; fast unless α ≠ 0.")
        a_ = st.number_input("Mean-field interaction α (H_eff = H + αM)", value=float(P["alpha"]),
                             min_value=-0.3, max_value=0.3, step=0.005, format="%.3f",
                             help="0 = no interactions. α < 0: neighbours oppose switching (demagnetising); "
                                  "α > 0: they help it. Used in tab 2 only (it makes each loop ~30x slower).")
        if st.form_submit_button("Apply", type="primary"):
            P.update(Ms=Ms_, rho=rho_, K=K_, d=d_, tau0=tau0_, Tc=Tc_, s=s_, ds=ds_, alpha=a_)
            st.rerun()
    if Tc_ < 400:
        st.warning("Tc looks like °C. The box is in kelvin (°C + 273).")

    part = k.Particle(P["Ms"], P["rho"], P["K"], P["d"], P["tau0"])
    st.markdown("---")
    st.write(f"μ₀H_K = **{k.MU0 * part.HK * 1e3:.1f} mT**")
    st.write(f"KV/k_BT (300 K) = **{part.sigma(300):.1f}**")
    if part.sigma(300) < 3:
        st.warning("Barrier < 3 k_BT at room temperature: KME unreliable.")

tab_help, tab_vsm, tab_ac, tab_sar, tab_T = st.tabs(
    ["0 · How to use", "1 · VSM → Ms, K", "2 · AC loops", "3 · SAR vs field", "4 · Temperature"])

# --------------------------------------------------------------------------
# 0. How to use
# --------------------------------------------------------------------------
with tab_help:
    st.markdown(HOW_TO_USE)

# --------------------------------------------------------------------------
# 1. VSM
# --------------------------------------------------------------------------
with tab_vsm:
    st.subheader("Get Ms and K_eff from a quasi-static VSM loop")
    up = st.file_uploader("VSM loop file (columns: field, magnetisation)", key="vsm")
    if up:
        df = read_table(up)
        c1, c2, c3, c4 = st.columns(4)
        hcol = c1.selectbox("Field column", df.columns, 0)
        mcol = c2.selectbox("Magnetisation column", df.columns, min(1, len(df.columns) - 1))
        hunit = c3.selectbox("Field unit", list(H_TO_MT), 0)
        munit = c4.selectbox("Magnetisation unit", ["A·m²/kg (emu/g)", "emu (needs mass)"])
        mass_mg = None
        if munit.startswith("emu ("):
            mass_mg = st.number_input("Magnetic mass in sample [mg]", value=1.0)
        H = df[hcol].to_numpy() * H_TO_MT[hunit]
        M = df[mcol].to_numpy()
        if mass_mg:
            M = M * 1e-3 / (mass_mg * 1e-6)
        nums = k.loop_numbers(H, M)
        las = k.law_of_approach(H, M, st.slider("Law-of-approach fit: use |H| above this fraction of Hmax", 0.2, 0.9, 0.5))

        fig = go.Figure(go.Scatter(x=H, y=M, mode="lines", name="VSM"))
        fig.update_layout(xaxis_title="μ₀H [mT]", yaxis_title="M [A·m²/kg]", height=420)
        st.plotly_chart(fig, width="stretch")

        c1, c2, c3 = st.columns(3)
        c1.metric("Hc [mT]", f"{nums['Hc_mT']:.2f}")
        c2.metric("Mr / Ms", f"{nums['Mr'] / las['Ms']:.3f}", help="0.5 expected for ideal random uniaxial particles")
        c3.metric("Ms (approach fit)", f"{las['Ms']:.2f}")

        if not np.isfinite(nums["Mr"]) or nums["Mr"] / las["Ms"] < 0.05:
            st.error("No remanence: these particles are superparamagnetic on the VSM timescale. "
                     "The VSM gives Ms but NOT K. Get K_eff by fitting the AC loops (tab 2) instead.")
        st.markdown("**K_eff estimates**")
        t_meas = st.number_input("Duration of one VSM loop [s] (sets the 'frequency' of the VSM)", value=600.0)
        Kc = k.K_from_Hc(nums["Hc_mT"], las["Ms"], P["rho"], P["d"], 300, t_meas, P["tau0"], float(np.max(np.abs(H))))
        K_las = k.K_from_HK(las["HK_mT"], las["Ms"], P["rho"]) if np.isfinite(las["HK_mT"]) else np.nan
        st.table(pd.DataFrame({
            "Method": ["Hc, T = 0 (Hc = 0.48 H_K)", "Hc, thermal (Carrey κ formula)", "Law of approach (b = H_K²/15)"],
            "K_eff [J/m³]": [f"{Kc['K_T0']:.3g}", f"{Kc['K_thermal']:.3g}", f"{K_las:.3g}"]}))
        st.caption("The thermal Hc method is the most physical at room temperature; "
                   "the law-of-approach value is an independent cross-check.")
        st.markdown("**Spread of K_eff from the loop shape**")
        st.caption("Steep switching = similar particles; gentle slope = a mix. Reliable up to a spread of about 0.8. Takes ~20 s.")
        if st.button("Estimate spread"):
            with st.spinner("Fitting loop shape..."):
                e = k.estimate_K_spread(H, M, float(las["Ms"]), P["rho"], P["d"], 300, t_meas, P["tau0"])
            st.session_state.spread_est = e
        if "spread_est" in st.session_state:
            e = st.session_state.spread_est
            st.write(f"Estimated spread = **{e['spread']:.2f}**, median K_eff = **{e['K_median']:.3g} J/m³**")
            if st.button("Use this spread and median K"):
                P.update(s=float(e["spread"]), K=float(e["K_median"]), Ms=float(las["Ms"]))
                st.rerun()
        choice = st.radio("Send to model", ["Hc thermal", "Hc T=0", "Law of approach"], horizontal=True)
        if st.button("Use Ms and this K_eff"):
            Kpick = {"Hc thermal": Kc["K_thermal"], "Hc T=0": Kc["K_T0"], "Law of approach": K_las}[choice]
            if np.isfinite(Kpick):
                P.update(Ms=float(las["Ms"]), K=float(Kpick))
                st.rerun()
            else:
                st.error("That K estimate could not be computed for this loop.")
    else:
        st.info("Upload a VSM loop, or type Ms and K_eff in the sidebar.")

# --------------------------------------------------------------------------
# 2. AC loops
# --------------------------------------------------------------------------
with tab_ac:
    st.subheader("Dynamic loops: how the loop changes with field amplitude")
    with st.form("ac_form"):
        c1, c2, c3 = st.columns(3)
        f_kHz = c1.number_input("Frequency [kHz]", value=300.0, min_value=0.001)
        T_ac = c2.number_input("Temperature [K]", value=300.0, min_value=1.0)
        fields = c3.text_input("Field amplitudes μ₀Hmax [mT], comma-separated", "5, 10, 20, 30, 90")
        run_ac = st.form_submit_button("Run", type="primary")
    meas = st.file_uploader("Optional: measured AC loop (columns μ₀H [mT], M [A·m²/kg])", key="ac")
    try:
        Hlist = tuple(float(x) for x in fields.split(",") if x.strip())
    except ValueError:
        Hlist = ()
        st.error("Field amplitudes must be numbers separated by commas, e.g. 10, 30, 90")
    now = (ptuple(part), f_kHz, T_ac, Hlist, P["s"], P["alpha"], P["ds"])
    if run_ac and Hlist:
        st.session_state.ac_inputs = now
    if "ac_inputs" in st.session_state:
        stale_note("ac_inputs", now)
        pt, f_, T_, Hl, s_run, a_run, ds_run = (tuple(st.session_state.ac_inputs) + (0.0,))[:7]
        fig = go.Figure()
        rows = []
        with st.spinner("Calculating loops... (about 5-10 s per field with a spread)"):
            for Hm in Hl:
                r = loop_cached(pt, Hm, f_ * 1e3, T_, s_run, a_run, ds=ds_run)
                Mm = r["M"] / pt[1]
                fig.add_trace(go.Scatter(x=np.append(r["H_mT"], r["H_mT"][0]), y=np.append(Mm, Mm[0]),
                                         mode="lines", name=f"model {Hm:g} mT"))
                rows.append({"μ₀Hmax [mT]": Hm, "loop shape": r["regime"], "SAR KME [W/g]": round(r["SAR"], 2),
                             "SAR LRT [W/g]": round(k.lrt_SAR(k.Particle(*pt), Hm, f_ * 1e3, T_), 2),
                             "Hmax/H_K": round(r["h"], 2), "ξ": round(r["xi"], 2), "KV/k_BT": round(r["sigma"], 1),
                             "warnings": "; ".join(r["warnings"])})
        if meas:
            dm = read_table(meas)
            fig.add_trace(go.Scatter(x=dm.iloc[:, 0], y=dm.iloc[:, 1], mode="markers",
                                     marker=dict(size=4), name="measured"))
        fig.update_layout(xaxis_title="μ₀H [mT]", yaxis_title="M [A·m²/kg]", height=520)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.DataFrame(rows), width="stretch")
        st.caption("ξ ≪ 1 → linear-response ellipse (KME and LRT agree). "
                   "ξ > 1 → non-linear loop; LRT is no longer valid and overestimates the heat.")
    else:
        st.info("Set the values above and press **Run**.")

# --------------------------------------------------------------------------
# 3. SAR vs field
# --------------------------------------------------------------------------
with tab_sar:
    st.subheader("Heating vs field amplitude: where LRT breaks down")
    with st.form("sar_form"):
        c1, c2 = st.columns(2)
        f3 = c1.number_input("Frequency [kHz] ", value=300.0, min_value=0.001)
        Hmax3 = c2.number_input("Max field [mT]", value=100.0, min_value=1.0)
        run_sar = st.form_submit_button("Run", type="primary")
    now = (ptuple(part), f3, Hmax3, P["s"], P["ds"])
    if run_sar:
        st.session_state.sar_inputs = now
    if "sar_inputs" in st.session_state:
        stale_note("sar_inputs", now)
        pt, f_, Hm_, s_run, ds_run = (tuple(st.session_state.sar_inputs) + (0.0,))[:5]
        Hs = np.linspace(1, Hm_, 13)
        bar = st.progress(0.0, text="Calculating...")
        sar = []
        for i, h in enumerate(Hs):
            sar.append(loop_cached(pt, float(h), f_ * 1e3, 300.0, s_run, 0.0, 400, n_K=21, ds=ds_run)["SAR"])
            bar.progress((i + 1) / len(Hs), text=f"Calculating... {i + 1}/{len(Hs)}")
        bar.empty()
        lrt = [k.lrt_SAR(k.Particle(*pt), h, f_ * 1e3, 300) for h in Hs]
        fig = go.Figure([go.Scatter(x=Hs, y=sar, name="KME (unified)"),
                         go.Scatter(x=Hs, y=lrt, name="LRT", line=dict(dash="dash"))])
        fig.update_layout(xaxis_title="μ₀Hmax [mT]", yaxis_title="SAR [W/g]", height=480,
                          yaxis_range=[0, max(max(sar), 1e-9) * 1.5])
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Set the values above and press **Run**.")

# --------------------------------------------------------------------------
# 4. Temperature
# --------------------------------------------------------------------------
with tab_T:
    st.subheader("Extrapolate to reactor temperature")
    st.markdown("Ms(T) = Ms(25 °C)·[(1 − T/Tc)/(1 − T_RT/Tc)]^β (guideline power law; Tc and β from your "
                "heating curve if you upload it). K(T) = K(25 °C)·[Ms(T)/Ms(25 °C)]^γ.")
    mt = st.file_uploader("Optional heating curve M(T) (columns T [°C], M [any units])", key="mt")
    with st.form("T_form"):
        c1, c2, c3, c4, c5 = st.columns(5)
        f4 = c1.number_input("Frequency [kHz]  ", value=300.0, min_value=0.001)
        H4 = c2.number_input("Field μ₀Hmax [mT]", value=30.0, min_value=0.1)
        Tmax = c3.number_input("Max temperature [°C]", value=600.0)
        gamma = c4.number_input("γ in K ∝ Ms^γ", value=2.0, min_value=0.0, max_value=10.0,
                                help="NOT known for CoNi. Callen & Callen (1966) say 3d metals like Co and Ni do not "
                                     "follow their 3 / 10 laws. 2 = shape anisotropy (default); the Almind 2021 CoNi data "
                                     "suggested about 1. Try 1, 2 and 3 and see how much the answer moves.")
        beta_in = c5.number_input("β (if no file)", value=0.4, min_value=0.1, max_value=1.0,
                                  help="Critical exponent. Replaced by the fitted value when you upload a heating curve.")
        Tmin_C = st.number_input("Heating curve: fit the tail above [°C]", value=700.0)
        run_T = st.form_submit_button("Run", type="primary")
    table, beta, Tc_use = None, None, P["Tc"]
    if mt:
        d = read_table(mt)
        table = (d.iloc[:, 0].to_numpy() + 273.15, d.iloc[:, 1].to_numpy())
        st.info("The heating curve is used for Tc and β only (tail fit), not as Ms(T) or m_eq: M measured at "
                "30 mT in a powder mixes Ms(T), K(T) and unblocking (Hopkinson peak).")
        try:
            A_, Tc_use, beta = k.fit_Tc_beta(table[0], table[1], Tmin_C + 273.15)
            st.success(f"Fit: Tc = {Tc_use - 273.15:.0f} °C, β = {beta:.3f}")
        except Exception as e:
            st.error(f"Tail fit failed ({e}); using Tc from the sidebar and β = {beta_in}.")
            beta = None
    if beta is None:
        beta = beta_in
    now = (ptuple(part), f4, H4, Tmax, gamma, float(beta), float(Tc_use), P["s"], mt is not None, P["ds"])
    if run_T:
        st.session_state.T_inputs = now
        st.session_state.T_table = table
    if "T_inputs" in st.session_state:
        stale_note("T_inputs", now)
        pt, f_, H_, Tmax_, g_, b_, Tc_, s_run, _, ds_run = (tuple(st.session_state.T_inputs) + (0.0,))[:10]
        table_run = st.session_state.get("T_table")
        p0 = k.Particle(*pt)
        Ts = np.linspace(300, Tmax_ + 273.15, 13)
        out = []
        bar = st.progress(0.0, text="Calculating...")
        for i, T in enumerate(Ts):
            pT = k.particle_at_T(p0, T, Tc=Tc_, n=g_, beta=b_)
            if pT.Ms_mass <= 0.01:
                out.append((T, 0, 0, 0, 0))
            else:
                r = loop_cached(ptuple(pT), H_, f_ * 1e3, float(T), s_run, 0.0, 400, n_K=21, ds=ds_run)
                out.append((T, r["SAR"], pT.sigma(T), pT.Ms_mass, pT.K_eff))
            bar.progress((i + 1) / len(Ts), text=f"Calculating... {i + 1}/{len(Ts)}")
        bar.empty()
        o = pd.DataFrame(out, columns=["T [K]", "SAR [W/g]", "KV/kBT", "Ms [Am2/kg]", "K [J/m3]"])
        o["T [°C]"] = o["T [K]"] - 273.15
        fig = go.Figure(go.Scatter(x=o["T [°C]"], y=o["SAR [W/g]"], name="SAR"))
        bad = o[o["KV/kBT"] < 3]
        if len(bad):
            fig.add_vrect(x0=bad["T [°C]"].min(), x1=o["T [°C]"].max(), opacity=0.12, line_width=0,
                          annotation_text="KV/kBT < 3: check with LLG")
        fig.update_layout(xaxis_title="T [°C]", yaxis_title="SAR [W/g]", height=460)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(o.round(3), width="stretch")

        if table_run is not None:
            st.markdown("**Check: does the model reproduce your heating curve?**")
            st.caption("Model M(T) in a constant field equal to the field above, heated at 10 K/min from a "
                       "demagnetised state, compared with your measured curve (both scaled to 1 at their maximum).")
            Tg = np.linspace(table_run[0].min(), min(table_run[0].max(), Tc_ - 1), 40)
            mod = k.field_heating_curve(p0, Tg, B_mT=H_, Tc=Tc_, beta=b_, gamma=g_)
            fig = go.Figure([go.Scatter(x=table_run[0] - 273.15, y=table_run[1] / np.max(table_run[1]),
                                        mode="markers", marker=dict(size=4), name="measured"),
                             go.Scatter(x=Tg - 273.15, y=mod / max(np.max(mod), 1e-12), name="model")])
            fig.update_layout(xaxis_title="T [°C]", yaxis_title="M / max", height=400)
            st.plotly_chart(fig, width="stretch")
    else:
        st.info("Set the values above and press **Run**.")
