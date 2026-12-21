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
    "CoNi (50:50)":      (100.0, 8850.0, 5.0e4, 1000.0),
    "Cobalt":            (160.0, 8900.0, 1.0e5, 1388.0),
    "Nickel":            (55.0, 8900.0, 5.0e3, 627.0),
    "Iron":              (210.0, 7870.0, 4.8e4, 1043.0),
}

if "params" not in st.session_state:
    Ms, rho, K, Tc = PRESETS["Magnetite (Fe3O4)"]
    st.session_state.params = dict(Ms=Ms, rho=rho, K=K, Tc=Tc, d=18.0, tau0=5e-11, s=0.0)
P = st.session_state.params


def read_table(upload):
    """Read a 2+ column text/CSV file; returns numeric DataFrame."""
    raw = upload.getvalue().decode("utf-8", errors="ignore")
    df = pd.read_csv(io.StringIO(raw), sep=None, engine="python", comment="#")
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna()
    return df


H_TO_MT = {"mT": 1.0, "T": 1e3, "Oe": 0.1, "kA/m": 4e-7 * np.pi * 1e6, "A/m": 4e-7 * np.pi * 1e3}

# --------------------------------------------------------------------------
# Sidebar: particle parameters
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Particle")
    preset = st.selectbox("Load preset (placeholder values)", ["—"] + list(PRESETS))
    if preset != "—" and st.button("Apply preset"):
        Ms, rho, K, Tc = PRESETS[preset]
        P.update(Ms=Ms, rho=rho, K=K, Tc=Tc)
        st.rerun()
    P["Ms"] = st.number_input("Ms  [A·m²/kg = emu/g]", value=float(P["Ms"]), min_value=0.1)
    P["rho"] = st.number_input("Density  [kg/m³]", value=float(P["rho"]), min_value=100.0)
    P["K"] = st.number_input("K_eff  [J/m³]", value=float(P["K"]), min_value=1.0, format="%.4g")
    P["d"] = st.number_input("Diameter  [nm]", value=float(P["d"]), min_value=1.0)
    P["tau0"] = st.number_input("τ₀  [s] (Carrey: 5e-11, guideline: 1e-9)", value=float(P["tau0"]), format="%.1e")
    P["Tc"] = st.number_input("Curie temperature Tc  [K]", value=float(P["Tc"]))
    P.setdefault("s", 0.0)
    P["s"] = st.slider("Spread of K_eff (log-normal width)", 0.0, 1.2, float(P["s"]), 0.05,
                       help="0 = identical particles. Real powders: ~0.3-1. Estimate it from a VSM loop in tab 1.")
    P.setdefault("alpha", 0.0)
    P["alpha"] = st.number_input("Mean-field interaction α (H_eff = H + αM)", value=float(P["alpha"]),
                                 min_value=-0.3, max_value=0.3, step=0.005, format="%.3f",
                                 help="0 = no interactions. α < 0: neighbours oppose switching (demagnetising); "
                                      "α > 0: they help it. Used in tab 2 only (it makes each loop ~30x slower).")

    part = k.Particle(P["Ms"], P["rho"], P["K"], P["d"], P["tau0"])
    st.markdown("---")
    st.write(f"μ₀H_K = **{k.MU0 * part.HK * 1e3:.1f} mT**")
    st.write(f"KV/k_BT (300 K) = **{part.sigma(300):.1f}**")
    if part.sigma(300) < 3:
        st.warning("Barrier < 3 k_BT at room temperature: KME unreliable.")

tab_vsm, tab_ac, tab_sar, tab_T = st.tabs(
    ["1 · VSM → Ms, K", "2 · AC loops", "3 · SAR vs field", "4 · Temperature"])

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
    st.subheader("Dynamic loops: ellipse at low field → hysteresis at high field")
    c1, c2, c3 = st.columns(3)
    f_kHz = c1.number_input("Frequency [kHz]", value=300.0, min_value=0.001)
    T_ac = c2.number_input("Temperature [K]", value=300.0, min_value=1.0)
    fields = c3.text_input("Field amplitudes μ₀Hmax [mT], comma-separated", "10, 30, 60, 90")
    Hlist = [float(x) for x in fields.split(",") if x.strip()]

    meas = st.file_uploader("Optional: measured AC loop (columns μ₀H [mT], M [A·m²/kg])", key="ac")

    fig = go.Figure()
    rows = []
    for Hm in Hlist:
        r = k.simulate_loop(part, Hm, f_kHz * 1e3, T_ac, K_spread=P['s'], alpha=P['alpha'])
        Mm = r.M / part.density
        fig.add_trace(go.Scatter(x=np.append(r.H_mT, r.H_mT[0]), y=np.append(Mm, Mm[0]),
                                 mode="lines", name=f"model {Hm:g} mT"))
        rows.append({"μ₀Hmax [mT]": Hm, "loop shape": k.loop_regime(r), "SAR KME [W/g]": round(r.SAR, 2),
                     "SAR LRT [W/g]": round(k.lrt_SAR(part, Hm, f_kHz * 1e3, T_ac), 2),
                     "Hmax/H_K": round(r.h, 2), "ξ": round(r.xi, 2), "KV/k_BT": round(r.sigma, 1),
                     "warnings": "; ".join(r.warnings)})
    if meas:
        dm = read_table(meas)
        fig.add_trace(go.Scatter(x=dm.iloc[:, 0], y=dm.iloc[:, 1], mode="markers",
                                 marker=dict(size=4), name="measured"))
    fig.update_layout(xaxis_title="μ₀H [mT]", yaxis_title="M [A·m²/kg]", height=520)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(rows), width="stretch")
    st.caption("ξ < 1 and Hmax/H_K ≪ 1 → LRT regime (KME and LRT agree). "
               "Hmax/H_K ≳ 0.5 → Stoner–Wohlfarth regime (LRT overestimates).")

# --------------------------------------------------------------------------
# 3. SAR vs field
# --------------------------------------------------------------------------
with tab_sar:
    st.subheader("Heating vs field amplitude: where LRT breaks down")
    c1, c2 = st.columns(2)
    f3 = c1.number_input("Frequency [kHz] ", value=300.0, min_value=0.001)
    Hmax3 = c2.number_input("Max field [mT]", value=100.0, min_value=1.0)
    Hs = np.linspace(1, Hmax3, 25)
    sar = [k.simulate_loop(part, h, f3 * 1e3, 300, n_steps=400, K_spread=P['s'], n_K=15).SAR for h in Hs]
    lrt = [k.lrt_SAR(part, h, f3 * 1e3, 300) for h in Hs]
    fig = go.Figure([go.Scatter(x=Hs, y=sar, name="KME (unified)"),
                     go.Scatter(x=Hs, y=lrt, name="LRT", line=dict(dash="dash"))])
    fig.update_layout(xaxis_title="μ₀Hmax [mT]", yaxis_title="SAR [W/g]", height=480,
                      yaxis_range=[0, max(sar) * 1.5])
    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
# 4. Temperature
# --------------------------------------------------------------------------
with tab_T:
    st.subheader("Extrapolate to reactor temperature")
    st.markdown("Ms(T) from your M(T) data (or Bloch law with Tc); "
                "K(T) = K(300 K)·[Ms(T)/Ms(300 K)]³ (Callen–Callen, uniaxial).")
    c1, c2, c3, c4 = st.columns(4)
    gamma = c4.number_input("γ in K ∝ Ms^γ", value=3.0, min_value=1.0, max_value=10.0,
                            help="2 = shape anisotropy; 3 = uniaxial single-ion; 10 = cubic K1. Callen & Callen (1966) say 3d metals like Co, Ni do NOT follow these laws, so treat γ as a fit parameter, or derive K(T) from coercivity measured at temperature.")
    f4 = c1.number_input("Frequency [kHz]  ", value=300.0, min_value=0.001)
    H4 = c2.number_input("Field μ₀Hmax [mT]", value=30.0, min_value=0.1)
    Tmax = c3.number_input("Max temperature [°C]", value=600.0)
    mt = st.file_uploader("Optional M(T) file (columns T [°C], M [any units])", key="mt")
    table, beta = None, None
    Tc_use = P["Tc"]
    if mt:
        d = read_table(mt)
        table = (d.iloc[:, 0].to_numpy() + 273.15, d.iloc[:, 1].to_numpy())
        st.warning("M measured at 30 mT is NOT Ms: in a randomly oriented, partly blocked powder it mixes Ms(T), K(T) and unblocking (Hopkinson peak). Only the tail just below Tc approximates Ms(T).")
        if st.checkbox("Guideline mode: fit M = A(1 - T/Tc)^β to the tail and use that power law", True):
            Tmin_C = st.number_input("Fit tail above [°C]", value=700.0)
            try:
                A_, Tc_use, beta = k.fit_Tc_beta(table[0], table[1], Tmin_C + 273.15)
                st.success(f"Fit: Tc = {Tc_use - 273.15:.0f} °C, β = {beta:.3f}")
            except Exception as e:
                st.error(f"Tail fit failed ({e}); using the data directly.")
                beta = None
    Ts = np.linspace(300, Tmax + 273.15, 20)
    out = []
    for T in Ts:
        pT = k.particle_at_T(part, T, Tc=Tc_use, MsT_table=table, n=gamma, beta=beta)
        if pT.Ms_mass <= 0.01:
            out.append((T, 0, 0, 0, 0)); continue
        r = k.simulate_loop(pT, H4, f4 * 1e3, T, n_steps=400, K_spread=P['s'], n_K=15)
        out.append((T, r.SAR, pT.sigma(T), pT.Ms_mass, pT.K_eff))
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
