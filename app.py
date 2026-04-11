"""
ColorAI v3 — Streamlit Interface
Run: streamlit run app.py
Features: Predict, Similar, Optimize, Correct, Dashboard, Train
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import os, sys, json, csv, math, random, tempfile
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.qtx_parser import parse_qtx, xyz_to_lab, reflectance_to_KS
from utils.db_connector import DatacolorDB
from models.engine_v2 import RecipePredictor, SimilaritySearch, CorrectionPredictor, build_features, WAVELENGTHS_DB
from models.simulator import KSSimulator, SmartGA, spectrum_to_lab, delta_e_cie76

# ================================================================
# CONFIG
# ================================================================
st.set_page_config(page_title="ColorAI", page_icon="🎨", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;700&family=JetBrains+Mono:wght@400;500&display=swap');
.stApp{font-family:'DM Sans',sans-serif}
.dye-bar{min-height:36px;border-radius:6px;display:flex;align-items:center;padding:6px 12px;color:white;font-size:.82rem;font-weight:500;font-family:'JetBrains Mono',monospace;margin:6px 0;width:100%;box-sizing:border-box}
</style>""", unsafe_allow_html=True)

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
KS_PATH = os.path.join(DATA_DIR, 'ks_tables_v2.json')

QUALITIES = ["CO-Gabardine", "CO-Popeline", "CO-Sergé", "CO-Toile", "CO-Velour",
             "Cotton Interlock", "CO-JERSEY-PAT", "gabardine CAT", "COTTON KNITTED",
             "Knitted Polyester", "Lin Toile", "POLYAMIDE", "UNIQUE"]

DYES_PER_SET = {
    "Corafix Reactif 60": ["Corafix Blue MERS 150%", "Corafix Red ME4B 150%", "Corafix Yellow GD-3R",
                           "Corafix G. Yellow MER 150%", "Corafix Navy GDB", "CORAFIX BLUE FG",
                           "Corafix Black GD-NNX", "Corafix Red ME3B", "CORAFIX JET BLACK GDG 110%", "Corafix Rubine GD-N"],
    "Direct": ["kemantina Rouge L-BWS/BWS", "kemantina Jaune L-SR/GR", "kemantina Gris LGBN/ CGLL",
               "kemantina Bleu LGL300% / BRR", "kemantina Brun L-AGL/GGL", "kemantina Noir L-CFAC/ VSF",
               "kemantina orange L-GL/GGL", "kemantine Jaune S-2G"],
    "Acid Dyes On Polyamide": ["LEVASET RED G", "LEVASET YELLOW 2R", "LEVASET NAVY R", "LEVASET GREY G",
                                "LEVASET YELLOW 4GN", "Levaset Blue 2R", "LEVASET BORDEAUX B",
                                "LEVASET BROWN B", "LEVASET ORANGE RN", "Levaset Black B"],
    "Direct Bezema": ["TUBANTIN RED BWS", "TUBANTIN JAUNE GR", "TUBANTIN GRIS CGLL", "TUBANTIN BLEU BRR",
                       "TUBANTIN BRUN CGLL", "TUBANTIN JAUNE 2G", "TUBANTIN ORANGE GGL",
                       "TUBANTIN TURQUOISE GL200", "TUBANTIN Blue 2RL 200%", "TUBANTIN BLEU 3G", "SIRUS ROUGE F-3B"],
    "Reactive Warm": ["Corafix Red ME4B 150%", "CORAFIX YELLOW ME4G 150%", "Corafix Blue MERS 150%",
                       "CORAFIX ROYAL BLUE 2R", "Corafix Yellow GD-3R", "CORAFIX BLUE FG",
                       "Corazol Turquoise Blue G 266%", "Corafix Orange GD-3R", "Corafix G. Yellow MER 150%"],
}

DEFAULT_TRIO = {"Corafix Reactif 60": ["Corafix Blue MERS 150%", "Corafix Red ME4B 150%", "Corafix Yellow GD-3R"]}

DYE_COLORS = {'Red':'#e63946','Rouge':'#e63946','Bordeaux':'#722f37','Blue':'#457b9d','Bleu':'#457b9d',
              'Navy':'#1d3557','Yellow':'#f4a261','Jaune':'#f4a261','Green':'#2a9d8f','Turquoise':'#2a9d8f',
              'Black':'#264653','Noir':'#264653','Grey':'#6c757d','Gris':'#6c757d','Brown':'#bc6c25',
              'Brun':'#bc6c25','Orange':'#e76f51','Rubine':'#c44569','Pink':'#e84393'}

def get_dye_color(name):
    for k, c in DYE_COLORS.items():
        if k.lower() in name.lower(): return c
    return '#6c757d'

def lab_to_rgb(L, a, b):
    Y = (L + 16) / 116; X = a / 500 + Y; Z = Y - b / 200
    def fi(t): return t**3 if t > 0.2069 else (t - 16/116) / 7.787
    X, Y, Z = fi(X)*95.047, fi(Y)*100.0, fi(Z)*108.883
    r = X*3.2406-Y*1.5372-Z*0.4986; g = -X*0.9689+Y*1.8758+Z*0.0415; bl = X*0.0557-Y*0.2040+Z*1.0570
    def gm(v): return max(0,min(255,int(((max(0,v/100))**(1/2.2))*255)))
    return gm(r), gm(g), gm(bl)

def show_color_preview(L, a, b):
    r, g, bl = lab_to_rgb(L, a, b)
    tc = "white" if L < 50 else "black"
    st.markdown(f'<div style="width:100%;height:55px;border-radius:10px;background:rgb({r},{g},{bl});'
                f'border:1px solid #ddd;display:flex;align-items:center;justify-content:center;'
                f'color:{tc};font-weight:500;font-size:14px;">L*={L:.1f}  a*={a:.1f}  b*={b:.1f}</div>',
                unsafe_allow_html=True)

def show_recipe(recipe, title="", fabric_weight_g=10.0):
    if title: st.markdown(f"#### {title}")
    m1, m2, m3 = st.columns(3)
    m1.metric("Colorant set", recipe.get('colorantset', recipe.get('set', ''))[:22])
    m2.metric("Confiance", f"{recipe.get('confidence', 1.0):.0%}")
    total_pct = recipe['total_conc']
    total_g = total_pct / 100 * fabric_weight_g
    m3.metric("Total o.w.f.", f"{total_pct:.4f}%", help=f"{total_g:.4f} g pour {fabric_weight_g}g de tissu")
    for d in recipe['dyes']:
        pct = d['concentration'] / max(total_pct, 0.001) * 100
        color = get_dye_color(d['name'])
        grams = d['concentration'] / 100 * fabric_weight_g
        extra = ""
        if 'xgb_original' in d:
            chg = d.get('change_pct', 0)
            arrow = "↑" if chg > 0 else "↓" if chg < 0 else "="
            extra = f"  ({arrow}{abs(chg):.0f}%)"
        dark = color + "99"
        st.markdown(
            f'<div class="dye-bar" style="background:linear-gradient(90deg,{color} {pct}%,{dark} {pct}%);">'
            f'{d["name"][:30]} &nbsp;—&nbsp; <strong>{d["concentration"]:.4f}%</strong>'
            f' &nbsp;<span style="opacity:0.75;font-size:0.78rem">= {grams:.4f} g</span>{extra}</div>',
            unsafe_allow_html=True)


# ================================================================
# LOAD MODELS
# ================================================================
@st.cache_resource
def load_models():
    rp = RecipePredictor(); ss = SimilaritySearch(); cp = CorrectionPredictor()
    rp_path = os.path.join(MODEL_DIR, 'recipe_model.pkl')
    ss_path = os.path.join(MODEL_DIR, 'similarity_model.pkl')
    cp_path = os.path.join(MODEL_DIR, 'correction_model.pkl')
    ready = False
    if os.path.exists(rp_path): rp.load(rp_path); ready = True
    if os.path.exists(ss_path): ss.load(ss_path)
    if os.path.exists(cp_path): cp.load(cp_path)
    sim = KSSimulator(KS_PATH) if os.path.exists(KS_PATH) else None
    return rp, ss, cp, sim, ready

@st.cache_resource
def load_master(): 
    p = os.path.join(DATA_DIR, 'MASTER_training_dataset.csv')
    return pd.read_csv(p) if os.path.exists(p) else None


# ================================================================
# SIDEBAR
# ================================================================
with st.sidebar:
    st.markdown("## 🎨 ColorAI")
    st.caption("Intelligent Color Matching")
    st.divider()
    page = st.radio("Navigation", [
        "🎯 Predict Recipe", "🔧 Correction", "🔍 Find Similar",
        "🧬 Optimize (GA)", "📊 Dashboard", "⚙️ Train Models",
    ], label_visibility="collapsed")
    st.divider()
    st.caption("Datacolor 500 + XGBoost + K/S + GA")


# ================================================================
# PAGE: PREDICT RECIPE (updated with dropdowns)
# ================================================================
if page == "🎯 Predict Recipe":
    st.markdown("## 🎯 Prédiction de recette")
    rp, ss, cp, sim, ready = load_models()
    if not ready: st.error("Modèles non entraînés. Aller dans ⚙️ Train Models."); st.stop()

    col_in, col_out = st.columns([1, 1.4])

    with col_in:
        st.markdown("### Couleur cible")
        input_mode = st.radio("Source", ["L*a*b* manuel", "Fichier QTX"], horizontal=True)

        if input_mode == "L*a*b* manuel":
            c1, c2, c3 = st.columns(3)
            L = c1.number_input("L*", 0.0, 100.0, 55.0, 0.1)
            a = c2.number_input("a*", -128.0, 128.0, 5.0, 0.1)
            b = c3.number_input("b*", -128.0, 128.0, 10.0, 0.1)
            show_color_preview(L, a, b)
            spectrum = {wl: max(0.01, min(0.99, (L / 100) ** 2)) for wl in WAVELENGTHS_DB}
            qtx_loaded = False
        else:
            uploaded = st.file_uploader("Fichier .QTX", type=['qtx', 'QTX'])
            if uploaded:
                tmp = os.path.join(tempfile.gettempdir(), uploaded.name)
                with open(tmp, 'wb') as f: f.write(uploaded.read())
                standards = parse_qtx(tmp)
                sel = st.selectbox("Standard", [s['std_name'] for s in standards])
                std = next(s for s in standards if s['std_name'] == sel)
                if std['std_X'] and std['std_Y'] and std['std_Z']:
                    L, a, b = xyz_to_lab(std['std_X'], std['std_Y'], std['std_Z'])
                else: L, a, b = 50.0, 0.0, 0.0
                show_color_preview(L, a, b)
                spectrum = {360 + i * 10: r / 100.0 for i, r in enumerate(std['std_reflectance'])}
                qtx_loaded = True
            else:
                L, a, b = 50.0, 0.0, 0.0; spectrum = {}; qtx_loaded = False

        st.divider()
        st.markdown("### Paramètres")

        # DROPDOWN 1: Quality / Tissu
        quality = st.selectbox("Qualité / Tissu", QUALITIES, index=0)

        # DROPDOWN 2: Colorant Set
        cs_options = ["Auto-detect"] + list(DYES_PER_SET.keys())
        cs_choice = st.selectbox("Colorant set", cs_options)

        # DROPDOWN 3: Liquor ratio
        lr = st.slider("Liquor ratio", 5.0, 30.0, 10.0, 0.5)

        # Poids échantillon
        fabric_weight_g = st.number_input("Poids tissu (g)", min_value=0.1, max_value=10000.0,
                                          value=10.0, step=0.5,
                                          help="Poids réel de l'échantillon — les quantités en grammes seront calculées en conséquence")

        # Solution mère
        conc_sol = st.number_input("Solution mère (g/L)", min_value=0.1, max_value=100.0,
                                   value=10.0, step=0.1,
                                   help="Concentration de tes solutions mères préparées")
        volume_bain = fabric_weight_g * lr
        st.caption(f"Volume bain total : **{volume_bain:.0f} mL** (= {fabric_weight_g:.1f}g × LR {lr:.0f})")

        # DYE SELECTION: checkboxes
        st.markdown("### Sélection des colorants")
        dye_mode = st.radio("Mode", ["Trio standard (recommandé)", "Tous les colorants", "Sélection manuelle"], horizontal=True)

        selected_dyes = []
        if cs_choice != "Auto-detect":
            available = DYES_PER_SET.get(cs_choice, [])
            if dye_mode == "Trio standard (recommandé)":
                trio = DEFAULT_TRIO.get(cs_choice, available[:3])
                selected_dyes = trio
                st.caption(f"Colorants : {', '.join(d.split(' ')[1] if len(d.split(' '))>1 else d for d in trio)}")
            elif dye_mode == "Tous les colorants":
                selected_dyes = available
                st.caption(f"{len(available)} colorants actifs")
            else:  # Manual — visual color card grid
                selected_dyes = []
                cols = st.columns(2)
                for i, dye in enumerate(available):
                    ks_tag = " ✓K/S" if sim and dye in sim.dyes else ""
                    if cols[i % 2].checkbox(f"{dye[:30]}{ks_tag}", value=(i < 3), key=f"dye_{dye}"):
                        selected_dyes.append(dye)
        else:
            st.caption("Le set sera détecté automatiquement, trio standard utilisé par défaut.")

        if st.button("🎯 Prédire", type="primary", use_container_width=True):
            if not spectrum:
                st.error("Pas de données spectrales. Entrer L*a*b* ou charger un QTX.")
            else:
                cs_force = None if cs_choice == "Auto-detect" else cs_choice

                # Step 1: XGBoost prediction
                xgb_recipe = rp.predict(spectrum, L, a, b, lr, cs_force)

                # Step 2: If trio mode + K/S available → run GA
                ga_recipe = None
                detected_set = xgb_recipe.get('colorantset', cs_choice)
                use_ga = (sim is not None and dye_mode == "Trio standard (recommandé)"
                          and detected_set in DEFAULT_TRIO)

                if use_ga:
                    trio_names = DEFAULT_TRIO[detected_set]
                    xgb_concs = []
                    for dn in trio_names:
                        c = next((d['concentration'] for d in xgb_recipe['dyes'] if d['name'] == dn), 0.05)
                        xgb_concs.append(c)

                    # Constrained GA (±50% of XGBoost)
                    ga = SmartGA(sim)
                    ga_result = ga.optimize(spectrum, (L, a, b), trio_names,
                                            initial_concs=xgb_concs, generations=100, pop_size=60)
                    ga_recipe = {
                        'colorantset': detected_set,
                        'confidence': xgb_recipe.get('confidence', 1.0),
                        'dyes': ga_result['dyes'],
                        'total_conc': ga_result['total_conc'],
                        'delta_e': ga_result.get('delta_e', None),
                    }

                elif selected_dyes and cs_force:
                    # Filter XGBoost to selected dyes only
                    xgb_recipe['dyes'] = [d for d in xgb_recipe['dyes'] if d['name'] in selected_dyes]
                    xgb_recipe['total_conc'] = round(sum(d['concentration'] for d in xgb_recipe['dyes']), 4)

                st.session_state['xgb_recipe'] = xgb_recipe
                st.session_state['ga_recipe'] = ga_recipe
                st.session_state['input_Lab'] = (L, a, b)
                st.session_state['use_ga'] = use_ga
                st.session_state['fabric_weight_g'] = fabric_weight_g
                st.session_state['conc_sol'] = conc_sol
                st.session_state['lr'] = lr
                st.session_state['quality'] = quality

    with col_out:
        if 'xgb_recipe' in st.session_state:
            xgb = st.session_state['xgb_recipe']
            ga = st.session_state.get('ga_recipe')
            use_ga = st.session_state.get('use_ga', False)
            fw = st.session_state.get('fabric_weight_g', 10.0)

            if use_ga and ga:
                tab_ga, tab_xgb = st.tabs(["🧬 GA optimisé (recommandé)", "📊 XGBoost brut"])
                with tab_ga:
                    show_recipe(ga, "Recette GA-optimisée", fabric_weight_g=fw)
                    # if ga.get('delta_e') is not None:
                    #     # st.info(f"ΔE simulé : {ga['delta_e']:.2f}")
                    #     st.info("  {}")
                with tab_xgb:
                    show_recipe(xgb, "Prédiction XGBoost (avant GA)")
            else:
                show_recipe(xgb, "Recette prédite", fabric_weight_g=fw)
                if not use_ga:
                    st.caption("💡 Sélectionner 'Trio standard' avec Corafix Reactif 60 pour activer l'optimisation GA.")

            # Pie chart
            rec = ga if (use_ga and ga) else xgb
            if rec['dyes']:
                fig = go.Figure(data=[go.Pie(
                    labels=[d['name'][:22] for d in rec['dyes']],
                    values=[d['concentration'] for d in rec['dyes']],
                    marker=dict(colors=[get_dye_color(d['name']) for d in rec['dyes']]),
                    textinfo='label+percent', hole=0.4)])
                fig.update_layout(height=280, margin=dict(t=10, b=10), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            # ── FICHE DE TEINTURE ──
            st.divider()
            st.markdown("#### 📋 Fiche de teinture")

            pt = st.session_state.get('fabric_weight_g', 10.0)
            cs_ml = st.session_state.get('conc_sol', 1.0)
            lr_val = st.session_state.get('lr', 20.0)
            qual = st.session_state.get('quality', 'CO-Gabardine')
            lab_vals = st.session_state.get('input_Lab', (0, 0, 0))
            vol_bain = pt * lr_val

            rows_html = ""
            total_ml = 0
            for d in rec['dyes']:
                poids_g = pt * d['concentration'] / 100
                ml_sol = poids_g / (cs_ml / 1000)
                total_ml += ml_sol
                color = get_dye_color(d['name'])
                rows_html += (
                    f'<tr>'
                    f'<td style="padding:6px 8px;"><span style="display:inline-block;width:10px;height:10px;'
                    f'border-radius:3px;background:{color};margin-right:6px;"></span>{d["name"]}</td>'
                    f'<td style="padding:6px 8px;text-align:right;">{d["concentration"]:.4f}%</td>'
                    f'<td style="padding:6px 8px;text-align:right;font-weight:600;font-size:15px;">{ml_sol:.2f} mL</td>'
                    f'</tr>')

            eau_complete = max(0, vol_bain - total_ml)

            fiche_html = f'''
            <div style="background:white;border-radius:12px;padding:20px;color:#333;font-family:'DM Sans',sans-serif;">
              <div style="text-align:center;font-weight:600;font-size:18px;margin-bottom:2px;">FICHE DE TEINTURE</div>
              <div style="text-align:center;font-size:12px;color:#888;margin-bottom:14px;">
                ColorAI — L*={lab_vals[0]:.1f}  a*={lab_vals[1]:.1f}  b*={lab_vals[2]:.1f}
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 20px;font-size:13px;margin-bottom:14px;padding:10px;background:#f7f7f7;border-radius:8px;">
                <div><strong>Tissu :</strong> {qual}</div>
                <div><strong>Poids :</strong> {pt:.1f} g</div>
                <div><strong>Liquor ratio :</strong> 1:{lr_val:.0f}</div>
                <div><strong>Volume bain :</strong> {vol_bain:.0f} mL</div>
                <div><strong>Solution mère :</strong> {cs_ml:.1f} g/L</div>
                <div><strong>Set :</strong> {rec.get("colorantset","")[:25]}</div>
              </div>
              <table style="width:100%;border-collapse:collapse;font-size:13px;">
                <tr style="background:#f0f0f0;">
                  <th style="padding:8px;text-align:left;">Colorant</th>
                  <th style="padding:8px;text-align:right;">% o.w.f.</th>
                  <th style="padding:8px;text-align:right;">À pipetter</th>
                </tr>
                {rows_html}
                <tr style="border-top:2px solid #ddd;">
                  <td style="padding:6px 8px;font-weight:600;">Total solutions</td>
                  <td style="padding:6px 8px;text-align:right;">{rec["total_conc"]:.4f}%</td>
                  <td style="padding:6px 8px;text-align:right;font-weight:600;font-size:15px;">{total_ml:.2f} mL</td>
                </tr>
                <tr style="background:#e8f5e9;">
                  <td colspan="2" style="padding:6px 8px;font-weight:600;">Eau pour compléter à {vol_bain:.0f} mL</td>
                  <td style="padding:6px 8px;text-align:right;font-weight:600;font-size:15px;">{eau_complete:.1f} mL</td>
                </tr>
              </table>
              <div style="margin-top:12px;font-size:11px;color:#999;border-top:1px solid #eee;padding-top:8px;">
                + Auxiliaires (sel, soude, etc.) selon process. Pipetter les solutions mères, compléter avec l'eau, ajouter le tissu.
              </div>
            </div>
            '''
            st.markdown(fiche_html, unsafe_allow_html=True)


# ================================================================
# PAGE: CORRECTION (NEW)
# ================================================================
elif page == "🔧 Correction":
    st.markdown("## 🔧 Mode correction")
    st.markdown("Le premier essai n'a pas marché ? Entre les résultats pour obtenir une recette corrigée.")

    rp, ss, cp, sim, ready = load_models()
    if not ready: st.error("Modèles non entraînés."); st.stop()

    col_left, col_right = st.columns([1, 1.3])

    with col_left:
        st.markdown("### Couleur cible")
        c1, c2, c3 = st.columns(3)
        tL = c1.number_input("L* cible", 0.0, 100.0, 55.0, 0.1, key="corr_tL")
        ta = c2.number_input("a* cible", -128.0, 128.0, 5.0, 0.1, key="corr_ta")
        tb = c3.number_input("b* cible", -128.0, 128.0, 10.0, 0.1, key="corr_tb")
        show_color_preview(tL, ta, tb)

        st.markdown("### Résultat obtenu (mauvais)")
        c4, c5, c6 = st.columns(3)
        oL = c4.number_input("L* obtenu", 0.0, 100.0, 52.0, 0.1, key="corr_oL")
        oa = c5.number_input("a* obtenu", -128.0, 128.0, 7.0, 0.1, key="corr_oa")
        ob = c6.number_input("b* obtenu", -128.0, 128.0, 12.0, 0.1, key="corr_ob")
        show_color_preview(oL, oa, ob)

        de = delta_e_cie76(tL, ta, tb, oL, oa, ob)
        if de <= 1.0:
            st.success(f"ΔE = {de:.2f} — C'est bon ! Pas de correction nécessaire.")
        else:
            st.error(f"ΔE = {de:.2f} — Correction nécessaire.")

        st.markdown("### Recette utilisée")
        st.caption("Entrer les concentrations de la recette qui a échoué")
        cs_corr = st.selectbox("Set", list(DYES_PER_SET.keys()), key="corr_cs")
        trio_corr = DEFAULT_TRIO.get(cs_corr, DYES_PER_SET[cs_corr][:3])

        used_concs = {}
        for dye in trio_corr:
            short = dye.replace("Corafix ", "").replace(" 150%", "").replace("kemantina ", "")
            val = st.number_input(f"{short} (%)", 0.0, 10.0, 0.1, 0.001, key=f"corr_{dye}", format="%.4f")
            used_concs[dye] = val

        if st.button("🔧 Calculer correction", type="primary", use_container_width=True):
            # Strategy: use GA to optimize towards TARGET, starting from the FAILED recipe
            if sim and cs_corr in DEFAULT_TRIO:
                dye_names = list(used_concs.keys())
                init_concs = [used_concs[d] for d in dye_names]
                target_spectrum = {wl: max(0.01, min(0.99, (tL / 100) ** 2)) for wl in range(360, 700, 10)}

                ga = SmartGA(sim)
                result = ga.optimize(target_spectrum, (tL, ta, tb), dye_names,
                                     initial_concs=init_concs, generations=150, pop_size=80)
                st.session_state['correction'] = {
                    'original': used_concs,
                    'corrected': result,
                    'target_Lab': (tL, ta, tb),
                    'obtained_Lab': (oL, oa, ob),
                }
            else:
                # Fallback: XGBoost re-predict from target
                spectrum = {wl: max(0.01, min(0.99, (tL / 100) ** 2)) for wl in WAVELENGTHS_DB}
                new_recipe = rp.predict(spectrum, tL, ta, tb, 10.0, cs_corr)
                st.session_state['correction'] = {
                    'original': used_concs,
                    'corrected': new_recipe,
                    'target_Lab': (tL, ta, tb),
                    'obtained_Lab': (oL, oa, ob),
                    'method': 'xgboost_repredict',
                }

    with col_right:
        if 'correction' in st.session_state:
            corr = st.session_state['correction']
            original = corr['original']
            corrected = corr['corrected']

            st.markdown("### Recette corrigée")

            if isinstance(corrected, dict) and 'dyes' in corrected:
                for d in corrected['dyes']:
                    orig_val = original.get(d['name'], 0)
                    new_val = d['concentration']
                    diff = new_val - orig_val
                    arrow = "↑" if diff > 0 else "↓" if diff < 0 else "="
                    color = get_dye_color(d['name'])
                    st.markdown(
                        f'<div class="dye-bar" style="background:{color};">'
                        f'{d["name"][:25]}: {orig_val:.4f}% → <strong>{new_val:.4f}%</strong> ({arrow}{abs(diff):.4f}%)</div>',
                        unsafe_allow_html=True)

                if 'delta_e' in corrected:
                    st.metric("ΔE simulé après correction", f"{corrected['delta_e']:.2f}")

                # Comparison chart
                dye_names = [d['name'][:18] for d in corrected['dyes']]
                fig = go.Figure()
                fig.add_trace(go.Bar(name='Avant (échoué)', x=dye_names,
                    y=[original.get(d['name'], 0) for d in corrected['dyes']], marker_color='#e63946'))
                fig.add_trace(go.Bar(name='Après (corrigé)', x=dye_names,
                    y=[d['concentration'] for d in corrected['dyes']], marker_color='#1D9E75'))
                fig.update_layout(barmode='group', height=300, title="Comparaison avant/après")
                st.plotly_chart(fig, use_container_width=True)


# ================================================================
# PAGE: FIND SIMILAR
# ================================================================
elif page == "🔍 Find Similar":
    st.markdown("## 🔍 Recettes similaires (KNN)")
    rp, ss, cp, sim, ready = load_models()
    if not ss.trained: st.warning("Index KNN non construit."); st.stop()

    c1, c2, c3, c4 = st.columns(4)
    L = c1.number_input("L*", 0.0, 100.0, 55.0, 0.1, key="kL")
    a = c2.number_input("a*", -128.0, 128.0, 5.0, 0.1, key="ka")
    b = c3.number_input("b*", -128.0, 128.0, 10.0, 0.1, key="kb")
    k = c4.number_input("K voisins", 1, 20, 5, key="kk")

    if st.button("🔍 Chercher", type="primary"):
        spectrum = {wl: max(0.01, min(0.99, (L / 100) ** 2)) for wl in WAVELENGTHS_DB}
        results = ss.search(spectrum, L, a, b, k=k)
        for i, r in enumerate(results):
            with st.expander(f"**#{i+1}** — {r['name']} (ΔE={r['delta_e']:.1f})", expanded=(i == 0)):
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Set", r['colorantset'][:20])
                mc2.metric("ΔE", f"{r['delta_e']:.2f}")
                mc3.metric("Total", f"{r['total_conc']:.4f}%")
                for d in r['dyes']:
                    color = get_dye_color(d['name'])
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:8px;padding:4px 0;font-size:13px;">'
                        f'<span style="min-width:12px;height:12px;border-radius:3px;background:{color};display:inline-block;"></span>'
                        f'<span style="flex:1;color:var(--color-text-primary);">{d["name"]}</span>'
                        f'<strong style="font-family:var(--font-mono);color:var(--color-text-primary);">{d["concentration"]:.4f}%</strong>'
                        f'</div>', unsafe_allow_html=True)


# ================================================================
# PAGE: GA OPTIMIZE
# ================================================================
elif page == "🧬 Optimize (GA)":
    st.markdown("## 🧬 Optimisation génétique")
    rp, ss, cp, sim, ready = load_models()
    if not ready or not sim: st.error("Modèles ou simulateur non disponibles."); st.stop()

    c1, c2, c3 = st.columns(3)
    L = c1.number_input("L*", 0.0, 100.0, 55.0, 0.1, key="gL")
    a = c2.number_input("a*", -128.0, 128.0, 5.0, 0.1, key="ga_a")
    b = c3.number_input("b*", -128.0, 128.0, 10.0, 0.1, key="gb")

    gc1, gc2 = st.columns(2)
    gens = gc1.slider("Générations", 20, 500, 150)
    pop = gc2.slider("Population", 20, 200, 80)

    # Dye selection for GA
    cs_ga = st.selectbox("Colorant set", [k for k in DEFAULT_TRIO.keys()], key="ga_cs")
    dyes_ga = DEFAULT_TRIO.get(cs_ga, [])
    st.caption(f"Optimisation sur : {', '.join(d.split(' ')[1] for d in dyes_ga)}")

    if st.button("🧬 Optimiser", type="primary"):
        spectrum = {wl: max(0.01, min(0.99, (L / 100) ** 2)) for wl in WAVELENGTHS_DB}

        # XGBoost initial
        xgb = rp.predict(spectrum, L, a, b)
        xgb_concs = [next((d['concentration'] for d in xgb['dyes'] if d['name'] == dn), 0.05) for dn in dyes_ga]

        ga = SmartGA(sim)
        with st.spinner(f"GA: {gens} générations..."):
            result = ga.optimize(spectrum, (L, a, b), dyes_ga, xgb_concs, gens, pop)

        col_b, col_a = st.columns(2)
        with col_b:
            st.markdown("### XGBoost")
            for i, dn in enumerate(dyes_ga):
                st.text(f"  {dn[:35]:38s} {xgb_concs[i]:.4f}%")
        with col_a:
            st.markdown("### GA optimisé")
            for d in result['dyes']:
                chg = d.get('change_pct', 0)
                arrow = "↑" if chg > 0 else "↓" if chg < 0 else "="
                st.text(f"  {d['name'][:35]:38s} {d['concentration']:.4f}% ({arrow}{abs(chg):.0f}%)")
            st.metric("ΔE simulé", f"{result['delta_e']:.2f}")

        fig = go.Figure()
        names = [d.split(' ')[1][:15] for d in dyes_ga]
        fig.add_trace(go.Bar(name='XGBoost', x=names, y=xgb_concs, marker_color='#457b9d'))
        fig.add_trace(go.Bar(name='GA', x=names, y=[d['concentration'] for d in result['dyes']], marker_color='#1D9E75'))
        fig.update_layout(barmode='group', height=300)
        st.plotly_chart(fig, use_container_width=True)


# ================================================================
# PAGE: DASHBOARD
# ================================================================
elif page == "📊 Dashboard":
    st.markdown("## 📊 Analyse de la base")
    df = load_master()
    if df is None: st.error("Pas de données."); st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recettes", len(df))
    c2.metric("Sets", df['colorantset'].nunique())
    complete = df.dropna(subset=['target_L', 'R_400'])
    c3.metric("Complètes", len(complete))
    c4.metric("Moy. colorants", f"{df['num_dyes'].mean():.1f}")

    col1, col2 = st.columns(2)
    with col1:
        cs_counts = df['colorantset'].value_counts()
        fig = px.pie(values=cs_counts.values, names=cs_counts.index, title="Par set", hole=0.4)
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        if 'target_L' in complete.columns:
            fig = px.histogram(complete, x='target_L', nbins=25, title="Distribution L*",
                               color_discrete_sequence=['#457b9d'])
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

    if 'target_a' in complete.columns and 'target_b' in complete.columns:
        fig = px.scatter(complete, x='target_a', y='target_b', color='target_L',
                         color_continuous_scale='Turbo', title="Diagramme a*b*",
                         hover_data=['colortype_name', 'colorantset'])
        fig.update_layout(height=450, xaxis_title="a* (vert ← → rouge)", yaxis_title="b* (bleu ← → jaune)")
        st.plotly_chart(fig, use_container_width=True)


# ================================================================
# PAGE: TRAIN
# ================================================================
elif page == "⚙️ Train Models":
    st.markdown("## ⚙️ Entraîner les modèles")
    csv_files = ['request_1.csv', 'request_2.csv', 'request_3.csv', 'request_4.csv',
                 'request_6.csv', 'request_9.csv', 'request_A.csv', 'request_B.csv']
    all_ok = True
    for f in csv_files:
        exists = os.path.exists(os.path.join(DATA_DIR, f))
        st.markdown(f"{'✅' if exists else '❌'} `{f}`")
        if not exists: all_ok = False
    st.markdown(f"{'✅' if os.path.exists(KS_PATH) else '❌'} `ks_tables_v2.json`")

    if st.button("🚀 Entraîner tout", type="primary", use_container_width=True):
        if not all_ok: st.error("Fichiers manquants."); st.stop()
        progress = st.progress(0, "Chargement...")

        db = DatacolorDB(DATA_DIR); db.load_all()
        records = db.get_recipe_dataset()
        complete = [r for r in records if 'spectrum' in r and 'target_L' in r and 'dye1' in r]
        st.info(f"{len(complete)} recettes complètes")
        progress.progress(20, "XGBoost...")

        rp = RecipePredictor(); rp.train(complete, verbose=False)
        rp.save(os.path.join(MODEL_DIR, 'recipe_model.pkl'))
        progress.progress(50, "KNN...")

        ss = SimilaritySearch(); ss.train(complete, verbose=False)
        ss.save(os.path.join(MODEL_DIR, 'similarity_model.pkl'))
        progress.progress(70, "Correction...")

        qtx_path = os.path.join(DATA_DIR, 'test1.QTX')
        if os.path.exists(qtx_path):
            qtx = parse_qtx(qtx_path)
            cp = CorrectionPredictor(); cp.train(qtx, verbose=False)
            cp.save(os.path.join(MODEL_DIR, 'correction_model.pkl'))
        progress.progress(100, "Terminé!")

        st.balloons()
        st.success("Tous les modèles entraînés !")
        st.cache_resource.clear()
