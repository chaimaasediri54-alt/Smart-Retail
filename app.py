import html as _html
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

from models import CheckoutSystem
import llm_assistant


# --------------------------------------------------
# Configuration
# --------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Smart Retail | Autonomous Checkout",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# Outils d'affichage (design uniquement, aucune logique de modèle)
# --------------------------------------------------
def esc(value):
    """Protège le texte avant de l'insérer dans du HTML."""
    return _html.escape(str(value))


def H(block):
    """Affiche du HTML. On retire les indentations et les lignes vides,
    car Markdown les interpréterait comme du code."""
    cleaned = "\n".join(
        line.strip() for line in block.strip().splitlines() if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


# Icônes vectorielles (style trait fin) : plus sobres que les emojis
_ICON_PATHS = {
    "cart": '<circle cx="8" cy="21" r="1"/><circle cx="19" cy="21" r="1"/><path d="M2.05 2.05h2l2.66 12.42a2 2 0 0 0 2 1.58h9.78a2 2 0 0 0 1.95-1.57l1.65-7.43H5.12"/>',
    "eye": '<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>',
    "monitor": '<rect width="20" height="14" x="2" y="3" rx="2"/><path d="M8 21h8M12 17v4"/>',
    "dashboard": '<rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4M12 17h.01"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "chevron": '<path d="m9 18 6-6-6-6"/>',
}


def icon(name, size=20):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round">{_ICON_PATHS[name]}</svg>'
    )


# --------------------------------------------------
# Thème visuel : sobre, "enterprise"
# Navy très sombre + teal comme unique couleur d'accent
# --------------------------------------------------
H("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #f6f8fb;
    --surface: #ffffff;
    --ink: #0f172a;
    --text: #334155;
    --muted: #64748b;
    --line: #e2e8f0;
    --line-strong: #cbd5e1;
    --accent: #0f766e;
    --accent-hover: #115e59;
    --accent-soft: #ecfdf5;
    --success: #15803d;
    --success-soft: #f0fdf4;
    --danger: #b91c1c;
    --danger-soft: #fef2f2;
    --warn: #b45309;
    --warn-soft: #fffbeb;
    --side: #0b1220;
    --radius: 12px;
    --shadow: 0 1px 2px rgba(15,23,42,0.05), 0 4px 16px rgba(15,23,42,0.04);
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
}
.stApp { background: var(--bg); color: var(--text); }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: var(--ink); letter-spacing: -0.2px; font-weight: 650;
}
.stApp h4 { font-size: 16px; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: var(--side);
    border-right: 1px solid #1c2740;
}
section[data-testid="stSidebar"] * { color: #cbd5e1; }
section[data-testid="stSidebar"] hr { border-color: #1c2740; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #64748b; }

.brand { display: flex; align-items: center; gap: 12px; padding: 4px 2px 2px 2px; }
.brand-logo {
    width: 38px; height: 38px; border-radius: 10px;
    background: var(--accent); color: #fff !important;
    display: flex; align-items: center; justify-content: center;
}
.brand-logo svg { stroke: #ffffff; }
.brand-name { font-weight: 700; font-size: 15px; letter-spacing: 0.6px; color: #f8fafc !important; }
.brand-sub  { font-size: 11.5px; color: #64748b !important; margin-top: 1px; }

.side-label {
    font-size: 10.5px; font-weight: 700; letter-spacing: 1.6px;
    color: #475569 !important; margin: 18px 0 8px 4px;
}
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; }
section[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 8px; padding: 9px 12px;
    border-left: 2px solid transparent;
    transition: background 0.15s ease;
}
section[data-testid="stSidebar"] [role="radiogroup"] label p {
    font-size: 14px; font-weight: 500;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: rgba(148,163,184,0.10);
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: rgba(45,212,191,0.10);
    border-left-color: #2dd4bf;
}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: #f8fafc; font-weight: 600;
}

.side-status {
    display: flex; align-items: center; gap: 10px;
    background: #111a2e; border: 1px solid #1c2740;
    border-radius: 10px; padding: 10px 12px; font-size: 12.5px;
}
.dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex: none; }
.dot-ok  { background: #22c55e; box-shadow: 0 0 0 3px rgba(34,197,94,0.18); }
.dot-bad { background: #ef4444; box-shadow: 0 0 0 3px rgba(239,68,68,0.18); }

/* ---------- En-tête de page ---------- */
.crumb { font-size: 12.5px; color: var(--muted); font-weight: 500; letter-spacing: 0.2px; }
.crumb b { color: var(--accent); font-weight: 600; }
.page-head {
    display: flex; align-items: flex-end; justify-content: space-between;
    gap: 16px; padding: 4px 0 18px 0; margin-bottom: 20px;
    border-bottom: 1px solid var(--line);
}
.page-title { font-size: 26px; font-weight: 750; letter-spacing: -0.6px; color: var(--ink); line-height: 1.2; margin-top: 4px; }
.page-sub   { color: var(--muted); font-size: 14px; margin-top: 5px; max-width: 720px; }

.badge {
    display: inline-flex; align-items: center; gap: 7px; white-space: nowrap;
    padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    border: 1px solid var(--line); background: var(--surface); color: var(--text);
}
.badge-ok   { background: var(--success-soft); color: var(--success); border-color: #bbf7d0; }
.badge-bad  { background: var(--danger-soft);  color: var(--danger);  border-color: #fecaca; }

/* ---------- Cartes ---------- */
.card {
    background: var(--surface); border: 1px solid var(--line);
    border-radius: var(--radius); padding: 20px 22px;
    box-shadow: var(--shadow); height: 100%;
}
.card-head { display: flex; align-items: center; gap: 12px; margin-bottom: 12px; }
.card-ico {
    width: 38px; height: 38px; border-radius: 10px; flex: none;
    background: var(--accent-soft); color: var(--accent);
    display: flex; align-items: center; justify-content: center;
}
.card-title { font-size: 15.5px; font-weight: 650; color: var(--ink); line-height: 1.25; }
.card-step  { font-size: 11px; font-weight: 700; letter-spacing: 1.2px; color: var(--muted); }
.card p     { margin: 0; color: var(--muted); font-size: 13.5px; line-height: 1.6; }

.tag {
    display: inline-flex; align-items: center; gap: 6px; margin-top: 14px;
    padding: 3px 10px; border-radius: 6px;
    background: #f1f5f9; border: 1px solid var(--line);
    color: var(--text); font-size: 12px; font-weight: 600;
}
.tag-ok  { background: var(--success-soft); border-color: #bbf7d0; color: var(--success); }
.tag-bad { background: var(--danger-soft);  border-color: #fecaca; color: var(--danger); }

.pipeline { display: grid; grid-template-columns: 1fr 28px 1fr 28px 1fr; gap: 10px; align-items: stretch; }
.connector { display: flex; align-items: center; justify-content: center; color: var(--line-strong); }
@media (max-width: 900px) {
    .pipeline { grid-template-columns: 1fr; }
    .connector { display: none; }
}

/* ---------- KPI ---------- */
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 8px; }
@media (max-width: 900px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
.kpi {
    background: var(--surface); border: 1px solid var(--line);
    border-radius: var(--radius); padding: 16px 18px; box-shadow: var(--shadow);
}
.kpi-label { font-size: 11.5px; font-weight: 600; letter-spacing: 0.8px; text-transform: uppercase; color: var(--muted); }
.kpi-value { font-size: 28px; font-weight: 750; color: var(--ink); letter-spacing: -0.8px; margin-top: 6px; line-height: 1.1; }
.kpi-note  { font-size: 12.5px; color: var(--muted); margin-top: 6px; }

.section-title {
    font-size: 12px; font-weight: 700; letter-spacing: 1.4px; text-transform: uppercase;
    color: var(--muted); margin: 28px 0 12px 0;
}

.note {
    display: flex; gap: 12px; align-items: flex-start;
    border-radius: 10px; padding: 13px 16px; font-size: 13.5px; line-height: 1.55; margin-top: 12px;
    border: 1px solid var(--line); background: var(--surface); color: var(--text);
}
.note svg { flex: none; margin-top: 1px; }
.note-info { border-left: 3px solid var(--accent); }
.note-info svg { color: var(--accent); }
.note-warn { border-left: 3px solid #d97706; background: var(--warn-soft); }
.note-warn svg { color: var(--warn); }

/* ---------- Verdict ---------- */
.verdict {
    background: var(--surface); border: 1px solid var(--line);
    border-left-width: 5px; border-radius: var(--radius);
    padding: 22px 26px; margin: 4px 0 16px 0; box-shadow: var(--shadow);
}
.verdict-ok  { border-left-color: var(--success); }
.verdict-bad { border-left-color: var(--danger); }
.verdict-top { display: flex; align-items: center; justify-content: space-between; gap: 20px; }
.verdict-left { display: flex; align-items: center; gap: 16px; }
.verdict-ico { width: 46px; height: 46px; border-radius: 12px; display: flex; align-items: center; justify-content: center; }
.verdict-ok  .verdict-ico { background: var(--success-soft); color: var(--success); }
.verdict-bad .verdict-ico { background: var(--danger-soft);  color: var(--danger); }
.verdict-h { font-size: 20px; font-weight: 750; color: var(--ink); letter-spacing: -0.4px; }
.verdict-s { font-size: 13.5px; color: var(--muted); margin-top: 3px; }
.verdict-num { text-align: right; }
.verdict-num .n { font-size: 32px; font-weight: 800; letter-spacing: -1px; line-height: 1; }
.verdict-ok  .verdict-num .n { color: var(--success); }
.verdict-bad .verdict-num .n { color: var(--danger); }
.verdict-num .l { font-size: 11.5px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px; margin-top: 5px; }

.gauge-wrap { margin-top: 22px; }
.gauge-labels { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); font-weight: 600; margin-bottom: 8px; }
.gauge { position: relative; height: 8px; border-radius: 999px; background: #e8edf3; }
.gauge-fill { height: 8px; border-radius: 999px; }
.verdict-ok  .gauge-fill { background: var(--success); }
.verdict-bad .gauge-fill { background: var(--danger); }
.gauge-mark { position: absolute; top: -5px; width: 2px; height: 18px; background: var(--ink); border-radius: 2px; }
.gauge-mark-label {
    position: absolute; top: 18px; transform: translateX(-50%);
    font-size: 11px; font-weight: 600; color: var(--ink); white-space: nowrap;
}

/* ---------- Séquence ---------- */
.seq { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.seq-item {
    display: inline-flex; align-items: center; gap: 9px;
    background: var(--surface); border: 1px solid var(--line);
    border-radius: 8px; padding: 8px 14px; font-size: 13.5px; font-weight: 550; color: var(--ink);
    box-shadow: 0 1px 2px rgba(15,23,42,0.04);
}
.seq-n {
    display: inline-flex; align-items: center; justify-content: center;
    width: 20px; height: 20px; border-radius: 6px;
    background: var(--accent); color: #fff; font-size: 11px; font-weight: 700;
}
.seq-arrow { color: var(--line-strong); display: inline-flex; }

/* ---------- Étapes du formulaire ---------- */
.step-label {
    font-size: 11px; font-weight: 700; letter-spacing: 1.4px; color: var(--accent);
    margin-bottom: 2px;
}

/* ---------- Composants Streamlit ---------- */
div[data-testid="stMetric"] {
    background: var(--surface); padding: 16px 18px; border-radius: var(--radius);
    border: 1px solid var(--line); box-shadow: var(--shadow);
}
div[data-testid="stMetricLabel"] p {
    color: var(--muted); font-weight: 600; font-size: 12px;
    text-transform: uppercase; letter-spacing: 0.7px;
}
div[data-testid="stMetricValue"] { color: var(--ink); font-weight: 750; letter-spacing: -0.6px; }

.stButton > button {
    border-radius: 10px; font-weight: 600; min-height: 46px;
    border: 1px solid var(--line-strong); background: var(--surface); color: var(--ink);
    transition: all 0.15s ease;
}
.stButton > button:hover { border-color: var(--accent); color: var(--accent); }
.stButton > button[kind="primary"] {
    background: var(--accent); color: #ffffff; border: 1px solid var(--accent);
    font-size: 15px; letter-spacing: 0.2px;
    box-shadow: 0 1px 2px rgba(15,118,110,0.25);
}
.stButton > button[kind="primary"]:hover { background: var(--accent-hover); border-color: var(--accent-hover); color: #fff; }
.stButton > button:disabled { opacity: 0.4; box-shadow: none; }

div[data-testid="stFileUploader"] section {
    background: #fbfdff; border: 1.5px dashed var(--line-strong); border-radius: 10px;
}
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: var(--radius); }
div[data-testid="stDataFrame"] {
    border: 1px solid var(--line); border-radius: 10px; overflow: hidden;
}
div[data-testid="stAlert"]    { border-radius: 10px; }
div[data-testid="stExpander"] {
    background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
}
div[data-testid="stImage"] img { border-radius: 10px; border: 1px solid var(--line); }
.stMultiSelect [data-baseweb="select"] > div { border-radius: 10px; }
hr { border-color: var(--line); }

.app-foot { margin-top: 34px; padding-top: 14px; border-top: 1px solid var(--line); font-size: 12px; color: var(--muted); }

@media (max-width: 768px) {
    .block-container { padding: 1rem 0.9rem 2rem; }
    .page-head { flex-direction: column; align-items: flex-start; }
    .verdict-top { flex-direction: column; align-items: flex-start; }
    .verdict-num { text-align: left; }
}
</style>
""")


# Load the three trained models once and reuse them between Streamlit reruns.
@st.cache_resource
def load_system(project_path):
    return CheckoutSystem(project_path)


try:
    system = load_system(str(PROJECT_DIR))
    model_error = None
except Exception as exc:
    system = None
    model_error = str(exc)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    H(f"""
    <div class="brand">
      <div class="brand-logo">{icon("cart", 20)}</div>
      <div>
        <div class="brand-name">SMART RETAIL</div>
        <div class="brand-sub">Autonomous Checkout Platform</div>
      </div>
    </div>
    """)
    H('<div class="side-label">NAVIGATION</div>')

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Reconnaissance des produits",
            "Analyse séquentielle",
            "Détection des anomalies",
            "Décision finale",
            "Assistant IA",
            "Agents Monitoring",
        ],
        label_visibility="collapsed",
    )

    H('<div class="side-label">SYSTÈME</div>')
    if system is None:
        H('<div class="side-status"><span class="dot dot-bad"></span>Erreur de chargement des modèles</div>')
    else:
        H('<div class="side-status"><span class="dot dot-ok"></span>3 modèles chargés</div>')
    st.caption("CNN  ·  GRU  ·  Logistic Regression")


# --------------------------------------------------
# Shared helpers
# --------------------------------------------------
def page_header(section, title, subtitle):
    """En-tête de page : fil d'Ariane, titre, sous-titre, badge d'état."""
    if system is None:
        badge = '<span class="badge badge-bad"><span class="dot dot-bad"></span>Modèles indisponibles</span>'
    else:
        badge = '<span class="badge badge-ok"><span class="dot dot-ok"></span>Système opérationnel</span>'
    H(f"""
    <div class="page-head">
      <div>
        <div class="crumb">Smart Retail &nbsp;/&nbsp; <b>{esc(section)}</b></div>
        <div class="page-title">{esc(title)}</div>
        <div class="page-sub">{esc(subtitle)}</div>
      </div>
      <div>{badge}</div>
    </div>
    """)


def note(kind, text):
    ico = icon("info", 18) if kind == "info" else icon("alert", 18)
    H(f'<div class="note note-{kind}">{ico}<span>{esc(text)}</span></div>')


def section_title(text):
    H(f'<div class="section-title">{esc(text)}</div>')


def verdict_card(result):
    """Carte de décision : verdict, probabilité et jauge avec le seuil."""
    p = float(result["p_anomaly"])
    thr = float(result["threshold"])
    p_w = max(0.0, min(p, 1.0)) * 100
    thr_w = max(0.0, min(thr, 1.0)) * 100

    if result["decision"] == "CALL_SECURITY":
        css, ico = "verdict-bad", icon("alert", 24)
        title = "Vérification de sécurité recommandée"
        sub = "La probabilité d'anomalie dépasse le seuil de décision du modèle."
    else:
        css, ico = "verdict-ok", icon("check", 24)
        title = "Paiement autorisé"
        sub = "Aucun signal d'anomalie selon le seuil de décision du modèle."

    H(f"""
    <div class="verdict {css}">
      <div class="verdict-top">
        <div class="verdict-left">
          <div class="verdict-ico">{ico}</div>
          <div>
            <div class="verdict-h">{title}</div>
            <div class="verdict-s">{sub}</div>
          </div>
        </div>
        <div class="verdict-num">
          <div class="n">{p:.2%}</div>
          <div class="l">Probabilité d'anomalie</div>
        </div>
      </div>
      <div class="gauge-wrap">
        <div class="gauge-labels"><span>0 %</span><span>100 %</span></div>
        <div class="gauge">
          <div class="gauge-fill" style="width:{p_w:.2f}%"></div>
          <div class="gauge-mark" style="left:calc({thr_w:.2f}% - 1px)"></div>
          <div class="gauge-mark-label" style="left:{thr_w:.2f}%">Seuil {thr:.2%}</div>
        </div>
      </div>
      <div style="height:18px"></div>
    </div>
    """)


def show_result_summary(result):
    verdict_card(result)
    c1, c2, c3 = st.columns(3)
    c1.metric("Produits analysés", len(result["predicted_names"]))
    c2.metric("Probabilité d'anomalie", f'{result["p_anomaly"]:.2%}')
    c3.metric("Seuil de décision", f'{result["threshold"]:.2%}')

    st.caption(
        "Cette décision est une sortie du modèle et doit être interprétée "
        "dans le cadre des limites des données d'entraînement."
    )


def predictions_table(names, confidences):
    df = pd.DataFrame({
        "Produit prédit": names,
        "Confiance": [float(x) * 100 for x in confidences],
    })
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Confiance": st.column_config.ProgressColumn(
                "Confiance", min_value=0, max_value=100, format="%.1f%%"
            )
        },
    )


def top5_tables(result):
    for image_index, predictions in enumerate(result["top5_predictions"], start=1):
        st.markdown(f"**Image {image_index}**")
        top5_df = pd.DataFrame([
            {
                "Rang": rank,
                "Classe prédite": item["name"],
                "Confiance": float(item["confidence"]) * 100,
            }
            for rank, item in enumerate(predictions, start=1)
        ])
        st.dataframe(
            top5_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Confiance": st.column_config.ProgressColumn(
                    "Confiance", min_value=0, max_value=100, format="%.1f%%"
                )
            },
        )


def tags(items, css_class="tag-bad"):
    """Liste de produits sous forme d'étiquettes sobres."""
    if not items:
        return '<span class="tag tag-ok" style="margin-top:0">Aucun</span>'
    parts = [
        f'<span class="tag {css_class}" style="margin:0 6px 6px 0">{esc(name)}</span>'
        for name in items
    ]
    return "".join(parts)


def require_system():
    if system is None:
        st.error("Les modèles n'ont pas pu être chargés.")
        st.code(model_error)
        st.info(
            "Vérifiez que models.py, les trois fichiers de modèles, "
            "classes.json et rpc2dept.json sont dans le même dossier que app.py."
        )
        return False
    return True


def footer():
    H('<div class="app-foot">Smart Retail · Plateforme de caisse autonome · CNN · GRU · Régression logistique</div>')


# --------------------------------------------------
# Dashboard
# --------------------------------------------------
if page == "Dashboard":
    page_header(
        "Dashboard",
        "Vue d'ensemble du système",
        "Plateforme intelligente de caisse autonome : trois agents d'IA vérifient "
        "que le panier déclaré correspond au panier réellement présenté.",
    )

    ready = system is not None
    thr_txt = f"{system.threshold:.2%}" if ready else "—"
    H(f"""
    <div class="kpis">
      <div class="kpi">
        <div class="kpi-label">Agents intelligents</div>
        <div class="kpi-value">3</div>
        <div class="kpi-note">Vision · Séquence · Décision</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Classes de produits</div>
        <div class="kpi-value">200</div>
        <div class="kpi-note">Reconnues par le CNN</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Seuil de décision</div>
        <div class="kpi-value">{thr_txt}</div>
        <div class="kpi-note">Probabilité d'anomalie</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Statut</div>
        <div class="kpi-value">{"Prêt" if ready else "Erreur"}</div>
        <div class="kpi-note">{"Modèles chargés" if ready else "Chargement impossible"}</div>
      </div>
    </div>
    """)

    section_title("Architecture multi-agents")
    H(f"""
    <div class="pipeline">
      <div class="card">
        <div class="card-head">
          <div class="card-ico">{icon("eye", 20)}</div>
          <div><div class="card-step">ÉTAPE 01</div><div class="card-title">Vision Agent</div></div>
        </div>
        <p>Classification des images individuelles de produits.</p>
        <span class="tag">CNN ResNet18</span>
      </div>
      <div class="connector">{icon("chevron", 24)}</div>
      <div class="card">
        <div class="card-head">
          <div class="card-ico">{icon("activity", 20)}</div>
          <div><div class="card-step">ÉTAPE 02</div><div class="card-title">Sequence Agent</div></div>
        </div>
        <p>Analyse de la séquence des départements déclarés.</p>
        <span class="tag">GRU bidirectionnel</span>
      </div>
      <div class="connector">{icon("chevron", 24)}</div>
      <div class="card">
        <div class="card-head">
          <div class="card-ico">{icon("shield", 20)}</div>
          <div><div class="card-step">ÉTAPE 03</div><div class="card-title">Decision Agent</div></div>
        </div>
        <p>Estimation du risque d'anomalie du panier.</p>
        <span class="tag">Régression logistique</span>
      </div>
    </div>
    """)

    section_title("Mode d'emploi et limites")
    note(
        "info",
        "Pour tester le système, ouvrez « Décision finale », "
        "sélectionnez les produits déclarés et importez une image recadrée par produit.",
    )
    note(
        "warn",
        "Limite actuelle : le CNN reçoit des images de produits déjà recadrées. "
        "Il ne détecte pas automatiquement plusieurs objets dans une photo complète du panier.",
    )
    footer()


# --------------------------------------------------
# Product recognition
# --------------------------------------------------
elif page == "Reconnaissance des produits":
    page_header("Reconnaissance des produits", "Reconnaissance des produits", "Agent 1 — CNN ResNet18")
    note(
        "info",
        "Le modèle classe chaque image de produit fournie séparément. "
        "Pour lancer l'analyse complète, utilisez la page « Décision finale ».",
    )
    st.write("")

    if require_system():
        st.metric("Nombre de classes connues", len(system.id2name))
        st.caption("Prétraitement : redimensionnement 224 × 224 et normalisation ImageNet.")

    result = st.session_state.get("checkout_result")
    if result:
        section_title("Dernière reconnaissance")
        predictions_table(result["predicted_names"], result["confidences"])

        if "top5_predictions" in result:
            section_title("Top-5 des prédictions")
            top5_tables(result)
    footer()


# --------------------------------------------------
# Sequence analysis
# --------------------------------------------------
elif page == "Analyse séquentielle":
    page_header("Analyse séquentielle", "Analyse séquentielle", "Agent 2 — GRU bidirectionnel")
    note(
        "info",
        "Le GRU analyse la séquence des départements correspondant aux produits déclarés. "
        "Il ne suit pas la position physique du client dans le magasin.",
    )
    st.write("")

    result = st.session_state.get("checkout_result")
    if result:
        score = result["agents"]["sequence"]["rnn_score"]
        st.metric("Score GRU", f"{score:.4f}")

        section_title("Produits déclarés dans l'ordre choisi")
        parts = []
        total = len(result["declared_names"])
        for i, name in enumerate(result["declared_names"], start=1):
            parts.append(
                f'<span class="seq-item"><span class="seq-n">{i}</span>{esc(name)}</span>'
            )
            if i < total:
                parts.append(f'<span class="seq-arrow">{icon("chevron", 18)}</span>')
        H('<div class="seq">' + "".join(parts) + "</div>")
    else:
        st.warning("Aucun résultat pour le moment. Lancez une analyse depuis « Décision finale ».")
    footer()


# --------------------------------------------------
# Anomaly detection
# --------------------------------------------------
elif page == "Détection des anomalies":
    page_header("Détection des anomalies", "Détection des anomalies", "Agent 3 — Régression logistique")

    result = st.session_state.get("checkout_result")
    if result:
        show_result_summary(result)

        section_title("Éléments utilisés par l'agent de décision")
        agent = result["agents"]["decision"]
        c1, c2 = st.columns(2)
        c1.metric("Éléments non concordants", agent["n_unm_total"])
        c2.metric("Différence absolue du nombre d'articles", agent["abs_count_diff"])
    else:
        st.warning("Aucun résultat pour le moment. Lancez une analyse depuis « Décision finale ».")
    footer()


# --------------------------------------------------
# Final decision / main input form
# --------------------------------------------------
elif page == "Décision finale":
    page_header(
        "Décision finale",
        "Décision finale",
        "Exécution du pipeline complet : CNN → GRU → Régression logistique.",
    )

    if require_system():
        left_in, right_in = st.columns(2, gap="large")

        # ----- Étape 1 : produits déclarés -----
        with left_in:
            with st.container(border=True):
                H('<div class="step-label">ÉTAPE 1</div>')
                st.markdown("#### Déclarer les produits du panier")
                options = sorted(system.id2name.values())
                selected_names = st.multiselect(
                    "Choisissez les produits déclarés (l'ordre de sélection est conservé) :",
                    options=options,
                    help="Sélectionnez les catégories des produits que le client déclare avoir dans son panier.",
                )

        name_to_id = {name: class_id - 1 for class_id, name in system.id2name.items()}
        declared_ids = [name_to_id[name] for name in selected_names]

        # ----- Étape 2 : images -----
        with right_in:
            with st.container(border=True):
                H('<div class="step-label">ÉTAPE 2</div>')
                st.markdown("#### Importer les images des produits")
                uploaded_files = st.file_uploader(
                    "Importez une image recadrée par produit",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    help="Chaque fichier doit montrer un produit individuellement, pas une photo globale contenant plusieurs produits.",
                )

        if uploaded_files:
            st.write(f"Images importées : **{len(uploaded_files)}**")
            preview_cols = st.columns(min(6, len(uploaded_files)))
            for i, file in enumerate(uploaded_files):
                with preview_cols[i % len(preview_cols)]:
                    st.image(file, caption=file.name, use_container_width=True)

        st.caption(
            "Pour une comparaison cohérente, le nombre d'images doit correspondre "
            "au nombre de produits déclarés. Les images doivent être des produits individuels."
        )

        run = st.button(
            "Analyser le panier",
            type="primary",
            use_container_width=True,
            disabled=(len(declared_ids) == 0 or len(uploaded_files) == 0),
        )

        if run:
            if len(declared_ids) != len(uploaded_files):
                st.error(
                    f"Le nombre de produits déclarés ({len(declared_ids)}) "
                    f"doit correspondre au nombre d'images ({len(uploaded_files)})."
                )
            else:
                try:
                    pil_images = []
                    for uploaded in uploaded_files:
                        uploaded.seek(0)
                        pil_images.append(Image.open(uploaded).convert("RGB"))

                    with st.spinner("Les trois agents analysent le panier..."):
                        result = system.process(declared_ids, pil_images)

                    st.session_state["checkout_result"] = result
                    st.success("Analyse terminée.")
                except Exception as exc:
                    st.error("Une erreur est survenue pendant l'analyse.")
                    st.exception(exc)

        result = st.session_state.get("checkout_result")
        if result:
            st.divider()
            section_title("Résultat de l'analyse")
            show_result_summary(result)

            left, right = st.columns(2, gap="large")
            with left:
                with st.container(border=True):
                    st.markdown("**Produits prédits par le CNN**")
                    predictions_table(result["predicted_names"], result["confidences"])

                    if "top5_predictions" in result:
                        with st.expander("Afficher les 5 meilleures prédictions (Top-5)"):
                            top5_tables(result)

            with right:
                with st.container(border=True):
                    st.markdown("**Comparaison avec la déclaration**")
                    st.write("Produits déclarés non reconnus :")
                    H(tags(result["declared_not_seen"]))
                    st.write("")
                    st.write("Produits reconnus non déclarés :")
                    H(tags(result["seen_not_declared"]))

            with st.expander("Détails techniques des agents"):
                st.json(result["agents"])
    footer()


# --------------------------------------------------
# Assistant IA (Llama local via Ollama)
# --------------------------------------------------
elif page == "Assistant IA":
    page_header(
        "Assistant IA",
        "Assistant IA",
        "Explication du résultat en langage naturel avec Llama (local et gratuit).",
    )
    note(
        "info",
        "L'assistant ne prend aucune décision : il explique seulement le résultat "
        "calculé par les trois agents. La décision reste celle de la régression logistique.",
    )
    st.write("")

    model_name = st.text_input(
        "Modèle Ollama",
        value=llm_assistant.DEFAULT_MODEL,
        help="Exemples : llama3.2 (3B) ou llama3.2:1b (plus léger et plus rapide).",
    )
    ollama_ok, ollama_msg = llm_assistant.check_ollama(model_name)
    if not ollama_ok:
        st.error(ollama_msg)
        st.code(f"ollama pull {model_name}", language="bash")

    result = st.session_state.get("checkout_result")
    if not result:
        st.warning("Aucun résultat pour le moment. Lancez une analyse depuis « Décision finale ».")
    elif ollama_ok:
        # Nouvelle analyse => on efface l'ancienne conversation
        signature = (round(float(result["p_anomaly"]), 6), tuple(result["declared_names"]))
        if st.session_state.get("llm_signature") != signature:
            st.session_state["llm_signature"] = signature
            st.session_state["llm_messages"] = []
            st.session_state["llm_explanation"] = None

        section_title("Résultat à expliquer")
        verdict_card(result)

        if st.button("Générer l'explication", type="primary", use_container_width=True):
            with st.spinner("Llama rédige l'explication..."):
                try:
                    st.session_state["llm_explanation"] = llm_assistant.explain_decision(
                        result, model_name
                    )
                except Exception as exc:
                    st.error("Le modèle n'a pas pu répondre.")
                    st.exception(exc)

        if st.session_state.get("llm_explanation"):
            with st.container(border=True):
                st.markdown("**Explication**")
                st.markdown(st.session_state["llm_explanation"])
            st.caption(
                "Texte généré par un modèle de langage : à lire comme une aide à la "
                "compréhension, pas comme une preuve."
            )

        section_title("Poser une question sur ce résultat")
        history = st.session_state.setdefault("llm_messages", [])
        for message in history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ex. : pourquoi le système a-t-il appelé la sécurité ?")
        if question:
            history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Llama réfléchit..."):
                    try:
                        answer = llm_assistant.answer_question(result, history, model_name)
                    except Exception as exc:
                        answer = f"Erreur lors de l'appel au modèle : {exc}"
                st.markdown(answer)
            history.append({"role": "assistant", "content": answer})

        if history and st.button("Effacer la conversation"):
            st.session_state["llm_messages"] = []
            st.rerun()
    footer()


# --------------------------------------------------
# Monitoring
# --------------------------------------------------
elif page == "Agents Monitoring":
    page_header("Agents Monitoring", "Agents Monitoring", "État de chargement des modèles.")

    if system is not None:
        rows = [
            ("eye", "Vision Agent", "ResNet18 CNN"),
            ("activity", "Sequence Agent", "Bidirectional GRU"),
            ("shield", "Decision Agent", "Logistic Regression"),
        ]
        cols = st.columns(3)
        for col, (ico, agent_name, model_name) in zip(cols, rows):
            with col:
                H(f"""
                <div class="card">
                  <div class="card-head">
                    <div class="card-ico">{icon(ico, 20)}</div>
                    <div><div class="card-step">AGENT</div><div class="card-title">{agent_name}</div></div>
                  </div>
                  <p>{model_name}</p>
                  <span class="tag tag-ok"><span class="dot dot-ok"></span>Chargé</span>
                </div>
                """)

        st.write("")
        m1, m2 = st.columns(2)
        m1.metric("Appareil de calcul", str(system.device).upper())
        m2.metric("Seuil de décision", f"{system.threshold:.6f}")
    else:
        st.error("Un ou plusieurs modèles n'ont pas pu être chargés.")
        st.code(model_error)

    result = st.session_state.get("checkout_result")
    if result:
        st.divider()
        section_title("Dernière exécution")
        c1, c2 = st.columns(2)
        c1.metric("Décision", result["decision"])
        c2.metric("Probabilité d'anomalie", f'{result["p_anomaly"]:.2%}')
    footer()
