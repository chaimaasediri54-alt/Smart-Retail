import streamlit as st
from pathlib import Path
from PIL import Image
import pandas as pd

from models import CheckoutSystem


# --------------------------------------------------
# Configuration
# --------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Smart Retail",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp { background-color: #f5f7fb; }
.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #17365D;
}
.subtitle { color: #64748b; font-size: 16px; }
div[data-testid="stMetric"] {
    background: white;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #e5eaf2;
}
</style>
""", unsafe_allow_html=True)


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
st.sidebar.title("🛒 SMART RETAIL")
st.sidebar.caption("Autonomous Checkout Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Reconnaissance des produits",
        "Analyse séquentielle",
        "Détection des anomalies",
        "Décision finale",
        "Agents Monitoring"
    ]
)

if system is None:
    st.sidebar.error("Erreur de chargement des modèles")
else:
    st.sidebar.success("3 modèles chargés")

st.sidebar.caption("CNN • GRU • Logistic Regression")


# --------------------------------------------------
# Shared helpers
# --------------------------------------------------
def show_result_summary(result):
    c1, c2, c3 = st.columns(3)
    c1.metric("Produits analysés", len(result["predicted_names"]))
    c2.metric("Probabilité d'anomalie", f'{result["p_anomaly"]:.2%}')
    c3.metric("Seuil de décision", f'{result["threshold"]:.2%}')

    if result["decision"] == "CALL_SECURITY":
        st.error("⚠️ Anomalie détectée : vérification par un agent de sécurité recommandée.")
    else:
        st.success("✅ Aucun signal d'anomalie selon le seuil du modèle. Paiement autorisé par le système.")

    st.caption(
        "Cette décision est une sortie du modèle et doit être interprétée "
        "dans le cadre des limites des données d'entraînement."
    )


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


# --------------------------------------------------
# Dashboard
# --------------------------------------------------
if page == "Dashboard":
    st.markdown(
        '<div class="main-title">Smart Retail Dashboard</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">Plateforme intelligente de caisse autonome</div>',
        unsafe_allow_html=True
    )
    st.write("")
    st.subheader("Vue générale du système")

    col1, col2, col3 = st.columns(3)
    col1.metric("Agents intelligents", "3")
    col2.metric("Classes de produits", "200")
    col3.metric("Statut", "Prêt" if system is not None else "Erreur")

    st.divider()
    st.subheader("Architecture Multi-Agents")
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### 👁️ Vision Agent")
        st.write("CNN ResNet18 : classification des images individuelles de produits.")

    with c2:
        st.markdown("### 🔄 Sequence Agent")
        st.write("GRU bidirectionnel : analyse de la séquence des départements déclarés.")

    with c3:
        st.markdown("### 🛡️ Decision Agent")
        st.write("Régression logistique : estimation du risque d'anomalie du panier.")

    st.divider()
    st.info(
        "Pour tester le système, ouvrez « Décision finale », "
        "sélectionnez les produits déclarés et importez une image recadrée par produit."
    )
    st.warning(
        "Limite actuelle : le CNN reçoit des images de produits déjà recadrées. "
        "Il ne détecte pas automatiquement plusieurs objets dans une photo complète du panier."
    )


# --------------------------------------------------
# Product recognition
# --------------------------------------------------
elif page == "Reconnaissance des produits":
    st.title("👁️ Reconnaissance des produits")
    st.write("Agent 1 — CNN ResNet18")
    st.info(
        "Le modèle classe chaque image de produit fournie séparément. "
        "Pour lancer l'analyse complète, utilisez la page « Décision finale »."
    )

    if require_system():
        st.metric("Nombre de classes connues", len(system.id2name))
        st.caption("Prétraitement : redimensionnement 224 × 224 et normalisation ImageNet.")

    result = st.session_state.get("checkout_result")
    if result:
        st.subheader("Dernière reconnaissance")
        df = pd.DataFrame({
            "Produit prédit": result["predicted_names"],
            "Confiance": [f"{x:.2%}" for x in result["confidences"]]
        })
        st.dataframe(df, use_container_width=True, hide_index=True)

        if "top5_predictions" in result:
            st.subheader("Top-5 Predictions")
            for image_index, predictions in enumerate(result["top5_predictions"], start=1):
                st.markdown(f"**Image {image_index}**")
                top5_df = pd.DataFrame([
                    {
                        "Rang": rank,
                        "Classe prédite": item["name"],
                        "Confiance": f'{item["confidence"]:.2%}',
                    }
                    for rank, item in enumerate(predictions, start=1)
                ])
                st.dataframe(top5_df, use_container_width=True, hide_index=True)


# --------------------------------------------------
# Sequence analysis
# --------------------------------------------------
elif page == "Analyse séquentielle":
    st.title("🔄 Analyse séquentielle")
    st.write("Agent 2 — GRU bidirectionnel")

    st.info(
        "Le GRU analyse la séquence des départements correspondant aux produits déclarés. "
        "Il ne suit pas la position physique du client dans le magasin."
    )

    result = st.session_state.get("checkout_result")
    if result:
        score = result["agents"]["sequence"]["rnn_score"]
        st.metric("Score GRU", f"{score:.4f}")
        st.write("Produits déclarés dans l'ordre choisi :")
        st.write(" → ".join(result["declared_names"]))
    else:
        st.warning("Aucun résultat pour le moment. Lancez une analyse depuis « Décision finale ».")


# --------------------------------------------------
# Anomaly detection
# --------------------------------------------------
elif page == "Détection des anomalies":
    st.title("🛡️ Détection des anomalies")
    st.write("Agent 3 — Logistic Regression")

    result = st.session_state.get("checkout_result")
    if result:
        show_result_summary(result)
        st.subheader("Éléments utilisés par l'agent de décision")
        agent = result["agents"]["decision"]
        c1, c2 = st.columns(2)
        c1.metric("Éléments non concordants", agent["n_unm_total"])
        c2.metric("Différence absolue du nombre d'articles", agent["abs_count_diff"])
    else:
        st.warning("Aucun résultat pour le moment. Lancez une analyse depuis « Décision finale ».")


# --------------------------------------------------
# Final decision / main input form
# --------------------------------------------------
elif page == "Décision finale":
    st.title("✅ Décision finale")
    st.write("Exécuter le pipeline complet : CNN → GRU → Logistic Regression")

    if require_system():
        st.markdown("#### 1. Déclarer les produits du panier")
        options = sorted(system.id2name.values())
        selected_names = st.multiselect(
            "Choisissez les produits déclarés (l'ordre de sélection est conservé) :",
            options=options,
            help="Sélectionnez les catégories des produits que le client déclare avoir dans son panier."
        )

        name_to_id = {name: class_id - 1 for class_id, name in system.id2name.items()}
        declared_ids = [name_to_id[name] for name in selected_names]

        st.markdown("#### 2. Importer les images des produits")
        uploaded_files = st.file_uploader(
            "Importez une image recadrée par produit",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            help="Chaque fichier doit montrer un produit individuellement, pas une photo globale contenant plusieurs produits."
        )

        if uploaded_files:
            st.write(f"Images importées : **{len(uploaded_files)}**")
            preview_cols = st.columns(min(4, len(uploaded_files)))
            for i, file in enumerate(uploaded_files):
                with preview_cols[i % len(preview_cols)]:
                    st.image(file, caption=file.name, use_container_width=True)

        st.caption(
            "Pour une comparaison cohérente, le nombre d'images doit correspondre "
            "au nombre de produits déclarés. Les images doivent être des produits individuels."
        )

        run = st.button(
            "🚀 Analyser le panier",
            type="primary",
            use_container_width=True,
            disabled=(len(declared_ids) == 0 or len(uploaded_files) == 0)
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
            st.subheader("Résultat de l'analyse")
            show_result_summary(result)

            left, right = st.columns(2)
            with left:
                st.markdown("**Produits prédits par CNN**")
                pred_df = pd.DataFrame({
                    "Produit": result["predicted_names"],
                    "Confiance": [f"{x:.2%}" for x in result["confidences"]]
                })
                st.dataframe(pred_df, use_container_width=True, hide_index=True)

                if "top5_predictions" in result:
                    with st.expander("Afficher les 5 meilleures prédictions (Top-5)"):
                        for image_index, predictions in enumerate(result["top5_predictions"], start=1):
                            st.markdown(f"**Image {image_index}**")
                            top5_df = pd.DataFrame([
                                {
                                    "Rang": rank,
                                    "Classe prédite": item["name"],
                                    "Confiance": f'{item["confidence"]:.2%}',
                                }
                                for rank, item in enumerate(predictions, start=1)
                            ])
                            st.dataframe(top5_df, use_container_width=True, hide_index=True)

            with right:
                st.markdown("**Comparaison avec la déclaration**")
                st.write("Produits déclarés non reconnus :")
                st.write(result["declared_not_seen"] or "Aucun")
                st.write("Produits reconnus non déclarés :")
                st.write(result["seen_not_declared"] or "Aucun")

            with st.expander("Détails techniques des agents"):
                st.json(result["agents"])


# --------------------------------------------------
# Monitoring
# --------------------------------------------------
elif page == "Agents Monitoring":
    st.title("📊 Agents Monitoring")
    st.write("État de chargement des modèles")

    if system is not None:
        rows = [
            {"Agent": "Vision Agent", "Modèle": "ResNet18 CNN", "Statut": "Chargé"},
            {"Agent": "Sequence Agent", "Modèle": "Bidirectional GRU", "Statut": "Chargé"},
            {"Agent": "Decision Agent", "Modèle": "Logistic Regression", "Statut": "Chargé"},
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.metric("Appareil de calcul", str(system.device).upper())
        st.metric("Seuil de décision", f"{system.threshold:.6f}")
    else:
        st.error("Un ou plusieurs modèles n'ont pas pu être chargés.")
        st.code(model_error)

    result = st.session_state.get("checkout_result")
    if result:
        st.divider()
        st.subheader("Dernière exécution")
        st.write("Décision :", result["decision"])
        st.write("Probabilité d'anomalie :", f'{result["p_anomaly"]:.2%}')
