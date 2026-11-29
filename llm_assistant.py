"""
llm_assistant.py : assistant en langage naturel pour Smart Retail.

Rôle : expliquer en français le résultat calculé par les trois agents
(CNN, GRU, régression logistique) en utilisant Llama exécuté en local
avec Ollama (gratuit, sans clé API, sans envoi de données sur Internet).

IMPORTANT : le LLM ne prend AUCUNE décision. La décision (PAYMENT_OK ou
CALL_SECURITY) vient uniquement de la régression logistique et de son seuil.
Le LLM ne fait que reformuler et expliquer ce résultat.
"""

import requests

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:1b"   # 3B ; utilisez "llama3.2:1b" si le PC est lent


SYSTEM_PROMPT = (
    "Tu es l'assistant du système de caisse autonome Smart Retail. "
    "Tu expliques en français, de façon claire et courte, le résultat de l'analyse "
    "d'un panier à un employé du magasin.\n"
    "Règles strictes :\n"
    "- Utilise UNIQUEMENT les données fournies dans le contexte ci-dessous.\n"
    "- N'invente aucun chiffre, aucun produit, aucune cause.\n"
    "- Ne modifie jamais la décision : elle vient de la régression logistique "
    "et de son seuil. Tu ne fais que l'expliquer.\n"
    "- Si une information n'est pas dans le contexte, dis que tu ne la connais pas.\n"
    "- Rappelle que la décision est une sortie de modèle, pas une preuve de fraude."
)


# --------------------------------------------------
# Vérification d'Ollama
# --------------------------------------------------
def check_ollama(model=DEFAULT_MODEL):
    """Retourne (True, message) si Ollama tourne et si le modèle est installé."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        response.raise_for_status()
    except Exception:
        return False, (
            "Ollama n'est pas lancé. Installez-le depuis ollama.com, "
            "puis ouvrez l'application Ollama (ou lancez « ollama serve »)."
        )

    installed = [m.get("name", "") for m in response.json().get("models", [])]
    wanted = model if ":" in model else model + ":latest"
    if wanted not in installed and model not in installed:
        return False, (
            f"Le modèle « {model} » n'est pas téléchargé. "
            f"Dans un terminal, lancez : ollama pull {model}"
        )
    return True, "Ollama est prêt."


# --------------------------------------------------
# Construction du contexte à partir du résultat du système
# --------------------------------------------------
def build_context(result):
    decision = result.get("decision")
    decision_txt = (
        "VÉRIFICATION PAR UN AGENT DE SÉCURITÉ RECOMMANDÉE (CALL_SECURITY)"
        if decision == "CALL_SECURITY"
        else "PAIEMENT AUTORISÉ (PAYMENT_OK)"
    )

    agents = result.get("agents", {})
    decision_agent = agents.get("decision", {})
    sequence_agent = agents.get("sequence", {})

    predicted = [
        f"{name} (confiance {float(conf):.1%})"
        for name, conf in zip(result.get("predicted_names", []), result.get("confidences", []))
    ]

    lines = [
        "CONTEXTE DU RÉSULTAT ACTUEL",
        f"- Décision du système : {decision_txt}",
        f"- Probabilité d'anomalie : {float(result['p_anomaly']):.2%}",
        f"- Seuil de décision : {float(result['threshold']):.2%}",
        f"- Produits déclarés (dans l'ordre) : {', '.join(result.get('declared_names', [])) or 'aucun'}",
        f"- Produits reconnus par le CNN : {', '.join(predicted) or 'aucun'}",
        f"- Produits déclarés non reconnus : {', '.join(result.get('declared_not_seen', [])) or 'aucun'}",
        f"- Produits reconnus non déclarés : {', '.join(result.get('seen_not_declared', [])) or 'aucun'}",
    ]
    if "n_unm_total" in decision_agent:
        lines.append(f"- Éléments non concordants : {decision_agent['n_unm_total']}")
    if "abs_count_diff" in decision_agent:
        lines.append(f"- Différence absolue du nombre d'articles : {decision_agent['abs_count_diff']}")
    if "rnn_score" in sequence_agent:
        lines.append(f"- Score du GRU (séquence des départements) : {float(sequence_agent['rnn_score']):.4f}")

    return "\n".join(lines)


# --------------------------------------------------
# Appel au modèle
# --------------------------------------------------
def _chat(messages, model, timeout=180):
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2},   # bas = réponses plus sobres et fiables
    }
    response = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def explain_decision(result, model=DEFAULT_MODEL):
    """Explication courte du résultat pour un employé du magasin."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + build_context(result)},
        {
            "role": "user",
            "content": (
                "Explique ce résultat en 4 à 6 phrases : 1) la décision, "
                "2) les éléments qui l'expliquent (écarts entre déclaré et reconnu, "
                "probabilité par rapport au seuil), 3) ce que l'employé peut faire ensuite."
            ),
        },
    ]
    return _chat(messages, model)


def answer_question(result, history, model=DEFAULT_MODEL):
    """Répond à une question de l'utilisateur sur le résultat actuel.
    `history` est la liste des messages {role, content} de la conversation."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + build_context(result)}]
    messages.extend(history)
    return _chat(messages, model)
