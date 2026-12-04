"""Le seul fichier qui choisit le LLM (Ollama, Gemini ou Groq).

Chaque RÔLE a sa config dans .env :
  SUPERVISOR_PROVIDER / SUPERVISOR_MODEL  -> le superviseur (petites décisions, rapide)
  AGENT_PROVIDER      / AGENT_MODEL       -> les agents et les extractions (modèle principal)
Providers possibles : ollama | gemini | groq
"""
import json
import os

from dotenv import load_dotenv

load_dotenv()

# Modèles par défaut (vérifiés le 28/11/2026 : les noms de modèles changent vite !).
DEFAULT_MODELS = {
    "ollama": "qwen3:8b",
    "gemini": "gemini-3.6-flash",
    "groq": "openai/gpt-oss-120b",
}
API_KEYS = {"gemini": "GOOGLE_API_KEY", "groq": "GROQ_API_KEY"}


def get_chat_model(role: str = "agent"):
    """role = 'supervisor' ou 'agent'."""
    prefix = role.upper()
    provider = os.getenv(f"{prefix}_PROVIDER", "ollama").strip().lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(f"{prefix}_PROVIDER='{provider}' inconnu. Choisis : ollama, gemini ou groq.")
    model = os.getenv(f"{prefix}_MODEL", "").strip() or DEFAULT_MODELS[provider]

    key_name = API_KEYS.get(provider)
    if key_name and not os.getenv(key_name):
        raise RuntimeError(f"Clé manquante : ajoute {key_name}=... dans ton fichier .env")

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        # Pas de temperature : les modèles Gemini 3.x l'ignorent.
        return ChatGoogleGenerativeAI(model=model, max_retries=4)
    if provider == "groq":
        from langchain_groq import ChatGroq

        class RobustChatGroq(ChatGroq):
            """Deux défauts de Groq/gpt-oss corrigés par un réessai (3 essais max) :
            1) erreur 400 'tool_use_failed' (JSON d'appel d'outil mal écrit) ;
            2) réponse VIDE (ni texte, ni outil)."""

            def _generate(self, *args, **kwargs):
                for essai in range(1, 4):
                    try:
                        result = super()._generate(*args, **kwargs)
                    except Exception as e:
                        if "tool_use_failed" in str(e) and essai < 3:
                            continue
                        raise
                    msg = result.generations[0].message
                    vide = not getattr(msg, "tool_calls", None) and not _text(msg.content).strip()
                    if vide and essai < 3:
                        continue
                    return result

        # petite température : un réessai doit pouvoir donner une réponse différente
        return RobustChatGroq(model=model, temperature=0.2, max_retries=4)
    from langchain_ollama import ChatOllama
    return ChatOllama(model=model, base_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
                      temperature=0)


def _text(content) -> str:
    """Certains modèles renvoient une liste de blocs au lieu d'un texte."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


def _extract_json(text: str) -> str:
    """Garde seulement ce qui est entre la première '{' et la dernière '}'."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Aucun JSON trouvé dans la réponse")
    return text[start:end + 1]


def _ask_json(schema, prompt: str):
    """Plan B fiable : on demande du JSON en texte, puis Pydantic le vérifie.
    (Évite le mode 'appel d'outil forcé' de Groq, qui échoue parfois.)"""
    model = get_chat_model("agent")
    consigne = (
        prompt
        + "\n\nRéponds UNIQUEMENT avec un objet JSON valide, sans texte autour et sans ```, "
        + "qui respecte ce schéma :\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )
    derniere_erreur = None
    for _ in range(3):
        texte = _text(model.invoke(consigne).content)
        try:
            return schema.model_validate_json(_extract_json(texte))
        except Exception as e:  # JSON absent ou invalide : on redemande
            derniere_erreur = e
            consigne += f"\n\nTa réponse précédente était invalide ({e}). Réponds avec le JSON seulement."
    raise ValueError(f"Impossible d'obtenir un JSON valide : {derniere_erreur}")


def ask_structured(schema, prompt: str):
    """Pose une question et reçoit un objet Pydantic."""
    if os.getenv("AGENT_PROVIDER", "ollama").strip().lower() == "groq":
        return _ask_json(schema, prompt)
    return get_chat_model("agent").with_structured_output(schema).invoke(prompt)


def ask_text(prompt: str) -> str:
    return _text(get_chat_model("agent").invoke(prompt).content)
