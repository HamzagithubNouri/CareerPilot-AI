# 🧭 CareerPilot AI (v2 : vraiment agentique)

Un SUPERVISOR (LLM, `create_supervisor`) choisit quel agent travailler :
pfe_scout (ReAct) -> cv_coach (ReAct) -> writer -> critic, puis VALIDATION HUMAINE (interrupt).

## Installation (une seule fois)
1. Installer Python 3.12 (3.14 est trop récent pour certains paquets) et Git
2. (Plan B local) Installer Ollama : https://ollama.com puis `ollama pull qwen3:8b`
3. `py -3.12 -m venv .venv`
4. Activer : `.venv\Scripts\activate`
5. `pip install -r requirements.txt`
6. `copy .env.example .env` puis ouvrir `.env` et coller tes clés GOOGLE_API_KEY (aistudio.google.com) et GROQ_API_KEY (console.groq.com)

## Modèles
Superviseur = Groq (openai/gpt-oss-120b), agents = Gemini (gemini-3.6-flash). Les noms changent vite : vérifie-les dans la doc si une erreur 404 apparaît. Plan B : `ollama` dans les deux PROVIDER.

## Tester sans Ollama ni clés
`pytest`  (le workflow est joué par un faux LLM)

## Tester avec Ollama, dans le terminal
`python -m app.multi_agent`  (utilise cv_test.txt)

## Lancer l'application (2 terminaux, venv activé)
1. `uvicorn app.main:app --reload`
2. `streamlit run frontend/streamlit_app.py`

## À faire
- Remplacer les sujets EXEMPLE de `data/pfe_topics.json` par de vrais sujets
- Compléter `KNOWN_SKILLS` dans `app/tools.py`

## Fichiers clés
- app/multi_agent.py : supervisor + agents + human review
- app/tools.py       : les outils des agents
- app/scoring.py     : score transparent (sans LLM)
- app/llm.py         : appels LLM structurés (Ollama)
