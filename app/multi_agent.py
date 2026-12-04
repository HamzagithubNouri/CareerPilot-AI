"""Système multi-agents CareerPilot (app/multi_agent.py).

Structure :
  graphe externe  :  START -> team -> human_review -> (accept: END | refus: team)
  'team' (supervisor LLM) : pfe_scout, cv_coach, writer, critic

Le supervisor est un LLM (il choisit les agents). La validation humaine est dans le
graphe externe : elle est donc garantie, le LLM ne peut pas la sauter.
"""
import os
from typing import Literal 
import re
import json

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command, interrupt
from langgraph_supervisor import create_supervisor

from app.llm import get_chat_model
from app.tools import (
    check_claims_against_cv, extract_cv_profile, extract_job_requirements,
    match_cv_to_topic, read_webpage, search_local_pfe, set_cv, web_search,rank_local_topics,
)

try:  # lit le fichier .env s'il y a python-dotenv
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MAX_REVISIONS = 2          # nombre max de refus de l'utilisateur
RECURSION_LIMIT = 80       # filet de sécurité contre les boucles

# Deux modèles : un rapide pour le superviseur, un principal pour les agents (voir .env)
supervisor_llm = get_chat_model("supervisor")
llm = get_chat_model("agent")

# ---------------- Limiter la taille des messages envoyés au LLM ----------------
# Groq gratuit : environ 8000 tokens par minute pour gpt-oss-120b (sinon erreur 413).

CAP_TOOL, CAP_AI = 1500, 4500          # caractères max par message
BUDGET_TOTAL = 16000                    # au-delà, on raccourcit encore
HARD_BUDGET = 14000                     # limite finale (caractères)


def compact_context(state):
    """Raccourcit les longs résultats d'outils et les longues réponses d'agents.
    Le message de départ (le CV) n'est jamais coupé."""
    messages = state["messages"]
    total = sum(len(_as_text(m.content)) for m in messages)
    facteur = 0.4 if total > BUDGET_TOTAL else 1.0
    caps = {"tool": int(CAP_TOOL * facteur), "ai": int(CAP_AI * facteur)}
    sortie = []
    for i, m in enumerate(messages):
        texte = _as_text(m.content)
        cap = caps.get(m.type)
        if i > 0 and cap and len(texte) > cap:
            m = m.model_copy(update={"content": texte[:cap] + " […texte raccourci]"})
        sortie.append(m)
    # budget dur : on vide les plus anciens résultats (on garde les messages, donc les appels
    # d'outils restent bien associés à leur réponse)
    total = sum(len(_as_text(m.content)) for m in sortie)
    i = 1
    while total > HARD_BUDGET and i < len(sortie) - 2:
        texte = _as_text(sortie[i].content)
        if sortie[i].type in ("tool", "ai") and len(texte) > 120:
            sortie[i] = sortie[i].model_copy(update={"content": "[ancien résultat supprimé]"})
            total -= len(texte) - 26
        i += 1
    return {"llm_input_messages": sortie}


AGENTS_ORDER = ["pfe_scout", "cv_coach", "writer", "critic"]
MAX_CALLS_PER_AGENT = 2


def supervisor_hook(state):
    """Comme compact_context, + un petit tableau de bord pour le superviseur :
    combien de fois chaque agent a déjà été appelé (évite les boucles)."""
    sortie = compact_context(state)["llm_input_messages"]
    appels = {a: 0 for a in AGENTS_ORDER}
    for m in state["messages"]:
        nom = getattr(m, "name", None) or ""
        if m.type == "tool" and nom.startswith("transfer_to_"):
            agent = nom[len("transfer_to_"):]
            if agent in appels:
                appels[agent] += 1
    suivant = next((a for a in AGENTS_ORDER if appels[a] == 0), None)
    consigne = (f"Prochain agent conseillé : {suivant}." if suivant
                else "Tous les agents ont travaillé : écris maintenant la réponse finale.")
    bloquer = [a for a, n in appels.items() if n >= MAX_CALLS_PER_AGENT]
    if bloquer:
        consigne += f" Ne rappelle PLUS : {', '.join(bloquer)}."
    tableau = ", ".join(f"{a}={n}" for a, n in appels.items())
    sortie.append(HumanMessage(content=f"[Suivi automatique] Appels déjà faits : {tableau}. {consigne}"))
    return {"llm_input_messages": sortie}


# ---------------- Agents ----------------

pfe_scout = create_react_agent(
    llm,
    tools=[search_local_pfe, web_search, read_webpage, extract_job_requirements],
    prompt=(
        "Tu es pfe_scout : tu trouves des sujets de PFE adaptés au candidat.\n"
        "- Commence par search_local_pfe. Si moins de 3 résultats, utilise web_search.\n"
        "- Si search_local_pfe renvoie au moins 3 sujets, tu ne fais AUCUN web_search ni "
        "read_webpage : réponds tout de suite avec les sujets locaux.\n"
        "- Pour web_search : requête COURTE (3 à 6 mots simples), SANS guillemets ni "
        "apostrophes ni caractères spéciaux, en français avec PFE 2027. "
        "Exemple : stage PFE 2027 python NLP.\n"
        "- Pour un lien prometteur, utilise read_webpage puis extract_job_requirements.\n"
        "- Un sujet valide est une VRAIE offre de PFE ou de stage. IGNORE les tutoriels, "
        "dépôts GitHub, documentations, conférences et articles de blog.\n"
        "- Réponds avec 3 sujets maximum : titre, compétences requises, source.\n"
        "- Si web_search répond RECHERCHE_WEB_INDISPONIBLE, ne le rappelle plus. "
        "Ne lis jamais deux fois la même page.\n"
        "- Les sujets trouvés sur le web sont des PISTES : présente-les à part, avec leur lien.\n"
        "- Pour chaque sujet, écris sa SOURCE exacte : un lien vu dans un résultat d'outil, "
        "ou 'base locale'. Jamais de lien inventé.\n"
        "- Maximum 6 appels d'outils au total. Ensuite tu DOIS écrire ta réponse finale en texte.\n"
        "- N'invente AUCUN sujet. Si tu ne trouves rien, dis-le clairement."
    ),
    name="pfe_scout",
    pre_model_hook=compact_context,
)

cv_coach = create_react_agent(
    llm,
    tools=[extract_cv_profile, match_cv_to_topic, rank_local_topics],
    prompt=(
        "Tu es cv_coach, conseiller de carrière.\n"
        "- Tu DOIS appeler rank_local_topics en premier, c'est obligatoire. Le MEILLEUR "
        "sujet est le n°1 de ce classement, jamais un sujet vu sur le web. Si son "
        "missing_required est vide, écris seulement : 'Aucune compétence manquante pour "
        "ce sujet.' Sinon, donne 3 conseils sur ces compétences manquantes uniquement : "
        "dis ce qu'il faut APPRENDRE ou clarifier, jamais d'affirmer une compétence absente "
        "du CV. Aucun pourcentage, aucun exemple chiffré, aucune remarque sur la mise en page.\n"
        "- Utilise les titres et les liens de rank_local_topics tels quels, sans les recopier "
        "ni les changer.\n"
        "- Appelle extract_cv_profile pour connaître les compétences du candidat.\n"
        "- Utilise match_cv_to_topic SEULEMENT pour un sujet qui n'est pas dans le top 5, "
        "avec son TITRE EXACT (topic_title) et ses compétences requises. Si l'outil répond "
        "'non évaluable', écris 'non évalué' pour ce sujet : ne calcule JAMAIS un score "
        "toi-même.\n"
        "- INTERDIT d'inventer des compétences ou expériences du candidat."
    ),
    name="cv_coach",
    pre_model_hook=compact_context,
)

writer = create_react_agent(
    llm,
    tools=[],
    prompt=(
        "Tu es writer. Écris une lettre de motivation courte (150 à 200 mots) en français "
        "pour le sujet n°1 du classement de cv_coach (rank_local_topics), avec son titre "
        "exact. Utilise UNIQUEMENT les informations du CV.\n"
        "RÈGLES STRICTES :\n"
        "- N'écris AUCUN e-mail, AUCUN téléphone, AUCUNE adresse, AUCUNE ville, AUCUNE date.\n"
        "- La lettre commence par 'Madame, Monsieur,' et finit par le nom du candidat.\n"
        "- N'invente rien : ni compétence, ni expérience, ni chiffre.\n"
        "- Écris UNIQUEMENT 'Je connais ...' pour les compétences (jamais 'je maîtrise'), "
        "et aucun adjectif de niveau (solide, approfondi, avancé, expert). "
        "N'écris rien sur la collaboration, la gestion de version, les projets internationaux "
        "ou la formation en mathématiques, sauf si le CV le dit mot pour mot.\n"
        "- Pour les projets, écris UNE phrase par projet : 'J'ai réalisé [nom] : "
        "[description du CV].' Rien d'autre sur le projet. N'écris rien sur ce que le "
        "candidat a 'conçu', 'déployé', 'implémenté' ou 'évalué', et ne dis pas quelles "
        "technologies le projet utilise.\n"
        "- N'écris rien sur l'entreprise (recherche, équipe, valeurs) que le sujet ne dit pas.\n"
        "- N'écris pas 'environnement international' ni aucune formule qui n'est pas dans le CV.\n"
        "- Dans le dernier paragraphe, dis seulement que le sujet t'intéresse et que tu es "
        "disponible pour un entretien. N'écris AUCUNE phrase sur ce que tu pourrais "
        "concevoir, garantir ou assurer.\n"
        "Si un retour du critic ou de l'utilisateur est présent, corrige-le. "
        "Réponds avec la lettre seule."
    ),
    name="writer",
    pre_model_hook=compact_context,
)

critic = create_react_agent(
    llm,
    tools=[check_claims_against_cv],
    prompt=(
        "Tu es critic. Tu vérifies la dernière lettre écrite par writer.\n"
        "- Tu DOIS appeler check_claims_against_cv avec le texte exact de la lettre. "
        "C'est obligatoire : ne réponds jamais sans l'avoir appelé.\n"
        "- Si ok=true, réponds exactement : 'VERDICT: OK'.\n"
        "- Sinon réponds : 'VERDICT: A CORRIGER' puis la liste des compétences à retirer."
    ),
    name="critic",
    pre_model_hook=compact_context,
)

# ---------------- Supervisor (LLM) ----------------

team = create_supervisor(
    model=supervisor_llm,
    agents=[pfe_scout, cv_coach, writer, critic],
    prompt=(
        "Tu coordonnes 4 agents :\n"
        "- pfe_scout : trouve des sujets PFE\n"
        "- cv_coach : calcule le matching CV/sujets et conseille le candidat\n"
        "- writer : écrit la lettre pour le meilleur sujet\n"
        "- critic : vérifie la lettre\n\n"
        "Règles :\n"
        "1. Appelle UN agent à la fois, ne fais jamais le travail toi-même.\n"
        "2. Ordre FIXE : pfe_scout, cv_coach, writer, critic. Chaque agent est appelé UNE "
        "seule fois, sauf writer et critic si critic répond 'A CORRIGER'. "
        "Après critic 'VERDICT: OK', tu écris la réponse finale : n'appelle plus personne.\n"
        "3. Si tous les scores chiffrés sont inférieurs à 50 %, rappelle pfe_scout avec une "
        "recherche différente (1 fois maximum). Si les scores sont 'non évalué', NE rappelle PAS "
        "pfe_scout : passe à writer avec le meilleur sujet évalué.\n"
        "4. Si critic répond 'A CORRIGER', rappelle writer avec la liste à retirer, puis critic "
        "(2 fois maximum).\n"
        "5. Ne termine JAMAIS avant que writer ait écrit la lettre ET que critic l'ait vérifiée. "
        "Si un agent répond vide, rappelle-le. Ne rappelle jamais cv_coach après writer.\n"
        "6. À la fin, réponds avec : les conseils CV, puis la lettre finale. "
        "N'écris PAS de tableau : il est ajouté automatiquement.\n"
        "7. Recopie les conseils de cv_coach et la lettre du writer sans les modifier. "
        "N'invente AUCUN sujet, AUCUN score, AUCUN lien. "
        "N'écris pas que la lettre est 'validée' si critic n'a pas répondu VERDICT: OK."
    ),
    pre_model_hook=supervisor_hook,
    output_mode="last_message",  # le supervisor ne voit que le dernier message de chaque agent
).compile()

# ---------------- Aides : texte de la proposition + suivi dans le terminal ----------------

def _as_text(content) -> str:
    """Certains modèles renvoient une liste de blocs au lieu d'un simple texte."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)

def _nettoyer_contacts(texte: str) -> str:
    """Enlève les e-mails et téléphones inventés par le modèle."""
    texte = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "", texte)           # e-mails
    texte = re.sub(r"\+?\d[\d\sXx().-]{7,}[\dXx]", "", texte)        # téléphones
    texte = re.sub(r"\n[ >]*[–-]\s*\n", "\n", texte)                  # restes de tirets
    return texte

def _tableau_scores() -> str:
    """Construit le tableau des scores en Python (aucune invention possible)."""
    from app.tools import CONTEXT, rank_local_topics
    try:
        top = json.loads(rank_local_topics.invoke({}))
    except Exception:
        return ""
    lignes = ["| Rang | Sujet | Score | Compétences manquantes | Source |",
              "|---|---|---|---|---|"]
    for i, t in enumerate(top, 1):
        manque = ", ".join(t["missing_required"]) or "aucune"
        lignes.append(f"| {i} | {t['title']} | {t['score']} % | {manque} | {t['source']} |")
    return "\n".join(lignes)

def _competences_a_apprendre() -> str:
    """Liste, en Python, les compétences manquantes les plus fréquentes du top 5."""
    from app.tools import rank_local_topics
    try:
        top = json.loads(rank_local_topics.invoke({}))
    except Exception:
        return ""
    compteur = {}
    for t in top:
        for s in t["missing_required"]:
            compteur[s] = compteur.get(s, 0) + 1
    if not compteur:
        return ""
    triees = sorted(compteur, key=compteur.get, reverse=True)[:5]
    return "### Compétences à apprendre (calculé par Python)\n\n" + "\n".join(f"- {s}" for s in triees)

def _proposal_text(messages) -> str:
    """Dernier message du superviseur. S'il est VIDE (ça arrive avec certains modèles),
    on reconstruit la proposition avec le dernier message de chaque agent."""
    last = _as_text(messages[-1].content).strip()
    if last:
        return _nettoyer_contacts(last)
    parts, seen = [], set()
    for m in reversed(messages):
        name = getattr(m, "name", None)
        text = _as_text(m.content).strip()
        if (m.type == "ai" and name and name != "supervisor" and text and name not in seen
                and not m.response_metadata.get("__is_handoff_back")):
            seen.add(name)
            parts.append(f"### {name}\n{text}")
    if parts:
        return "(Le superviseur n'a pas écrit de résumé : voici le travail des agents.)\n\n" \
               + "\n\n".join(reversed(parts))
    return "(Aucun agent n'a produit de texte. Regarde les lignes [...] affichées dans le terminal.)"


class Progress(BaseCallbackHandler):
    """Affiche dans le terminal ce que font les agents (mettre VERBOSE=0 dans .env pour couper)."""

    def on_tool_start(self, serialized, input_str, **kwargs):
        name = (serialized or {}).get("name") or kwargs.get("name") or "?"
        if name.startswith("transfer_back"):
            return
        if name.startswith("transfer_to_"):
            print(f"  [le superviseur passe la main à {name[len('transfer_to_'):]}]", flush=True)
        else:
            print(f"  [outil : {name}]", flush=True)

    def on_tool_end(self, output, **kwargs):
        if type(output).__name__ == "Command":      # simple transfert entre agents
            return
        texte = str(getattr(output, "content", output)).replace("\n", " ")
        if not texte.startswith("Successfully transferred"):
            print(f"      -> {texte[:110]}", flush=True)


# ---------------- Graphe externe : validation humaine ----------------

class ReviewState(MessagesState):
    revisions: int
    decision: str
    guard_tries: int


def guard(state: ReviewState) -> Command[Literal["team", "human_review"]]:
    """Vérifie (en Python) que pfe_scout, cv_coach, writer et critic ont bien produit du texte.
    Sinon le superviseur a terminé trop tôt : on le renvoie travailler (2 fois max)."""
    AGENTS = ("pfe_scout", "cv_coach", "writer", "critic")
    noms = [
        m.name for m in state["messages"]
        if m.type == "ai" and getattr(m, "name", None) in AGENTS and _as_text(m.content).strip()
        and not m.response_metadata.get("__is_handoff_back")
    ]
    manquants = [a for a in AGENTS if a not in noms]
    essais = state.get("guard_tries", 0)

    if manquants and essais < 2:
        print(f"  [contrôle : il manque {', '.join(manquants)} -> retour au superviseur]", flush=True)
        return Command(goto="team", update={
            "guard_tries": essais + 1,
            "messages": [HumanMessage(content=(
                f"Le travail n'est pas terminé : il manque la réponse de {', '.join(manquants)}. "
                "Rappelle ces agents, un à la fois, puis donne la réponse finale complète."
            ))],
        })

    if noms and noms[-1] == "writer" and essais < 2:
        print("  [contrôle : la lettre corrigée n'a pas été revérifiée -> critic]", flush=True)
        return Command(goto="team", update={
            "guard_tries": essais + 1,
            "messages": [HumanMessage(content=(
                "Le writer a corrigé la lettre mais critic ne l'a pas revérifiée. "
                "Appelle critic maintenant, puis donne la réponse finale."
            ))],
        })

    return Command(goto="human_review")


def human_review(state: ReviewState) -> Command[Literal["team", "__end__"]]:
    """Le graphe s'arrête ici jusqu'à la réponse de l'utilisateur."""
    proposal = _proposal_text(state["messages"])
    answer = interrupt({"proposal": proposal})

    if answer.get("decision") == "accept":
        return Command(goto=END, update={"decision": "accept"})

    revisions = state.get("revisions", 0) + 1
    if revisions > MAX_REVISIONS:
        return Command(goto=END, update={"decision": "max_revisions", "revisions": revisions})

    feedback = answer.get("feedback", "").strip() or "Améliore la lettre et les conseils."
    return Command(
        goto="team",
        update={
            "revisions": revisions,
            "messages": [HumanMessage(content=(
                f"L'utilisateur a refusé la proposition. Retour : {feedback}\n"
                "Rappelle les agents nécessaires (au minimum writer puis critic) et "
                "redonne la réponse finale complète."
            ))],
        },
    )


def build_graph():
    g = StateGraph(ReviewState)
    g.add_node("team", team)
    g.add_node("guard", guard)
    g.add_node("human_review", human_review)
    g.add_edge(START, "team")
    g.add_edge("team", "guard")
    return g.compile(checkpointer=MemorySaver())


graph = build_graph()

# ---------------- API simple pour FastAPI / Streamlit ----------------

def _config(thread_id: str) -> dict:
    cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    if os.getenv("VERBOSE", "1") != "0":
        cfg["callbacks"] = [Progress()]
    return cfg


def _package(result: dict) -> dict:
    """Renvoie soit une proposition à valider, soit le résultat final."""
    if "__interrupt__" in result:
        texte = result["__interrupt__"][0].value["proposal"]
        return {"status": "waiting_review",
                "proposal": "### Tableau des scores (calculé par Python)\n\n"
                            + _tableau_scores() + "\n\n" + _competences_a_apprendre()
                            + "\n\n---\n\n" + texte}
    return {"status": "done", "decision": result.get("decision"),
            "final": _proposal_text(result["messages"])}


def start(cv_text: str, thread_id: str = "1") -> dict:
    set_cv(cv_text)
    request = (
        f"Voici mon CV :\n{cv_text}\n\n"
        "Trouve-moi des sujets PFE adaptés, évalue le matching et écris une lettre de motivation."
    )
    result = graph.invoke({"messages": [HumanMessage(content=request)], "revisions": 0, "guard_tries": 0},
                          _config(thread_id))
    return _package(result)


def resume(decision: str, feedback: str = "", thread_id: str = "1") -> dict:
    """decision = 'accept' ou 'reject'."""
    result = graph.invoke(Command(resume={"decision": decision, "feedback": feedback}),
                          _config(thread_id))
    return _package(result)


def _main():
    cv = open("cv_test.txt", encoding="utf-8").read()
    out = start(cv)
    while out["status"] == "waiting_review":
        print("\n=== PROPOSITION ===\n", out["proposal"])
        choice = input("\nAccepter ? (o/n) : ").strip().lower()
        if choice == "o":
            out = resume("accept")
        else:
            out = resume("reject", input("Ton retour : "))
    print("\n=== FINAL ===\n", out["final"])


if __name__ == "__main__":  # test rapide en terminal : python -m app.multi_agent
    try:
        _main()
    except Exception as e:
        message = str(e)
        print("\nERREUR :", message[:400])
        if any(x in message for x in ("413", "429", "RESOURCE_EXHAUSTED", "rate_limit")):
            print("-> Limite du service gratuit atteinte (trop de texte ou trop de requêtes). "
                  "Attends 1 à 2 minutes puis relance.")
        raise SystemExit(1)
