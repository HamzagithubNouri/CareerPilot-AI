"""Outils utilisés par les agents ReAct (app/tools.py).

Principe : le CV n'est PAS passé en argument par le LLM (un 7B recopie mal un long
texte). On le stocke une fois avec set_cv() et les outils le lisent eux-mêmes.
"""
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain_core.tools import tool

from app import llm
from app.schemas import CVData, JobData
from app.scoring import compute_match

TOPICS_PATH = Path(__file__).resolve().parent.parent / "data" / "pfe_topics.json"

# Contexte de la session (suffisant pour un usage local à un seul utilisateur).
CONTEXT: dict = {"cv_text": "", "cv_data": None, "pages": {}, "web_calls": 0}
# Limites par lancement (évite les boucles et protège le quota gratuit)
MAX_WEB, MAX_PAGES = 6, 3

# Vocabulaire pour la vérification anti-invention (à compléter selon ton domaine).
KNOWN_SKILLS = [
    "python", "java", "javascript", "typescript", "sql", "docker", "kubernetes", "git",
    "machine learning", "deep learning", "nlp", "langchain", "langgraph", "pytorch",
    "tensorflow", "scikit-learn", "pandas", "numpy", "fastapi", "django", "flask",
    "react", "angular", "spark", "hadoop", "power bi", "tableau", "aws", "azure",
    "gcp", "linux", "mongodb", "postgresql", "mysql", "c++", "devops", "ci/cd",
    "agile", "agiles", "scrum", "méthodologies agiles",
]


def set_cv(cv_text: str) -> None:
    """À appeler avant de lancer les agents."""
    CONTEXT["cv_text"] = cv_text
    CONTEXT["cv_data"] = None
    CONTEXT["pages"] = {}
    CONTEXT["web_calls"] = 0


def _get_cv_data() -> dict:
    """Extrait le profil une seule fois (mis en cache)."""
    if CONTEXT["cv_data"] is None:
        prompt = (
            "Extrais les informations de ce CV. N'invente rien : si une info est absente, "
            "laisse la liste vide.\n\nCV:\n" + CONTEXT["cv_text"]
        )
        CONTEXT["cv_data"] = llm.ask_structured(CVData, prompt).model_dump()
    return CONTEXT["cv_data"]


# ---------- Outils de pfe_scout ----------

@tool
def search_local_pfe(query: str) -> str:
    """Cherche dans la base locale de sujets PFE (la source la plus fiable).
    Entrée : quelques mots-clés, ex: 'nlp python'."""
    try:
        topics = json.loads(TOPICS_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        return f"Base locale indisponible : {e}"
    words = query.lower().split()
    hits = [
        t for t in topics
        if any(w in (t["title"] + " " + " ".join(t["skills"] + t.get("nice_to_have", []))).lower()
               for w in words)
    ]
    return json.dumps(hits[:5], ensure_ascii=False) if hits else "Aucun résultat."


SEARCH_BACKENDS = ["auto", "duckduckgo", "bing", "brave", "mojeek", "yahoo"]


def _search_once(query: str):
    """Essaie plusieurs moteurs. Renvoie (résultats, erreurs)."""
    erreurs = []
    for backend in SEARCH_BACKENDS:
        try:
            results = DDGS().text(query, max_results=5, backend=backend)
            if results:
                return results, erreurs
            erreurs.append(f"{backend}: aucun résultat")
        except Exception as e:  # moteur bloqué, nom de moteur inconnu, réseau...
            erreurs.append(f"{backend}: {e}")
    return None, erreurs


@tool
def web_search(query: str) -> str:
    """Cherche sur le web des sujets ou offres de PFE.
    Renvoie des lignes 'titre | lien | extrait'."""
    if CONTEXT["web_calls"] >= MAX_WEB:
        return (f"LIMITE_RECHERCHES_ATTEINTE : {MAX_WEB} recherches déjà faites. "
                "N'appelle plus web_search ; réponds avec ce que tu as.")
    CONTEXT["web_calls"] += 1
    query = query.replace('"', " ").replace("'", " ").replace("’", " ").strip()  # guillemets = problèmes
    results, erreurs = _search_once(query)
    if results:
        results = [r for r in results if "/aclick" not in r.get("href", "")]   # publicités Bing
    if results:
        return "\n".join(f"- {r['title']} | {r['href']} | {r['body'][:120]}" for r in results)
    print(f"  [web_search : AUCUN résultat -> {' ; '.join(erreurs[:3])}]", flush=True)
    return ("RECHERCHE_WEB_INDISPONIBLE : aucun résultat. N'insiste pas : n'appelle plus "
            "web_search. Utilise seulement search_local_pfe et dis clairement que le web "
            "n'a rien donné.")


@tool
def read_webpage(url: str) -> str:
    """Lit le texte d'une page web (offre de PFE) à partir de son URL.
    Ne marche pas sur LinkedIn (connexion obligatoire)."""
    if url in CONTEXT["pages"]:
        return "PAGE DÉJÀ LUE : ne rappelle pas read_webpage sur cette URL, utilise ce que tu as déjà."
    if len(CONTEXT["pages"]) >= MAX_PAGES:
        return (f"LIMITE_PAGES_ATTEINTE : {MAX_PAGES} pages déjà lues. "
                "N'appelle plus read_webpage ; réponds avec ce que tu as.")
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript"]):
            tag.decompose()                     # on enlève menus et pieds de page
        texte = soup.get_text(" ", strip=True)[:1200]
        CONTEXT["pages"][url] = True
        return texte
    except Exception as e:
        return f"Erreur de lecture : {e}"


@tool
def extract_job_requirements(job_text: str) -> str:
    """Extrait d'un texte d'offre ou de sujet PFE les compétences obligatoires et souhaitées."""
    prompt = (
        "Analyse cette offre de stage. Sépare les compétences obligatoires et souhaitées. "
        "N'invente rien.\n\nOFFRE:\n" + job_text[:3000]
    )
    return llm.ask_structured(JobData, prompt).model_dump_json()


# ---------- Outils de cv_coach ----------

@tool
def extract_cv_profile() -> str:
    """Extrait le profil du candidat (compétences, expériences, formation) depuis son CV.
    Aucun argument : le CV est déjà chargé."""
    return json.dumps(_get_cv_data(), ensure_ascii=False)


def _local_skills_for(title: str):
    """(obligatoires, souhaitées) d'un sujet de la base locale (par son titre), sinon None."""
    def clean(t: str) -> str:
        return t.lower().replace("exemple -", "").strip()
    wanted = clean(title)
    if not wanted:
        return None
    try:
        topics = json.loads(TOPICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    for t in topics:
        name = clean(t["title"])
        if wanted in name or name in wanted:
            return t["skills"], t.get("nice_to_have", [])
    return None


@tool
def match_cv_to_topic(required_skills: list[str], topic_title: str = "") -> str:
    """Calcule le score de matching entre le CV du candidat et un sujet PFE de la base locale.
    Entrées : topic_title = le TITRE EXACT du sujet ; required_skills = ses compétences.
    Les compétences utilisées sont celles de la base locale. Un sujet absent de la base
    locale n'est PAS évalué (ses compétences ne sont pas vérifiées)."""
    local = _local_skills_for(topic_title)
    if not local:
        return json.dumps({
            "score": None, "evaluable": False,
            "note": ("Score non calculé : sujet absent de la base locale, donc compétences "
                     "non vérifiées. Écris 'non évalué' pour ce sujet."),
        }, ensure_ascii=False)
    used, nice = local
    cv_skills = _get_cv_data().get("skills", [])
    job = JobData(required_skills=used, nice_to_have=nice)
    result = json.loads(compute_match(cv_skills, job).model_dump_json())
    result["competences_requises_utilisees"] = used
    result["competences_souhaitees_utilisees"] = nice
    result["origine_des_competences"] = "base locale"
    return json.dumps(result, ensure_ascii=False)

@tool
def rank_local_topics() -> str:
    """Calcule le score du CV pour TOUS les sujets de la base locale
    et renvoie le top 5 (titre, score, compétences manquantes, source).
    Aucun argument."""
    cv_skills = _get_cv_data().get("skills", [])
    try:
        topics = json.loads(TOPICS_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        return f"Base locale indisponible : {e}"
    resultats = []
    for t in topics:
        job = JobData(required_skills=t["skills"], nice_to_have=t.get("nice_to_have", []))
        m = compute_match(cv_skills, job)
        resultats.append({"title": t["title"], "score": m.score,
                          "missing_required": m.missing_required,
                          "source": t["source"]})
    resultats.sort(key=lambda r: r["score"], reverse=True)
    return json.dumps(resultats[:5], ensure_ascii=False)

# ---------- Outil du critic ----------

def _contacts_inventes(letter: str, cv: str) -> list[str]:
    """E-mails ou numéros de téléphone présents dans la lettre mais PAS dans le CV
    (ou placeholders du genre 'XX XX XX')."""
    trouves = re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", letter)
    trouves += re.findall(r"\+?\d[\d\s().-]{7,}\d", letter)
    trouves += re.findall(r"\b(?:XX\s?){2,}", letter)
    return [t.strip() for t in trouves if t.strip().lower() not in cv.lower() or "xx" in t.lower()]


VILLES = ["tunis", "sfax", "sousse", "paris", "lyon", "ariana", "monastir", "bizerte"]
PHRASES_SUSPECTES = [
    "à l'aise", "a l'aise", "m'a permis", "ma permis", "grâce à", "grace a",
    "intégration continue", "integration continue", "flux de données",
    "automatiser des traitements", "déploiement", "deploiement",
    "scalabilité", "scalabilite", "environnement", "maîtrise", "maitrise",
    "résultats", "gérer des", "gerer des", "me permettra", "convaincu", "contribuer efficacement", "m’a permis",
]

@tool
def check_claims_against_cv(letter: str) -> str:
    """Vérifie (en Python) que les compétences citées dans la lettre existent dans le CV,
    et que les coordonnées, villes et chiffres ne sont pas inventés.
    Entrée : le texte de la lettre. Renvoie la liste des éléments non supportés."""
    cv = CONTEXT["cv_text"].lower()
    letter_l = letter.lower()
    unsupported = []
    for skill in KNOWN_SKILLS:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
        if re.search(pattern, letter_l) and not re.search(pattern, cv):
            unsupported.append(skill)
    contacts = _contacts_inventes(letter, CONTEXT["cv_text"])
    chiffres = [c for c in re.findall(r"\d+\s?%", letter)
                if c.replace(" ", "") not in CONTEXT["cv_text"].replace(" ", "")]
    contacts += [f"chiffre inventé : {c}" for c in chiffres]
    # nouveau : villes inventées
    contacts += [f"ville inventée : {v}" for v in VILLES
                 if re.search(r"(?<!\w)" + v + r"(?!\w)", letter_l) and v not in cv]
    contacts += [f"phrase non présente dans le CV : '{p}'" for p in PHRASES_SUSPECTES
                 if p in letter_l and p not in cv]             
    return json.dumps(
        {"ok": not unsupported and not contacts,
         "competences_non_presentes_dans_le_cv": unsupported,
         "coordonnees_inventees_a_retirer": contacts},
        ensure_ascii=False,
    )
