"""Test du workflow complet SANS Ollama : un faux LLM joue un scénario écrit à l'avance."""
import importlib
import sys

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app import llm
from app.schemas import CVData, JobData


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name, args, id_):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id_}])


def fresh_module(monkeypatch, script):
    monkeypatch.setenv("AGENT_PROVIDER", "ollama")
    monkeypatch.setenv("SUPERVISOR_PROVIDER", "ollama")
    fake = ScriptedModel(messages=iter(script))
    monkeypatch.setattr("langchain_ollama.ChatOllama", lambda **kw: fake)
    monkeypatch.setattr(llm, "ask_structured",
                        lambda schema, prompt: CVData(skills=["Python", "NLP"]) if schema is CVData
                        else JobData(required_skills=["Python"]))
    sys.modules.pop("app.multi_agent", None)
    return importlib.import_module("app.multi_agent")


SCRIPT_ROUND_1 = [
    call("transfer_to_pfe_scout", {}, "a1"),
    call("search_local_pfe", {"query": "nlp"}, "a2"),
    AIMessage(content="Sujet : Classification de textes (NLP)"),
    call("transfer_to_cv_coach", {}, "b1"),
    call("extract_cv_profile", {}, "b2"),
    call("match_cv_to_topic", {"required_skills": ["Python", "NLP"]}, "b3"),
    AIMessage(content="Score 100%"),
    call("transfer_to_writer", {}, "c1"),
    AIMessage(content="Madame, Monsieur, je maitrise Python."),
    call("transfer_to_critic", {}, "d1"),
    call("check_claims_against_cv", {"letter": "je maitrise Python"}, "d2"),
    AIMessage(content="VERDICT: OK"),
    AIMessage(content="PROPOSITION V1"),
]


def test_workflow_accept(monkeypatch):
    m = fresh_module(monkeypatch, SCRIPT_ROUND_1)
    out = m.start("Python NLP " * 10, thread_id="t1")
    assert out["status"] == "waiting_review"          # l'humain doit valider
    assert "PROPOSITION V1" in out["proposal"]
    out = m.resume("accept", thread_id="t1")
    assert out["status"] == "done" and out["decision"] == "accept"


def test_workflow_refus_puis_accept(monkeypatch):
    m = fresh_module(monkeypatch, SCRIPT_ROUND_1 + [AIMessage(content="PROPOSITION V2")])
    m.start("Python NLP " * 10, thread_id="t2")
    out = m.resume("reject", "lettre plus courte", thread_id="t2")
    assert out["status"] == "waiting_review" and "V2" in out["proposal"]
    out = m.resume("accept", thread_id="t2")
    assert out["decision"] == "accept"


def test_choix_du_provider(monkeypatch):
    from app.llm import get_chat_model
    monkeypatch.setenv("AGENT_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")
    assert type(get_chat_model("agent")).__name__ == "ChatGoogleGenerativeAI"
    monkeypatch.setenv("SUPERVISOR_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    assert "Groq" in type(get_chat_model("supervisor")).__name__


def test_cle_manquante(monkeypatch):
    import pytest
    from app.llm import get_chat_model
    monkeypatch.setenv("AGENT_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        get_chat_model("agent")


def test_groq_reessaie_si_json_outil_invalide(monkeypatch):
    import langchain_groq
    from app.llm import get_chat_model
    monkeypatch.setenv("AGENT_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    appels = []

    def fausse_generate(self, *a, **k):
        appels.append(1)
        if len(appels) < 3:
            raise RuntimeError("Error code: 400 - tool_use_failed")
        from langchain_core.outputs import ChatGeneration, ChatResult
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="OK"))])

    monkeypatch.setattr(langchain_groq.ChatGroq, "_generate", fausse_generate)
    assert get_chat_model("agent")._generate([]).generations[0].message.content == "OK"
    assert len(appels) == 3


def test_proposition_vide_du_superviseur_reconstruite(monkeypatch):
    """Si le superviseur termine avec un message vide, on montre quand même le travail des agents."""
    script = SCRIPT_ROUND_1[:-1] + [AIMessage(content="")]
    m = fresh_module(monkeypatch, script)
    out = m.start("Python NLP " * 10, thread_id="t3")
    assert out["status"] == "waiting_review"
    assert "Madame, Monsieur" in out["proposal"]      # la lettre du writer
    assert "Transferring back" not in out["proposal"]


def test_extraction_json_avec_groq(monkeypatch):
    """Avec Groq on lit du JSON en texte ; une 1re réponse invalide est redemandée."""
    from app import llm as llm_module
    monkeypatch.setenv("AGENT_PROVIDER", "groq")
    faux = ScriptedModel(messages=iter([
        AIMessage(content="Voici les compétences : Python, FastAPI"),          # invalide
        AIMessage(content='```json\n{"title": "PFE", "required_skills": ["Python"]}\n```'),
    ]))
    monkeypatch.setattr(llm_module, "get_chat_model", lambda role="agent": faux)
    job = llm_module.ask_structured(JobData, "Analyse cette offre")
    assert job.required_skills == ["Python"]


def test_controle_renvoie_au_superviseur_si_travail_incomplet(monkeypatch):
    """Le superviseur finit trop tôt (writer n'a rien écrit) : le contrôle le relance."""
    incomplet = [
        call("transfer_to_pfe_scout", {}, "z1"),
        AIMessage(content=""),                                  # pfe_scout répond vide
        AIMessage(content="(En attente de pfe_scout.)"),        # le superviseur abandonne
    ]
    m = fresh_module(monkeypatch, incomplet + SCRIPT_ROUND_1)
    out = m.start("Python NLP " * 10, thread_id="t4")
    assert out["status"] == "waiting_review"
    assert "PROPOSITION V1" in out["proposal"]                  # 2e tentative complète


def test_groq_reessaie_si_reponse_vide(monkeypatch):
    import langchain_groq
    from langchain_core.outputs import ChatGeneration, ChatResult
    from app.llm import get_chat_model
    monkeypatch.setenv("AGENT_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    reponses = iter(["", "", "Bonjour"])

    def fausse_generate(self, *a, **k):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=next(reponses)))])

    monkeypatch.setattr(langchain_groq.ChatGroq, "_generate", fausse_generate)
    res = get_chat_model("agent")._generate([])
    assert res.generations[0].message.content == "Bonjour"


def _msgs(*noms):
    return [AIMessage(content=f"texte de {n}", name=n) for n in noms]


def test_controle_exige_aussi_le_critic(monkeypatch):
    """Sans critic, le contrôle renvoie au superviseur ; avec les 4 agents, il laisse passer."""
    m = fresh_module(monkeypatch, [])
    incomplet = m.guard({"messages": _msgs("pfe_scout", "cv_coach", "writer"), "guard_tries": 0})
    assert incomplet.goto == "team"
    assert "critic" in incomplet.update["messages"][0].content
    complet = m.guard({"messages": _msgs("pfe_scout", "cv_coach", "writer", "critic"), "guard_tries": 0})
    assert complet.goto == "human_review"


def test_controle_abandonne_apres_2_essais(monkeypatch):
    m = fresh_module(monkeypatch, [])
    res = m.guard({"messages": _msgs("pfe_scout"), "guard_tries": 2})
    assert res.goto == "human_review"      # pas de boucle infinie


def test_compactage_du_contexte(monkeypatch):
    """Les longs messages sont raccourcis, le CV (1er message) jamais."""
    from langchain_core.messages import HumanMessage, ToolMessage
    m = fresh_module(monkeypatch, [])
    cv = "CV " * 5000
    msgs = [HumanMessage(content=cv),
            ToolMessage(content="x" * 10000, tool_call_id="1"),
            AIMessage(content="y" * 10000)]
    out = m.compact_context({"messages": msgs})["llm_input_messages"]
    assert out[0].content == cv
    assert len(out[1].content) < 700 and len(out[2].content) < 1900   # budget dépassé -> coupe plus
    petit = m.compact_context({"messages": msgs[1:2]})["llm_input_messages"]
    assert petit[0].content == "x" * 10000 or len(petit[0].content) <= m.CAP_TOOL + 30


def test_tableau_de_bord_du_superviseur(monkeypatch):
    from langchain_core.messages import HumanMessage, ToolMessage
    m = fresh_module(monkeypatch, [])
    msgs = [HumanMessage(content="CV"),
            ToolMessage(content="ok", name="transfer_to_pfe_scout", tool_call_id="1"),
            ToolMessage(content="ok", name="transfer_to_pfe_scout", tool_call_id="2")]
    hint = m.supervisor_hook({"messages": msgs})["llm_input_messages"][-1].content
    assert "pfe_scout=2" in hint and "Ne rappelle PLUS : pfe_scout" in hint
    assert "Prochain agent conseillé : cv_coach" in hint


def test_budget_dur_du_contexte(monkeypatch):
    from langchain_core.messages import HumanMessage, ToolMessage
    m = fresh_module(monkeypatch, [])
    msgs = [HumanMessage(content="CV")] + [
        ToolMessage(content="x" * 3000, tool_call_id=str(i)) for i in range(40)]
    sortie = m.compact_context({"messages": msgs})["llm_input_messages"]
    assert sum(len(str(x.content)) for x in sortie) <= m.HARD_BUDGET + 200
    assert len(sortie) == len(msgs)           # on garde tous les messages (appels/réponses associés)
