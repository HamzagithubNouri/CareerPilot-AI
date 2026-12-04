import json

from app import tools


def test_search_local_pfe_trouve_un_sujet():
    out = tools.search_local_pfe.invoke({"query": "nlp"})
    assert "NLP" in out


def test_search_local_pfe_aucun_resultat():
    assert tools.search_local_pfe.invoke({"query": "zzzzz"}) == "Aucun résultat."


def _sujets(tmp_path, monkeypatch, sujets):
    fichier = tmp_path / "sujets.json"
    fichier.write_text(json.dumps(sujets), encoding="utf-8")
    monkeypatch.setattr(tools, "TOPICS_PATH", fichier)


def test_match_cv_to_topic(monkeypatch, tmp_path):
    _sujets(tmp_path, monkeypatch, [{"title": "Sujet X", "skills": ["Python", "LangGraph"], "source": "x"}])
    monkeypatch.setattr(tools, "_get_cv_data", lambda: {"skills": ["Python"]})
    out = json.loads(tools.match_cv_to_topic.invoke({"required_skills": [], "topic_title": "Sujet X"}))
    assert out["missing_required"] == ["langgraph"]


def test_critic_detecte_une_invention():
    tools.set_cv("Je connais Python et SQL.")
    out = json.loads(tools.check_claims_against_cv.invoke({"letter": "Je maitrise Python et Kubernetes."}))
    assert out["ok"] is False
    assert out["competences_non_presentes_dans_le_cv"] == ["kubernetes"]


def test_critic_ok():
    tools.set_cv("Je connais Python et SQL.")
    out = json.loads(tools.check_claims_against_cv.invoke({"letter": "Je connais Python."}))
    assert out["ok"] is True


def test_critic_detecte_des_coordonnees_inventees():
    tools.set_cv("Je connais Python.")
    out = json.loads(tools.check_claims_against_cv.invoke(
        {"letter": "Python. Contact : hamza.nouri@email.com - +216 XX XX XX"}))
    assert out["ok"] is False
    assert out["coordonnees_inventees_a_retirer"]


def test_critic_accepte_les_vraies_coordonnees():
    tools.set_cv("Contact : hamza@mail.tn")
    out = json.loads(tools.check_claims_against_cv.invoke({"letter": "Mon mail : hamza@mail.tn"}))
    assert out["ok"] is True


def test_critic_detecte_ci_cd_non_present():
    tools.set_cv("Projet CampConnect : application web en equipe. Java, Docker.")
    out = json.loads(tools.check_claims_against_cv.invoke(
        {"letter": "Sur CampConnect j'ai utilise Java, Docker et des pratiques CI/CD."}))
    assert out["competences_non_presentes_dans_le_cv"] == ["ci/cd"]


def test_web_search_ok(monkeypatch):
    class FauxDDGS:
        def text(self, query, **kw):
            return [{"title": "Offre PFE", "href": "https://exemple.tn/pfe", "body": "Python NLP"}]
    monkeypatch.setattr(tools, "DDGS", FauxDDGS)
    out = tools.web_search.invoke({"query": "pfe python"})
    assert "https://exemple.tn/pfe" in out


def test_web_search_indisponible_message_clair(monkeypatch):
    class FauxDDGS:
        def text(self, query, **kw):
            raise RuntimeError("No results found.")
    monkeypatch.setattr(tools, "DDGS", FauxDDGS)
    out = tools.web_search.invoke({"query": "pfe python"})
    assert out.startswith("RECHERCHE_WEB_INDISPONIBLE")


def test_web_search_essaie_un_autre_moteur(monkeypatch):
    class FauxDDGS:
        def text(self, query, backend="auto", **kw):
            if backend != "bing":
                raise RuntimeError("bloqué")
            return [{"title": "T", "href": "https://x.tn", "body": "b"}]
    monkeypatch.setattr(tools, "DDGS", FauxDDGS)
    assert "https://x.tn" in tools.web_search.invoke({"query": "q"})


def test_web_search_enleve_les_guillemets(monkeypatch):
    vus = []

    class FauxDDGS:
        def text(self, query, **kw):
            vus.append(query)
            return [{"title": "T", "href": "https://x.tn", "body": "b"}]
    monkeypatch.setattr(tools, "DDGS", FauxDDGS)
    tools.web_search.invoke({"query": "\"projet de fin d'etudes\" NLP"})
    assert '"' not in vus[0] and "'" not in vus[0]


def test_match_utilise_les_competences_de_la_base_locale(monkeypatch):
    """Même si l'agent donne de mauvaises compétences, la base locale gagne."""
    monkeypatch.setattr(tools, "_get_cv_data", lambda: {"skills": ["Python", "Git", "Docker"]})
    out = json.loads(tools.match_cv_to_topic.invoke({
        "required_skills": ["Git", "Docker"],                    # inventées par l'agent
        "topic_title": "PFE 2027 - Python / Django Backend Engineer (Neuralbey)"}))
    assert out["origine_des_competences"] == "base locale"
    assert "django" in out["missing_required"]                  # Django manque vraiment


def test_sujet_absent_de_la_base_n_est_pas_note(monkeypatch):
    """Un sujet venu du web (compétences non vérifiées) n'a PAS de score : plus de faux 100 %."""
    monkeypatch.setattr(tools, "_get_cv_data", lambda: {"skills": ["Python"]})
    out = json.loads(tools.match_cv_to_topic.invoke({"required_skills": ["Python"], "topic_title": "Autre"}))
    assert out["score"] is None and out["evaluable"] is False


def test_critic_detecte_agile_et_chiffres():
    tools.set_cv("Python. ProjectInsight AI.")
    out = json.loads(tools.check_claims_against_cv.invoke(
        {"letter": "Python, travail en mode agile, 95 % d'exactitude."}))
    assert out["ok"] is False
    assert "agile" in out["competences_non_presentes_dans_le_cv"]
    assert any("95" in c for c in out["coordonnees_inventees_a_retirer"])


def test_read_webpage_ne_relit_pas_la_meme_page(monkeypatch):
    class Rep:
        text = "<html><nav>MENU</nav><body><p>Sujet 1 : IA</p></body></html>"
        def raise_for_status(self): pass
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: Rep())
    tools.set_cv("cv")
    premiere = tools.read_webpage.invoke({"url": "https://x.tn/p"})
    assert "Sujet 1" in premiere and "MENU" not in premiere
    assert "DÉJÀ LUE" in tools.read_webpage.invoke({"url": "https://x.tn/p"})


def test_match_compte_les_competences_souhaitees(monkeypatch, tmp_path):
    fichier = tmp_path / "sujets.json"
    fichier.write_text(json.dumps([{
        "title": "Sujet test", "skills": ["Python"], "nice_to_have": ["Docker", "Kafka"],
        "source": "x"}]), encoding="utf-8")
    monkeypatch.setattr(tools, "TOPICS_PATH", fichier)
    monkeypatch.setattr(tools, "_get_cv_data", lambda: {"skills": ["Python", "Docker"]})
    out = json.loads(tools.match_cv_to_topic.invoke({"required_skills": [], "topic_title": "Sujet test"}))
    assert out["missing_nice"] == ["kafka"] and out["common_skills"] == ["python", "docker"]
    assert out["score"] == 85            # 70 % (obligatoires 100 %) + 30 % x 50 %


def test_web_search_limite_par_lancement(monkeypatch):
    class FauxDDGS:
        def text(self, query, **kw):
            return [{"title": "T", "href": "https://x.tn", "body": "b"}]
    monkeypatch.setattr(tools, "DDGS", FauxDDGS)
    tools.set_cv("cv")
    for _ in range(tools.MAX_WEB):
        assert "https://x.tn" in tools.web_search.invoke({"query": "q"})
    assert tools.web_search.invoke({"query": "q"}).startswith("LIMITE_RECHERCHES_ATTEINTE")


def test_web_search_filtre_les_publicites(monkeypatch):
    class FauxDDGS:
        def text(self, query, **kw):
            return [{"title": "Pub", "href": "https://www.bing.com/aclick?ld=abc", "body": "b"},
                    {"title": "Vrai", "href": "https://vrai.tn/pfe", "body": "b"}]
    monkeypatch.setattr(tools, "DDGS", FauxDDGS)
    tools.set_cv("cv")
    out = tools.web_search.invoke({"query": "q"})
    assert "vrai.tn" in out and "aclick" not in out

def test_critic_detecte_une_phrase_suspecte():
    tools.set_cv("Je connais Python et Docker.")
    out = json.loads(tools.check_claims_against_cv.invoke(
        {"letter": "Je suis à l'aise avec le déploiement grâce à Docker."}))
    assert out["ok"] is False