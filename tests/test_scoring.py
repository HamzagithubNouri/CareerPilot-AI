from app.schemas import JobData
from app.scoring import compute_match


def test_score_parfait():
    job = JobData(required_skills=["Python", "FastAPI"], nice_to_have=["Docker"])
    assert compute_match(["python", "fastapi", "docker"], job).score == 100


def test_competences_manquantes():
    job = JobData(required_skills=["Python", "LangGraph"], nice_to_have=[])
    r = compute_match(["Python"], job)
    assert r.missing_required == ["langgraph"]
    assert r.score == 50
