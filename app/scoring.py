"""Score TRANSPARENT, sans LLM : 70% compétences obligatoires + 30% souhaitées."""
from app.schemas import JobData, MatchResult

ALIASES = {"js": "javascript", "ts": "typescript", "postgres": "postgresql",
           "sklearn": "scikit-learn", "k8s": "kubernetes", "llms": "llm"}


def norm(skill: str) -> str:
    s = skill.strip().lower()
    return ALIASES.get(s, s)


def compute_match(cv_skills: list[str], job: JobData) -> MatchResult:
    cv = {norm(s) for s in cv_skills}
    req = [norm(s) for s in job.required_skills]
    nice = [norm(s) for s in job.nice_to_have]

    req_ok = [s for s in req if s in cv]
    nice_ok = [s for s in nice if s in cv]
    req_ratio = len(req_ok) / len(req) if req else 1.0
    nice_ratio = len(nice_ok) / len(nice) if nice else req_ratio

    score = round(100 * (0.7 * req_ratio + 0.3 * nice_ratio))
    reasons = [
        f"{len(req_ok)}/{len(req)} compétences obligatoires trouvées dans le CV",
        f"{len(nice_ok)}/{len(nice)} compétences souhaitées trouvées dans le CV",
    ]
    return MatchResult(
        score=score,
        common_skills=req_ok + nice_ok,
        missing_required=[s for s in req if s not in cv],
        missing_nice=[s for s in nice if s not in cv],
        reasons=reasons,
    )
