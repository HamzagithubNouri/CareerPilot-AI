"""Les 'formes' des données. Pydantic force le LLM à répondre dans ce format."""
from pydantic import BaseModel, Field


class CVData(BaseModel):
    skills: list[str] = Field(default_factory=list, description="Compétences techniques")
    projects: list[str] = Field(default_factory=list)
    experiences: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)


class JobData(BaseModel):
    title: str = ""
    required_skills: list[str] = Field(default_factory=list, description="Obligatoires")
    nice_to_have: list[str] = Field(default_factory=list, description="Souhaitées")


class MatchResult(BaseModel):
    score: int
    common_skills: list[str]
    missing_required: list[str]
    missing_nice: list[str]
    reasons: list[str]
    disclaimer: str = (
        "Score indicatif calculé à partir de critères explicites. "
        "Ce n'est PAS une probabilité d'être recruté."
    )


class Advice(BaseModel):
    cv_suggestions: list[str] = Field(
        default_factory=list,
        description="Améliorations du CV, sans inventer d'expérience",
    )
    summary: str = ""
