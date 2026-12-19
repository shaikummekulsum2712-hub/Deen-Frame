# WHAT: The Pydantic shapes for data coming into and going out of the API, including
#       OutputSpec (the structured "what video do we want" object).
# WHY:  The blueprint's rule: never pass loose text like "make a nice response video"
#       through the system. Everything is converted into a validated OutputSpec first,
#       so later steps (research, script, renderer) can trust the values.
# HOW:  Each class lists its fields with types. Pydantic rejects wrong types and unknown
#       enum values automatically. The model_validator in OutputSpec holds the one
#       business rule we need now: Islamic response/fact-check/educational videos must
#       do research, because every religious claim needs traceable evidence.

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.enums import Domain, Language, OutputType, ProjectStatus, Tone

# output types that do NOT need religious evidence even in the islamic domain
NO_RESEARCH_TYPES = {OutputType.summary, OutputType.commentary}

# safety rule from the plan: no depiction of Prophets or companions. Always present.
ALWAYS_ON_CONSTRAINTS = ["no_depiction_of_prophets_or_companions"]


class OutputSpec(BaseModel):
    domain: Domain
    output_type: OutputType
    language: Language = Language.en
    target_audience: str = "general"
    tone: Tone = Tone.clear_and_respectful
    target_duration_seconds: int = Field(default=60, ge=15, le=180)
    include_original_clip: bool = True
    research_required: bool = True
    user_instructions: str = Field(default="", max_length=2000)
    content_constraints: list[str] = []

    @model_validator(mode="after")
    def check_rules(self):
        if (
            self.domain == Domain.islamic
            and self.output_type not in NO_RESEARCH_TYPES
            and not self.research_required
        ):
            raise ValueError("Islamic responses, fact-checks and explanations require research")
        # make sure the always-on safety constraints can never be removed by the client
        for rule in ALWAYS_ON_CONSTRAINTS:
            if rule not in self.content_constraints:
                self.content_constraints.append(rule)
        return self


class ProjectCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    domain: Domain


class ProjectUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    status: ProjectStatus | None = None


class ProjectResponse(BaseModel):
    # lets Pydantic read values straight off the SQLAlchemy object
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    status: str
    domain: str
    output_type: str | None
    output_spec: dict | None
    selected_character_id: int | None
    created_at: datetime
    updated_at: datetime
