# WHAT: All fixed-choice values used across the app: domain, output type, language,
#       tone, project status.
# WHY:  The blueprint says domain and output type are separate, and the output type
#       controls how the script is written. Using enums means a typo like "rebutal"
#       is rejected at the API instead of silently reaching the script generator.
# HOW:  Each class inherits from (str, Enum) so the value is a plain string in JSON
#       and in the database, e.g. Domain.islamic is stored as "islamic".

from enum import Enum


class Domain(str, Enum):
    islamic = "islamic"
    general_education = "general_education"
    commentary = "commentary"
    general_information = "general_information"


class OutputType(str, Enum):
    respectful_rebuttal = "respectful_rebuttal"
    fact_check = "fact_check"
    educational_explanation = "educational_explanation"
    myth_vs_fact = "myth_vs_fact"
    commentary = "commentary"
    summary = "summary"


class Language(str, Enum):
    en = "en"  # MVP is English only; Hindi/Urdu can be added here later


class Tone(str, Enum):
    clear_and_respectful = "clear_and_respectful"
    friendly = "friendly"
    serious = "serious"


# the full lifecycle from section 12.3 of the blueprint
class ProjectStatus(str, Enum):
    CREATED = "CREATED"
    UPLOADING = "UPLOADING"
    MEDIA_READY = "MEDIA_READY"
    TRANSCRIBING = "TRANSCRIBING"
    ANALYSING = "ANALYSING"
    NEEDS_ANALYSIS_REVIEW = "NEEDS_ANALYSIS_REVIEW"
    RESEARCHING = "RESEARCHING"
    NEEDS_SCRIPT_REVIEW = "NEEDS_SCRIPT_REVIEW"
    SCRIPT_APPROVED = "SCRIPT_APPROVED"
    GENERATING_AUDIO = "GENERATING_AUDIO"
    RENDER_QUEUED = "RENDER_QUEUED"
    RENDERING = "RENDERING"
    NEEDS_VIDEO_REVIEW = "NEEDS_VIDEO_REVIEW"
    VIDEO_APPROVED = "VIDEO_APPROVED"
    EXPORTED = "EXPORTED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
