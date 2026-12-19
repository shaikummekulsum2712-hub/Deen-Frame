# WHAT: The four tools the LLM can ask for: search_quran, get_ayah, search_hadith,
#       get_hadith. Each has a name, a plain-English description, and a typed argument
#       schema. run_tool() is the one place that executes a tool request.
# WHY:  The LLM never touches the database. It only writes a REQUEST like
#       {"name": "get_ayah", "args": {"surah": 2, "ayah": 185}}. We decide whether to run
#       it. Arguments written by an LLM are untrusted input (lesson 2.6): surah 200 or
#       collection "tirmidhi" must be refused with a helpful message the model can learn
#       from, not crash the run or hit the database. The descriptions below are also part
#       of what the model reads when it chooses a tool, so they are written carefully.
# HOW:  StructuredTool checks the arguments against the Pydantic schema before the
#       function runs. run_tool() turns every outcome into {ok, rows, text}:
#         rows = full records (kept by our code for the evidence list)
#         text = a short version sent back to the LLM (translation only, no Arabic,
#                to save tokens), or an error sentence.

import json
from typing import Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError

from engine import evidence_db
from engine.errors import EngineError


class SearchQuranArgs(BaseModel):
    topic: str = Field(min_length=3, max_length=200, description="short English topic, e.g. 'ease in worship'")


class GetAyahArgs(BaseModel):
    surah: int = Field(ge=1, le=114, description="surah number, 1 to 114")
    ayah: int = Field(ge=1, le=286, description="verse number inside the surah")


class SearchHadithArgs(BaseModel):
    topic: str = Field(min_length=3, max_length=200, description="short English topic, e.g. 'intentions'")
    collection: Literal["bukhari", "muslim", "any"] = "any"


class GetHadithArgs(BaseModel):
    collection: Literal["bukhari", "muslim"]
    number: int = Field(ge=1, le=9000, description="hadith number inside the collection")


def _search_quran(topic: str) -> list[dict]:
    return evidence_db.search_quran(topic, limit=4)


def _get_ayah(surah: int, ayah: int) -> list[dict]:
    row = evidence_db.get_ayah(surah, ayah)
    return [row] if row else []


def _search_hadith(topic: str, collection: str = "any") -> list[dict]:
    return evidence_db.search_hadith(topic, None if collection == "any" else collection, limit=4)


def _get_hadith(collection: str, number: int) -> list[dict]:
    row = evidence_db.get_hadith(collection, str(number))
    return [row] if row else []


TOOLS = [
    StructuredTool.from_function(
        func=_search_quran, name="search_quran", args_schema=SearchQuranArgs,
        description="Find Quran verses whose meaning matches a topic. Use first when you do not know the exact verse.",
    ),
    StructuredTool.from_function(
        func=_get_ayah, name="get_ayah", args_schema=GetAyahArgs,
        description="Fetch ONE Quran verse by surah and verse number. Use to check an exact reference.",
    ),
    StructuredTool.from_function(
        func=_search_hadith, name="search_hadith", args_schema=SearchHadithArgs,
        description="Find hadith in Sahih al-Bukhari or Sahih Muslim whose meaning matches a topic.",
    ),
    StructuredTool.from_function(
        func=_get_hadith, name="get_hadith", args_schema=GetHadithArgs,
        description="Fetch ONE hadith by collection (bukhari or muslim) and number. Use to check an exact reference.",
    ),
]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}


def _for_the_llm(rows: list[dict]) -> str:
    # the model only needs the id, the reference and the English meaning
    return json.dumps(
        [{"id": r["id"], "reference": r["reference"], "text": r["translation"][:500]} for r in rows],
        ensure_ascii=False,
    )


def run_tool(name: str, args) -> dict:
    tool = TOOLS_BY_NAME.get(name)
    if tool is None:
        return {"ok": False, "rows": [], "text": f"Error: there is no tool called '{name}'. Tools: {', '.join(TOOLS_BY_NAME)}."}
    try:
        rows = tool.invoke(args if isinstance(args, dict) else {})
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        return {"ok": False, "rows": [], "text": f"Error: invalid arguments for {name}: {problems}"}
    except EngineError as e:
        return {"ok": False, "rows": [], "text": f"Error: {e}"}
    if not rows:
        return {"ok": True, "rows": [], "text": "No results. That reference or topic is not in the database."}
    return {"ok": True, "rows": rows, "text": _for_the_llm(rows)}
