# WHAT: Turns text into a 384-number "meaning vector" so we can search Quran and Hadith by
#       meaning (pgvector compares the vectors). Two providers:
#         "fastembed" : a small real model (BAAI/bge-small-en-v1.5), runs on your CPU, free.
#         "hash"      : a fake that just hashes words. Same word = same direction, so it
#                       finds texts sharing words. Only for tests and offline demos.
# WHY:  Searching "prayer is easy" should find verses about ease in worship even if the
#       words differ. That needs vectors, not just keyword matching. Loading the data and
#       searching later MUST use the same provider, or the numbers are not comparable.
# HOW:  embed_texts() is for passages (used by the loaders), embed_query() is for the
#       search question (bge models work best when the query is embedded slightly
#       differently). The model downloads itself on first use (about 130 MB).

import math
import re
import zlib

from app.config import settings
from app.models import EMBEDDING_DIM
from engine.errors import EngineError

_model = None


def _fastembed_model():
    global _model
    if _model is None:
        try:
            from fastembed import TextEmbedding
        except ImportError:
            raise EngineError("fastembed is not installed. Run: pip install -r requirements-engine.txt")
        _model = TextEmbedding("BAAI/bge-small-en-v1.5")
    return _model


def _hash_vector(text: str) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    for word in re.findall(r"[a-z]{3,}", text.lower()):
        vec[zlib.crc32(word.encode()) % EMBEDDING_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def embed_texts(texts: list[str], provider: str | None = None) -> list[list[float]]:
    provider = provider or settings.embed_provider
    if provider == "hash":
        return [_hash_vector(t) for t in texts]
    if provider == "fastembed":
        return [[float(x) for x in v] for v in _fastembed_model().embed(texts)]
    raise EngineError(f"Unknown embedding provider: {provider}")


def embed_query(text: str, provider: str | None = None) -> list[float]:
    provider = provider or settings.embed_provider
    if provider == "fastembed":
        return [float(x) for x in next(iter(_fastembed_model().query_embed(text)))]
    return embed_texts([text], provider)[0]
