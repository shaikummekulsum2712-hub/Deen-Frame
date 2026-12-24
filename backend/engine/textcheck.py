# WHAT: Small text helpers for safety checks: normalise text, find a copied run of words,
#       find the numbers in a text.
# WHY:  Two rules need exact text comparison and an LLM cannot be trusted to follow them
#       by itself: (1) a distilled playbook must not copy a speaker's sentences, and
#       (2) the script writer must not write Quran or hadith wording itself. Our code
#       checks both.
# HOW:  norm() lowercases and strips punctuation. shared_run() looks for any run of
#       n words that appears in both texts (set lookup, fast even for long transcripts).
#       numbers_in() returns the digit groups, used to catch invented statistics and dates.

import re


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def shared_run(a: str, b: str, n: int) -> str | None:
    """Return the first run of n words that appears in both texts, or None."""
    wa, wb = norm(a).split(), norm(b).split()
    if len(wa) < n or len(wb) < n:
        return None
    grams = {" ".join(wa[i:i + n]) for i in range(len(wa) - n + 1)}
    for i in range(len(wb) - n + 1):
        gram = " ".join(wb[i:i + n])
        if gram in grams:
            return gram
    return None


def exact_excerpt(source: str, excerpt: str) -> str | None:
    """If the excerpt's words appear in order inside source, return that stretch of the source with its
    original wording and punctuation, else None. This is how a long verse is shortened without ever
    letting the model change a word of it."""
    spans = [(m.start(), m.end(), norm(m.group())) for m in re.finditer(r"\S+", source)]
    spans = [s for s in spans if s[2]]
    want = norm(excerpt).split()
    if not want:
        return None
    flat = [w for _, _, n in spans for w in n.split()]
    owner = [i for i, (_, _, n) in enumerate(spans) for _ in n.split()]
    for k in range(len(flat) - len(want) + 1):
        if flat[k:k + len(want)] == want:
            first, last = spans[owner[k]], spans[owner[k + len(want) - 1]]
            return source[first[0]:last[1]].strip(" ,;:-")
    return None


def numbers_in(text: str) -> set[str]:
    return set(re.findall(r"\d+", text))
