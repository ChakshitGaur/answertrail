"""Measure the answers themselves, not only the search behind them.

Each case is a question over known documents. An answerable one lists the facts the answer must state and the
evidence span its citation must point at; an unanswerable one is about the same subject but is nowhere in the
documents, so the right reply is "that is not in your documents". The checks are plain text matching, so they cost
no extra model calls and give the same result every time. An optional second model call per answer judges whether
every claim is supported by the passages.
"""

import re

from docqa.services import llm

_REFUSAL = re.compile(
    r"\b(?:i )?(?:don't|do not|cannot|can't) (?:know|find|determine|tell)\b"
    r"|\b(?:is|are|was|does|do) ?(?:not|n't) (?:mention|specif|provid|state|contain|cover|includ|say|address)\w*"
    r"|\bnot (?:mentioned|specified|provided|stated|covered|included|available) (?:in|by)\b"
    r"|\bno (?:information|mention|details?)\b"
    r"|\bcouldn't find\b",
    re.IGNORECASE,
)
_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def normalise(text: str) -> str:
    """Lower case, no Markdown emphasis, no thousands separators, single spaces, plain apostrophes."""
    text = text.lower().replace("*", "").replace("`", "").replace("’", "'")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return " ".join(text.split())


def mentions(answer: str, phrase: str) -> bool:
    """Whether the phrase appears as whole words, so "5" is not found inside "45"."""
    return re.search(rf"(?<!\w){re.escape(normalise(phrase))}(?!\w)", normalise(answer)) is not None


def states_expected(answer: str, expected: list[list[str]]) -> bool:
    """Every group must be matched by at least one of its wordings."""
    return all(any(mentions(answer, phrase) for phrase in group) for group in expected)


def is_refusal(answer: str) -> bool:
    return llm.declined(answer) or _REFUSAL.search(answer.replace("’", "'")) is not None


def cites_evidence(answer: str, passages: list[str], evidence: str) -> bool:
    """Whether at least one passage the answer cites contains the evidence."""
    cited = {int(n) for group in _CITATION.findall(answer) for n in group.split(",")}
    return any(0 < n <= len(passages) and normalise(evidence) in normalise(passages[n - 1]) for n in cited)


def score(case: dict, answer: str | None, passages: list[str]) -> dict:
    """The checks for one reply. `answer` is None when the app did not answer from the documents at all."""
    refused = answer is None or is_refusal(answer)
    if not case.get("expected"):  # unanswerable
        return {"answerable": False, "refused": refused}
    # a reply that states the facts is an answer, even if it also remarks that something else is not mentioned
    correct = answer is not None and not llm.declined(answer) and states_expected(answer, case["expected"])
    return {
        "answerable": True,
        "refused": refused and not correct,
        "correct": correct,
        "cited": correct and cites_evidence(answer, passages, case["evidence"]),
    }


def summarise(records: list[dict]) -> dict:
    """Counts as (passed, out of) pairs, ignoring cases whose model call failed."""
    done = [r for r in records if not r.get("error")]
    answerable = [r for r in done if r["answerable"]]
    correct = [r for r in answerable if r["correct"]]
    unanswerable = [r for r in done if not r["answerable"]]
    judged = [r for r in done if r.get("supported") is not None]
    return {
        "correct": (len(correct), len(answerable)),
        "cited": (sum(r["cited"] for r in correct), len(correct)),
        "wrongly_refused": (sum(r["refused"] for r in answerable), len(answerable)),
        "refused_unanswerable": (sum(r["refused"] for r in unanswerable), len(unanswerable)),
        "supported": (sum(r["supported"] for r in judged), len(judged)),
        "errors": len(records) - len(done),
    }
