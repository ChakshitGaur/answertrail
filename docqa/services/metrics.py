"""How fast, how often failing, and how many tokens: one row per question that reached the language model.

Token counts are estimates (about four characters per token) because streaming replies do not report them, and a
follow-up's rewrite call is not counted. Money is only shown when prices are configured.
"""

import logging
import math

from django.conf import settings

from docqa.models import AnswerMetric
from docqa.services import llm

log = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def prompt_tokens(question: str, passages: list[str] | None, history: list[dict], allow_decline: bool) -> int:
    messages = llm.build_messages(question, passages, history, allow_decline)
    return sum(estimate_tokens(m["content"]) for m in messages)


def record(user, **fields) -> None:
    """Store one measurement and drop the oldest beyond the limit. Never raises: statistics must not break answers."""
    try:
        AnswerMetric.objects.create(user=user, **fields)
        mine = AnswerMetric.objects.filter(user=user)
        oldest_kept = mine.order_by("-id").values_list("id", flat=True)[
            AnswerMetric.KEEP_PER_USER - 1 : AnswerMetric.KEEP_PER_USER
        ]
        if oldest_kept:
            mine.filter(id__lt=oldest_kept[0]).delete()
    except Exception:
        log.exception("could not record the answer's statistics")


def percentile(values: list[int], share: float) -> int | None:
    """Nearest-rank percentile: a value that really occurred."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def _spread(values: list[int]) -> dict:
    return {"median": percentile(values, 0.5), "p95": percentile(values, 0.95)}


def summary(user) -> dict:
    rows = list(AnswerMetric.objects.filter(user=user).values())
    good = [r for r in rows if r["ok"]]
    failed = [r for r in rows if not r["ok"] and r["error"] != "stopped"]
    tokens_in = sum(r["input_tokens"] for r in rows)
    tokens_out = sum(r["output_tokens"] for r in rows)
    price_in, price_out = settings.PRICE_INPUT_PER_MTOK, settings.PRICE_OUTPUT_PER_MTOK
    cost = (tokens_in * price_in + tokens_out * price_out) / 1_000_000 if price_in or price_out else None

    models: dict[str, list[int]] = {}
    for r in good:
        models.setdefault(r["model"] or "unknown", []).append(r["total_ms"])
    errors: dict[str, int] = {}
    for r in failed:
        errors[r["error"]] = errors.get(r["error"], 0) + 1

    return {
        "questions": len(rows),
        "answered": len(good),
        "failed": len(failed),
        "stopped": len(rows) - len(good) - len(failed),
        "first_word_ms": _spread([r["first_word_ms"] for r in good if r["first_word_ms"] is not None]),
        "total_ms": _spread([r["total_ms"] for r in good]),
        "search_ms": _spread([r["search_ms"] for r in rows]),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost": None if cost is None else round(cost, 6),
        "cost_per_100": None if cost is None or not rows else round(cost / len(rows) * 100, 4),
        "models": [
            {"model": name, "answers": len(times), "median_total_ms": percentile(times, 0.5)}
            for name, times in sorted(models.items(), key=lambda item: -len(item[1]))
        ],
        "errors": errors,
    }
