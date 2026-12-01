from dataclasses import dataclass, field

from docqa.services.retrieval import search, search_ex


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


@dataclass
class EvalResult:
    n: int
    hit_rate: dict[int, float]
    mrr: float
    misses: list[dict] = field(default_factory=list)  # questions with no hit within max(k)


@dataclass
class RoutingReport:
    threshold: float  # best similarity cutoff separating on-topic from off-topic questions
    on_topic_recall: float  # share of on-topic questions at or above the cutoff (answered from documents)
    off_topic_rejection: float  # share of off-topic questions below it (sent to general knowledge)
    on_topic_scores: list[float]
    off_topic_scores: list[float]

    @property
    def balanced_accuracy(self) -> float:
        return (self.on_topic_recall + self.off_topic_rejection) / 2


def best_similarity(user, question: str, top_k: int = 4, hybrid: bool | None = None) -> float:
    return search_ex(user, question, top_k=top_k, hybrid=hybrid).best_similarity


def _share(scores: list[float], predicate) -> float:
    return sum(1 for s in scores if predicate(s)) / len(scores)


def balanced_cutoff(on: list[float], off: list[float]) -> tuple[float, float, float]:
    """The cutoff that maximises balanced accuracy between two lists of best-passage scores.

    Returns (cutoff, share of on-topic scores at or above it, share of off-topic scores below it). It sits midway
    between neighbouring scores. Treats both kinds of mistake as equally bad; see `suggest_cutoff` for why they are not.
    """
    values = sorted(set(on + off))
    best = None
    for lo, hi in zip(values, values[1:] + [values[-1] + 0.02]):
        cutoff = (lo + hi) / 2
        recall = sum(s >= cutoff for s in on) / len(on)
        rejection = sum(s < cutoff for s in off) / len(off)
        score = (recall + rejection) / 2
        if best is None or score > best[0]:
            best = (score, cutoff, recall, rejection)
    _, cutoff, recall, rejection = best
    return cutoff, recall, rejection


def routing_report(user, on_topic: list[str], off_topic: list[str], hybrid: bool | None = None) -> RoutingReport:
    """Find the similarity cutoff that best tells "answerable from the documents" from "unrelated".

    A question is routed to the documents when its best passage scores at or above the cutoff.
    The returned cutoff maximises balanced accuracy, and sits midway between neighbouring scores.
    """
    on = sorted(best_similarity(user, q, hybrid=hybrid) for q in on_topic)
    off = sorted(best_similarity(user, q, hybrid=hybrid) for q in off_topic)
    cutoff, recall, rejection = balanced_cutoff(on, off)
    return RoutingReport(cutoff, recall, rejection, on, off)


@dataclass
class CutoffAdvice:
    cutoff: float  # the suggested RELEVANCE_THRESHOLD
    on_topic_recall: float  # share of on-topic questions at or above it (answered from the documents)
    off_topic_rejection: float  # share of off-topic questions below it (sent to general knowledge)
    balanced_cutoff: float  # the cutoff that treats both mistakes as equally bad, for comparison
    balanced_recall: float
    balanced_rejection: float
    overlap: bool  # the lowest on-topic score is not above the highest off-topic score: no cutoff separates them
    current_recall: float | None = None  # the same two shares for the cutoff in use now, when given
    current_rejection: float | None = None


def suggest_cutoff(
    on: list[float], off: list[float], min_recall: float = 0.95, current: float | None = None
) -> CutoffAdvice:
    """Suggest a relevance cutoff from the best-passage scores of real on-topic and off-topic questions.

    The two mistakes cost different amounts. An on-topic question scoring below the cutoff gets a general answer
    that ignores the user's documents, and nothing can undo that. An off-topic question scoring above it still goes
    to the model together with the passages, and the model can decline it (the answer then switches to general
    knowledge), at the price of one extra model call. So the suggestion is the HIGHEST cutoff that still sends at
    least `min_recall` of the on-topic questions to the documents, with a small margin below the lowest score it must
    keep, and the balanced cutoff is returned beside it for comparison.
    """
    if not on or not off:
        raise ValueError("need at least one on-topic and one off-topic score")
    if not 0 < min_recall <= 1:
        raise ValueError("min_recall must be in (0, 1]")
    on, off = sorted(on), sorted(off)
    allowed_misses = int(len(on) * (1 - min_recall) + 1e-9)  # on-topic questions we accept sending to general
    cutoff = round(max(on[allowed_misses] - 0.005, 0.0), 3)  # the margin keeps the lowest score we must keep clear
    b_cutoff, b_recall, b_rejection = balanced_cutoff(on, off)
    return CutoffAdvice(
        cutoff=cutoff,
        on_topic_recall=_share(on, lambda s: s >= cutoff),
        off_topic_rejection=_share(off, lambda s: s < cutoff),
        balanced_cutoff=round(b_cutoff, 3),
        balanced_recall=b_recall,
        balanced_rejection=b_rejection,
        overlap=on[0] <= off[-1],
        current_recall=None if current is None else _share(on, lambda s: s >= current),
        current_rejection=None if current is None else _share(off, lambda s: s < current),
    )


def evaluate(user, questions: list[dict], ks: list[int], hybrid: bool | None = None) -> EvalResult:
    """Score retrieval: a hit is a retrieved chunk containing the question's evidence span.

    hit_rate[k] = fraction of questions with a hit in the top k;
    MRR = mean of 1/rank of the first hit (0 if none within max(k)).
    """
    ks = sorted(ks)
    hits_at = {k: 0 for k in ks}
    reciprocal_ranks = []
    misses = []
    for item in questions:
        evidence = _norm(item["evidence"])
        ranked = search(user, item["q"], top_k=ks[-1], hybrid=hybrid)
        rank = next(
            (i for i, h in enumerate(ranked, start=1) if evidence in _norm(h.chunk.text)), None
        )
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        for k in ks:
            if rank is not None and rank <= k:
                hits_at[k] += 1
        if rank is None:
            misses.append(
                {"q": item["q"], "evidence": item["evidence"], "top": ranked[0].chunk.text if ranked else ""}
            )
    n = len(questions)
    return EvalResult(
        n=n,
        hit_rate={k: hits_at[k] / n for k in ks},
        mrr=sum(reciprocal_ranks) / n,
        misses=misses,
    )
