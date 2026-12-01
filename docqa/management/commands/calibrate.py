import json
import statistics
from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand, CommandError

from docqa.models import Chunk, Document
from docqa.services.evaluation import best_similarity, suggest_cutoff
from docqa.services.routing import relevance_threshold

MAX_QUESTIONS = 500  # each one is a search; plenty to place a cutoff
MAX_LENGTH = 2000  # the API's own limit for a question


def read_questions(path: str) -> list[str]:
    """One question per line; blank lines and lines starting with # are ignored; duplicates are dropped."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise CommandError(f"Cannot read {path}: {exc}") from exc
    seen, questions = set(), []
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and line.lower() not in seen:
            seen.add(line.lower())
            questions.append(line[:MAX_LENGTH])
    return questions[:MAX_QUESTIONS]


class Command(BaseCommand):
    help = (
        "Suggest a RELEVANCE_THRESHOLD for Auto mode from questions about YOUR documents. In Auto mode a question is "
        "answered from the documents when its best passage scores at or above the cutoff; the shipped default was "
        "tuned on clean sample documents and may not suit yours."
    )

    def add_arguments(self, parser):
        parser.add_argument("--user", required=True, help="username whose uploaded documents are searched")
        parser.add_argument("--on-topic", required=True, metavar="FILE",
                            help="text file, one question per line, that your documents SHOULD answer")
        parser.add_argument("--off-topic", metavar="FILE",
                            help="questions that are NOT about your documents (default: the 14 generic ones in "
                                 "eval/dataset.json: capital cities, jokes, greetings...)")
        parser.add_argument("--min-recall", type=float, default=0.95,
                            help="the share of on-topic questions that must still be answered from the documents "
                                 "(default 0.95)")

    def handle(self, *args, **opts):
        if not 0 < opts["min_recall"] <= 1:
            raise CommandError("--min-recall must be above 0 and at most 1")
        try:
            user = get_user_model().objects.get(username=opts["user"])
        except get_user_model().DoesNotExist as exc:
            raise CommandError(f"No user named {opts['user']!r}") from exc
        documents = Document.objects.filter(owner=user, status="ready").count()
        passages = Chunk.objects.filter(document__owner=user).count()
        if not passages:
            raise CommandError(f"{opts['user']} has no indexed documents to search. Upload some first.")

        on_questions = read_questions(opts["on_topic"])
        if opts["off_topic"]:
            off_questions, off_source = read_questions(opts["off_topic"]), opts["off_topic"]
        else:
            dataset = settings.BASE_DIR / "eval" / "dataset.json"
            off_questions, off_source = json.loads(dataset.read_text(encoding="utf-8"))["off_topic"], "built-in set"
        if not on_questions:
            raise CommandError(f"{opts['on_topic']} has no questions in it (one per line).")
        if not off_questions:
            raise CommandError(f"{opts['off_topic']} has no questions in it (one per line).")

        on = [best_similarity(user, q) for q in on_questions]
        off = [best_similarity(user, q) for q in off_questions]
        current = relevance_threshold()
        advice = suggest_cutoff(on, off, opts["min_recall"], current)

        def spread(scores):
            return f"min {min(scores):.3f}  median {statistics.median(scores):.3f}  max {max(scores):.3f}"

        out = self.stdout.write
        out(f"Embedder: {settings.EMBEDDING_BACKEND}   search: {'hybrid' if settings.HYBRID_SEARCH else 'vector'}   "
            f"documents: {documents} ({passages} passages) of {opts['user']}")
        out(f"On-topic questions  ({len(on):>3}) best-passage similarity: {spread(on)}")
        out(f"Off-topic questions ({len(off):>3}, {off_source}):          {spread(off)}")
        out("")
        out(f"Cutoff in use now ({current:g}): {advice.current_recall:.0%} of on-topic questions use the documents, "
            f"{advice.current_rejection:.0%} of off-topic ones are sent to general knowledge")
        out(f"Suggested cutoff {advice.cutoff:g}: {advice.on_topic_recall:.0%} of on-topic questions use the documents, "
            f"{advice.off_topic_rejection:.0%} of off-topic ones are sent to general knowledge")
        out(f"  (balanced alternative {advice.balanced_cutoff:g}: {advice.balanced_recall:.0%} / "
            f"{advice.balanced_rejection:.0%})")
        out("")
        out("Why the suggestion keeps on-topic questions first: an on-topic question below the cutoff gets a general "
            "answer that ignores your documents, which nothing corrects. An off-topic question above it still reaches "
            "the model with the passages, and the model can decline it (the answer then switches to general "
            "knowledge) at the cost of one extra model call.")
        if advice.overlap:
            out("")
            out(f"Note: the lowest on-topic score ({min(on):.3f}) is not above the highest off-topic score "
                f"({max(off):.3f}). No cutoff separates them, so some off-topic questions will reach the model; "
                "Auto mode relies on it declining those.")
        if advice.off_topic_rejection < 0.5:
            out("")
            out(f"Note: at this cutoff only {advice.off_topic_rejection:.0%} of the unrelated questions are stopped by "
                "the cutoff itself. The rest go to the model with the passages and rely on it declining them, which "
                "costs an extra model call each. A better embedder, or answering with --min-recall lower, changes "
                "that; Documents-only mode avoids the question entirely.")
        if len(on) < 10:
            out(f"Note: only {len(on)} on-topic questions. More (20 or more, in the way you really ask) make the "
                "suggestion steadier.")
        if settings.EMBEDDING_BACKEND == "hash":
            out("Note: the lexical `hash` embedder separates these poorly. Auto mode is meant for the neural model "
                "(EMBEDDING_BACKEND=fastembed); calibrate with it set, or the number will not carry over.")
        out("")
        out(f"To use it, add this to .env and restart:  RELEVANCE_THRESHOLD={advice.cutoff:g}")
