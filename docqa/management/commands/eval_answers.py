import json
import time
from pathlib import Path

from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from docqa.services import llm, routing
from docqa.services.answer_eval import score, summarise
from docqa.services.ingest import ingest_document

_STOP_AFTER_FAILURES = 3  # in a row: the quota is gone or the service is down, so stop spending calls


class Command(BaseCommand):
    help = (
        "Measure answer quality with the configured language model: correct facts, citations that point at them, "
        "and 'not in your documents' for questions they cannot answer. Each case is at most one model call "
        "(two with --judge). Leaves no data behind."
    )

    def add_arguments(self, parser):
        parser.add_argument("--dataset", default=str(settings.BASE_DIR / "eval" / "answers.json"))
        parser.add_argument("--backend", choices=["hash", "fastembed"])
        parser.add_argument("--judge", action="store_true", help="also ask the model whether each answer is supported")
        parser.add_argument("--delay", type=float, default=4.0, help="seconds between model calls (free quotas)")
        parser.add_argument("--limit", type=int, help="run at most this many cases that are not done yet")
        parser.add_argument("--out", help="save every reply to this JSON file, and skip cases already in it")

    def handle(self, *args, **opts):
        if not llm.is_configured():
            raise CommandError("No language model is configured (see .env.example).")
        if opts["backend"]:
            settings.EMBEDDING_BACKEND = opts["backend"]
        dataset_path = Path(opts["dataset"])
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
        documents = data.get("documents")
        if documents is None:  # share the documents of another dataset instead of copying them
            source = dataset_path.parent / data["documents_from"]
            documents = json.loads(source.read_text(encoding="utf-8"))["documents"]
        cases = data["cases"]

        out = Path(opts["out"]) if opts["out"] else None
        records = json.loads(out.read_text(encoding="utf-8")) if out and out.exists() else []
        # a failed call is tried again; saved replies are scored afresh, so correcting a check costs no calls
        by_question = {c["q"]: c for c in cases}
        records = [r for r in records if not r.get("error") and r["q"] in by_question]
        for r in records:
            r.update(score(by_question[r["q"]], r["answer"], r["passages"]))
        finished = {r["q"] for r in records}
        todo = [c for c in cases if c["q"] not in finished][: opts["limit"]]

        # search first, inside a transaction that is rolled back; the slow model calls then hold no database lock
        with transaction.atomic():
            user = get_user_model().objects.create_user("answer-eval-user")
            for doc in documents:
                ingest_document(user, doc["title"], doc["text"])
            plans = [routing.plan_answer(user, c["q"], "auto", [], 4, None) for c in todo]
            transaction.set_rollback(True)

        failures = calls = 0
        for case, plan in zip(todo, plans):
            record = {"q": case["q"], "answer": None, "passages": plan.passages or []}
            try:
                if plan.mode == "documents":  # otherwise the app would not claim to answer from the documents
                    if calls:
                        time.sleep(opts["delay"])
                    calls += 1
                    try:
                        record["answer"] = llm.answer(case["q"], plan.passages, [], True)
                    except llm.NotInDocuments:
                        record["answer"] = llm.NOT_IN_DOCUMENTS_SENTINEL
                record.update(score(case, record["answer"], record["passages"]))
                if opts["judge"] and record["answer"] and record["answerable"] and not record["refused"]:
                    time.sleep(opts["delay"])
                    calls += 1
                    record["supported"] = llm.is_supported(record["answer"], record["passages"])
                failures = 0
            except llm.LLMError as exc:
                record["error"] = str(exc)
                failures += 1
            records.append(record)
            if out:
                out.write_text(json.dumps(records, indent=1, ensure_ascii=False), encoding="utf-8")
            if failures >= _STOP_AFTER_FAILURES:
                self.stderr.write(f"Stopped after {failures} failures in a row: {record['error']}")
                break

        self._report(records, len(cases), calls, opts["judge"])

    def _report(self, records, total, calls, judged):
        result = summarise(records)
        models = ", ".join(llm._models()) if settings.LLM_BASE_URL else settings.ANSWER_MODEL
        self.stdout.write(
            f"embedder={settings.EMBEDDING_BACKEND} models={models} cases={len(records)}/{total} model calls={calls}"
        )
        labels = [
            ("correct", "answerable questions answered correctly"),
            ("cited", "correct answers that cite the passage with the fact"),
            ("wrongly_refused", "answerable questions wrongly refused"),
            ("refused_unanswerable", "unanswerable questions refused"),
        ]
        if judged or result["supported"][1]:
            labels.append(("supported", "answers the model judged fully supported"))
        for key, label in labels:
            passed, out_of = result[key]
            share = f" ({passed / out_of:.0%})" if out_of else ""
            self.stdout.write(f"  {label}: {passed}/{out_of}{share}")
        if result["errors"]:
            self.stdout.write(f"  model calls that failed (not scored): {result['errors']}")
        for r in records:
            if r.get("error"):
                continue
            wrong = not (r["correct"] and r["cited"]) if r["answerable"] else not r["refused"]
            if wrong or r.get("supported") is False:
                self.stdout.write(f"  CHECK: {r['q']!r} -> {(r['answer'] or '(not answered from the documents)')[:160]!r}")
