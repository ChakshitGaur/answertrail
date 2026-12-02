import io
import json
import re

import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.core.management.base import CommandError

from docqa.services.evaluation import balanced_cutoff, best_similarity, suggest_cutoff
from docqa.services.ingest import ingest_document

# ---- the cutoff logic -----------------------------------------------------------------------


def test_cleanly_separated_scores_keep_every_on_topic_question_and_reject_every_off_topic_one():
    on = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    off = [0.30, 0.35, 0.40, 0.45, 0.50]
    advice = suggest_cutoff(on, off)
    assert advice.cutoff == 0.595  # just under the lowest on-topic score
    assert (advice.on_topic_recall, advice.off_topic_rejection, advice.overlap) == (1.0, 1.0, False)


def test_overlapping_scores_favour_keeping_on_topic_questions():
    """The case CI found on the messy documents: lowest on-topic 0.503, highest off-topic 0.594."""
    on = [0.503, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    off = [0.34, 0.40, 0.44, 0.47, 0.52, 0.55, 0.594]
    advice = suggest_cutoff(on, off, min_recall=1.0)
    assert advice.cutoff == 0.498 and advice.on_topic_recall == 1.0
    assert advice.off_topic_rejection < 1.0  # some off-topic questions reach the model, which can decline them
    assert advice.overlap is True
    # the balanced cutoff gives up an on-topic question to reject more off-topic ones
    assert advice.balanced_cutoff > advice.cutoff and advice.balanced_recall < 1.0


def test_min_recall_lets_a_stray_on_topic_question_fall_below_the_cutoff():
    on = [0.20] + [0.60 + i / 100 for i in range(19)]  # one oddly low question among 20
    off = [0.30, 0.35, 0.40]
    strict, relaxed = suggest_cutoff(on, off, min_recall=1.0), suggest_cutoff(on, off, min_recall=0.95)
    assert strict.cutoff < 0.2 and strict.off_topic_rejection == 0.0  # one outlier would drag the cutoff to nothing
    assert relaxed.cutoff == 0.595 and relaxed.on_topic_recall == 0.95 and relaxed.off_topic_rejection == 1.0


def test_the_cutoff_in_use_is_scored_for_comparison():
    advice = suggest_cutoff([0.6, 0.7, 0.8], [0.3, 0.4, 0.5], current=0.65)
    assert advice.current_recall == pytest.approx(2 / 3) and advice.current_rejection == 1.0
    assert suggest_cutoff([0.6, 0.7], [0.3, 0.4]).current_recall is None


def test_the_cutoff_is_never_negative():
    assert suggest_cutoff([0.001, 0.2], [0.0, 0.1]).cutoff == 0.0


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        suggest_cutoff([], [0.1])
    with pytest.raises(ValueError):
        suggest_cutoff([0.5], [])
    for bad in (0, -0.1, 1.5):
        with pytest.raises(ValueError):
            suggest_cutoff([0.5], [0.1], min_recall=bad)


def test_balanced_cutoff_is_what_routing_report_uses():
    cutoff, recall, rejection = balanced_cutoff([0.6, 0.7, 0.8], [0.3, 0.4, 0.5])
    assert 0.5 < cutoff < 0.6 and (recall, rejection) == (1.0, 1.0)


# ---- the command ----------------------------------------------------------------------------

DATASET = json.loads((settings.BASE_DIR / "eval" / "dataset.json").read_text(encoding="utf-8"))


@pytest.fixture
def alice(db):
    user = get_user_model().objects.create_user("alice", password="pw12345678x")
    for doc in DATASET["documents"]:
        ingest_document(user, doc["title"], doc["text"])
    return user


def run(*args):
    out = io.StringIO()
    call_command("calibrate", *args, stdout=out)
    return out.getvalue()


def write(tmp_path, name, lines):
    path = tmp_path / name
    path.write_text("\n".join(lines), encoding="utf-8")
    return str(path)


def test_the_suggested_cutoff_really_has_the_recall_and_rejection_it_reports(alice, tmp_path):
    on = write(tmp_path, "on.txt", [q["q"] for q in DATASET["questions"]])
    text = run("--user", "alice", "--on-topic", on)
    suggested = float(re.search(r"RELEVANCE_THRESHOLD=([\d.]+)", text).group(1))
    reported = re.search(r"Suggested cutoff [\d.]+: (\d+)% .* (\d+)% of off-topic", text)
    on_scores = [best_similarity(alice, q["q"]) for q in DATASET["questions"]]
    off_scores = [best_similarity(alice, q) for q in DATASET["off_topic"]]
    recall = sum(s >= suggested for s in on_scores) / len(on_scores)
    rejection = sum(s < suggested for s in off_scores) / len(off_scores)
    assert recall >= 0.95  # the default --min-recall
    assert (int(reported.group(1)), int(reported.group(2))) == (round(recall * 100), round(rejection * 100))
    assert "built-in set" in text and "Cutoff in use now" in text and "balanced alternative" in text


def test_own_off_topic_questions_blank_lines_comments_and_duplicates(alice, tmp_path):
    on = write(tmp_path, "on.txt", ["# my questions", "", "How long do I have to return an item?", "how long do i have to return an item?", "  ", "What is the warranty period?"])
    off = write(tmp_path, "off.txt", ["# unrelated", "What is the capital of France?", "Tell me a joke."])
    text = run("--user", "alice", "--on-topic", on, "--off-topic", off)
    assert "On-topic questions  (  2)" in text  # the comment, the blanks and the repeat were ignored
    assert "Off-topic questions (  2, " in text and off in text
    assert "only 2 on-topic questions" in text  # a small sample is called out


def test_the_lexical_embedder_is_warned_about(alice, tmp_path):
    on = write(tmp_path, "on.txt", [q["q"] for q in DATASET["questions"][:12]])
    assert settings.EMBEDDING_BACKEND == "hash"
    assert "lexical `hash` embedder" in run("--user", "alice", "--on-topic", on)


def test_a_cutoff_that_stops_few_unrelated_questions_says_so(alice, tmp_path):
    """With the weak embedder, keeping on-topic questions leaves most unrelated ones to the model's decline."""
    on = write(tmp_path, "on.txt", [q["q"] for q in DATASET["questions"]])
    text = run("--user", "alice", "--on-topic", on)
    rejection = int(re.search(r"Suggested cutoff [\d.]+: \d+% .* (\d+)% of off-topic", text).group(1))
    assert rejection < 50 and "rely on it declining them" in text


def test_the_command_refuses_bad_setups(alice, tmp_path):
    on = write(tmp_path, "on.txt", ["How long do I have to return an item?"])
    empty = write(tmp_path, "empty.txt", ["# nothing here", ""])
    get_user_model().objects.create_user("nodocs", password="pw12345678x")
    with pytest.raises(CommandError, match="No user named"):
        run("--user", "ghost", "--on-topic", on)
    with pytest.raises(CommandError, match="no indexed documents"):
        run("--user", "nodocs", "--on-topic", on)
    with pytest.raises(CommandError, match="Cannot read"):
        run("--user", "alice", "--on-topic", str(tmp_path / "missing.txt"))
    with pytest.raises(CommandError, match="no questions"):
        run("--user", "alice", "--on-topic", empty)
    with pytest.raises(CommandError, match="no questions"):
        run("--user", "alice", "--on-topic", on, "--off-topic", empty)
    for bad in ("0", "1.5", "-1"):
        with pytest.raises(CommandError, match="min-recall"):
            run("--user", "alice", "--on-topic", on, "--min-recall", bad)


def test_the_command_leaves_no_data_behind(alice, tmp_path):
    from docqa.models import Chunk, Document

    before = (Document.objects.count(), Chunk.objects.count())
    run("--user", "alice", "--on-topic", write(tmp_path, "on.txt", ["How long do I have to return an item?"]))
    assert (Document.objects.count(), Chunk.objects.count()) == before
