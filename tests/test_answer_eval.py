import json
from io import StringIO
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.core.management import CommandError, call_command

from docqa.models import Document
from docqa.services import llm
from docqa.services.answer_eval import cites_evidence, is_refusal, mentions, score, states_expected, summarise

ROOT = Path(__file__).resolve().parent.parent


def test_numbers_match_whole_words_only():
    assert not mentions("within 45 days", "5 days")
    assert mentions("Within **5 business days**.", "5 business days")
    assert mentions("over 1,000 dollars", "1000 dollars")
    assert mentions("It costs $18.", "$18")


def test_every_group_of_expected_facts_is_needed():
    expected = [["18 dollars", "$18"], ["2 business days"]]
    assert states_expected("$18, arriving in 2 business days", expected)
    assert not states_expected("It costs $18.", expected)


@pytest.mark.parametrize("reply", [
    "NOT_IN_DOCUMENTS",
    "I don’t know.",
    "The context does not mention gift wrapping.",
    "There is no information about a student discount.",
    "That isn't something I can find: I couldn't find it.",
    "A phone number is not provided in the passages.",
])
def test_refusals_are_recognised(reply):
    assert is_refusal(reply)


def test_a_normal_answer_is_not_a_refusal():
    assert not is_refusal("Alcohol is not reimbursable [1].")
    assert not is_refusal("SMS codes are not allowed [2].")


def test_citation_must_point_at_the_passage_with_the_fact():
    passages = ["Shipping is free.", "Returns are accepted within 45 days of delivery."]
    assert cites_evidence("45 days [2].", passages, "within 45 days of delivery")
    assert cites_evidence("45 days [1, 2].", passages, "within 45 days of delivery")
    assert not cites_evidence("45 days [1].", passages, "within 45 days of delivery")
    assert not cites_evidence("45 days [7].", passages, "within 45 days of delivery")
    assert not cites_evidence("45 days.", passages, "within 45 days of delivery")


def test_scoring_answerable_and_unanswerable_cases():
    case = {"q": "?", "expected": [["45 days"]], "evidence": "within 45 days"}
    good = score(case, "You have 45 days [1].", ["within 45 days"])
    assert good == {"answerable": True, "refused": False, "correct": True, "cited": True}
    assert score(case, None, [])["refused"] and not score(case, None, [])["correct"]
    # stating the fact and noting something else is missing is still an answer
    mixed = score(case, "45 days [1]. Gift cards are not mentioned in the text.", ["within 45 days"])
    assert mixed["correct"] and not mixed["refused"]

    missing = {"q": "?", "expected": []}
    assert score(missing, "NOT_IN_DOCUMENTS", ["x"]) == {"answerable": False, "refused": True}
    assert score(missing, "It costs $3 [1].", ["x"]) == {"answerable": False, "refused": False}


def test_summary_leaves_failed_calls_out():
    records = [
        {"answerable": True, "refused": False, "correct": True, "cited": False, "supported": True},
        {"answerable": False, "refused": True},
        {"error": "quota", "q": "?"},
    ]
    assert summarise(records) == {
        "correct": (1, 1), "cited": (0, 1), "wrongly_refused": (0, 1),
        "refused_unanswerable": (1, 1), "supported": (1, 1), "errors": 1,
    }


def test_the_shipped_cases_are_consistent_with_their_documents():
    data = json.loads((ROOT / "eval" / "answers.json").read_text(encoding="utf-8"))
    documents = json.loads((ROOT / "eval" / data["documents_from"]).read_text(encoding="utf-8"))["documents"]
    text = " ".join(" ".join(d["text"].lower().split()) for d in documents)
    assert len({c["q"] for c in data["cases"]}) == len(data["cases"])
    for case in data["cases"]:
        if case["expected"]:
            assert case["evidence"] in text, case["q"]
            assert states_expected(text, case["expected"]), case["q"]


@pytest.fixture
def small_set(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({
        "documents": [{"title": "Returns", "text": "Items may be returned within 45 days of delivery."}],
        "cases": [
            {"q": "return window days", "expected": [["45 days"]], "evidence": "within 45 days"},
            {"q": "gift wrapping price", "expected": []},
        ],
    }), encoding="utf-8")
    return path


@pytest.mark.django_db
def test_command_scores_replies_saves_them_and_leaves_no_data(settings, monkeypatch, small_set, tmp_path):
    settings.LLM_BASE_URL, settings.LLM_MODEL = "http://127.0.0.1:1/v1", "fake"

    def fake_answer(question, passages, history, allow_decline):
        if "gift" in question:
            raise llm.NotInDocuments
        return "You have 45 days [1]."

    monkeypatch.setattr(llm, "answer", fake_answer)
    monkeypatch.setattr(llm, "is_supported", lambda answer, passages: True)
    out, saved = StringIO(), tmp_path / "replies.json"

    call_command("eval_answers", dataset=str(small_set), delay=0, judge=True, out=str(saved), stdout=out)

    report = out.getvalue()
    assert "answered correctly: 1/1 (100%)" in report
    assert "unanswerable questions refused: 1/1" in report
    assert "judged fully supported: 1/1" in report
    assert "model calls=3" in report
    assert len(json.loads(saved.read_text(encoding="utf-8"))) == 2
    assert not Document.objects.exists() and not get_user_model().objects.exists()

    # a second run finds everything done and makes no calls
    again = StringIO()
    call_command("eval_answers", dataset=str(small_set), delay=0, out=str(saved), stdout=again)
    assert "model calls=0" in again.getvalue()


@pytest.mark.django_db
def test_saved_replies_are_rescored_without_new_calls(settings, monkeypatch, small_set, tmp_path):
    settings.LLM_BASE_URL, settings.LLM_MODEL = "http://127.0.0.1:1/v1", "fake"
    monkeypatch.setattr(llm, "answer", lambda *a: "You have forty-five days [1].")
    saved = tmp_path / "replies.json"
    first = StringIO()
    call_command("eval_answers", dataset=str(small_set), delay=0, out=str(saved), stdout=first)
    assert "answered correctly: 0/1" in first.getvalue()

    data = json.loads(small_set.read_text(encoding="utf-8"))
    data["cases"][0]["expected"] = [["45 days", "forty-five days"]]  # the check was too strict
    small_set.write_text(json.dumps(data), encoding="utf-8")
    second = StringIO()
    call_command("eval_answers", dataset=str(small_set), delay=0, out=str(saved), stdout=second)

    assert "answered correctly: 1/1" in second.getvalue() and "model calls=0" in second.getvalue()


@pytest.mark.django_db
def test_command_stops_when_the_model_keeps_failing(settings, monkeypatch, tmp_path):
    settings.LLM_BASE_URL, settings.LLM_MODEL = "http://127.0.0.1:1/v1", "fake"
    path = tmp_path / "many.json"
    path.write_text(json.dumps({
        "documents": [{"title": "t", "text": "alpha beta gamma."}],
        "cases": [{"q": f"alpha beta {i}", "expected": []} for i in range(8)],
    }), encoding="utf-8")

    def broken(*args):
        raise llm.LLMError("quota used up")

    monkeypatch.setattr(llm, "answer", broken)
    out, err = StringIO(), StringIO()

    call_command("eval_answers", dataset=str(path), delay=0, stdout=out, stderr=err)

    assert "model calls=3" in out.getvalue() and "failed (not scored): 3" in out.getvalue()
    assert "Stopped after 3 failures" in err.getvalue()


def test_command_needs_a_model():
    with pytest.raises(CommandError, match="No language model"):
        call_command("eval_answers")
