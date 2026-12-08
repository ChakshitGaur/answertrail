"""Statistics of questions that reach the model: recorded for streams and plain answers, summarised per user."""

import pytest
from rest_framework.test import APIClient

from docqa.models import AnswerMetric
from docqa.services import metrics
from docqa.services.ingest import ingest_document

pytestmark = pytest.mark.django_db


@pytest.fixture
def ana(django_user_model):
    user = django_user_model.objects.create_user("ana")
    ingest_document(user, "Returns", "Refunds are accepted within 45 days of delivery.")
    client = APIClient()
    client.force_authenticate(user)
    return user, client


def stream(client, question="refunds accepted days", **extra):
    response = client.post("/api/ask/stream/", {"question": question, **extra}, format="json")
    return b"".join(response.streaming_content).decode()


def test_a_streamed_answer_is_recorded_with_the_model_that_wrote_it(ana, llm_settings):
    _, client = ana
    assert "event: done" in stream(client)

    row = AnswerMetric.objects.get()
    assert (row.ok, row.error, row.mode, row.model) == (True, "", "documents", "good")
    assert row.input_tokens > 10 and row.output_tokens > 0
    assert 0 <= row.first_word_ms <= row.total_ms


def test_after_failover_the_model_that_answered_is_recorded(ana, llm_settings, settings):
    settings.LLM_MODEL, settings.LLM_FALLBACK_MODELS = "busy", "good"
    _, client = ana
    assert "event: done" in stream(client)
    assert AnswerMetric.objects.get().model == "good"


def test_a_plain_answer_is_recorded_too(ana, llm_settings):
    _, client = ana
    assert client.post("/api/ask/", {"question": "refunds accepted days"}, format="json").status_code == 200

    row = AnswerMetric.objects.get()
    assert row.ok and row.model == "good" and row.first_word_ms is None and row.output_tokens > 0


def test_a_failed_model_call_is_recorded_as_a_failure(ana, llm_settings, settings):
    settings.LLM_MODEL = "denied"
    _, client = ana
    assert "event: error" in stream(client)
    assert client.post("/api/ask/", {"question": "refunds"}, format="json").status_code == 502

    assert list(AnswerMetric.objects.values_list("ok", "error")) == [(False, "model"), (False, "model")]


def test_a_reader_who_leaves_early_is_recorded_as_stopped(ana, llm_settings):
    _, client = ana
    response = client.post("/api/ask/stream/", {"question": "refunds accepted days"}, format="json")
    events = iter(response.streaming_content)
    next(events)  # the sources
    next(events)  # the first words
    response._iterator.close()  # what closing the connection does to the generator (without closing the database)

    assert list(AnswerMetric.objects.values_list("ok", "error")) == [(False, "stopped")]


def test_answers_that_never_reach_a_model_are_not_counted(ana):
    _, client = ana  # no model configured
    stream(client)
    client.post("/api/ask/", {"question": "refunds"}, format="json")
    assert not AnswerMetric.objects.exists()


def test_a_broken_statistics_write_never_breaks_the_answer(ana, llm_settings, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("database is full")

    monkeypatch.setattr(AnswerMetric.objects, "create", fail)
    _, client = ana
    assert "event: done" in stream(client)


def add(user, **extra):
    fields = {"mode": "documents", "model": "m", "total_ms": 1000, "first_word_ms": 500, "search_ms": 10,
              "input_tokens": 1000, "output_tokens": 100, **extra}
    metrics.record(user, **fields)


def test_summary_percentiles_failures_models_and_cost(ana, settings, django_user_model):
    user, client = ana
    for total in range(1, 21):
        add(user, total_ms=total * 100)
    add(user, ok=False, error="model", first_word_ms=None)
    add(user, ok=False, error="stopped")
    add(django_user_model.objects.create_user("ben"), total_ms=999999)

    data = client.get("/api/stats/").json()
    assert (data["questions"], data["answered"], data["failed"], data["stopped"]) == (22, 20, 1, 1)
    assert data["total_ms"] == {"median": 1000, "p95": 1900}
    assert data["errors"] == {"model": 1}
    assert data["models"] == [{"model": "m", "answers": 20, "median_total_ms": 1000}]
    assert data["input_tokens"] == 22000 and data["cost"] is None and data["cost_per_100"] is None

    settings.PRICE_INPUT_PER_MTOK, settings.PRICE_OUTPUT_PER_MTOK = 1.0, 10.0
    data = client.get("/api/stats/").json()
    assert data["cost"] == pytest.approx(0.044)  # 22,000 in at 1.0 plus 2,200 out at 10.0 per million
    assert data["cost_per_100"] == pytest.approx(0.2)


def test_empty_summary_and_sign_in(ana):
    _, client = ana
    data = client.get("/api/stats/").json()
    assert data["questions"] == 0 and data["total_ms"] == {"median": None, "p95": None}
    assert APIClient().get("/api/stats/").status_code == 401


def test_only_the_newest_are_kept(ana, monkeypatch):
    user, _ = ana
    monkeypatch.setattr(AnswerMetric, "KEEP_PER_USER", 3)
    for total in range(6):
        add(user, total_ms=total)
    assert list(AnswerMetric.objects.order_by("id").values_list("total_ms", flat=True)) == [3, 4, 5]
