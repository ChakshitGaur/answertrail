import pytest

from docqa.services import rerank, retrieval, routing
from docqa.services.ingest import ingest_document
from tests.neural import require_neural_model

pytestmark = pytest.mark.django_db


@pytest.fixture
def corpus(django_user_model):
    user = django_user_model.objects.create_user("ana")
    for title, text in [("A", "alpha beta gamma."), ("B", "alpha beta delta."), ("C", "alpha epsilon zeta.")]:
        ingest_document(user, title, text)
    return user


def titles(hits):
    return [h.chunk.document.title for h in hits]


@pytest.fixture
def prefer_c(monkeypatch):
    """A stand-in model that likes the passage about epsilon best."""
    monkeypatch.setattr(rerank, "enabled", lambda: True)
    seen = []

    def scores(question, passages):
        seen.append(len(passages))
        return [1.0 if "epsilon" in p else 0.0 for p in passages]

    monkeypatch.setattr(rerank, "scores", scores)
    return seen


@pytest.mark.parametrize("hybrid", [True, False])
def test_the_reranker_chooses_among_more_candidates_than_asked_for(corpus, prefer_c, hybrid):
    result = retrieval.search_ex(corpus, "alpha beta gamma", top_k=1, hybrid=hybrid)
    assert titles(result.hits) == ["C"]
    assert prefer_c == [3]  # all three were candidates, though only one was asked for


def test_scores_and_relevance_stay_cosine_similarity(corpus, prefer_c, monkeypatch):
    reranked = retrieval.search_ex(corpus, "alpha beta gamma", top_k=3)
    monkeypatch.setattr(rerank, "enabled", lambda: False)
    plain = retrieval.search_ex(corpus, "alpha beta gamma", top_k=3)

    assert reranked.best_similarity == plain.best_similarity
    assert {h.chunk.id: h.score for h in reranked.hits} == {h.chunk.id: h.score for h in plain.hits}
    assert titles(plain.hits)[0] == "A" and titles(reranked.hits)[0] == "C"


def test_a_failing_model_leaves_the_search_order(corpus, monkeypatch):
    plain = titles(retrieval.search(corpus, "alpha beta gamma", top_k=2))
    monkeypatch.setattr(rerank, "enabled", lambda: True)
    monkeypatch.setattr(rerank, "_failed_until", 0.0)
    calls = []

    def broken():
        calls.append(1)
        raise OSError("model download failed")

    monkeypatch.setattr(rerank, "_model", broken)

    assert titles(retrieval.search(corpus, "alpha beta gamma", top_k=2)) == plain
    assert titles(retrieval.search(corpus, "alpha beta gamma", top_k=2)) == plain
    assert calls == [1]  # not retried on every question


def test_only_with_the_neural_embedder_and_when_switched_on(settings):
    settings.RERANK, settings.EMBEDDING_BACKEND = True, "hash"
    assert not rerank.enabled()
    settings.EMBEDDING_BACKEND = "fastembed"
    assert rerank.enabled()
    settings.RERANK = False
    assert not rerank.enabled()


def test_real_models_find_the_passage_the_embedding_search_missed(settings, django_user_model):
    import json
    from pathlib import Path

    require_neural_model()
    data = json.loads((Path(__file__).resolve().parent.parent / "eval" / "dataset.json").read_text(encoding="utf-8"))
    settings.EMBEDDING_BACKEND, settings.RERANK = "fastembed", True
    user = django_user_model.objects.create_user("neural")
    for doc in data["documents"]:
        ingest_document(user, doc["title"], doc["text"])

    plan = routing.plan_answer(user, "What is the cutoff for same-day dispatch?", "documents", [], 4, None)

    assert any("before 2 pm Eastern" in s["text"] for s in plan.sources)
