import pytest
from rest_framework.test import APIClient

from docqa.models import Exchange
from docqa.services import history
from docqa.services.ingest import ingest_document

pytestmark = pytest.mark.django_db


def make_user(django_user_model, name):
    user = django_user_model.objects.create_user(name)
    client = APIClient()
    client.force_authenticate(user)
    return user, client


def source(doc, **extra):
    return {"n": 1, "document_id": doc.pk, "document_title": doc.title, "chunk_index": 0, "page": 2, "page_end": 2,
            "score": 0.7, "text": "Refunds within 45 days.", **extra}


def exchange(doc=None, **extra):
    return {"question": "refunds?", "answer": "45 days [1].", "mode": "documents", "searched_for": None,
            "sources": [source(doc)] if doc else [], **extra}


def test_saved_exchanges_come_back_oldest_first(django_user_model):
    user, client = make_user(django_user_model, "ana")
    doc = ingest_document(user, "Returns", "Refunds within 45 days.")

    assert client.post("/api/history/", exchange(doc), format="json").status_code == 201
    client.post("/api/history/", exchange(question="second", mode="general", answer="Hello"), format="json")

    items = client.get("/api/history/").json()
    assert [i["question"] for i in items] == ["refunds?", "second"]
    assert items[0]["sources"][0]["page"] == 2 and items[0]["sources"][0]["text"] == "Refunds within 45 days."
    assert items[1]["sources"] == [] and items[1]["searched_for"] == ""


def test_each_user_sees_and_clears_only_their_own(django_user_model):
    _, ana = make_user(django_user_model, "ana")
    _, ben = make_user(django_user_model, "ben")
    ana.post("/api/history/", exchange(), format="json")
    ben.post("/api/history/", exchange(question="ben's"), format="json")

    assert [i["question"] for i in ben.get("/api/history/").json()] == ["ben's"]
    assert ben.delete("/api/history/").status_code == 204
    assert ben.get("/api/history/").json() == []
    assert len(ana.get("/api/history/").json()) == 1


def test_history_needs_sign_in():
    assert APIClient().get("/api/history/").status_code == 401


@pytest.mark.parametrize("bad", [
    {"question": ""},
    {"answer": "x" * 40001},
    {"mode": "nonsense"},
    {"sources": [{"n": 1}]},
    {"sources": "not a list"},
])
def test_bad_input_is_refused(django_user_model, bad):
    _, client = make_user(django_user_model, "ana")
    assert client.post("/api/history/", exchange(**bad), format="json").status_code == 400
    assert not Exchange.objects.exists()


def test_someone_elses_document_cannot_be_attached(django_user_model):
    ana, _ = make_user(django_user_model, "ana")
    _, ben = make_user(django_user_model, "ben")
    doc = ingest_document(ana, "Private", "Secret salary table.")

    ben.post("/api/history/", exchange(doc), format="json")

    saved = Exchange.objects.get().sources[0]
    assert saved["text"] == history.REMOVED_TEXT and saved["document_title"] == history.REMOVED_TITLE


def test_deleting_a_document_removes_its_passages_but_keeps_the_numbering(django_user_model):
    user, client = make_user(django_user_model, "ana")
    gone = ingest_document(user, "Returns", "Refunds within 45 days.")
    kept = ingest_document(user, "Shipping", "Free over 75 dollars.")
    client.post("/api/history/", exchange(sources=[source(gone), source(kept, n=2, text="Free over 75 dollars.")]),
                format="json")

    assert client.delete(f"/api/documents/{gone.pk}/").status_code == 204

    first, second = client.get("/api/history/").json()[0]["sources"]
    assert (first["n"], first["text"], first["page"]) == (1, history.REMOVED_TEXT, None)
    assert (second["n"], second["text"]) == (2, "Free over 75 dollars.")


def test_only_the_newest_are_kept(django_user_model, monkeypatch):
    user, client = make_user(django_user_model, "ana")
    monkeypatch.setattr(Exchange, "KEEP_PER_USER", 3)
    for i in range(5):
        client.post("/api/history/", exchange(question=f"q{i}"), format="json")

    assert list(Exchange.objects.values_list("question", flat=True)) == ["q2", "q3", "q4"]
