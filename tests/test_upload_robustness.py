"""Things found by trying to break the running app: a failed upload left a ghost document, and SQLite refused writes."""

import pytest

from docqa.models import Document
from docqa.services import ingest

pytestmark = pytest.mark.django_db


@pytest.fixture
def background(settings):
    settings.INGEST_ASYNC = True
    settings.INGEST_EMBEDDED_WORKER = False  # nothing indexes behind the test's back


@pytest.mark.parametrize("is_async", [True, False])
def test_a_failure_while_storing_the_text_leaves_no_document(django_user_model, settings, monkeypatch, is_async):
    """The row used to be created first; if saving its text then failed (e.g. SQLite was busy) the user got an
    error and a document that later failed with "no extractable text"."""
    settings.INGEST_ASYNC, settings.INGEST_EMBEDDED_WORKER = is_async, False
    user = django_user_model.objects.create_user("ana")

    def fail(self, text):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(Document, "set_source_text", fail)

    with pytest.raises(RuntimeError):
        ingest.start_ingest(user, "t", "Some real text to index.")

    assert not Document.objects.exists()


def test_a_queued_document_always_has_its_text(django_user_model, background):
    user = django_user_model.objects.create_user("ana")

    doc = ingest.start_ingest(user, "t", "Refunds are accepted within 45 days.")

    assert doc.status == "processing" and doc.get_source_text() == "Refunds are accepted within 45 days."
    assert ingest.run_pending() == 1
    doc.refresh_from_db()
    assert doc.status == "ready" and doc.chunks.count() == 1


def test_sqlite_waits_for_a_busy_database_instead_of_failing(monkeypatch):
    from config import settings as project_settings

    monkeypatch.delenv("DATABASE_URL", raising=False)
    options = project_settings._database_from_env()["OPTIONS"]

    assert options["timeout"] >= 20
    assert options["transaction_mode"] == "IMMEDIATE"
    assert "journal_mode=WAL" in options["init_command"]
