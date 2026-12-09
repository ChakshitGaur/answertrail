"""Small uploads must not wait behind a huge one: a second worker lane takes only small documents."""

import threading
import time

import pytest
from django.core.management import call_command
from django.utils import timezone

from docqa.models import Document
from docqa.services import ingest


def queue(user, title, chars, *, claimed=False):
    doc = Document.objects.create(owner=user, title=title, status="processing", reindexable=True,
                                  processing_since=timezone.now(), text_chars=chars,
                                  claimed_at=timezone.now() if claimed else None)
    doc.set_source_text(("Refunds are accepted within 45 days. " * (chars // 38 + 1))[:chars])
    return doc


@pytest.fixture
def ana(django_user_model):
    return django_user_model.objects.create_user("ana")


@pytest.mark.django_db
def test_the_small_lane_skips_big_documents_and_takes_small_ones(ana):
    big = queue(ana, "big", 200_000)
    small = queue(ana, "small", 500)

    taken = ingest.claim_next(max_chars=50_000)

    assert taken.pk == small.pk
    assert ingest.claim_next(max_chars=50_000) is None  # only the big one is left, and it is not for this lane
    assert ingest.claim_next().pk == big.pk  # the main lane takes anything


@pytest.mark.django_db
def test_the_main_lane_still_goes_oldest_first(ana):
    first = queue(ana, "first", 100_000)
    queue(ana, "second", 10)
    assert ingest.claim_next().pk == first.pk


@pytest.mark.django_db
def test_run_pending_and_the_command_can_be_limited_to_small_documents(ana, settings):
    settings.INGEST_SMALL_DOC_CHARS = 1000
    big, small = queue(ana, "big", 5000), queue(ana, "small", 400)

    call_command("run_ingest_worker", "--once", "--small-only")

    assert Document.objects.get(pk=small.pk).status == "ready"
    assert Document.objects.get(pk=big.pk).status == "processing"


@pytest.mark.django_db(transaction=True)
def test_a_small_upload_finishes_while_a_huge_one_is_still_being_indexed(django_user_model, settings, monkeypatch):
    settings.INGEST_ASYNC, settings.INGEST_EMBEDDED_WORKER, settings.INGEST_SMALL_WORKER = True, True, True
    settings.INGEST_SMALL_DOC_CHARS, settings.INGEST_POLL_SECONDS = 1000, 1
    user = django_user_model.objects.create_user("ana")
    release, started = threading.Event(), threading.Event()
    real = ingest._store_chunks

    def slow_for_big(doc, pieces):
        if doc.text_chars > 1000:
            started.set()
            assert release.wait(30), "the test never released the big document"
        return real(doc, pieces)

    monkeypatch.setattr(ingest, "_store_chunks", slow_for_big)

    big = ingest.start_ingest(user, "big", "Big document sentence about shipping. " * 100)
    assert started.wait(10), "the main worker never started the big document"
    small = ingest.start_ingest(user, "small", "A short note about refunds within 45 days.")

    deadline = time.time() + 10
    while Document.objects.get(pk=small.pk).status != "ready" and time.time() < deadline:
        time.sleep(0.05)
    assert Document.objects.get(pk=small.pk).status == "ready"
    assert Document.objects.get(pk=big.pk).status == "processing"  # still being worked on

    release.set()
    deadline = time.time() + 20
    while Document.objects.get(pk=big.pk).status != "ready" and time.time() < deadline:
        time.sleep(0.05)
    assert Document.objects.get(pk=big.pk).status == "ready"


@pytest.mark.django_db(transaction=True)
def test_the_small_lane_can_be_switched_off_and_both_lanes_stop_cleanly(settings):
    settings.INGEST_ASYNC, settings.INGEST_EMBEDDED_WORKER = True, True

    settings.INGEST_SMALL_WORKER = False
    ingest.ensure_worker()
    assert ingest._worker.is_alive() and ingest._small_worker is None
    ingest.stop_worker()

    settings.INGEST_SMALL_WORKER = True
    ingest.ensure_worker()
    lanes = [ingest._worker, ingest._small_worker]
    assert all(t is not None and t.is_alive() for t in lanes)
    ingest.stop_worker()
    assert not any(t.is_alive() for t in lanes) and ingest._worker is None and ingest._small_worker is None


@pytest.mark.django_db
def test_uploads_and_re_indexing_record_the_text_length(ana, settings):
    settings.INGEST_ASYNC, settings.INGEST_EMBEDDED_WORKER = True, False
    doc = ingest.start_ingest(ana, "t", "Twelve chars" * 10)
    assert doc.text_chars == 120

    Document.objects.filter(pk=doc.pk).update(text_chars=0, status="ready")  # as if added before this existed
    ingest.start_reindex(Document.objects.get(pk=doc.pk))
    assert Document.objects.get(pk=doc.pk).text_chars == 120

    settings.INGEST_ASYNC = False
    inline = ingest.start_ingest(ana, "inline", "Short one.")
    assert inline.text_chars == 10
