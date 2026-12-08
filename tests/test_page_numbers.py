"""PDF passages remember which page they came from, all the way to the cited source."""

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework.test import APIClient

from docqa.models import Chunk
from docqa.services.chunking import chunk_pages, chunk_spans, chunk_text
from docqa.services.ingest import extract_text, ingest_document
from tests.pdfs import paged_pdf


def paged(*pages: str) -> str:
    return "".join(page + "\n\f" for page in pages)


def test_spans_point_at_the_chunk_in_the_normalised_text():
    text = "One two.  Three\nfour five. " * 40 + "x" * 700 + " The end."
    normalised = " ".join(text.split())
    for size, overlap in ((60, 20), (200, 0), (500, 100)):
        spans = chunk_spans(text, size, overlap)
        assert [chunk for chunk, _, _ in spans] == chunk_text(text, size, overlap)
        for chunk, start, end in spans:
            assert normalised[start:end] == chunk


def test_chunks_are_unchanged_by_page_marks():
    pages = ["Alpha is first. " * 20, "Beta is second. " * 20]
    assert [c for c, _, _ in chunk_pages(paged(*pages), 120, 30)] == chunk_text("\n".join(pages), 120, 30)


def test_each_chunk_gets_its_pages_and_a_chunk_may_cross_two():
    result = chunk_pages(paged("Alpha one. Alpha two.", "Beta one. Beta two."), size=25, overlap=0)
    assert result == [
        ("Alpha one. Alpha two.", 1, 1),
        ("Beta one. Beta two.", 2, 2),
    ]
    assert chunk_pages(paged("Alpha.", "Beta."), size=100, overlap=0) == [("Alpha. Beta.", 1, 2)]


def test_blank_pages_still_count():
    result = chunk_pages(paged("", "Second page.", "", "", "Fifth page."), size=15, overlap=0)
    assert result == [("Second page.", 2, 2), ("Fifth page.", 5, 5)]


def test_repeated_text_is_given_the_right_page():
    """The same sentence on every page must not all be reported as page 1."""
    # (the last page differs: the chunker drops a final passage identical to the one before it)
    result = chunk_pages(paged(*["The same line."] * 5, "The last line."), size=14, overlap=0)
    assert [(page, end) for _, page, end in result] == [(n, n) for n in range(1, 7)]


def test_text_without_page_marks_has_no_pages():
    assert chunk_pages("Just some text.", 100, 0) == [("Just some text.", None, None)]


def test_a_form_feed_in_a_text_file_is_not_a_page():
    assert "\f" not in extract_text("a.txt", b"one\ftwo")


@pytest.mark.django_db
def test_upload_a_pdf_and_the_source_names_the_page(django_user_model):
    user = django_user_model.objects.create_user("pat", password="x-long-password-1")
    client = APIClient()
    client.force_authenticate(user)
    data = paged_pdf(["Parking is free on weekends.", "", "The refund window is thirty days."])

    upload = client.post("/api/documents/", {"file": SimpleUploadedFile("rules.pdf", data)}, format="multipart")
    assert upload.status_code == 201, upload.content
    answer = client.post("/api/ask/", {"question": "refund window thirty days"}, format="json").json()

    top = answer["sources"][0]
    assert top["page"] <= 3 <= top["page_end"]


@pytest.mark.django_db
def test_pages_survive_a_re_index(django_user_model, settings):
    from docqa.services.ingest import start_reindex

    user = django_user_model.objects.create_user("sam")
    doc = ingest_document(user, "d", paged("First page text.", "Second page text."))
    settings.CHUNK_SIZE, settings.CHUNK_OVERLAP = 20, 0

    start_reindex(doc)

    assert list(Chunk.objects.filter(document=doc).values_list("page", "page_end")) == [(1, 1), (2, 2)]


@pytest.mark.django_db
def test_pasted_text_gets_no_pages(django_user_model):
    user = django_user_model.objects.create_user("kim", password="x-long-password-1")
    client = APIClient()
    client.force_authenticate(user)

    client.post("/api/documents/", {"title": "t", "text": "alpha\fbeta"}, format="json")

    assert list(Chunk.objects.values_list("page", "page_end")) == [(None, None)]
