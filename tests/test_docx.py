import io
import zipfile

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework.test import APIClient

from docqa.models import Chunk
from docqa.services import docx as docx_module
from docqa.services.ingest import IngestError, extract_text
from tests.docxs import docx, docx_from_body, paragraph


def test_paragraphs_split_runs_tables_and_tabs():
    body = (
        paragraph("Refunds are ", "accepted within 45 days.")
        + "<w:tbl><w:tr><w:tc>" + paragraph("Plan") + "</w:tc><w:tc>" + paragraph("Price") + "</w:tc></w:tr></w:tbl>"
        + "<w:p><w:r><w:t>Left</w:t><w:tab/><w:t>Right</w:t><w:br/><w:t>Below</w:t></w:r></w:p>"
        + "<w:p/>"
    )
    assert extract_text("Rules.DOCX", docx_from_body(body)).splitlines() == [
        "Refunds are accepted within 45 days.", "Plan", "Price", "Left Right Below",
    ]


def test_deleted_tracked_changes_are_not_indexed():
    body = "<w:p><w:r><w:t>Kept.</w:t></w:r><w:del><w:r><w:delText>Removed secret.</w:delText></w:r></w:del></w:p>"
    assert extract_text("a.docx", docx_from_body(body)) == "Kept."


def zip_without_body() -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("other.txt", "hi")
    return out.getvalue()


@pytest.mark.parametrize("data", [b"", b"plain text, not a zip", b"PK\x03\x04", zip_without_body(), docx("x")[:40]])
def test_broken_files_are_refused(data):
    with pytest.raises(IngestError, match="Could not read Word file"):
        extract_text("a.docx", data)


def test_damaged_xml_is_refused():
    with pytest.raises(IngestError, match="damaged"):
        extract_text("a.docx", docx_from_body("<w:p>"))


def test_entity_declarations_are_refused():
    bomb = docx_from_body(paragraph("&a;"), prolog='<!DOCTYPE d [<!ENTITY a "aaaaaaaaaa">]>')
    with pytest.raises(IngestError, match="not allowed"):
        extract_text("a.docx", bomb)


def test_a_file_that_unpacks_too_large_is_refused(monkeypatch):
    monkeypatch.setattr(docx_module, "_MAX_XML_BYTES", 1000)
    with pytest.raises(IngestError, match="too large"):
        extract_text("a.docx", docx("a" * 5000))


def test_old_doc_files_are_still_unsupported():
    with pytest.raises(IngestError, match="Unsupported"):
        extract_text("a.doc", b"\xd0\xcf\x11\xe0")


@pytest.mark.django_db
def test_upload_a_word_file_and_ask_about_it(django_user_model):
    client = APIClient()
    client.force_authenticate(django_user_model.objects.create_user("ana"))
    data = docx("Parking is free on weekends.", "The refund window is thirty days.")

    upload = client.post("/api/documents/", {"file": SimpleUploadedFile("rules.docx", data)}, format="multipart")
    assert upload.status_code == 201, upload.content
    answer = client.post("/api/ask/", {"question": "refund window thirty days"}, format="json").json()

    assert "thirty days" in answer["sources"][0]["text"] and answer["sources"][0]["page"] is None
    assert Chunk.objects.count() == 1
