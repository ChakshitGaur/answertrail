import io

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework.test import APIClient

from docqa.services import ocr
from docqa.services.ingest import IngestError, extract_text
from tests.pdfs import blank_pdf, text_pdf

SCANNED_MESSAGE = "no selectable text"


def scan_pdf(*pages: list[str]) -> bytes:
    """A PDF whose pages are pictures of text, like a scan."""
    from PIL import Image, ImageDraw, ImageFont

    images = []
    for lines in pages:
        image = Image.new("RGB", (1240, 600), "white")
        draw = ImageDraw.Draw(image)
        for i, line in enumerate(lines):
            draw.text((60, 60 + i * 90), line, fill="black", font=ImageFont.load_default(size=40))
        images.append(image)
    out = io.BytesIO()
    images[0].save(out, "PDF", save_all=True, append_images=images[1:], resolution=150)
    return out.getvalue()


@pytest.fixture
def fake_ocr(monkeypatch):
    """Stand in for the OCR engine, so these tests run everywhere."""
    calls = []
    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "pdf_pages", lambda data: calls.append(1) or ["", "Read from the picture."])
    return calls


def test_a_pdf_without_text_is_read_by_ocr_and_keeps_page_numbers(fake_ocr):
    text = extract_text("scan.pdf", blank_pdf())
    assert text.split("\f")[1].strip() == "Read from the picture."
    assert fake_ocr == [1]


def test_a_pdf_with_text_never_goes_through_ocr(fake_ocr):
    assert "Hello PDF world" in extract_text("a.pdf", text_pdf())
    assert fake_ocr == []


def test_without_ocr_a_scan_is_refused_as_before(monkeypatch):
    monkeypatch.setattr(ocr, "available", lambda: False)
    with pytest.raises(IngestError, match=SCANNED_MESSAGE):
        extract_text("scan.pdf", blank_pdf())


def test_nothing_readable_even_with_ocr(monkeypatch):
    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "pdf_pages", lambda data: ["", ""])
    with pytest.raises(IngestError, match="even with OCR"):
        extract_text("scan.pdf", blank_pdf())


def test_an_ocr_failure_is_reported_as_a_normal_upload_error(monkeypatch):
    def fail(data):
        raise ocr.OcrError("at most 10 can be read")

    monkeypatch.setattr(ocr, "available", lambda: True)
    monkeypatch.setattr(ocr, "pdf_pages", fail)
    with pytest.raises(IngestError, match="at most 10"):
        extract_text("scan.pdf", blank_pdf())


def test_the_switch_turns_it_off(settings):
    settings.OCR = False
    assert not ocr.available()


# ---- with the real engine (skipped where requirements-ocr.txt is not installed) ----------------


@pytest.fixture
def real_ocr(settings):
    pytest.importorskip("rapidocr")
    pytest.importorskip("pypdfium2")
    settings.OCR = True


def test_real_engine_reads_a_two_page_scan(real_ocr):
    data = scan_pdf(["Returns are accepted within 45 days."], ["Orders before 2 pm leave the same day."])
    first, second = extract_text("scan.pdf", data).split("\f")[:2]
    assert "45 days" in first and "same day" in second


def test_real_engine_refuses_too_many_pages(real_ocr, settings):
    settings.OCR_MAX_PAGES = 1
    with pytest.raises(IngestError, match="2 pages"):
        extract_text("scan.pdf", scan_pdf(["one"], ["two"]))


@pytest.mark.django_db
def test_upload_a_scan_and_ask_about_it(real_ocr, django_user_model):
    client = APIClient()
    client.force_authenticate(django_user_model.objects.create_user("ana"))
    data = scan_pdf(["Parking is free on weekends."], ["The refund window is thirty days."])

    upload = client.post("/api/documents/", {"file": SimpleUploadedFile("scan.pdf", data)}, format="multipart")
    assert upload.status_code == 201, upload.content
    source = client.post("/api/ask/", {"question": "refund window thirty days"}, format="json").json()["sources"][0]

    assert "thirty days" in source["text"] and source["page"] <= 2 <= source["page_end"]
