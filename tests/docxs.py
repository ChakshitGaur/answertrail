"""Tiny .docx builders for tests (no extra dependencies)."""

import io
import zipfile

NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def docx_from_body(body: str, prolog: str = "") -> bytes:
    """A .docx whose document.xml has this inside <w:body>."""
    xml = f'<?xml version="1.0" encoding="UTF-8"?>{prolog}<w:document {NS}><w:body>{body}</w:body></w:document>'
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml.encode("utf-8"))
    return out.getvalue()


def paragraph(*runs: str) -> str:
    return "<w:p>" + "".join(f"<w:r><w:t xml:space=\"preserve\">{text}</w:t></w:r>" for text in runs) + "</w:p>"


def docx(*paragraphs: str) -> bytes:
    return docx_from_body("".join(paragraph(p) for p in paragraphs))
