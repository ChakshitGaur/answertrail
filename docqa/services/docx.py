"""Text from Word (.docx) files, with the standard library only.

A .docx file is a zip archive whose body is word/document.xml. Paragraphs (including those in table cells) become
lines. Headers, footers, footnotes and comments are not read, and Word files have no fixed pages, so passages from
them carry no page numbers.
"""

import io
import zipfile
from xml.etree import ElementTree

_BODY = "word/document.xml"
_MAX_XML_BYTES = 30 * 1024 * 1024  # a small upload can unpack to gigabytes; real documents stay far below this
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class DocxError(ValueError):
    pass


def docx_text(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive, archive.open(_BODY) as body:
            xml = body.read(_MAX_XML_BYTES + 1)  # reads no more than this, whatever the zip header claims
    except (zipfile.BadZipFile, KeyError, RuntimeError, NotImplementedError, OSError, EOFError) as exc:
        # not a zip, no document body, password protected, an unknown compression method, or cut off
        raise DocxError("this is not a readable .docx file (old .doc files and protected files are not supported)") from exc
    if len(xml) > _MAX_XML_BYTES:
        raise DocxError("the document is too large once unpacked")
    if b"<!DOCTYPE" in xml or b"<!ENTITY" in xml:  # Word never writes these; they are how XML bombs are built
        raise DocxError("the document contains XML declarations that are not allowed")
    try:
        root = ElementTree.fromstring(xml)
    except (ElementTree.ParseError, ValueError, LookupError) as exc:
        raise DocxError("the document's contents are damaged") from exc

    lines = []
    for paragraph in root.iter(f"{_W}p"):
        pieces = []
        for node in paragraph.iter():
            if node.tag == f"{_W}t":  # deleted text from tracked changes uses a different tag, so it is skipped
                pieces.append(node.text or "")
            elif node.tag in (f"{_W}tab", f"{_W}br", f"{_W}cr"):
                pieces.append(" ")
        lines.append("".join(pieces))
    return "\n".join(line for line in lines if line.strip())
