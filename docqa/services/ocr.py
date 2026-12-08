"""Text from scanned PDFs: pages are drawn as images and read with RapidOCR.

Optional (requirements-ocr.txt). It is slow next to ordinary extraction (about a second a page on a laptop) and
needs several hundred MB while it works, so it only runs for a PDF with no text at all, one file at a time, and up
to OCR_MAX_PAGES pages.
"""

import importlib.util
import threading
from functools import lru_cache

from django.conf import settings

_DPI = 150
_MAX_PIXELS = 12_000_000  # a page can claim to be metres wide; never draw more than this
_lock = threading.Lock()  # one file at a time, so memory use does not multiply


class OcrError(ValueError):
    pass


def available() -> bool:
    return settings.OCR and all(importlib.util.find_spec(name) for name in ("rapidocr", "pypdfium2"))


@lru_cache(maxsize=1)
def _engine():
    from rapidocr import RapidOCR

    return RapidOCR(params={"Global.log_level": "error"})


def pdf_pages(data: bytes) -> list[str]:
    """The text read from each page, in order (an empty string for a page with nothing readable)."""
    import numpy as np
    import pypdfium2 as pdfium

    with _lock:
        try:
            pdf = pdfium.PdfDocument(data)
            try:
                if len(pdf) > settings.OCR_MAX_PAGES:
                    raise OcrError(
                        f"this scanned PDF has {len(pdf)} pages; at most {settings.OCR_MAX_PAGES} can be read. "
                        "Split it into smaller files."
                    )
                engine = _engine()
                pages = []
                for page in pdf:
                    width, height = page.get_size()  # in points, 72 per inch
                    scale = min(_DPI / 72, (_MAX_PIXELS / max(width * height, 1)) ** 0.5)
                    image = np.asarray(page.render(scale=scale).to_pil().convert("RGB"))
                    pages.append("\n".join(engine(image).txts or ()))
                return pages
            finally:
                pdf.close()
        except OcrError:
            raise
        except Exception as exc:
            raise OcrError(f"reading the scanned pages failed: {exc}") from exc
