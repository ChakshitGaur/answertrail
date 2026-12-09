import io
import logging
import threading

from django.conf import settings
from django.db import close_old_connections, connection, transaction
from django.db.models import F, Q
from django.utils import timezone

from docqa.models import Chunk, Document
from docqa.services import ocr
from docqa.services.chunking import chunk_pages
from docqa.services.docx import DocxError, docx_text
from docqa.services.embeddings import embed_passages

log = logging.getLogger(__name__)


class IngestError(ValueError):
    pass


def _decode(data: bytes) -> str:
    """Text files come in several encodings; guessing wrong would silently store garbage."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")  # Windows "ANSI": covers Latin-1 accents and smart quotes


def _paged(pages) -> str:
    """Every page ends with a form feed, which is how page numbers survive into the stored text."""
    return "".join(page.replace("\f", " ") + "\n\f" for page in pages)


def _read_scan(data: bytes) -> str:
    """The text of a PDF that has none to select, if OCR is installed."""
    if not ocr.available():
        raise IngestError(
            "This PDF has no selectable text; it is probably a scan (an image of pages). "
            "Run it through OCR first, or upload a text version."
        )
    try:
        text = _paged(ocr.pdf_pages(data))
    except ocr.OcrError as exc:
        raise IngestError(f"This PDF has no selectable text, and {exc}") from exc
    if not text.strip():
        raise IngestError("This PDF has no selectable text, and none could be read from its pages even with OCR.")
    return text


def extract_text(filename: str, data: bytes) -> str:
    """The text of an uploaded file. It may not be longer than MAX_UPLOAD_BYTES characters.

    A small .docx can unpack into tens of megabytes of text, so the limit is on the text, not only on the file.
    """
    text = _extract(filename, data)
    if len(text) > settings.MAX_UPLOAD_BYTES:
        raise IngestError(
            f"The text in this file is longer than {settings.MAX_UPLOAD_BYTES:,} characters. Split it into smaller files."
        )
    return text


def _extract(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        try:
            reader = PdfReader(io.BytesIO(data))
            text = _paged(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise IngestError(f"Could not read PDF: {exc}") from exc
        return text if text.strip() else _read_scan(data)
    if name.endswith(".docx"):
        try:
            return docx_text(data)
        except DocxError as exc:
            raise IngestError(f"Could not read Word file: {exc}") from exc
    if name.endswith((".txt", ".md")):
        return _decode(data).replace("\f", "\n")  # only PDF pages may be marked with form feeds
    raise IngestError("Unsupported file type; use .pdf, .docx, .txt or .md")


def _clean(value: str) -> str:
    """PostgreSQL text columns cannot hold NUL characters (PDFs and binary-ish files can contain them)."""
    return value.replace(chr(0), "")


Passage = tuple[str, int | None, int | None]  # text, first page, last page (pages only for PDFs)


def _prepare(title: str, text: str) -> tuple[str, list[Passage]]:
    """The cheap checks and the split into passages; raises IngestError for a document that cannot be indexed."""
    title = _clean(title).strip()[:255] or "Untitled"
    pieces = chunk_pages(_clean(text), settings.CHUNK_SIZE, settings.CHUNK_OVERLAP)
    if not pieces or not any(ch.isalnum() for piece, _, _ in pieces for ch in piece):
        raise IngestError("Document contains no extractable text")
    return title, pieces


def _store_chunks(doc: Document, pieces: list[Passage]) -> None:
    """Embed the passages and make them the document's chunks, replacing any it had; then mark it ready.

    The embedding happens first and the swap is one transaction, so a document being re-indexed keeps its old
    passages (and stays searchable) until the new ones are complete.
    """
    vectors = embed_passages([text for text, _, _ in pieces])
    with transaction.atomic():
        doc.chunks.all().delete()
        Chunk.objects.bulk_create(
            Chunk(document=doc, index=i, text=text, page=page, page_end=page_end, embedding=v)
            for i, ((text, page, page_end), v) in enumerate(zip(pieces, vectors))
        )
        Document.objects.filter(pk=doc.pk).update(status="ready", error="")
    doc.status = "ready"


def ingest_document(user, title: str, text: str) -> Document:
    """Index a document inside the caller's request."""
    title, pieces = _prepare(title, text)
    with transaction.atomic():  # a document without its text must never be visible
        doc = Document.objects.create(owner=user, title=title, reindexable=True, text_chars=len(text))
        doc.set_source_text(_clean(text))
    try:
        _store_chunks(doc, pieces)
    except Exception:
        doc.delete()
        raise
    return doc


# ---- the indexing queue -----------------------------------------------------------------------
#
# The queue is the Document table: status "processing" means waiting (claimed_at empty) or being worked on
# (claimed_at inside the lease). A worker claims a document with one conditional UPDATE, so two workers never
# take the same one, and a worker that dies simply lets its claim expire. Nothing is held in memory, so a restart
# loses no work.

_RETRY_DELAY_SECONDS = 60  # after a failure that may be temporary, the document is tried again this much later


def _claimable(now):
    lease_ends_before = now - timezone.timedelta(seconds=settings.INGEST_LEASE_SECONDS)
    return Q(status="processing") & (Q(claimed_at__isnull=True) | Q(claimed_at__lt=lease_ends_before))


def _give_up(doc_id: int, message: str) -> None:
    """Stop retrying. A first indexing that failed leaves nothing to search: "failed". A re-index that failed leaves
    the old passages in place: the document stays "ready", with the reason attached."""
    has_chunks = Chunk.objects.filter(document_id=doc_id).exists()
    Document.objects.filter(pk=doc_id).update(
        status="ready" if has_chunks else "failed", error=message[:255], claimed_at=None
    )


def claim_next(max_chars: int | None = None) -> Document | None:
    """Take the oldest document that is waiting (or whose worker's lease ran out). None if there is none.

    With `max_chars`, only documents whose text is at most that long: the small-document lane.
    """
    now = timezone.now()
    waiting = Document.objects.filter(_claimable(now))
    if max_chars is not None:
        waiting = waiting.filter(text_chars__lte=max_chars)
    for doc in waiting.order_by("processing_since", "id")[:10]:
        if doc.attempts >= settings.INGEST_MAX_ATTEMPTS:  # kept killing its workers, or kept failing
            _give_up(doc.pk, f"Indexing failed after {doc.attempts} attempts.")
            continue
        won = Document.objects.filter(_claimable(now), pk=doc.pk).update(
            claimed_at=now, attempts=F("attempts") + 1
        )
        if won:
            doc.attempts += 1
            return doc
    return None


def _index_claimed(doc: Document) -> None:
    from docqa.services import retrieval

    try:
        full = Document.objects.get(pk=doc.pk)
        _, pieces = _prepare(full.title, full.get_source_text())
        _store_chunks(full, pieces)
        retrieval.prime(full.owner)
    except Document.DoesNotExist:  # deleted while it waited
        return
    except Exception as exc:
        message = f"Indexing failed: {exc}"
        permanent = isinstance(exc, IngestError) or doc.attempts >= settings.INGEST_MAX_ATTEMPTS
        log.exception("indexing document %s failed (attempt %s)", doc.pk, doc.attempts)
        if permanent:
            _give_up(doc.pk, message)
        else:  # try again after a short pause: claim again once the (shortened) lease has run out
            retry_at = timezone.now() - timezone.timedelta(seconds=settings.INGEST_LEASE_SECONDS - _RETRY_DELAY_SECONDS)
            Document.objects.filter(pk=doc.pk).update(claimed_at=retry_at, error=message[:255])


def run_pending(limit: int | None = None, max_chars: int | None = None) -> int:
    """Index waiting documents, one after another, until there are none (or `limit` were done). Returns how many."""
    done = 0
    while limit is None or done < limit:
        doc = claim_next(max_chars)
        if doc is None:
            break
        _index_claimed(doc)
        done += 1
    return done


# Two worker threads per server process (INGEST_EMBEDDED_WORKER). Embedding is CPU-bound, so each lane indexes one
# document at a time. The "small" lane only takes documents of at most INGEST_SMALL_DOC_CHARS characters, so a
# few-page file never waits minutes behind a huge one that the main lane is busy with.
_worker: threading.Thread | None = None  # the main lane: any document
_small_worker: threading.Thread | None = None  # the small-document lane
_worker_lock = threading.Lock()
_wake = threading.Event()
_small_wake = threading.Event()
_stop = threading.Event()


def _worker_loop(max_chars: int | None, wake: threading.Event) -> None:
    try:
        while not _stop.is_set():
            try:
                worked = run_pending(limit=1, max_chars=max_chars)
            except Exception:  # e.g. the database is briefly unavailable: wait and look again
                log.exception("ingest worker error")
                worked = 0
            close_old_connections()
            if not worked:
                wake.wait(settings.INGEST_POLL_SECONDS)
                wake.clear()
    finally:
        connection.close()


def _start(name: str, max_chars: int | None, wake: threading.Event) -> threading.Thread:
    thread = threading.Thread(target=_worker_loop, args=(max_chars, wake), name=name, daemon=True)
    thread.start()
    return thread


def ensure_worker() -> None:
    """Start this process's worker threads if they are enabled and not running. Cheap; safe to call often."""
    global _worker, _small_worker
    if not (settings.INGEST_ASYNC and settings.INGEST_EMBEDDED_WORKER):
        return
    with _worker_lock:
        _stop.clear()
        if _worker is None or not _worker.is_alive():
            _worker = _start("ingest-worker", None, _wake)
        if settings.INGEST_SMALL_WORKER and (_small_worker is None or not _small_worker.is_alive()):
            _small_worker = _start("ingest-worker-small", settings.INGEST_SMALL_DOC_CHARS, _small_wake)


def stop_worker(timeout: float = 10) -> None:
    """Stop this process's worker threads and wait for them (used by tests and clean shutdowns)."""
    global _worker, _small_worker
    with _worker_lock:
        workers, (_worker, _small_worker) = [_worker, _small_worker], (None, None)
    if any(workers):
        _stop.set()
        _wake.set()
        _small_wake.set()
        for worker in workers:
            if worker is not None:
                worker.join(timeout)


def _enqueue(doc_id: int) -> None:
    _wake.set()  # a sleeping worker looks now instead of at its next poll
    _small_wake.set()
    ensure_worker()


def start_ingest(user, title: str, text: str) -> Document:
    """Validate and accept a document; with INGEST_ASYNC it is queued and indexed by a worker.

    Returns at once with status "processing" (the passages appear when it is "ready"), or, with
    INGEST_ASYNC off, after indexing with status "ready".
    """
    if not settings.INGEST_ASYNC:
        return ingest_document(user, title, text)
    title, _ = _prepare(title, text)  # the cheap checks now, so an unindexable document is refused immediately
    # One transaction: the worker must not claim the document before its text is stored (it would fail it for having
    # none), and a failure while storing the text must not leave a document behind.
    with transaction.atomic():
        doc = Document.objects.create(
            owner=user, title=title, status="processing", reindexable=True, processing_since=timezone.now(),
            text_chars=len(text),
        )
        doc.set_source_text(_clean(text))
    _enqueue(doc.pk)
    return doc


def start_reindex(doc: Document) -> Document:
    """Split and embed a document's stored text again with the current settings (chunk size, embedding model)."""
    text = doc.get_source_text() if doc.reindexable else ""
    if not text:
        raise IngestError("This document was added before re-indexing was supported. Upload it again to re-index it.")
    _, pieces = _prepare(doc.title, text)
    if not settings.INGEST_ASYNC:
        _store_chunks(doc, pieces)
        return doc
    Document.objects.filter(pk=doc.pk).update(
        status="processing", error="", processing_since=timezone.now(), claimed_at=None, attempts=0,
        text_chars=len(text),
    )
    doc.status, doc.error = "processing", ""
    _enqueue(doc.pk)
    return doc
