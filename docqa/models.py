import json

from django.conf import settings
from django.db import models


class EmbeddingField(models.Field):
    """A vector: `vector(N)` on PostgreSQL (pgvector), JSON text elsewhere (SQLite)."""

    def db_type(self, connection):
        if connection.vendor == "postgresql":
            return f"vector({settings.EMBEDDING_DIM})"
        return "text"

    def get_prep_value(self, value):
        if value is None:
            return None
        # '[0.1,0.2]' is valid pgvector input and valid JSON
        return json.dumps([float(x) for x in value])

    def from_db_value(self, value, expression, connection):
        if value is None:
            return None
        return json.loads(value) if isinstance(value, str) else list(value)


class Document(models.Model):
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="documents"
    )
    title = models.CharField(max_length=255)
    # "processing": being split and embedded in the background; searchable only once "ready"
    status = models.CharField(max_length=12, default="ready")
    error = models.CharField(max_length=255, blank=True, default="")
    # the uploaded text is kept (see DocumentText) so the document can be re-indexed without re-uploading;
    # documents added before this existed have none and cannot be re-indexed
    reindexable = models.BooleanField(default=False)
    processing_since = models.DateTimeField(null=True, blank=True)  # when indexing (or re-indexing) was queued
    # the indexing queue is these rows: status "processing" is "waiting", or "being worked on" while claimed_at is
    # fresh. A worker that dies leaves its claim to expire (INGEST_LEASE_SECONDS) and another picks the document up.
    claimed_at = models.DateTimeField(null=True, blank=True)
    attempts = models.PositiveSmallIntegerField(default=0)
    text_chars = models.PositiveIntegerField(default=0)  # length of the stored text: decides which worker lane takes it
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.title

    def get_source_text(self) -> str:
        return DocumentText.objects.filter(document=self).values_list("text", flat=True).first() or ""

    def set_source_text(self, text: str) -> None:
        DocumentText.objects.update_or_create(document=self, defaults={"text": text})


class DocumentText(models.Model):
    """The text of a document as uploaded, for re-indexing.

    It is a table of its own on purpose. It can be megabytes, and a query that joins chunks to their document
    (every search does) would otherwise read it once per chunk: a 4.5 MB file with 12,000 passages made one search
    read about 55 GB. Here nothing loads it unless asked for by name.
    """

    document = models.OneToOneField(Document, on_delete=models.CASCADE, related_name="stored_text")
    text = models.TextField()


class Chunk(models.Model):
    document = models.ForeignKey(
        Document, on_delete=models.CASCADE, related_name="chunks"
    )
    index = models.PositiveIntegerField()
    text = models.TextField()
    # first and last PDF page the passage comes from; empty for other files and for documents added before this
    page = models.PositiveIntegerField(null=True, blank=True)
    page_end = models.PositiveIntegerField(null=True, blank=True)
    embedding = EmbeddingField()

    class Meta:
        ordering = ["document_id", "index"]
        constraints = [
            models.UniqueConstraint(
                fields=["document", "index"], name="unique_chunk_index_per_document"
            )
        ]


class DailyUsage(models.Model):
    """How many questions a user sent to the language model on one day (UTC); see DAILY_MODEL_QUESTIONS."""

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="daily_usage")
    day = models.DateField()
    questions = models.PositiveIntegerField(default=0)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["user", "day"], name="unique_usage_per_user_day")]


class Exchange(models.Model):
    """One question and its answer, saved so the chat is still there after a reload."""

    KEEP_PER_USER = 100  # of the unrated and of the rated each; older ones are removed

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="exchanges")
    question = models.TextField()
    answer = models.TextField()
    mode = models.CharField(max_length=12)  # "documents", "general" or "not_found"
    searched_for = models.CharField(max_length=500, blank=True, default="")
    sources = models.JSONField(default=list)  # the passages as they were shown
    rating = models.SmallIntegerField(default=0)  # 1 thumbs up, -1 thumbs down, 0 not rated
    in_chat = models.BooleanField(default=True)  # False once "New chat" has cleared a rated answer from the screen
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["id"]


class AnswerMetric(models.Model):
    """Timing and size of one question that reached the language model; see services/metrics.py."""

    KEEP_PER_USER = 500

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="answer_metrics")
    created_at = models.DateTimeField(auto_now_add=True)
    mode = models.CharField(max_length=12)
    model = models.CharField(max_length=100, blank=True, default="")  # the one that wrote the answer
    ok = models.BooleanField(default=True)
    error = models.CharField(max_length=40, blank=True, default="")  # "model", "unexpected" or "stopped"
    search_ms = models.PositiveIntegerField(default=0)
    first_word_ms = models.PositiveIntegerField(null=True, blank=True)  # from the request arriving
    total_ms = models.PositiveIntegerField(default=0)
    input_tokens = models.PositiveIntegerField(default=0)  # estimated
    output_tokens = models.PositiveIntegerField(default=0)  # estimated
