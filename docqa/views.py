import json
import logging
import time

from django.conf import settings
from django.contrib.auth import get_user_model
from django.db.models import Count
from django.http import StreamingHttpResponse
from django.views.generic import TemplateView
from rest_framework import mixins, status, viewsets
from rest_framework.authtoken.models import Token
from rest_framework.authtoken.views import ObtainAuthToken
from rest_framework.decorators import action
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.throttling import AnonRateThrottle, ScopedRateThrottle, UserRateThrottle
from rest_framework.views import APIView

from docqa.authentication import token_expired
from docqa.models import Document, Exchange
from docqa.serializers import (
    AskSerializer,
    DocumentRenameSerializer,
    DocumentSerializer,
    DocumentUploadSerializer,
    ExchangeSerializer,
    RatingSerializer,
    RegisterSerializer,
)
from docqa.services import history, ingest, llm, metrics, retrieval, routing, usage
from docqa.services.ingest import IngestError, extract_text, start_ingest, start_reindex


class HomeView(TemplateView):
    """The chat page. It hides the Register tab when public sign-up is closed."""

    template_name = "docqa/index.html"

    def get_context_data(self, **kwargs):
        return {**super().get_context_data(**kwargs), "registration_open": settings.ALLOW_REGISTRATION}


class AuthRateThrottle(AnonRateThrottle):
    """Per-IP limit on register/login, much stricter than the general limit, to slow password guessing."""

    scope = "auth"


class LoginView(ObtainAuthToken):
    """Signs in and returns the user's token. An expired token is swapped for a fresh one first;
    DRF's default would hand back the old token, so the first request after sign-in failed with 401."""

    throttle_classes = [AuthRateThrottle]

    def post(self, request, *args, **kwargs):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        user = serializer.validated_data["user"]
        token, _ = Token.objects.get_or_create(user=user)
        if token_expired(token):
            token.delete()
            token = Token.objects.create(user=user)
        return Response({"token": token.key})


class RegisterView(APIView):
    permission_classes = [AllowAny]
    authentication_classes = []
    throttle_classes = [AuthRateThrottle]

    def post(self, request):
        if not settings.ALLOW_REGISTRATION:
            return Response(
                {"detail": "Sign-up is closed on this server. Ask its owner for an account."},
                status=status.HTTP_403_FORBIDDEN,
            )
        ser = RegisterSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        user = get_user_model().objects.create_user(**ser.validated_data)
        token, _ = Token.objects.get_or_create(user=user)
        return Response({"token": token.key}, status=status.HTTP_201_CREATED)


class LogoutView(APIView):
    """Revokes the token used for this request."""

    def post(self, request):
        if request.auth is not None and hasattr(request.auth, "delete"):
            request.auth.delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class DocumentViewSet(
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    mixins.DestroyModelMixin,
    viewsets.GenericViewSet,
):
    serializer_class = DocumentSerializer
    parser_classes = [MultiPartParser, FormParser, JSONParser]

    def get_queryset(self):
        # explicit order: Meta.ordering is ignored once a query is grouped by an annotation
        return (
            Document.objects.filter(owner=self.request.user)
            .annotate(chunk_total=Count("chunks"))
            .order_by("-created_at", "-id")
        )

    def perform_destroy(self, instance):
        history.forget_document(instance)  # saved chats must not keep the text of a deleted file
        instance.delete()

    def list(self, request, *args, **kwargs):
        ingest.ensure_worker()  # after a restart, this is what picks up documents that were still waiting
        return super().list(request, *args, **kwargs)

    def partial_update(self, request, *args, **kwargs):
        """PATCH {title}: rename a document (the only field that can change)."""
        doc = self.get_object()
        ser = DocumentRenameSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        doc.title = ser.validated_data["title"].replace(chr(0), "").strip()[:255] or doc.title
        doc.save(update_fields=["title"])
        return Response(DocumentSerializer(doc).data)

    @action(detail=True, methods=["post"])
    def reindex(self, request, pk=None):
        """Split and embed the stored text again with the current settings, without uploading it again."""
        doc = self.get_object()
        if doc.status == "processing":
            return Response({"detail": "This document is already being indexed."}, status=status.HTTP_409_CONFLICT)
        try:
            doc = start_reindex(doc)
        except IngestError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        code = status.HTTP_202_ACCEPTED if doc.status == "processing" else status.HTTP_200_OK
        return Response(DocumentSerializer(doc).data, status=code)

    def create(self, request):
        limit = settings.MAX_DOCUMENTS_PER_USER
        if limit and Document.objects.filter(owner=request.user).count() >= limit:
            return Response(
                {"detail": f"Document limit reached ({limit}). Delete some documents first."},
                status=status.HTTP_400_BAD_REQUEST,
            )
        ser = DocumentUploadSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        upload = ser.validated_data.get("file")
        try:
            if upload:
                if upload.size > settings.MAX_UPLOAD_BYTES:
                    return Response(
                        {"detail": "File too large."},
                        status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    )
                text = extract_text(upload.name, upload.read())
                title = ser.validated_data.get("title") or upload.name
            else:
                text = ser.validated_data["text"].replace("\f", "\n")  # pasted text has no pages
                title = ser.validated_data["title"]
            doc = start_ingest(request.user, title, text)
        except IngestError as exc:
            return Response({"detail": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        if doc.status == "processing":  # indexing continues in the background; the client polls the list
            return Response(DocumentSerializer(doc).data, status=status.HTTP_202_ACCEPTED)
        retrieval.prime(request.user)  # so the first question after an upload is as fast as the rest
        return Response(DocumentSerializer(doc).data, status=status.HTTP_201_CREATED)


class HistoryView(APIView):
    """The saved chat: GET it, POST a finished exchange, DELETE to start a new one."""

    def get(self, request):
        newest = Exchange.objects.filter(user=request.user, in_chat=True).order_by("-id")[: history.SHOWN]
        return Response(ExchangeSerializer(reversed(list(newest)), many=True).data)

    def post(self, request):
        ser = ExchangeSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        exchange = history.save(request.user, ser.validated_data)
        return Response(ExchangeSerializer(exchange).data, status=status.HTTP_201_CREATED)

    def delete(self, request):
        history.start_new_chat(request.user)
        return Response(status=status.HTTP_204_NO_CONTENT)


class RatingView(APIView):
    """PATCH {rating: 1 | -1 | 0} on one of your own saved answers."""

    def patch(self, request, pk):
        ser = RatingSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        mine = Exchange.objects.filter(user=request.user, pk=pk)
        if not mine.update(rating=ser.validated_data["rating"]):
            return Response({"detail": "Not found."}, status=status.HTTP_404_NOT_FOUND)
        return Response(ExchangeSerializer(mine.get()).data)


class StatsView(APIView):
    """Speed, failures and estimated tokens of your own recent questions."""

    def get(self, request):
        return Response(metrics.summary(request.user))


class _Measure:
    """Collects the numbers of one question that goes to the model, and stores them once."""

    def __init__(self, request, data, plan, started):
        self.user, self.data, self.started = request.user, data, started
        self.mode = plan.mode
        self.search_ms = plan.timings.get("search_ms", 0)
        self.first_word_ms = None
        self.input_tokens = 0
        self.output = []
        self.note: dict = {}
        self.saved = False

    def asking(self, passages, can_decline):
        self.input_tokens += metrics.prompt_tokens(
            self.data["question"], passages, self.data["history"], bool(can_decline and passages)
        )
        llm.answered_by.set(self.note)

    def wrote(self, text):
        if self.first_word_ms is None:
            self.first_word_ms = round((time.perf_counter() - self.started) * 1000)
        self.output.append(text)

    def declined(self):
        self.mode = "general"
        self.note.clear()  # the model that writes the general answer is the one to report

    def save(self, error=""):
        if self.saved:
            return
        self.saved = True
        llm.answered_by.set(None)
        metrics.record(
            self.user, mode=self.mode, model=self.note.get("model", "")[:100], ok=not error, error=error,
            search_ms=self.search_ms, first_word_ms=self.first_word_ms,
            total_ms=round((time.perf_counter() - self.started) * 1000), input_tokens=self.input_tokens,
            output_tokens=metrics.estimate_tokens("".join(self.output)),
        )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _plan(request, data):
    """Validate the document scope and decide how the question is answered (None = unknown document)."""
    doc_id = data.get("document_id")
    if doc_id is not None and not Document.objects.filter(pk=doc_id, owner=request.user).exists():
        return None
    return routing.plan_answer(
        request.user, data["question"], data["mode"], data["history"], data["top_k"], doc_id
    )


def _uses_model(plan) -> bool:
    return not plan.message and llm.is_configured()


def _limit_reached(request, plan):
    """A 429 response if this question would call the model and today's allowance is spent, else None."""
    if _uses_model(plan) and not usage.try_spend(request.user):
        detail = usage.LIMIT_MESSAGE.format(limit=settings.DAILY_MODEL_QUESTIONS)
        return Response({"detail": detail}, status=status.HTTP_429_TOO_MANY_REQUESTS)
    return None


def _meta(plan) -> dict:
    """What the UI needs to label an answer: where it comes from, and what was actually searched."""
    return {
        "mode": plan.mode,
        "searched_for": plan.searched_for,
        "best_similarity": None if plan.best_similarity is None else round(plan.best_similarity, 4),
        "timings": plan.timings,
        "overview": plan.overview,
    }


class AskStreamView(APIView):
    """Server-sent events: `sources` (with the answer mode), then `token` pieces, then `done`/`error`."""

    throttle_classes = [UserRateThrottle, ScopedRateThrottle]
    throttle_scope = "ask"  # each question can cost model calls, so it has its own, lower limit

    def post(self, request):
        started = time.perf_counter()
        ser = AskSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        data = ser.validated_data
        plan = _plan(request, data)  # evaluated now: the generator below only writes its statistics at the end
        if plan is None:
            return Response({"detail": "Document not found."}, status=status.HTTP_404_NOT_FOUND)
        limited = _limit_reached(request, plan)
        if limited:
            return limited

        measure = _Measure(request, data, plan, started) if _uses_model(plan) else None

        def events():
            try:
                yield from answer_events()
            finally:
                if measure:  # still unsaved only if the reader went away mid-answer
                    measure.save("stopped")

        def answer_events():
            yield _sse("sources", {"sources": plan.sources, **_meta(plan)})
            if plan.message:
                yield _sse("token", {"t": plan.message})
                yield _sse("done", {})
                return
            passages = plan.passages
            for _attempt in (1, 2):
                try:
                    if measure:
                        measure.asking(passages, plan.can_decline)
                    for piece in llm.stream_answer(data["question"], passages, data["history"], plan.can_decline):
                        if measure:
                            measure.wrote(piece)
                        yield _sse("token", {"t": piece})
                except llm.NotInDocuments:
                    # the passages looked relevant but did not answer it: tell the UI, then answer generally
                    passages = None
                    if measure:
                        measure.declined()
                    yield _sse("mode", {"mode": "general", "sources": []})
                    continue
                except llm.LLMError as exc:
                    if measure:
                        measure.save("model")
                    yield _sse("error", {"detail": f"The language model request failed: {exc}"})
                    return
                except Exception:  # never leave the UI waiting on a stream that just stops
                    logging.getLogger("docqa").exception("unexpected error while streaming an answer")
                    if measure:
                        measure.save("unexpected")
                    yield _sse("error", {"detail": "Something went wrong while answering. Please try again."})
                    return
                break
            if measure:
                measure.save()
            yield _sse("done", {})

        response = StreamingHttpResponse(events(), content_type="text/event-stream")
        response["Cache-Control"] = "no-cache"
        response["X-Accel-Buffering"] = "no"  # tell nginx not to buffer the stream
        return response


class AskView(APIView):
    throttle_classes = [UserRateThrottle, ScopedRateThrottle]
    throttle_scope = "ask"  # each question can cost model calls, so it has its own, lower limit

    def post(self, request):
        started = time.perf_counter()
        ser = AskSerializer(data=request.data)
        ser.is_valid(raise_exception=True)
        data = ser.validated_data
        plan = _plan(request, data)
        if plan is None:
            return Response({"detail": "Document not found."}, status=status.HTTP_404_NOT_FOUND)
        limited = _limit_reached(request, plan)
        if limited:
            return limited
        mode, sources = plan.mode, plan.sources
        measure = _Measure(request, data, plan, started) if _uses_model(plan) else None
        try:
            if plan.message:
                text = plan.message
            else:
                try:
                    if measure:
                        measure.asking(plan.passages, plan.can_decline)
                    text = llm.answer(data["question"], plan.passages, data["history"], plan.can_decline)
                except llm.NotInDocuments:  # relevant-looking passages that don't answer it: go general
                    mode, sources = "general", []
                    if measure:
                        measure.declined()
                        measure.asking(None, False)
                    text = llm.answer(data["question"], None, data["history"])
                if measure:
                    measure.wrote(text)
                    measure.first_word_ms = None  # the whole answer arrives at once
                    measure.save()
        except llm.LLMError as exc:
            if measure:
                measure.save("model")
            return Response(
                {"detail": f"The language model request failed: {exc}"},
                status=status.HTTP_502_BAD_GATEWAY,
            )
        return Response({"answer": text, **_meta(plan), "mode": mode, "sources": sources})
