"""Second-stage ranking with a cross-encoder.

The embedding search compares the question and a passage as two separate vectors. A cross-encoder reads them
together, which is slower but much better at putting the passage that actually answers first. So search picks a few
candidates cheaply and this orders them. It runs only with the neural embedder, and RERANK=0 turns it off (it needs
about 140 MB more memory).
"""

import logging
import threading
import time
from functools import lru_cache

from django.conf import settings

log = logging.getLogger(__name__)

_RETRY_SECONDS = 300  # after a failure (offline, no disk space) searches stay in their old order this long
_lock = threading.Lock()
_failed_until = 0.0


def enabled() -> bool:
    return settings.RERANK and settings.EMBEDDING_BACKEND == "fastembed"


@lru_cache(maxsize=1)
def _load_model():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=settings.RERANK_MODEL)


def _model():
    with _lock:  # one load only, even if the warm-up thread and the first question arrive together
        return _load_model()


def scores(question: str, passages: list[str]) -> list[float] | None:
    """How well each passage answers the question, higher is better; None if the model cannot be used.

    A broken re-ranker must never break search, so failures are logged and the caller keeps its own order.
    """
    global _failed_until
    if time.monotonic() < _failed_until:
        return None
    try:
        return [float(s) for s in _model().rerank(question, passages, batch_size=settings.EMBEDDING_BATCH_SIZE)]
    except Exception:
        _failed_until = time.monotonic() + _RETRY_SECONDS
        log.exception("re-ranking failed; keeping the search order for %s s", _RETRY_SECONDS)
        return None


def warm_up() -> None:
    if enabled():
        scores("warm up", ["warm up"])
