import os
from pathlib import Path
from urllib.parse import unquote, urlparse

from config.env import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")  # optional local settings and keys; see .env.example

_DEV_SECRET_KEY = "dev-insecure-key-change-me"
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", _DEV_SECRET_KEY)
DEBUG = os.environ.get("DJANGO_DEBUG", "1") == "1"  # README: set 0 in production
if "DJANGO_DEBUG" not in os.environ:  # the local-development default; deployments must set DJANGO_DEBUG=0
    import logging
    logging.getLogger("django.security").warning(
        "DJANGO_DEBUG is not set, so DEBUG is ON (fine for local use). Set DJANGO_DEBUG=0 and DJANGO_SECRET_KEY in production.")
# With DEBUG on, any host is accepted (local use); with DEBUG off, list yours in DJANGO_ALLOWED_HOSTS.
ALLOWED_HOSTS = [
    h.strip()
    for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "*" if DEBUG else "localhost,127.0.0.1").split(",")
    if h.strip()
]

if not DEBUG and SECRET_KEY == _DEV_SECRET_KEY:
    from django.core.exceptions import ImproperlyConfigured

    raise ImproperlyConfigured("Set DJANGO_SECRET_KEY when DJANGO_DEBUG=0.")

# Set DJANGO_SECURE=1 when serving over HTTPS (directly or behind a proxy that sets X-Forwarded-Proto).
if os.environ.get("DJANGO_SECURE") == "1":
    SECURE_SSL_REDIRECT = True
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_HSTS_SECONDS = 3600  # raise once you are sure HTTPS works everywhere

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "rest_framework",
    "rest_framework.authtoken",
    "docqa",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",  # serves the UI's static files with DEBUG off
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ]
        },
    }
]

WSGI_APPLICATION = "config.wsgi.application"

def _database_from_env():
    """DATABASE_URL=postgres://user:pass@host:5432/name selects PostgreSQL (pgvector)."""
    url = os.environ.get("DATABASE_URL")
    if not url:
        return {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": os.environ.get("DATABASE_PATH", BASE_DIR / "db.sqlite3"),
            # The indexing worker writes in the background while requests write too. SQLite allows one writer, so
            # without these a request that arrives mid-indexing fails at once with "database is locked":
            # WAL lets readers carry on during a write, IMMEDIATE takes the write lock when a transaction starts
            # (instead of failing when it tries to upgrade later), and the timeout is how long a writer waits.
            "OPTIONS": {
                "timeout": 30,
                "transaction_mode": "IMMEDIATE",
                "init_command": "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;",
            },
        }
    parsed = urlparse(url)
    return {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": parsed.path.lstrip("/"),
        "USER": unquote(parsed.username or ""),
        "PASSWORD": unquote(parsed.password or ""),
        "HOST": parsed.hostname or "",
        "PORT": parsed.port or "",
    }


DATABASES = {"default": _database_from_env()}

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
try:  # WhiteNoise warns on every start if this directory is missing (it is only filled by collectstatic)
    STATIC_ROOT.mkdir(exist_ok=True)
except OSError:
    pass
STORAGES = {
    "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
    "staticfiles": {"BACKEND": "whitenoise.storage.CompressedStaticFilesStorage"},
}
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [
        "docqa.authentication.ExpiringTokenAuthentication",
        "rest_framework.authentication.SessionAuthentication",
    ],
    "DEFAULT_PERMISSION_CLASSES": ["rest_framework.permissions.IsAuthenticated"],
    "DEFAULT_THROTTLE_CLASSES": ["rest_framework.throttling.UserRateThrottle"],
    "DEFAULT_THROTTLE_RATES": {"user": "120/min", "auth": "20/min", "ask": os.environ.get("ASK_RATE", "30/min")},
}

# Timing of every model call ("model X answered: first word 1.7s") and of failures; DOCQA_LOG_LEVEL=WARNING hides the former
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"plain": {"format": "%(asctime)s %(name)s: %(message)s", "datefmt": "%H:%M:%S"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "plain"}},
    "loggers": {
        "docqa": {"handlers": ["console"], "level": os.environ.get("DOCQA_LOG_LEVEL", "INFO"), "propagate": False}
    },
}

# --- RAG settings ---
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANSWER_MODEL = os.environ.get("ANSWER_MODEL", "claude-sonnet-5-5")
# Free/local alternative: any OpenAI-compatible server (Ollama, Groq, Gemini, OpenRouter...)
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "")
LLM_FALLBACK_MODELS = os.environ.get("LLM_FALLBACK_MODELS", "")  # comma separated, tried in order
# Hedged requests: if the model has not produced a first word after this many seconds, the next model is started
# alongside it and whichever answers first is used (the other is dropped). 0 turns it off. It can use one extra
# request per slow answer, which matters on a small free quota.
LLM_HEDGE_SECONDS = float(os.environ.get("LLM_HEDGE_SECONDS", "6"))
# "Thinking" models (Gemini 3.x) reason before the first word; "minimal" cut the wait from ~3-4 s to ~1.3 s
# in measurements. Sent as reasoning_effort; a model that rejects it is retried without it. Empty = provider
# default. The first applies to answers from documents and question rewriting, the second to general answers.
LLM_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "")
LLM_REASONING_EFFORT_GENERAL = os.environ.get("LLM_REASONING_EFFORT_GENERAL", "")
# Load the neural embedding model when the server starts instead of on the first question (saves 10-20 s)
WARMUP_EMBEDDINGS = os.environ.get("WARMUP_EMBEDDINGS", "0") == "1"
# "hash" = offline lexical baseline; "fastembed" = neural model (pip install -r requirements-ml.txt)
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "hash")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", "384"))  # bge-small-en-v1.5 is 384-d
# Passages given to the neural model at once. Memory grows with the batch: indexing 256 passages in one batch peaked
# near 1.2 GB, in batches of 16 near 330 MB, which fits a 512 MB server.
EMBEDDING_BATCH_SIZE = max(1, int(os.environ.get("EMBEDDING_BATCH_SIZE", "16")))
HYBRID_SEARCH = os.environ.get("HYBRID_SEARCH", "1") == "1"  # vectors + BM25 keywords, fused
# A cross-encoder re-orders the best candidates (neural embedder only). On the evaluation sets it moved the answering
# passage to first place far more often (0.915 -> 0.979 and 0.793 -> 0.897), for 0.15-0.25 s per question on a laptop
# and about 140 MB more memory. Set RERANK=0 on a server with little memory.
RERANK = os.environ.get("RERANK", "1") == "1"
RERANK_MODEL = os.environ.get("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", "10"))  # 20 scored the same and took twice as long
# Up to this many extra passages per question: the chunks next to a hit that best match the question, so a
# section cut across two chunks is not answered from half of it. 0 turns it off.
# A hit scoring below this fraction of the best hit's similarity is dropped from the passages and citations
# (a 0.01 "source" next to a 0.49 one is noise). The best hit is always kept. 0 turns it off.
MIN_SOURCE_RATIO = float(os.environ.get("MIN_SOURCE_RATIO", "0.5"))
NEIGHBOUR_PASSAGES = int(os.environ.get("NEIGHBOUR_PASSAGES", "2"))
# PostgreSQL: exact per-user vector search by default. "1" lets the planner use the approximate HNSW index instead,
# which only pays off for very large collections and can return too few rows behind the owner filter.
PGVECTOR_USE_INDEX = os.environ.get("PGVECTOR_USE_INDEX", "0") == "1"
# Best-passage similarity needed to answer from the documents; empty = calibrated default per embedder
RELEVANCE_THRESHOLD = float(os.environ["RELEVANCE_THRESHOLD"]) if os.environ.get("RELEVANCE_THRESHOLD") else None
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))  # characters
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "100"))
# Scanned PDFs are read with OCR when requirements-ocr.txt is installed; "0" turns it off
OCR = os.environ.get("OCR", "1") == "1"
OCR_MAX_PAGES = int(os.environ.get("OCR_MAX_PAGES", "10"))  # about a second a page, inside the upload request
# "0" closes public sign-up: the Register tab disappears and the API refuses (create accounts with `manage.py create_user`)
ALLOW_REGISTRATION = os.environ.get("ALLOW_REGISTRATION", "1") == "1"
TOKEN_TTL_DAYS = int(os.environ.get("TOKEN_TTL_DAYS", "30"))  # 0 = tokens never expire
MAX_DOCUMENTS_PER_USER = int(os.environ.get("MAX_DOCUMENTS_PER_USER", "100"))  # 0 = unlimited
# Uploads are queued and indexed by a worker, so a big file does not hold the request (and a server worker) for
# minutes: the upload returns at once with status "processing". The queue lives in the database, so it survives
# restarts and works with several server processes. 0 = index inside the request instead.
INGEST_ASYNC = os.environ.get("INGEST_ASYNC", "1") == "1"
# "1": each server process runs a worker thread itself. "0": run `manage.py run_ingest_worker` as its own process.
INGEST_EMBEDDED_WORKER = os.environ.get("INGEST_EMBEDDED_WORKER", "1") == "1"
# A worker owns a document for this long; if it dies, another one takes the document over afterwards. Keep it above
# the time your biggest allowed file takes to index.
# A second worker thread takes only documents of at most this many characters (about 15 pages), so small uploads
# do not wait behind a huge one. "0" runs a single worker.
INGEST_SMALL_DOC_CHARS = int(os.environ.get("INGEST_SMALL_DOC_CHARS", "50000"))
INGEST_SMALL_WORKER = os.environ.get("INGEST_SMALL_WORKER", "1") == "1"
INGEST_LEASE_SECONDS = int(os.environ.get("INGEST_LEASE_SECONDS", "900"))
INGEST_MAX_ATTEMPTS = int(os.environ.get("INGEST_MAX_ATTEMPTS", "3"))  # then the document is marked failed
INGEST_POLL_SECONDS = int(os.environ.get("INGEST_POLL_SECONDS", "5"))  # how often an idle worker looks for work
# Each question that reaches the language model costs money on a paid key. A user can send at most this many
# per UTC day (0 = no limit); questions answered without the model (not found, passages only) do not count.
# Prices of your model per million tokens, in your currency, so the statistics screen can estimate cost. 0 = not shown.
PRICE_INPUT_PER_MTOK = float(os.environ.get("PRICE_INPUT_PER_MTOK", "0"))
PRICE_OUTPUT_PER_MTOK = float(os.environ.get("PRICE_OUTPUT_PER_MTOK", "0"))
DAILY_MODEL_QUESTIONS = int(os.environ.get("DAILY_MODEL_QUESTIONS", "300"))
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
