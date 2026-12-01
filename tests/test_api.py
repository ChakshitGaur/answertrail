import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from rest_framework.test import APIClient

pytestmark = pytest.mark.django_db

PASSWORD = "a-Strong-pass-98"


def make_client(username="alice"):
    client = APIClient()
    resp = client.post(
        "/api/auth/register/", {"username": username, "password": PASSWORD}, format="json"
    )
    assert resp.status_code == 201
    client.credentials(HTTP_AUTHORIZATION=f"Token {resp.data['token']}")
    return client


def upload_text(client, title, text):
    return client.post("/api/documents/", {"title": title, "text": text}, format="json")


def test_requires_auth():
    assert APIClient().get("/api/documents/").status_code == 401


def test_register_rejects_weak_password():
    resp = APIClient().post(
        "/api/auth/register/", {"username": "bob", "password": "123"}, format="json"
    )
    assert resp.status_code == 400


def test_upload_text_and_list():
    client = make_client()
    resp = upload_text(client, "Policy", "Refunds are accepted within 30 days. " * 40)
    assert resp.status_code == 201
    assert resp.data["chunk_count"] >= 1
    assert len(client.get("/api/documents/").data) == 1


def test_upload_file_txt():
    client = make_client()
    f = SimpleUploadedFile("notes.txt", b"Django is a Python web framework.")
    resp = client.post("/api/documents/", {"file": f}, format="multipart")
    assert resp.status_code == 201
    assert resp.data["title"] == "notes.txt"


def test_rejects_unsupported_file_and_empty_text():
    client = make_client()
    f = SimpleUploadedFile("evil.exe", b"MZ")
    assert client.post("/api/documents/", {"file": f}, format="multipart").status_code == 400
    assert upload_text(client, "Empty", "   ").status_code == 400


def test_ask_returns_relevant_source_with_fallback_answer(settings):
    settings.ANTHROPIC_API_KEY = ""
    client = make_client()
    upload_text(client, "Refunds", "Refunds are accepted within 30 days of purchase.")
    upload_text(client, "Plants", "Photosynthesis occurs in the chloroplasts of leaves.")
    resp = client.post("/api/ask/", {"question": "What is the refund window?"}, format="json")
    assert resp.status_code == 200
    assert resp.data["sources"][0]["document_title"] == "Refunds"
    assert "30 days" in resp.data["answer"]


def test_ask_returns_502_when_llm_backend_is_down(settings):
    import socket

    with socket.socket() as s:  # a port with nothing listening on it
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    settings.LLM_BASE_URL, settings.LLM_MODEL = f"http://127.0.0.1:{port}/v1", "m"
    client = make_client()
    upload_text(client, "Refunds", "Refunds are accepted within 30 days of purchase.")
    resp = client.post("/api/ask/", {"question": "refund window?"}, format="json")
    assert resp.status_code == 502
    assert "language model" in resp.data["detail"]


def test_ask_with_no_documents():
    resp = make_client().post("/api/ask/", {"question": "anything?"}, format="json")
    assert resp.status_code == 200
    assert resp.data["sources"] == []


def test_users_cannot_see_or_search_each_others_documents():
    alice, bob = make_client("alice"), make_client("bob")
    doc = upload_text(alice, "Secret", "The launch code is swordfish.").data

    assert bob.get(f"/api/documents/{doc['id']}/").status_code == 404
    assert bob.delete(f"/api/documents/{doc['id']}/").status_code == 404
    assert bob.post("/api/ask/", {"question": "launch code swordfish"}, format="json").data[
        "sources"
    ] == []
    assert (
        bob.post(
            "/api/ask/", {"question": "x", "document_id": doc["id"]}, format="json"
        ).status_code
        == 404
    )


def test_delete_removes_chunks():
    client = make_client()
    doc = upload_text(client, "Temp", "Some text to delete.").data
    assert client.delete(f"/api/documents/{doc['id']}/").status_code == 204
    resp = client.post("/api/ask/", {"question": "text delete"}, format="json")
    assert resp.data["sources"] == []


def test_usernames_are_unique_ignoring_case(db):
    from rest_framework.test import APIClient

    c = APIClient()
    assert c.post("/api/auth/register/", {"username": "Alice", "password": "pw12345678x"}).status_code == 201
    assert c.post("/api/auth/register/", {"username": "alice", "password": "pw12345678x"}).status_code == 400


def test_login_is_rate_limited_per_ip(db):
    from rest_framework.test import APIClient

    c = APIClient()
    codes = [c.post("/api/auth/token/", {"username": "x", "password": "y"}).status_code for _ in range(25)]
    assert codes[0] == 400 and codes[-1] == 429


def _token_client(db, username="tok"):
    from django.contrib.auth import get_user_model
    from rest_framework.authtoken.models import Token
    from rest_framework.test import APIClient

    user = get_user_model().objects.create_user(username, password="pw12345678x")
    token = Token.objects.create(user=user)
    c = APIClient()
    c.credentials(HTTP_AUTHORIZATION=f"Token {token.key}")
    return c, token


def test_expired_token_is_rejected(db):
    from django.utils import timezone

    c, token = _token_client(db)
    assert c.get("/api/documents/").status_code == 200
    type(token).objects.filter(pk=token.pk).update(created=timezone.now() - timezone.timedelta(days=31))
    assert c.get("/api/documents/").status_code == 401


def test_login_replaces_an_expired_token(db):
    from django.utils import timezone
    from rest_framework.test import APIClient

    _, old = _token_client(db, "relogin")
    type(old).objects.filter(pk=old.pk).update(created=timezone.now() - timezone.timedelta(days=31))

    c = APIClient()
    r = c.post("/api/auth/token/", {"username": "relogin", "password": "pw12345678x"}, format="json")
    assert r.status_code == 200
    new_key = r.json()["token"]
    assert new_key != old.key
    c.credentials(HTTP_AUTHORIZATION=f"Token {new_key}")
    assert c.get("/api/documents/").status_code == 200  # first request after sign-in works


def test_login_keeps_a_valid_token(db):
    from rest_framework.test import APIClient

    _, token = _token_client(db, "keep")
    r = APIClient().post("/api/auth/token/", {"username": "keep", "password": "pw12345678x"}, format="json")
    assert r.status_code == 200 and r.json()["token"] == token.key


def test_login_rejects_a_wrong_password(db):
    from rest_framework.test import APIClient

    _token_client(db, "wrongpw")
    r = APIClient().post("/api/auth/token/", {"username": "wrongpw", "password": "nope"}, format="json")
    assert r.status_code == 400 and "token" not in r.json()


def test_logout_revokes_the_token(db):
    c, _ = _token_client(db)
    assert c.post("/api/auth/logout/").status_code == 204
    assert c.get("/api/documents/").status_code == 401


def test_document_limit_per_user(db, settings):
    settings.MAX_DOCUMENTS_PER_USER = 1
    c, _ = _token_client(db)
    body = {"title": "a", "text": "Some text to store. More text here."}
    assert c.post("/api/documents/", body, format="json").status_code == 201
    assert c.post("/api/documents/", body, format="json").status_code == 400


def test_document_list_is_newest_first(db):
    c, _ = _token_client(db, "order")
    for t in ("first", "second", "third"):
        c.post("/api/documents/", {"title": t, "text": f"The {t} document has some words."}, format="json")
    assert [d["title"] for d in c.get("/api/documents/").json()] == ["third", "second", "first"]


def test_password_must_not_match_username_or_be_huge(db):
    from rest_framework.test import APIClient

    c = APIClient()
    assert c.post("/api/auth/register/", {"username": "samepassword1", "password": "samepassword1"}).status_code == 400
    assert c.post("/api/auth/register/", {"username": "bigpw", "password": "x1" * 5000}).status_code == 400


def test_text_files_in_other_encodings_are_read_correctly():
    from docqa.services.ingest import extract_text

    assert "café" in extract_text("a.txt", "café au lait.".encode("cp1252"))
    assert extract_text("a.txt", "hello world.".encode("utf-16")).startswith("hello")
    assert extract_text("a.txt", b"\xef\xbb\xbfhello").startswith("hello")  # BOM removed


def test_document_without_letters_or_digits_is_refused(db):
    c, _ = _token_client(db, "punct")
    assert c.post("/api/documents/", {"title": "p", "text": "!!! ??? ..."}, format="json").status_code == 400
