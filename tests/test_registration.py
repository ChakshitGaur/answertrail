import pytest
from django.core.management import CommandError, call_command
from rest_framework.test import APIClient

pytestmark = pytest.mark.django_db
PASSWORD = "a-long-test-passphrase-9"


def register(client=None):
    return (client or APIClient()).post("/api/auth/register/", {"username": "newbie", "password": PASSWORD}, format="json")


def test_sign_up_is_open_by_default():
    assert register().status_code == 201
    assert 'id="tab-register" aria-selected="false">Register' in APIClient().get("/").content.decode()


def test_closed_sign_up_refuses_the_api_and_hides_the_tab(settings, django_user_model):
    settings.ALLOW_REGISTRATION = False

    response = register()

    assert response.status_code == 403 and "closed" in response.json()["detail"]
    assert not django_user_model.objects.filter(username="newbie").exists()
    assert 'id="tab-register" aria-selected="false" hidden>Register' in APIClient().get("/").content.decode()


def test_signing_in_still_works_when_sign_up_is_closed(settings, django_user_model):
    django_user_model.objects.create_user("ana", password=PASSWORD)
    settings.ALLOW_REGISTRATION = False

    response = APIClient().post("/api/auth/token/", {"username": "ana", "password": PASSWORD}, format="json")

    assert response.status_code == 200 and "token" in response.json()


def test_create_user_makes_an_account_that_can_sign_in(settings, monkeypatch, django_user_model):
    settings.ALLOW_REGISTRATION = False
    monkeypatch.setenv("ANSWERTRAIL_NEW_PASSWORD", PASSWORD)

    call_command("create_user", "  grace ")

    assert django_user_model.objects.get(username="grace").check_password(PASSWORD)
    assert APIClient().post("/api/auth/token/", {"username": "grace", "password": PASSWORD}, format="json").status_code == 200


def test_create_user_asks_for_the_password_twice(monkeypatch, django_user_model):
    monkeypatch.delenv("ANSWERTRAIL_NEW_PASSWORD", raising=False)
    answers = iter([PASSWORD, PASSWORD])
    monkeypatch.setattr("getpass.getpass", lambda prompt="": next(answers))

    call_command("create_user", "heidi")

    assert django_user_model.objects.filter(username="heidi").exists()


@pytest.mark.parametrize("typed, message", [([PASSWORD, "different-passphrase-1"], "differ"), (["123", "123"], "short|common|numeric")])
def test_create_user_refuses_bad_passwords(monkeypatch, django_user_model, typed, message):
    monkeypatch.delenv("ANSWERTRAIL_NEW_PASSWORD", raising=False)
    answers = iter(typed)
    monkeypatch.setattr("getpass.getpass", lambda prompt="": next(answers))

    with pytest.raises(CommandError, match=message):
        call_command("create_user", "ivan")

    assert not django_user_model.objects.filter(username="ivan").exists()


def test_create_user_refuses_a_taken_or_empty_name(monkeypatch, django_user_model):
    monkeypatch.setenv("ANSWERTRAIL_NEW_PASSWORD", PASSWORD)
    django_user_model.objects.create_user("Judy", password=PASSWORD)

    with pytest.raises(CommandError, match="already taken"):
        call_command("create_user", "judy")
    with pytest.raises(CommandError, match="1 to 150"):
        call_command("create_user", "   ")
