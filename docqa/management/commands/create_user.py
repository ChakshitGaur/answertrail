import getpass
import os

from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.core.management.base import BaseCommand, CommandError
from rest_framework.authtoken.models import Token


class Command(BaseCommand):
    help = (
        "Create an account for the chat app. Use it when public sign-up is closed (ALLOW_REGISTRATION=0). "
        "The password is asked for without showing it, or taken from the ANSWERTRAIL_NEW_PASSWORD environment "
        "variable for scripts; it is never accepted on the command line, where shell history would keep it."
    )

    def add_arguments(self, parser):
        parser.add_argument("username")

    def handle(self, *args, **opts):
        user_model = get_user_model()
        username = opts["username"].strip()
        if not username or len(username) > 150:
            raise CommandError("The username must be 1 to 150 characters.")
        if user_model.objects.filter(username__iexact=username).exists():
            raise CommandError(f"The username {username!r} is already taken.")

        password = os.environ.get("ANSWERTRAIL_NEW_PASSWORD")
        if not password:
            password = getpass.getpass("Password: ")
            if password != getpass.getpass("Password (again): "):
                raise CommandError("The two passwords differ.")
        try:
            validate_password(password, user=user_model(username=username))
        except ValidationError as exc:
            raise CommandError(" ".join(exc.messages)) from exc

        user = user_model.objects.create_user(username=username, password=password)
        Token.objects.get_or_create(user=user)
        self.stdout.write(f"Created {username!r}. They can sign in on the web page now.")
