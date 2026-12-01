from django.conf import settings
from django.utils import timezone
from rest_framework import exceptions
from rest_framework.authentication import TokenAuthentication


def token_expired(token):
    """True once the token is older than TOKEN_TTL_DAYS (0 = tokens never expire)."""
    ttl = settings.TOKEN_TTL_DAYS
    return bool(ttl) and token.created + timezone.timedelta(days=ttl) < timezone.now()


class ExpiringTokenAuthentication(TokenAuthentication):
    """Tokens stop working after TOKEN_TTL_DAYS (0 = never); the user signs in again for a fresh one."""

    def authenticate_credentials(self, key):
        user, token = super().authenticate_credentials(key)
        if token_expired(token):
            token.delete()
            raise exceptions.AuthenticationFailed("Token expired. Sign in again.")
        return user, token
