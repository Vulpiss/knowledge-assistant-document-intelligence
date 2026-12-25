"""Authorize browser sessions opened by the local desktop launcher."""

from collections.abc import MutableMapping
from secrets import compare_digest
from urllib.parse import urlencode

ACCESS_PARAMETER = "desktop_access"
_SESSION_KEY = "knowledge_assistant_desktop_authorized"
_access_token: str | None = None


def configure_desktop_access(token: str) -> None:
    global _access_token
    _access_token = token


def desktop_url(local_url: str, token: str) -> str:
    return f"{local_url}/?{urlencode({ACCESS_PARAMETER: token})}"


def authorize_session(
    query: MutableMapping[str, str], session: MutableMapping[str, object]
) -> bool:
    presented = query.pop(ACCESS_PARAMETER, None)
    if _access_token is None:
        return False
    if (
        isinstance(presented, str)
        and presented.isascii()
        and compare_digest(presented, _access_token)
    ):
        session[_SESSION_KEY] = True
    return session.get(_SESSION_KEY) is True
