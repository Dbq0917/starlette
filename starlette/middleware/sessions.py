from __future__ import annotations

import copy
import inspect
import json
import secrets
import threading
import time
import typing
from base64 import b64decode, b64encode
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import itsdangerous
from itsdangerous.exc import BadSignature

from starlette.datastructures import MutableHeaders, Secret
from starlette.requests import HTTPConnection
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class SessionStore(Protocol):
    """The interface used by :class:`SessionMiddleware` for server-side sessions.

    Stores receive whole session snapshots keyed by an opaque session identifier.
    Implementations may be synchronous or asynchronous; the middleware awaits
    their results when necessary.
    """

    def get(self, session_id: str) -> dict[str, Any] | None | Awaitable[dict[str, Any] | None]: ...  # pragma: no cover

    def set(
        self, session_id: str, data: dict[str, Any], max_age: int | None = None
    ) -> None | Awaitable[None]: ...  # pragma: no cover

    def delete(self, session_id: str) -> None | Awaitable[None]: ...  # pragma: no cover


# Compatibility aliases for the common names used by session store implementations.
SessionBackend = SessionStore


@dataclass
class _StoredSession:
    data: dict[str, Any]
    expires_at: float | None


class InMemorySessionStore:
    """A process-local session store.

    The store is safe to use from concurrent requests.  Writes for the same
    session are applied in the order they reach the store, and each write
    replaces the previous snapshot (last write wins).
    """

    def __init__(self) -> None:
        self._sessions: dict[str, _StoredSession] = {}
        self._lock = threading.Lock()

    def _purge_expired(self) -> None:
        now = time.time()
        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if session.expires_at is not None and session.expires_at <= now
        ]
        for session_id in expired:
            del self._sessions[session_id]

    def _get(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if session.expires_at is not None and session.expires_at <= time.time():
                del self._sessions[session_id]
                return None
            return copy.deepcopy(session.data)

    def _set(self, session_id: str, data: dict[str, Any], max_age: int | None) -> None:
        expires_at = None if max_age is None else time.time() + max_age
        with self._lock:
            self._purge_expired()
            self._sessions[session_id] = _StoredSession(copy.deepcopy(data), expires_at)

    def _delete(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    async def get(self, session_id: str) -> dict[str, Any] | None:
        return self._get(session_id)

    async def set(self, session_id: str, data: dict[str, Any], max_age: int | None = None) -> None:
        self._set(session_id, data, max_age)

    async def delete(self, session_id: str) -> None:
        self._delete(session_id)

    async def load(self, session_id: str) -> dict[str, Any] | None:
        return await self.get(session_id)

    async def save(self, session_id: str, data: dict[str, Any], max_age: int | None = None) -> None:
        await self.set(session_id, data, max_age)

    async def clear(self) -> None:
        with self._lock:
            self._sessions.clear()


class MemorySessionStore(InMemorySessionStore):
    """Alias for :class:`InMemorySessionStore`."""


async def _call_store(store: Any, names: tuple[str, ...], *args: Any) -> Any:
    for name in names:
        method = getattr(store, name, None)
        if method is None:
            continue
        result = method(*args)
        if inspect.isawaitable(result):
            return await result
        return result
    raise TypeError(f"Session store must implement one of: {', '.join(names)}")


class SessionMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        secret_key: str | Secret,
        session_cookie: str = "session",
        max_age: int | None = 14 * 24 * 60 * 60,  # 14 days, in seconds
        path: str = "/",
        same_site: Literal["lax", "strict", "none"] = "lax",
        https_only: bool = False,
        domain: str | None = None,
        partitioned: bool = False,
        session_store: SessionStore | None = None,
        use_cookie_sessions: bool | None = None,
        store: SessionStore | None = None,
        backend: SessionStore | None = None,
        session_backend: SessionStore | None = None,
        cookie_sessions: bool | None = None,
        server_side: bool | None = None,
        server_side_sessions: bool | None = None,
        mode: Literal["cookie", "server"] | None = None,
    ) -> None:
        store_alias = next((value for value in (store, backend, session_backend) if value is not None), None)
        if session_store is None:
            session_store = store_alias
        elif store_alias is not None and store_alias is not session_store:
            raise TypeError("Pass only one session store argument.")

        mode_options = (
            cookie_sessions,
            None if server_side is None else not server_side,
            None if server_side_sessions is None else not server_side_sessions,
            None if mode is None else mode == "cookie",
        )
        mode_cookie: bool | None = None
        for value in mode_options:
            if value is None:
                continue
            if mode_cookie is not None and mode_cookie != value:
                raise TypeError("Pass only one session mode argument.")
            mode_cookie = value
        if use_cookie_sessions is None:
            use_cookie_sessions = mode_cookie
        elif mode_cookie is not None and use_cookie_sessions != mode_cookie:
            raise TypeError("Pass only one session mode argument.")

        if use_cookie_sessions is None:
            use_cookie_sessions = session_store is None
        if use_cookie_sessions:
            session_store = None
        elif session_store is None:
            session_store = InMemorySessionStore()

        self.app = app
        self.signer = itsdangerous.TimestampSigner(str(secret_key))
        self.session_cookie = session_cookie
        self.max_age = max_age
        self.session_store = session_store
        self.use_cookie_sessions = use_cookie_sessions
        self.path = path
        self.security_flags = "httponly; samesite=" + same_site
        if https_only:  # Secure flag can be used with HTTPS only
            self.security_flags += "; secure"
        if domain is not None:
            self.security_flags += f"; domain={domain}"
        if partitioned:
            self.security_flags += "; partitioned"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):  # pragma: no cover
            await self.app(scope, receive, send)
            return

        connection = HTTPConnection(scope)
        initial_session_was_empty = True
        session_id: str | None = None

        if self.session_cookie in connection.cookies:
            data = connection.cookies[self.session_cookie].encode("utf-8")
            if self.use_cookie_sessions:
                try:
                    data = self.signer.unsign(data, max_age=self.max_age)
                    scope["session"] = Session(json.loads(b64decode(data)))
                    initial_session_was_empty = False
                except (BadSignature, ValueError):
                    scope["session"] = Session()
            else:
                try:
                    unsigned_id = self.signer.unsign(data, max_age=self.max_age).decode("utf-8")
                except (BadSignature, UnicodeDecodeError):
                    unsigned_id = ""
                if unsigned_id:
                    stored_data = await _call_store(self.session_store, ("get", "load"), unsigned_id)
                    if stored_data is not None:
                        session_id = unsigned_id
                        scope["session"] = Session(stored_data)
                        initial_session_was_empty = False
                if "session" not in scope:
                    scope["session"] = Session()
        else:
            scope["session"] = Session()

        async def send_wrapper(message: Message) -> None:
            nonlocal session_id
            if message["type"] == "http.response.start":
                session: Session = scope["session"]
                message.setdefault("headers", [])
                headers = MutableHeaders(scope=message)
                if session.accessed:
                    headers.add_vary_header("Cookie")
                if session.modified and session:
                    if self.use_cookie_sessions:
                        # We have session data to persist in the signed cookie.
                        data = b64encode(json.dumps(session).encode("utf-8"))
                        data = self.signer.sign(data)
                    else:
                        # We only persist an opaque identifier in the cookie.
                        if session_id is None:
                            session_id = secrets.token_urlsafe(32)
                        await _call_store(
                            self.session_store,
                            ("set", "save", "store"),
                            session_id,
                            dict(session),
                            self.max_age,
                        )
                        data = self.signer.sign(session_id.encode("utf-8"))
                    header_value = "{session_cookie}={data}; path={path}; {max_age}{security_flags}".format(
                        session_cookie=self.session_cookie,
                        data=data.decode("utf-8"),
                        path=self.path,
                        max_age=f"Max-Age={self.max_age}; " if self.max_age is not None else "",
                        security_flags=self.security_flags,
                    )
                    headers.append("Set-Cookie", header_value)
                elif session.modified and not initial_session_was_empty:
                    # The session has been cleared.
                    if not self.use_cookie_sessions and session_id is not None:
                        await _call_store(self.session_store, ("delete", "clear"), session_id)
                    header_value = "{session_cookie}={data}; path={path}; {expires}{security_flags}".format(
                        session_cookie=self.session_cookie,
                        data="null",
                        path=self.path,
                        expires="expires=Thu, 01 Jan 1970 00:00:00 GMT; ",
                        security_flags=self.security_flags,
                    )
                    headers.append("Set-Cookie", header_value)
            await send(message)

        await self.app(scope, receive, send_wrapper)


class Session(dict[str, typing.Any]):
    accessed: bool = False
    modified: bool = False

    def mark_accessed(self) -> None:
        self.accessed = True

    def mark_modified(self) -> None:
        self.accessed = True
        self.modified = True

    def __setitem__(self, key: str, value: typing.Any) -> None:
        self.mark_modified()
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        self.mark_modified()
        super().__delitem__(key)

    def clear(self) -> None:
        self.mark_modified()
        super().clear()

    def pop(self, key: str, *args: typing.Any) -> typing.Any:
        if key in self:
            self.mark_modified()
        return super().pop(key, *args)

    def popitem(self) -> tuple[str, typing.Any]:
        item = super().popitem()
        self.mark_modified()
        return item

    def setdefault(self, key: str, default: typing.Any = None) -> typing.Any:
        if key not in self:
            self.mark_modified()
        return super().setdefault(key, default)

    def update(self, *args: typing.Any, **kwargs: typing.Any) -> None:
        self.mark_modified()
        super().update(*args, **kwargs)

    def __ior__(self, other: typing.Any, /) -> Session:  # type: ignore[override,misc]
        self.mark_modified()
        return super().__ior__(other)
