"""Explicit HTTP proxy selection without HTTP-client credential discovery."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from typing import Any

logger = logging.getLogger(__name__)

# The Slack Web API base the slack_sdk clients call; their proxy is picked for it.
SLACK_API_URL = "https://slack.com/api/"

# The common proxy variable names, kept for tests that set them one at a time.
# The resolver reads every ``*_proxy`` variable through the stdlib's
# ``getproxies_environment`` (lowercase over uppercase), not this tuple.
_PROXY_ENV_VARS = (
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "ALL_PROXY",
    "https_proxy",
    "http_proxy",
    "all_proxy",
)


def env_or_system_proxy() -> str | None:
    """The env-then-OS proxy pick the channels' HTTP clients use, or ``None`` for direct.

    Slack Socket Mode chooses its websocket proxy separately
    (``slack.socket_mode_proxy``). When the environment names a proxy variable
    beyond ``NO_PROXY``, its ``https``, then ``http``, then ``all`` entry is
    returned unchanged, as the stdlib's ``getproxies_environment`` maps it
    (lowercase over uppercase; ``HTTP_PROXY`` dropped under CGI), and an
    environment holding only another scheme's variable connects directly.
    Otherwise fall back to the OS proxy settings (the Windows registry, macOS System
    Settings) through :func:`usable_os_proxy`, so an OS entry the HTTP clients
    cannot speak (a Windows ``socks=`` entry as ``socks4://``) is skipped with
    one warning and the client connects directly. Bypass is the caller's:
    :func:`resolve_proxy` applies the bypass list, and the Discord, WeCom and
    Webex clients apply ``NO_PROXY`` per request with :func:`proxy_for_url`.
    """
    proxies, from_os = system_proxies()
    if from_os:
        return usable_os_proxy(proxies)
    return proxies.get("https") or proxies.get("http") or proxies.get("all") or None


def _system_proxies() -> dict[str, str]:
    """The OS proxy settings alone, ``{}`` on a platform that has none.

    Not ``getproxies()``: it returns the environment mapping whenever that is
    non-empty, so a lone ``NO_PROXY`` would hide the OS proxy.
    """
    reader = _os_reader()
    return dict(reader()) if reader else {}


def resolve_proxy(url: str) -> str | None:
    """:func:`env_or_system_proxy` for *url*, respecting the host's bypass list.

    Read environment and OS settings on each call. Passing the result explicitly
    lets HTTP clients keep their environment-driven netrc credential lookup off.
    """
    proxy = env_or_system_proxy()
    if not proxy:
        return None
    return None if is_bypassed(url) else proxy


def usable_os_proxy(proxies: dict[str, str]) -> str | None:
    """The Web API's pick from an OS-sourced map, or ``None`` for direct.

    Socket Mode takes the same entry (``usable_os_entry``) when one is usable.
    With only SOCKS the Web API goes direct, while Socket Mode uses SOCKS or
    raises ``SocksProxyUnavailable``.
    """
    # From the OS settings, not the operator's environment. A Windows
    # `socks=` entry reaches here as socks4://, which the HTTP clients
    # cannot speak, so take the first usable one of https then http, and
    # connect direct when neither is. An environment value passes through
    # unchanged in resolve_proxy, and the HTTP client's request through it fails
    # there; it never goes direct.
    usable = usable_os_entry(proxies)
    if usable is None:
        unusable = next((p for p in (proxies.get("https"), proxies.get("http")) if p), None)
        if unusable is not None:
            _warn_unusable_scheme(_scheme(unusable))
    return usable


def usable_os_entry(proxies: dict[str, str]) -> str | None:
    """The first HTTP(S)-scheme https then http entry of a proxy map, or ``None``. Pure.

    Used for an OS map, and by Slack Socket Mode as its SOCKS recovery on an
    environment map.
    """
    for proxy in (proxies.get("https"), proxies.get("http")):
        if proxy and _scheme(proxy) in _USABLE_PROXY_SCHEMES:
            return proxy
    return None


def proxy_environment() -> dict[str, str]:
    """The ``*_proxy`` environment as a dict: the snapshot the OS phase takes."""
    return urllib.request.getproxies_environment()


def os_phase_needed(env: dict[str, str]) -> bool:
    """Whether resolution reads the OS settings: no proxy variable beyond ``NO_PROXY``.

    False on a platform with no OS proxy reader (Linux), where the OS phase
    would always find nothing, so callers skip its worker-thread hop.
    """
    return _os_reader() is not None and not set(env) - {"no"}


def os_bypassed(url: str, env: dict[str, str]) -> bool:
    """``is_bypassed`` for an *env* with no proxy variable beyond ``NO_PROXY``.

    Reads ``NO_PROXY`` from the snapshot and the OS list from the OS, never
    ``os.environ``, so a worker thread can run it while the loop writes it.
    """
    checks: list[Callable[[str], bool]] = []
    if env:
        checks.append(lambda h: bool(urllib.request.proxy_bypass_environment(h, env)))  # type: ignore[attr-defined]
    os_bypass = _os_bypass()
    if os_bypass is not None:
        checks.append(os_bypass)
    return _host_matches(url, checks)


def _resolve_from_os(url: str, env: dict[str, str]) -> str | None:
    proxy = usable_os_proxy(_system_proxies())
    if not proxy:
        return None
    return None if os_bypassed(url, env) else proxy


async def resolve_proxy_off_loop(url: str) -> str | None:
    """``resolve_proxy`` for async code, with its OS phase in a worker thread.

    The OS bypass matcher behind ``is_bypassed`` can block on a DNS lookup
    (Windows ``proxy_bypass_registry``), which would stall the event loop. When
    ``os_phase_needed`` is true (Windows or macOS, no proxy variable beyond
    ``NO_PROXY``) the OS read and bypass check run in ``asyncio.to_thread``;
    otherwise ``resolve_proxy`` runs on the loop, where it reads only the
    environment (the ``if not os_phase_needed(env)`` branch below). Slack async
    callers that build a client pass it this result, and ``RealSlackClient``'s
    client calls it on its first Web API call
    (``slack.client._SystemProxyWebClient``). Telegram's async callers reach it
    through ``telegram.client_http._resolve_proxy_off_loop``.
    """
    # The environment is read here, on the loop that writes it. Only the OS
    # phase goes to the thread, with the snapshot, so it never iterates
    # os.environ while channel_config_writes changes it.
    env = proxy_environment()
    if not os_phase_needed(env):
        return resolve_proxy(url)
    return await asyncio.to_thread(_resolve_from_os, url, env)


def slack_web_client(token: str, proxy: str | None, **kwargs: Any) -> Any:
    """A slack_sdk ``AsyncWebClient`` that keeps *proxy* as given, ``None`` included.

    slack_sdk treats ``proxy=None`` as unset and reloads ``HTTPS_PROXY``, so a
    ``NO_PROXY`` bypass that resolved to "direct" would go through the proxy
    after all. Assigning ``proxy`` after construction keeps the decision; its
    aiohttp transport reads no proxy setting of its own, so ``None`` is direct.
    The Slack Web API clients other than ``RealSlackClient``'s
    ``_SystemProxyWebClient`` are built here, sync callers included
    (:func:`slack_call_sync`): slack_sdk's sync ``WebClient`` opens a ``None``
    proxy with ``urlopen``, which reads the system proxy again.
    """
    from slack_sdk.web.async_client import AsyncWebClient

    client = AsyncWebClient(token=token, proxy=proxy, **kwargs)
    client.proxy = proxy
    return client


class _Unset:
    """No Slack proxy snapshot was handed to this context."""


UNSET = _Unset()

#: The Slack Web API proxy the event loop resolved for a synchronous gate check.
#: ``asyncio.to_thread`` copies the context, so a worker reads the snapshot here
#: instead of iterating ``os.environ`` while ``channel_config_writes`` edits it.
gate_proxy: contextvars.ContextVar[str | None | _Unset] = contextvars.ContextVar(
    "kirocrew_gate_proxy", default=UNSET
)


@contextlib.contextmanager
def gate_proxy_snapshot(proxy: str | None) -> Iterator[None]:
    """Hand *proxy*, resolved on the loop, to the gate check run inside this block."""
    token = gate_proxy.set(proxy)
    try:
        yield
    finally:
        gate_proxy.reset(token)


def slack_gate_proxy() -> str | None:
    """The proxy for a gate check: the loop's snapshot, else (a sync caller) read now."""
    snapshot = gate_proxy.get()
    if isinstance(snapshot, _Unset):
        return resolve_proxy(SLACK_API_URL)
    return snapshot


def slack_call_sync(token: str, proxy: str | None, method: str, /, **kwargs: Any) -> Any:
    """One Slack Web API call from synchronous code, through :func:`slack_web_client`.

    For a thread with no running event loop (a CLI prompt, or a gate check run
    through ``asyncio.to_thread``); ``asyncio.run`` refuses to run inside one.
    *kwargs* go to the method, except ``timeout``, which goes to the client.
    """
    client_kwargs = {"timeout": kwargs.pop("timeout")} if "timeout" in kwargs else {}

    async def _call() -> Any:
        client = slack_web_client(token, proxy, **client_kwargs)
        return await getattr(client, method)(**kwargs)

    return asyncio.run(_call())


def system_proxies() -> tuple[dict[str, str], bool]:
    """The proxy map :func:`env_or_system_proxy` and Socket Mode read, and whether it is the OS's.

    The environment map (``getproxies_environment``) when it names a proxy
    variable beyond ``NO_PROXY``; otherwise the OS map from
    :func:`_system_proxies`. ``getproxies()`` is not used: it would return
    ``{"no": ...}`` for a lone ``NO_PROXY`` and never read the OS settings.
    """
    env = urllib.request.getproxies_environment()
    if not set(env) - {"no"}:
        return _system_proxies(), True
    return env, False


def _os_reader() -> Callable[[], dict[str, str]] | None:
    """The Windows registry or macOS proxy reader, or None on other platforms."""
    return getattr(urllib.request, "getproxies_registry", None) or getattr(
        urllib.request, "getproxies_macosx_sysconf", None
    )


def _scheme(proxy: str) -> str:
    try:
        return urllib.parse.urlsplit(proxy).scheme.lower()
    except ValueError:
        # A malformed OS value such as `http://[` is unusable, not a crash.
        return ""


# The proxy schemes aiohttp and slack_sdk can use. The stdlib already turns a
# Windows `http=` or `https=` entry into an http:// URL.
_USABLE_PROXY_SCHEMES = frozenset({"http", "https"})
_warned_schemes: set[str] = set()


def _warn_unusable_scheme(scheme: str) -> None:
    if scheme in _warned_schemes:
        return
    _warned_schemes.add(scheme)
    logger.warning(
        "Ignoring a %s:// system proxy: the HTTP clients cannot use it, so they connect direct",
        scheme or "schemeless",
    )


def is_bypassed(url: str) -> bool:
    """True when the bypass list names *url*'s host, bare or as ``host:port``.

    The port is the URL's own or its scheme's default. ``resolve_proxy`` and
    Slack Socket Mode's on-loop selector use this rule, which reads the OS bypass
    list too when only ``NO_PROXY`` is set. ``proxy_for_url`` reads ``NO_PROXY``
    alone, for callers that must not reach the OS fallback.
    """
    checks: list[Callable[[str], bool]] = [urllib.request.proxy_bypass]
    if set(urllib.request.getproxies_environment()) == {"no"}:
        # NO_PROXY alone: system_proxies() hands out the OS proxy, but the
        # stdlib's proxy_bypass then reads NO_PROXY only, so add the OS list.
        os_bypass = _os_bypass()
        if os_bypass is not None:
            checks.append(os_bypass)
    return _host_matches(url, checks)


def _host_matches(url: str, checks: list[Callable[[str], bool]]) -> bool:
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    if not host:
        return False
    default_port = 443 if parsed.scheme in ("https", "wss") else 80
    try:
        port = parsed.port or default_port
    except ValueError:
        # An out-of-range port must not make the shared check raise; fall back
        # to the scheme default so the bare-host check still runs.
        port = default_port
    return any(check(h) for check in checks for h in (host, f"{host}:{port}"))


def _os_bypass() -> Callable[[str], bool] | None:
    """The Windows registry or macOS bypass matcher, or None on other platforms."""
    return getattr(urllib.request, "proxy_bypass_registry", None) or getattr(
        urllib.request, "proxy_bypass_macosx_sysconf", None
    )


def proxy_for_url(proxy: str | None, url: str) -> str | None:
    """Return *proxy* for *url*, or ``None`` when ``NO_PROXY`` lists its host.

    Reads only the environment's bypass list, never OS proxy settings, so it is
    cheap enough to call per request on the event loop.
    """
    if not proxy:
        return None
    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port
    except ValueError:
        return proxy
    host = parsed.hostname or ""
    if not host:
        return proxy
    if port is None:
        port = 443 if parsed.scheme in ("https", "wss") else 80
    # ``host:port`` matches an entry naming the bare host or that exact port.
    if urllib.request.proxy_bypass_environment(f"{host}:{port}"):  # type: ignore[attr-defined]
        return None
    return proxy
