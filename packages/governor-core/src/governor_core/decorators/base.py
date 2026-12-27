"""Wrapping any port with cross-cutting behaviour (the Decorator pattern).

:func:`decorate` returns a proxy that looks like the wrapped port: every
attribute passes through, and every *async* method call runs through an
:class:`Interceptor`, which may act before and after the call or refuse it.
Interceptors stack: ``decorate(decorate(client, a), b)`` runs ``b``, then
``a``, then the call.

Only async methods are intercepted: the cross-cutting behaviours here
(timeouts, breakers, budgets, spans around I/O) are about I/O, and every
I/O port method is async. Sync methods and properties pass through unchanged.

There is deliberately no retry decorator (CLAUDE.md, Decorator): LLM retries
belong to the gateway, and tool calls are never retried automatically.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import dataclass, field
from functools import cache
from typing import Protocol, cast

__all__ = ["Interceptor", "PortCall", "CallNext", "decorate"]


@dataclass(frozen=True, slots=True)
class PortCall:
    """One intercepted call: the port, the method and its arguments."""

    port: str
    method: str
    args: tuple[object, ...] = ()
    kwargs: Mapping[str, object] = field(default_factory=dict)


type CallNext = Callable[[], Awaitable[object]]
"""Makes the wrapped call (or the next interceptor's)."""


class Interceptor(Protocol):
    async def __call__(self, call: PortCall, proceed: CallNext) -> object:
        """Return ``await proceed()``, possibly acting around it, or raise to refuse."""
        ...


class _Decorated:
    """Forwards everything to ``_target``. :func:`_proxy_type` adds the members."""

    __slots__ = ("_interceptor", "_port", "_target")

    def __init__(self, target: object, interceptor: Interceptor, port: str) -> None:
        self._target = target
        self._interceptor = interceptor
        self._port = port

    def __getattr__(self, name: str) -> object:
        # Instance attributes of the target; class members are on the proxy type.
        return getattr(self._target, name)

    def __repr__(self) -> str:
        return f"<{type(self._interceptor).__name__} on {self._target!r}>"


def _intercepting(name: str) -> Callable[..., Awaitable[object]]:
    async def intercepted(self: _Decorated, *args: object, **kwargs: object) -> object:
        method = getattr(self._target, name)
        call = PortCall(self._port, name, args, kwargs)
        return await self._interceptor(call, lambda: method(*args, **kwargs))

    intercepted.__name__ = name
    return intercepted


def _forwarding(name: str) -> property:
    return property(lambda self: getattr(self._target, name))


@cache
def _proxy_type(target_type: type, methods: frozenset[str] | None) -> type[_Decorated]:
    """A proxy class with a real member for each public member of ``target_type``.

    Real members, not just ``__getattr__``, because ``isinstance`` against a
    runtime-checkable protocol looks members up statically.
    """
    namespace: dict[str, object] = {"__slots__": ()}
    for name in dir(target_type):
        if name.startswith("_"):
            continue
        member = inspect.getattr_static(target_type, name)
        function = member.__func__ if isinstance(member, (staticmethod, classmethod)) else member
        selected = methods is None or name in methods
        if selected and inspect.iscoroutinefunction(function):
            namespace[name] = _intercepting(name)
        else:
            namespace[name] = _forwarding(name)
    return type(f"Decorated{target_type.__name__}", (_Decorated,), namespace)


def decorate[T](
    target: T,
    interceptor: Interceptor,
    *,
    port: str,
    methods: Collection[str] | None = None,
) -> T:
    """Wrap ``target``'s async methods (or only ``methods``) with ``interceptor``.

    ``port`` names the port in errors and spans (use its ``Port.name``). The
    result satisfies the same protocol as ``target``.
    """
    selected = frozenset(methods) if methods is not None else None
    target_type: type = type(target)
    proxy = _proxy_type(target_type, selected)(target, interceptor, port)
    # The proxy has a member for every public member of the target's class,
    # so it has T's interface; mypy cannot see that through a dynamic type.
    return cast(T, proxy)
