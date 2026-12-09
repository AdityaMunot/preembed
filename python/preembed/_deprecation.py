"""Internal helper for deprecating public names (see docs/API_STABILITY.md)."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def deprecated(
    reason: str, since: str, removed_in: str
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Make a callable emit ``DeprecationWarning`` at its caller on every call."""

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        message = (
            f"{fn.__qualname__} is deprecated since {since} and will be removed "
            f"in {removed_in}: {reason}"
        )

        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            warnings.warn(message, DeprecationWarning, stacklevel=2)
            return fn(*args, **kwargs)

        return wrapper

    return decorator
