"""Progress display helpers for ``Pipeline.run(progress=...)`` and ``Pipeline.stream``."""

from __future__ import annotations

from types import TracebackType
from typing import Any

__all__ = ["TqdmProgress", "tqdm_progress"]


class TqdmProgress:
    """Progress callback that draws one tqdm bar over the documents processed.

    The bar's description shows the current stage. Close it when the run ends, or use
    it as a context manager.
    """

    def __init__(self, tqdm: Any, options: dict[str, Any]) -> None:
        self._tqdm = tqdm
        self._options = options
        self._bar: Any = None

    def __call__(
        self,
        stage: str,
        current: int,
        total: int,
        *,
        elapsed: float | None = None,
        remaining: float | None = None,
    ) -> None:
        if self._bar is None:
            self._bar = self._tqdm(total=total, **self._options)
        if stage == "clean":
            self._bar.total = total
            self._bar.n = current
        self._bar.set_description_str(stage, refresh=False)
        if remaining is not None:
            self._bar.set_postfix_str(f"eta {remaining:.1f}s", refresh=False)
        self._bar.refresh()

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    def __enter__(self) -> TqdmProgress:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def tqdm_progress(**options: Any) -> TqdmProgress:
    """Return a progress callback that renders a tqdm bar.

    ``options`` are passed to ``tqdm.tqdm`` (e.g. ``file=``, ``leave=``). Requires
    tqdm: ``pip install tqdm`` or ``pip install "preembed[progress]"``.
    """
    try:
        from tqdm import tqdm
    except ImportError as exc:
        raise ImportError(
            "preembed.progress.tqdm_progress() requires tqdm; install it with "
            '`pip install tqdm` or `pip install "preembed[progress]"`'
        ) from exc
    return TqdmProgress(tqdm, options)
