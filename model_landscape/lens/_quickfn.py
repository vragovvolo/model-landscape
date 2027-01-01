"""Decorator that adds MLflow logging plumbing to panel quick functions.

Every quick function returns a tuple ``(fig, data)`` from its implementation;
the :func:`quickfn` wrapper handles the ``log=True`` path (writes the existing
JSON panel artifact via :func:`panels.log_panel` plus an interactive HTML
figure) and returns the figure to the caller.
"""

from __future__ import annotations

import functools
import inspect
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

from model_landscape._version import __version__
from model_landscape.lens.panels import PANEL_TYPES, log_panel

if TYPE_CHECKING:
    import plotly.graph_objects as go


class QuickFn(Protocol):
    """Protocol for ``@quickfn``-wrapped panel functions."""

    _panel_type: str
    __wrapped_impl__: Callable[..., tuple[go.Figure, Any]]
    __name__: str
    __doc__: str | None

    def __call__(
        self,
        *args: Any,
        log: bool = False,
        run_id: str | None = None,
        extra: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> go.Figure: ...


def quickfn(panel_type: str) -> Callable[[Callable[..., tuple[go.Figure, Any]]], QuickFn]:
    """Wrap a panel implementation with ``log=``/``run_id=``/``extra=`` plumbing.

    The wrapped function must return ``(fig, data)`` where ``fig`` is a Plotly
    figure and ``data`` is the payload accepted by :func:`panels.log_panel`.

    The returned callable accepts the same args/kwargs as the implementation,
    plus:

    * ``log: bool = False`` — log the panel JSON and HTML figure to the run.
    * ``run_id: str | None = None`` — log into that run via ``MlflowClient``
      instead of the active run.
    * ``extra: dict[str, Any] | None = None`` — arbitrary extra metadata
      merged into the logged panel JSON payload.

    Reserved kwargs ``top_n`` and ``labels`` are forwarded to both the
    implementation and :func:`log_panel`; ``extra`` is forwarded to the
    implementation only when the implementation explicitly declares an
    ``extra`` parameter.
    """
    if panel_type not in PANEL_TYPES:
        raise ValueError(
            f"Unknown panel type {panel_type!r}. "
            "Add it to model_landscape.lens.panels.PANEL_TYPES first."
        )

    def decorator(impl: Callable[..., tuple[go.Figure, Any]]) -> QuickFn:
        accepts_extra = "extra" in inspect.signature(impl).parameters

        @functools.wraps(impl)
        def runner(
            *args: Any,
            log: bool = False,
            run_id: str | None = None,
            extra: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> go.Figure:
            if extra is not None and not isinstance(extra, dict):
                raise TypeError(f"extra must be a dict or None, got {type(extra).__name__}")

            impl_kwargs = dict(kwargs)
            if accepts_extra and extra is not None:
                impl_kwargs["extra"] = extra

            fig, data = impl(*args, **impl_kwargs)
            if log:
                _log_with_figure(
                    panel_type,
                    fig,
                    data,
                    run_id=run_id,
                    top_n=kwargs.get("top_n"),
                    labels=kwargs.get("labels"),
                    extra=extra,
                )
            return fig

        runner._panel_type = panel_type  # type: ignore[attr-defined]
        runner.__wrapped_impl__ = impl  # type: ignore[attr-defined]
        return cast(QuickFn, runner)

    return decorator


def _log_with_figure(
    panel_type: str,
    fig: Any,
    data: Any,
    *,
    run_id: str | None,
    top_n: int | None,
    labels: list[str] | None,
    extra: dict[str, Any] | None,
) -> None:
    """Log the panel JSON payload and its interactive Plotly HTML."""
    import mlflow

    if run_id is None and mlflow.active_run() is None:
        raise RuntimeError(
            "Lens: log=True but no active MLflow run. "
            "Wrap the call in `with mlflow.start_run():` or pass run_id=..."
        )

    log_panel(panel_type, data, top_n=top_n, labels=labels, extra=extra, run_id=run_id)

    if run_id is not None:
        client = mlflow.tracking.MlflowClient()
        _log_figure_to_run(client, run_id, fig, panel_type)
        client.set_tag(run_id, f"lens.figure.{panel_type}", "true")
        client.set_tag(run_id, "lens.version", __version__)
    else:
        mlflow.log_figure(fig, f"lens/panels/{panel_type}.html")
        mlflow.set_tag(f"lens.figure.{panel_type}", "true")
        mlflow.set_tag("lens.version", __version__)


def _log_figure_to_run(client: Any, run_id: str, fig: Any, panel_type: str) -> None:
    """Write a Plotly figure as an HTML artifact directly to ``run_id``."""
    html = fig.to_html(full_html=True, include_plotlyjs="cdn")
    with tempfile.TemporaryDirectory(prefix="model_landscape_lens_") as tmp_dir:
        tmp_file = Path(tmp_dir) / f"{panel_type}.html"
        tmp_file.write_text(html, encoding="utf-8")
        client.log_artifact(run_id, str(tmp_file), artifact_path="lens/panels")
