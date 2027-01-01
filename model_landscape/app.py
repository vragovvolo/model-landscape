from __future__ import annotations

import threading

import dash
import dash_bootstrap_components as dbc
from dash import Input, Output, dcc, html
from flask import Flask, jsonify, request

# Private callbacks re-exported here so `tests/test_app.py` can import them
# from a single stable location. Don't drop the noqa comments — ruff will
# flag them as unused otherwise.
from model_landscape.callbacks import (
    _control_plane_ready,  # noqa: F401
    _feature_candidates,  # noqa: F401
    _non_numeric_features,  # noqa: F401
    _selected_model_from_search,  # noqa: F401
    _session_config,
    _workspace_lakebase_instances,  # noqa: F401
    register_callbacks,
)
from model_landscape.config import settings
from model_landscape.pages import (
    data_quality,
    drift_analysis,
    feature_deep_dive,
    incidents,
    onboarding,
    overview,
    performance,
    reference,
)
from model_landscape.services.user_auth import register_request_teardown
from model_landscape.ui.sidebar import build_sidebar
from model_landscape.ui.styles import INDEX_STRING


def _page_layout(pathname: str):
    if pathname == "/onboarding":
        return onboarding.layout()
    if pathname == "/drift":
        return drift_analysis.layout()
    if pathname == "/incidents":
        return incidents.layout()
    if pathname == "/features":
        return feature_deep_dive.layout()
    if pathname == "/performance":
        return performance.layout()
    if pathname == "/quality":
        return data_quality.layout()
    if pathname == "/reference":
        return reference.layout()
    return overview.layout()


def create_app() -> dash.Dash:
    app = dash.Dash(
        __name__,
        external_stylesheets=[dbc.themes.DARKLY, dbc.icons.FONT_AWESOME],
        title=settings.app_title,
        suppress_callback_exceptions=True,
    )
    app.index_string = INDEX_STRING

    session_defaults = _session_config(None)

    app.layout = html.Div(
        [
            dcc.Location(id="url", refresh=False),
            dcc.Store(id="session-config-store", data=session_defaults),
            dcc.Store(id="reload-token", data=0),
            build_sidebar(),
            html.Div(id="page-content", className="model-landscape-content"),
        ],
        className="model-landscape-shell",
    )

    app.validation_layout = html.Div(
        [
            dcc.Location(id="url", refresh=False),
            dcc.Store(id="session-config-store", data=session_defaults),
            dcc.Store(id="reload-token", data=0),
            build_sidebar(),
            html.Div(
                [
                    overview.layout(),
                    onboarding.layout(),
                    incidents.layout(),
                    drift_analysis.layout(),
                    feature_deep_dive.layout(),
                    performance.layout(),
                    data_quality.layout(),
                    reference.layout(),
                ],
                className="model-landscape-content",
            ),
        ],
        className="model-landscape-shell",
    )

    @app.callback(Output("page-content", "children"), Input("url", "pathname"))
    def display_page(pathname):
        return _page_layout(pathname or "/")

    register_callbacks(app)
    register_request_teardown(app.server)

    @app.server.route("/healthz", methods=["GET"])
    def healthz():
        return jsonify({"status": "ok"}), 200

    @app.server.after_request
    def _apply_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if not request.path.startswith(("/assets/", "/_dash-component-suites/")):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app


_default_app: dash.Dash | None = None
_default_app_lock = threading.Lock()


def _get_default_app() -> dash.Dash:
    global _default_app
    with _default_app_lock:
        if _default_app is None:
            _default_app = create_app()
        return _default_app


def create_wsgi_app() -> Flask:
    """Return the Flask WSGI callable for production servers such as Gunicorn."""
    return create_app().server


def __getattr__(name: str):
    if name == "app":
        return _get_default_app()
    if name == "server":
        return _get_default_app().server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    create_app().run(host="0.0.0.0", port=settings.app_port, debug=False)


if __name__ == "__main__":
    main()
