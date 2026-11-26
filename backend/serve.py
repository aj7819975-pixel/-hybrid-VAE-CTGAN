"""Run the dashboard with a production HTTP server on one machine."""

import os

try:
    from backend._project import PROJECT_ROOT
except ModuleNotFoundError:
    from _project import PROJECT_ROOT

from waitress import serve

# The production launcher exposes the user client while protecting the CS
# dashboard and non-user APIs with CS_USERNAME (or ADMIN_USERNAME) and CS_PASSWORD (or ADMIN_PASSWORD).
os.environ.setdefault("PUBLIC_DEPLOYMENT", "true")
os.environ.setdefault("SESSION_COOKIE_SECURE", "true")

from backend.app import app


if __name__ == "__main__":
    serve(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "5000")),
        threads=int(os.environ.get("WEB_THREADS", "8")),
    )
