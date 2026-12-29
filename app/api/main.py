"""ASGI entry point for the REST API.

Run from the repository root after `pip install -e .[api]`:

    uvicorn app.api.main:app --host 127.0.0.1 --port 8000

or equivalently `opendeepfake serve --port 8000`. The single FastAPI
implementation lives in `opendeepfake.api`; this module only re-exports
its `app` object (None when the api extra is not installed, in which
case `opendeepfake serve` prints the install command).
"""
from opendeepfake.api import app, serve

__all__ = ["app", "serve"]

if __name__ == "__main__":
    serve()
