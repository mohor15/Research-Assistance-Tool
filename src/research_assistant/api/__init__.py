"""HTTP API behind the React frontend (`frontend/`).

Run with: `uvicorn research_assistant.api:app --host 127.0.0.1 --port 8000`
"""

from research_assistant.api.server import app, create_app

__all__ = ["app", "create_app"]
