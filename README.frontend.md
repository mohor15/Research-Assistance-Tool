# React frontend

Backend (FastAPI, port 8000), from the project root:

```bash
.venv-fresh311/bin/uvicorn research_assistant.api:app --host 127.0.0.1 --port 8000
```

Frontend (React + Vite, port 5173), in a second terminal:

```bash
cd frontend
npm install   # first time only
npm run dev
```

Open http://127.0.0.1:5173 and log in with `admin` and the `APP_LOGIN_PASSWORD` from `.env`.

This setup is for local use. Sessions live in the backend's memory, so restarting it logs you out.
The Streamlit UI (`src/research_assistant/ui/app.py`) still works and shares the same database.
