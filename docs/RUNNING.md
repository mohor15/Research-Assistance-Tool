# How to start the app (macOS)

Run all commands from the project folder unless a step says otherwise:

```bash
cd /Users/meghnabh/Downloads/Research-Assistance-Tool-main
```

If your copy of the project is somewhere else, `cd` to that folder instead.

## 1. What you need installed

| Tool | Version | Check with |
|---|---|---|
| Python | 3.11 (the project needs 3.10 or later) | `python3.11 --version` |
| Node.js and npm | 20.19+ or 22.12+ | `node --version` |
| Ollama | any recent version | `ollama --version` |

## 2. First-time setup (once only)

### Python environment

```bash
# Skip the first line if the .venv-fresh311 folder already exists
python3.11 -m venv .venv-fresh311

source .venv-fresh311/bin/activate
pip install -r requirements.txt
pip install -e .
python -m playwright install chromium
```

### Settings file

```bash
# Creates .env only if you don't already have one
[ -f .env ] || cp .env.example .env
open -e .env
```

In `.env`, set `APP_LOGIN_PASSWORD` to a password of your choice.

### Frontend packages

```bash
cd frontend
npm install
cd ..
```

### Local AI model

```bash
ollama pull qwen2.5:3b
```

If this says it cannot connect, start Ollama first (see Terminal 1 below).

## 3. Start the app

Use a separate terminal window for each part, and leave them open.

### Terminal 1: Ollama

```bash
ollama serve
```

An `address already in use` error means Ollama is already running. That is fine.

### Terminal 2: backend (FastAPI, port 8000)

```bash
cd /Users/meghnabh/Downloads/Research-Assistance-Tool-main
source .venv-fresh311/bin/activate
uvicorn research_assistant.api:app --host 127.0.0.1 --port 8000
```

### Terminal 3: frontend (React, port 5173)

```bash
cd /Users/meghnabh/Downloads/Research-Assistance-Tool-main/frontend
npm run dev
```

### Open it in the browser

```bash
open http://127.0.0.1:5173
```

Log in with username `admin` and the `APP_LOGIN_PASSWORD` from `.env`.



## 4. Check that it is running

```bash
curl http://127.0.0.1:8000/api/health        # backend: {"status":"ok"}
curl -I http://127.0.0.1:5173                # frontend: HTTP/1.1 200 OK
curl http://127.0.0.1:11434/api/tags         # Ollama: lists qwen2.5:3b
```

## 5. Get articles into the app

A new database is empty. Either open **CURRENT / Live Scan (Admin)** and click
**Run Live Current Scan now**, or run this in a new terminal:

```bash
source .venv-fresh311/bin/activate
python -m research_assistant.scheduling.cli --digest-type current
```

A scan can take 20–40+ minutes and needs Ollama and an internet connection.
The `--digest-type` option also accepts `morning`, `evening` and `manual`.

## 6. Stop the app

Press `Ctrl + C` in each terminal.

If a server was started in the background or its terminal is gone:

```bash
# See what is using the ports
lsof -nP -iTCP:8000 -sTCP:LISTEN
lsof -nP -iTCP:5173 -sTCP:LISTEN

# Stop a process, using the PID from the output above
kill <PID>
```

## 7. Common problems

| Problem | Fix |
|---|---|
| `address already in use` on port 8000 or 5173 | A copy is already running. Use it, or stop it (section 6). |
| `No module named 'research_assistant'` or `uvicorn: command not found` | Run `source .venv-fresh311/bin/activate`. If it persists, repeat the Python setup. |
| Browser says it cannot reach the API | Start the backend (Terminal 2). |
| "Login is not configured" | Set `APP_LOGIN_PASSWORD` in `.env`, then restart the backend. |
| `Invalid YAML in .../config/sources.yaml` | Check the indentation at the line named in the error. |
| You are logged out unexpectedly | The backend restarted. Log in again. |

## 8. Optional

Run the tests:

```bash
source .venv-fresh311/bin/activate
pytest
```

Use the older Streamlit interface instead of React (no backend or frontend terminal needed):

```bash
source .venv-fresh311/bin/activate
streamlit run src/research_assistant/ui/app.py
```
