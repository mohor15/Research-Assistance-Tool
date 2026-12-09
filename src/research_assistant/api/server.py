"""FastAPI layer over the same queries and actions the Streamlit UI uses.

Everything is read through `ui.dashboard_data`; no scoring, clustering or
report logic lives here. Intended for local use (bind to 127.0.0.1).
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
import subprocess
import sys
import threading
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from research_assistant.config import get_config
from research_assistant.config.loader import load_app_login_password
from research_assistant.models.digest import DigestType
from research_assistant.models.enums import AgentName, EventType
from research_assistant.models.report import Report, ReportFailure
from research_assistant.storage import Database, PersistenceService
from research_assistant.storage.repositories.current_run_lock import probe_owner_liveness
from research_assistant.ui import dashboard_data as dd
from research_assistant.utils.paths import PROJECT_ROOT

logger = logging.getLogger(__name__)

SESSION_COOKIE = "ra_session"
CSRF_HEADER = "x-requested-with"

_ENTITY_PAGES = {"peers": "peers", "ai-providers": "ai_providers", "analysts": "analysts"}
_SOURCE_CATEGORIES = (
    ("Peers", "peers"), ("AI Providers", "ai_providers"), ("Analysts", "analysts"),
    ("Secondary Sources", "secondary_sources"),
)


@lru_cache(maxsize=None)
def _service_for(path: str) -> PersistenceService:
    database = Database(Path(path))
    database.initialize()
    return PersistenceService(database)


def get_service() -> PersistenceService:
    configured = os.environ.get("RESEARCH_DB_PATH") or get_config().settings.storage.database_path
    return _service_for(str(PROJECT_ROOT / configured))


class _State:
    """Process memory only, mirroring what Streamlit kept in session state."""

    def __init__(self) -> None:
        self.sessions: dict[str, dict] = {}
        self.scan_lock = threading.Lock()
        self.scan_proc: Optional[subprocess.Popen] = None
        self.scan_log: Optional[str] = None
        self.scan_launched_at: Optional[datetime] = None


class LoginBody(BaseModel):
    username: str
    password: str


class SelectionBody(BaseModel):
    id: str


class EmailSettingsBody(BaseModel):
    default_recipient: Optional[str] = None
    auto_delivery_enabled: Optional[bool] = None


class TranslateBody(BaseModel):
    texts: list[str]


class SendBody(BaseModel):
    recipient: Optional[str] = None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _report_payload(report):
    if isinstance(report, Report):
        return {"kind": "report", **jsonable_encoder(report)}
    if isinstance(report, ReportFailure):
        return {"kind": "failure", **jsonable_encoder(report)}
    return None


def _detail_payload(service: PersistenceService, event_id: str, *, evidence: bool = False):
    detail = dd.get_event_detail(service, event_id)
    if detail is None:
        return None
    payload = {
        "event": jsonable_encoder(detail.event),
        "research_items": jsonable_encoder(detail.research_items),
        "report": _report_payload(detail.report),
    }
    if evidence:
        payload["evidence"] = jsonable_encoder(dd.get_source_evidence(service, event_id))
    return payload


def _tier_b_payload(article, selected: set) -> dict:
    return {
        **jsonable_encoder(asdict(article)),
        "triage_confidence_label": dd.format_triage_confidence(article.triage_confidence),
        "selection_id": f"{dd.TIER_B_SELECTION_PREFIX}{article.article_id}",
        "is_selected": f"{dd.TIER_B_SELECTION_PREFIX}{article.article_id}" in selected,
    }


def _read_lock(service: PersistenceService):
    conn = service.database.connect()
    try:
        return service.current_run_lock.get(conn)
    finally:
        conn.close()


def _launch_current_scan() -> "tuple[subprocess.Popen, str]":
    """Same detached CLI subprocess the Streamlit admin page launches."""
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"current_scan_{_utcnow().strftime('%Y%m%dT%H%M%SZ')}.log"
    with open(log_path, "w", encoding="utf-8") as log_file:
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        proc = subprocess.Popen(
            [sys.executable, "-m", "research_assistant.scheduling.cli", "--digest-type", "current"],
            cwd=str(PROJECT_ROOT), stdout=log_file, stderr=log_file, stdin=subprocess.DEVNULL,
            creationflags=flags, start_new_session=sys.platform != "win32",
        )
    return proc, str(log_path)


def _scan_status(service: PersistenceService, state: _State) -> dict:
    lock = _read_lock(service)
    liveness = probe_owner_liveness(lock.owner_pid) if lock is not None else None
    running = lock is not None and liveness != "dead"
    initializing, failure = False, None
    with state.scan_lock:
        if state.scan_proc is not None:
            exit_code = state.scan_proc.poll()
            if lock is None and exit_code is None:
                initializing = True
            elif lock is None and exit_code != 0:
                failure = (
                    f"The last scan launch (pid={state.scan_proc.pid}) exited with code {exit_code} "
                    f"before starting a run. See its log: {state.scan_log}"
                )
        cooldown = (
            state.scan_launched_at is not None and (_utcnow() - state.scan_launched_at).total_seconds() < 10
        )
    return {
        "lock": None if lock is None else {
            "run_id": lock.run_id, "started_at": jsonable_encoder(lock.started_at), "liveness": liveness,
        },
        "running": running,
        "initializing": initializing,
        "startup_failure": failure,
        "can_launch": not (running or initializing or cooldown),
    }


def create_app() -> FastAPI:
    app = FastAPI(title="Nomura AI & Fintech Intelligence API", docs_url=None, redoc_url=None, openapi_url=None)
    state = _State()

    # Rejecting foreign Host headers blocks DNS-rebinding against a local server.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @app.middleware("http")
    async def require_csrf_header(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and CSRF_HEADER not in request.headers:
            return JSONResponse({"detail": "Missing request header."}, status_code=403)
        return await call_next(request)

    def session(request: Request) -> dict:
        if not get_config().settings.auth.enabled:
            return state.sessions.setdefault("anonymous", {})
        found = state.sessions.get(request.cookies.get(SESSION_COOKIE, ""))
        if found is None:
            raise HTTPException(401, "Not logged in.")
        return found

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/me")
    def me(request: Request):
        config = get_config()
        enabled = config.settings.auth.enabled
        return {
            "authenticated": not enabled or request.cookies.get(SESSION_COOKIE, "") in state.sessions,
            "auth_enabled": enabled,
            "login_configured": load_app_login_password() is not None,
            "timezone": config.settings.system.timezone,
            "current_window_hours": config.settings.research.current_window_hours,
            "event_types": [e.value for e in EventType],
        }

    @app.post("/api/login")
    def login(body: LoginBody, response: Response):
        config = get_config()
        password = load_app_login_password()
        if not password:
            raise HTTPException(503, "Login is not configured. Set APP_LOGIN_PASSWORD in .env and restart.")
        user_ok = hmac.compare_digest(body.username.encode(), config.settings.auth.username.encode())
        password_ok = hmac.compare_digest(body.password.encode(), password.encode())
        if not (user_ok and password_ok):
            raise HTTPException(401, "Invalid username or password.")
        token = secrets.token_urlsafe(32)
        state.sessions[token] = {}
        response.set_cookie(SESSION_COOKIE, token, httponly=True, samesite="strict")
        return {"authenticated": True}

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        state.sessions.pop(request.cookies.get(SESSION_COOKIE, ""), None)
        response.delete_cookie(SESSION_COOKIE)
        return {"authenticated": False}

    api = APIRouter(prefix="/api", dependencies=[Depends(session)])

    @api.get("/current")
    def current(service: PersistenceService = Depends(get_service)):
        config = get_config()
        view = dd.get_latest_current_intelligence(service, config)
        run = dd.get_latest_run_for_digest_type(service, DigestType.CURRENT)
        articles, omitted = ([], 0) if run is None else dd.get_current_tier_b_pending(service, config, run.run_id)
        selected = set(dd.get_newsletter_selection(service))
        return {
            "has_snapshot": view.status == dd.CURRENT_STATUS_OK,
            "view": jsonable_encoder(asdict(view)),
            "tier_b": [_tier_b_payload(a, selected) for a in articles],
            "tier_b_omitted": omitted,
        }

    @api.get("/newsletter")
    def newsletter(request: Request, service: PersistenceService = Depends(get_service)):
        from research_assistant.reporting.tier_b_newsletter_resolution import is_content_sufficient_for_report

        config = get_config()
        items = []
        for selection_id in dd.get_newsletter_selection(service):
            if selection_id.startswith(dd.TIER_B_SELECTION_PREFIX):
                article_id = selection_id[len(dd.TIER_B_SELECTION_PREFIX):]
                article = dd.get_tier_b_article_detail(service, config, article_id)
                items.append({
                    "id": selection_id, "tier": "B",
                    "title": (article.title or article.url) if article else selection_id,
                    "needs_fetch": is_content_sufficient_for_report(service, config, article_id) is False,
                })
            else:
                detail = dd.get_event_detail(service, selection_id)
                items.append({
                    "id": selection_id, "tier": "A",
                    "title": detail.event.canonical_title if detail else selection_id,
                    "needs_fetch": False,
                })
        generated = session(request).get("newsletter")
        return {
            "items": items,
            "generated": None if generated is None or not items else {
                "markdown": generated["markdown"],
                "stale": generated["ids"] != [i["id"] for i in items],
            },
        }

    @api.post("/newsletter/toggle")
    def toggle(body: SelectionBody, service: PersistenceService = Depends(get_service)):
        return {"selected": dd.toggle_newsletter_selection(service, body.id)}

    @api.post("/newsletter/fetch")
    def fetch_article(body: SelectionBody, service: PersistenceService = Depends(get_service)):
        from research_assistant.reporting.tier_b_newsletter_resolution import fetch_full_article_for_tier_b

        article_id = body.id.removeprefix(dd.TIER_B_SELECTION_PREFIX)
        result = fetch_full_article_for_tier_b(service, get_config(), article_id)
        if result.status == "improved":
            return {"level": "success", "message": f"Got more content ({result.new_text_chars} chars). Ready for report generation."}
        if result.status == "no_improvement":
            return {"level": "info", "message": "The live page didn't yield more usable text than what's already stored."}
        return {"level": "warning", "message": f"Could not fetch more content ({result.detail or result.status})."}

    @api.post("/newsletter/regenerate")
    def regenerate(body: SelectionBody, service: PersistenceService = Depends(get_service)):
        from research_assistant.reporting.tier_a_report_regeneration import regenerate_tier_a_report

        result = regenerate_tier_a_report(service, get_config(), body.id)
        if result is None:
            return {"level": "warning", "message": "That event could no longer be found."}
        if isinstance(result, Report):
            return {"level": "success", "message": "Report regenerated."}
        return {"level": "warning", "message": f"Regeneration failed ({getattr(result, 'reason', 'unknown')})."}

    @api.post("/newsletter/generate")
    def generate(request: Request, service: PersistenceService = Depends(get_service)):
        config = get_config()
        ids = dd.get_newsletter_selection(service)
        if not ids:
            raise HTTPException(400, "Nothing is selected.")
        tier_b_ids = [i[len(dd.TIER_B_SELECTION_PREFIX):] for i in ids if i.startswith(dd.TIER_B_SELECTION_PREFIX)]
        resolutions, warning = {}, None
        if tier_b_ids:
            try:
                from research_assistant.reporting.tier_b_newsletter_resolution import resolve_tier_b_reports

                resolutions = resolve_tier_b_reports(service, config, tier_b_ids)
            except Exception:
                logger.exception("api: Tier B report resolution failed")
                warning = "Could not generate full Tier B reports this time; showing excerpts instead."
        markdown = dd.render_newsletter_markdown(service, ids, config, tier_b_reports=resolutions)
        session(request)["newsletter"] = {"markdown": markdown, "ids": list(ids), "tier_b": resolutions}
        return {"markdown": markdown, "warning": warning}

    def generated_newsletter(request: Request) -> dict:
        generated = session(request).get("newsletter")
        if generated is None:
            raise HTTPException(409, "Generate the newsletter first.")
        return generated

    def _translator():
        from research_assistant.llm.client import create_ollama_client

        return create_ollama_client(get_config())

    @api.post("/translate")
    def translate(body: TranslateBody):
        from research_assistant.llm.translate import translate_texts

        if len(body.texts) > 100 or sum(len(t) for t in body.texts) > 60_000:
            raise HTTPException(413, "Too much text to translate at once.")
        return {"texts": translate_texts(_translator(), body.texts)}

    @api.post("/newsletter/translate")
    def translate_newsletter(generated: dict = Depends(generated_newsletter)):
        from research_assistant.llm.translate import translate_markdown

        return {"markdown": translate_markdown(_translator(), generated["markdown"])}

    @api.get("/newsletter/pdf")
    def newsletter_pdf(lang: str = "en", generated: dict = Depends(generated_newsletter)):
        from research_assistant.reporting.newsletter_pdf import render_newsletter_pdf

        markdown = generated["markdown"]
        if lang == "ja":
            from research_assistant.llm.translate import translate_markdown

            markdown = translate_markdown(_translator(), markdown)
        return Response(
            render_newsletter_pdf(markdown, japanese=lang == "ja"), media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="agentic_ai_research_newsletter.pdf"'},
        )

    @api.get("/email/settings")
    def email_settings(service: PersistenceService = Depends(get_service)):
        return asdict(dd.get_email_settings_view(service, get_config()))

    @api.post("/email/settings")
    def update_email_settings(body: EmailSettingsBody, service: PersistenceService = Depends(get_service)):
        config = get_config()
        if body.default_recipient is not None:
            if not dd.is_valid_email_address(body.default_recipient):
                raise HTTPException(400, "Not a valid email address.")
            dd.set_email_default_recipient(service, body.default_recipient)
        if body.auto_delivery_enabled is not None:
            dd.set_email_auto_delivery_enabled(service, body.auto_delivery_enabled, config)
        return asdict(dd.get_email_settings_view(service, config))

    @api.post("/email/send")
    def send_email(body: SendBody, request: Request, service: PersistenceService = Depends(get_service)):
        config = get_config()
        generated = generated_newsletter(request)
        if generated["ids"] != dd.get_newsletter_selection(service):
            raise HTTPException(409, "Selection changed since this newsletter was generated. Regenerate before sending.")
        view = dd.get_email_settings_view(service, config)
        if not view.smtp_configured:
            raise HTTPException(400, "Email delivery is not configured.")
        recipient = body.recipient or view.default_recipient
        if not dd.is_valid_email_address(recipient):
            raise HTTPException(400, "Not a valid email address.")
        result = dd.send_newsletter_email(
            service, config, event_ids=generated["ids"], recipient=recipient, tier_b_reports=generated["tier_b"],
        )
        if result is None or result.status != "sent":
            reason = result.failure_reason if result is not None else "unknown error"
            raise HTTPException(502, f"Failed to send to {recipient}: {reason}")
        return {"message": f"Newsletter sent to {recipient}."}

    @api.get("/dashboard")
    def dashboard(
        days: int = 30, company: str = "", event_type: str = "", min_relevance: float = 0.0,
        min_confidence: float = 0.0, service: PersistenceService = Depends(get_service),
    ):
        config = get_config()
        now = _utcnow()
        try:
            parsed_type = EventType(event_type) if event_type else None
        except ValueError:
            raise HTTPException(400, "Unknown event type.")
        activity = dd.get_market_activity(service)
        return jsonable_encoder({
            "scheduler": dd.get_scheduler_status(service),
            "last_run": dd.get_latest_run_summary(service),
            "latest": dd.get_latest_intelligence(service, limit=20),
            "by_event_type": activity["by_event_type"],
            "by_company": activity["by_company"],
            "high_relevance": dd.get_high_relevance_events(service, min_relevance=0.5, limit=50),
            "filtered": dd.search_events(
                service, since=now - timedelta(days=max(1, min(days, 3650))), until=now,
                company=company or None, event_type=parsed_type,
                min_relevance=min_relevance or None, min_confidence=min_confidence or None, limit=200,
            ),
            "timezone": config.settings.system.timezone,
        })

    @api.get("/events/{event_id}")
    def event_detail(event_id: str, service: PersistenceService = Depends(get_service)):
        payload = _detail_payload(service, event_id, evidence=True)
        if payload is None:
            raise HTTPException(404, "Event not found.")
        return payload

    @api.get("/digest/{kind}")
    def digest(kind: str, service: PersistenceService = Depends(get_service)):
        from research_assistant.scheduling.period import compute_digest_period

        if kind not in ("morning", "evening"):
            raise HTTPException(404, "Unknown digest.")
        digest_type = DigestType(kind)
        config, now = get_config(), _utcnow()
        start, end = compute_digest_period(digest_type, now, config)
        found = dd.get_operational_digest(service, digest_type, config, now=now)
        events = [] if found is None else [_detail_payload(service, i) for i in found.events]
        return jsonable_encoder({
            "expected_start": start, "expected_end": end, "digest": found,
            "events": [e for e in events if e is not None],
        })

    @api.get("/startups")
    def startups(service: PersistenceService = Depends(get_service)):
        return jsonable_encoder(dd.search_events(service, agent=AgentName.STARTUP.value, limit=100))

    @api.get("/entities/{page}")
    def entities(page: str, days: int = 7, service: PersistenceService = Depends(get_service)):
        if page not in _ENTITY_PAGES:
            raise HTTPException(404, "Unknown page.")
        now = _utcnow()
        since = now - timedelta(days=max(1, min(days, 3650)))
        entries = getattr(get_config().sources, _ENTITY_PAGES[page])
        statuses = dd.get_entity_statuses(service, entries, since=since, until=now)
        return jsonable_encoder({
            "since": since, "until": now,
            "entities": [
                {
                    **asdict(status),
                    "articles": dd.get_entity_articles(service, entry.name, since=since, until=now)
                    if status.articles_retrieved else [],
                }
                for entry, status in zip(entries, statuses)
            ],
        })

    @api.get("/sources")
    def sources():
        registry = get_config().sources
        return [
            {"category": label, "sources": [{"name": e.name, "urls": e.urls} for e in getattr(registry, key)]}
            for label, key in _SOURCE_CATEGORIES
        ]

    @api.get("/themes")
    def themes(service: PersistenceService = Depends(get_service)):
        digests = dd.get_recent_digests(service, limit=10)
        seen = {}
        for found in digests:
            for theme in found.themes:
                seen.setdefault(theme.label, theme)
        return {"has_digests": bool(digests), "themes": jsonable_encoder(list(seen.values()))}

    @api.get("/admin/current")
    def admin_current(service: PersistenceService = Depends(get_service)):
        found = dd.get_latest_digest(service, DigestType.CURRENT)
        events = [] if found is None else [_detail_payload(service, i) for i in found.events]
        return {
            "scan": _scan_status(service, state),
            "last_run": jsonable_encoder(dd.get_latest_run_for_digest_type(service, DigestType.CURRENT)),
            "has_digest": found is not None,
            "events": [e for e in events if e is not None],
        }

    @api.post("/admin/scan")
    def start_scan(service: PersistenceService = Depends(get_service)):
        if os.environ.get("RESEARCH_DB_PATH"):
            raise HTTPException(409, "Scans are disabled while a database override is active.")
        if not _scan_status(service, state)["can_launch"]:
            raise HTTPException(409, "A scan is already running or starting.")
        with state.scan_lock:
            if state.scan_proc is not None and state.scan_proc.poll() is None and _read_lock(service) is None:
                raise HTTPException(409, "A scan is already starting.")
            try:
                state.scan_proc, state.scan_log = _launch_current_scan()
            except OSError as exc:
                logger.exception("api: failed to launch the CURRENT scan")
                raise HTTPException(500, f"Failed to launch the CURRENT scan: {exc}")
            state.scan_launched_at = _utcnow()
            return {
                "message": f"CURRENT scan launched in the background (pid={state.scan_proc.pid}). "
                f"It can take 20-40+ minutes. Log: {state.scan_log}",
            }

    @api.get("/explorer/runs")
    def explorer_runs(service: PersistenceService = Depends(get_service)):
        return jsonable_encoder(dd.get_current_run_options(service, limit=20))

    @api.get("/explorer/runs/{run_id}")
    def explorer_run(run_id: str, service: PersistenceService = Depends(get_service)):
        data = dd.get_current_scan_explorer(service, get_config(), run_id)
        if data is None:
            raise HTTPException(404, "Could not load this run.")
        return {
            **jsonable_encoder(asdict(data)),
            "budget_messages": dd.get_run_diagnostic_messages(service, data.run_id, contains="top_k="),
        }

    @api.get("/explorer/articles/{article_id}")
    def explorer_article(article_id: str, service: PersistenceService = Depends(get_service)):
        detail = dd.get_scan_article_detail(service, get_config(), article_id)
        if detail is None:
            raise HTTPException(404, "Article not found.")
        return jsonable_encoder(asdict(detail))

    app.include_router(api)
    return app


app = create_app()
