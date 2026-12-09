import { useCallback, useEffect, useState } from "react";
import Admin from "./Admin.jsx";
import { api } from "./api.js";
import Current from "./Current.jsx";
import { Dashboard, Digest, Entities, Sources, Startups, Themes } from "./pages.jsx";
import { lookup, subscribe } from "./translate.jsx";
import { Alert, Caption, Card, Language, Meta, TRANSLATIONS, useLanguage } from "./ui.jsx";

const PAGES = [
  ["current", "CURRENT", () => <Current />, "Intelligence"],
  ["morning", "Morning Digest", () => <Digest key="morning" kind="morning" />, "Intelligence"],
  ["evening", "Evening Digest", () => <Digest key="evening" kind="evening" />, "Intelligence"],
  ["dashboard", "Dashboard", () => <Dashboard />, "Intelligence"],
  ["peers", "Peers", () => <Entities key="peers" page="peers" title="Peers" subtitle="Competitors and peer institutions" />, "Coverage"],
  ["ai-providers", "AI Providers", () => <Entities key="ai" page="ai-providers" title="AI Providers" subtitle="Foundation-model and AI platform vendors" />, "Coverage"],
  ["startups", "Startups", () => <Startups />, "Coverage"],
  ["analysts", "Analysts", () => <Entities key="analysts" page="analysts" title="Analysts" subtitle="Research houses and sell-side coverage" />, "Coverage"],
  ["themes", "Cross-Market Themes", () => <Themes />, "Coverage"],
  ["sources", "Sources", () => <Sources />, "Coverage"],
  ["admin", "CURRENT / Live Scan (Admin)", () => <Admin />, "Operations"],
];
const DEFAULT_PAGE = "admin";

const ICONS = {
  current: "M13 2 3 14h7l-1 8 10-12h-7l1-8z",
  morning: "M12 3v2m0 14v2M5 12H3m18 0h-2M6.3 6.3 4.9 4.9m14.2 14.2-1.4-1.4M17.7 6.3l1.4-1.4M6.3 17.7l-1.4 1.4M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8z",
  evening: "M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z",
  dashboard: "M3 3h8v10H3zM13 3h8v6h-8zM13 11h8v10h-8zM3 15h8v6H3z",
  peers: "M17 21v-2a4 4 0 0 0-4-4H7a4 4 0 0 0-4 4v2M10 11a4 4 0 1 0 0-8 4 4 0 0 0 0 8zM21 21v-2a4 4 0 0 0-3-3.9M16 3.1a4 4 0 0 1 0 7.8",
  "ai-providers": "M9 3v2M15 3v2M9 19v2M15 19v2M3 9h2M3 15h2M19 9h2M19 15h2M7 5h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2zM9 9h6v6H9z",
  startups: "M4.5 16.5c-1.5 1.3-2 5-2 5s3.7-.5 5-2c.7-.8.7-2.1-.1-2.9a2.2 2.2 0 0 0-2.9-.1zM12 15l-3-3a22 22 0 0 1 2-3.9A12.9 12.9 0 0 1 22 2c0 2.7-.8 7.5-6 11a22 22 0 0 1-4 2z",
  analysts: "M3 3v18h18M7 14l4-4 4 4 5-6",
  themes: "M12 2 2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5",
  sources: "M4 19.5A2.5 2.5 0 0 1 6.5 17H20M4 19.5V5a2 2 0 0 1 2-2h14v14H6.5A2.5 2.5 0 0 0 4 19.5z",
  admin: "M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6zM19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z",
};
const Icon = ({ name }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={ICONS[name]} /></svg>
);
const Brand = () => {
  const { t } = useLanguage();
  return (
    <div className="brand">
      <div className="brand-mark">A</div>
      <div><div className="brand-name">Agentic AI</div><div className="brand-sub">{t("Research Tool")}</div></div>
    </div>
  );
};

function Login({ meta, onDone }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState(null);
  const { t } = useLanguage();
  const submit = async (e) => {
    e.preventDefault();
    try {
      await api("/login", { method: "POST", body: { username, password } });
      window.location.hash = DEFAULT_PAGE;
      await onDone();
    } catch (err) {
      setError(err.message);
    }
  };
  return (
    <div className="login-shell">
      <section className="login-hero">
        <Brand />
        <div>
          <h2>{t("Autonomous research, distilled for decisions.")}</h2>
          <p>{t("Track peers, AI providers, startups and analysts in one workspace, from daily digests to a ready-to-send newsletter.")}</p>
          <ul className="hero-points">
            <li>{t("Twice-daily digests ranked by relevance and confidence")}</li>
            <li>{t("Full source evidence behind every development")}</li>
            <li>{t("One-click newsletter in English and Japanese")}</li>
          </ul>
        </div>
        <div className="hero-foot">{t("Internal use only. Access is monitored.")}</div>
      </section>
      <section className="login-panel">
        <div className="login-box">
          <Brand />
          <h1>{t("Log in")}</h1>
          <p className="lead">{t("Sign in to continue to your workspace.")}</p>
          {!meta.login_configured && <Alert level="error">{t("Login is not configured yet")} — APP_LOGIN_PASSWORD (.env)</Alert>}
          <Card>
            <form onSubmit={submit}>
              <label className="field"><span>{t("Username")}</span><input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" autoFocus /></label>
              <label className="field"><span>{t("Password")}</span><input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" /></label>
              {error && <Alert level="error">{error}</Alert>}
              <button className="button primary" disabled={!meta.login_configured}>{t("Log in")}</button>
            </form>
          </Card>
        </div>
      </section>
    </div>
  );
}

export default function App() {
  const [meta, setMeta] = useState(null);
  const [error, setError] = useState(null);
  const [hash, setHash] = useState(window.location.hash.slice(1));
  const [language, setLanguage] = useState(() => localStorage.getItem("ra-language") === "ja" ? "ja" : "en");
  const [, bump] = useState(0);
  useEffect(() => subscribe(() => bump((n) => n + 1)), []);
  // Dictionary first; anything unknown falls back to the cached/queued LLM translator.
  const t = (text) => (language === "ja" && typeof text === "string" && text ? (TRANSLATIONS[text] ?? lookup(text)) : text);
  const tf = (text, vars = {}) => t(text).replace(/\{(\w+)\}/g, (_, k) => vars[k] ?? "");
  const languageValue = {
    language,
    setLanguage: (next) => {
      localStorage.setItem("ra-language", next);
      document.documentElement.lang = next;
      setLanguage(next);
    },
    t,
    tf,
  };
  useEffect(() => { document.documentElement.lang = language; document.title = language === "ja" ? TRANSLATIONS["Agentic AI Research Tool"] : "Agentic AI Research Tool"; }, [language]);
  const load = useCallback(() => api("/me").then((m) => { setMeta(m); setError(null); }).catch((e) => setError(e.message)), []);

  useEffect(() => {
    load();
    const onHash = () => setHash(window.location.hash.slice(1));
    window.addEventListener("hashchange", onHash);
    window.addEventListener("ra-logout", load);
    return () => { window.removeEventListener("hashchange", onHash); window.removeEventListener("ra-logout", load); };
  }, [load]);

  if (!meta) return <Language.Provider value={languageValue}><main className="login-status">{error ? <><Alert level="error">{t("Cannot reach the API")}: {error}</Alert><Caption>{t("Check that the backend is running on port 8000.")}</Caption></> : <Caption><span className="spinner" />{t("Loading…")}</Caption>}</main></Language.Provider>;
  if (!meta.authenticated) return <Language.Provider value={languageValue}><Login meta={meta} onDone={load} /></Language.Provider>;

  const [key, , render] = PAGES.find(([k]) => k === hash) ?? PAGES.find(([k]) => k === DEFAULT_PAGE);
  return (
    <Language.Provider value={languageValue}>
      <Meta.Provider value={meta}>
        <div className="layout">
          <nav>
            <Brand />
            {["Intelligence", "Coverage", "Operations"].map((group) => (
              <div key={group} className="nav-group">
                <div className="section-label">{t(group)}</div>
                {PAGES.filter(([, , , g]) => g === group).map(([k, label]) => <a key={k} href={`#${k}`} className={k === key ? "active" : ""} aria-current={k === key ? "page" : undefined}><Icon name={k} />{t(label)}</a>)}
              </div>
            ))}
            <div className="nav-footer">
              <div className="language-toggle" role="group" aria-label="Language">
                <button type="button" className={language === "en" ? "active" : ""} onClick={() => languageValue.setLanguage("en")}>English</button>
                <button type="button" className={language === "ja" ? "active" : ""} onClick={() => languageValue.setLanguage("ja")}>日本語</button>
              </div>
              {meta.auth_enabled && <button className="button" onClick={() => api("/logout", { method: "POST" }).then(load)}>{t("Log out")}</button>}
            </div>
          </nav>
          <main>
            <header className="topbar">
              <div className="crumbs"><h1>{t("Agentic AI Research Tool")}</h1><span className="sep">/</span><b>{t(PAGES.find(([k]) => k === key)[1])}</b></div>
              <span className="status-chip">{t("Live")}</span>
            </header>
            {render()}
          </main>
        </div>
      </Meta.Provider>
    </Language.Provider>
  );
}
