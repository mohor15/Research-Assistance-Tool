import { useCallback, useEffect, useState } from "react";
import Admin from "./Admin.jsx";
import { api } from "./api.js";
import Current from "./Current.jsx";
import { Dashboard, Digest, Entities, Sources, Startups, Themes } from "./pages.jsx";
import { Alert, Caption, Card, Language, Meta, TRANSLATIONS, useLanguage } from "./ui.jsx";

const PAGES = [
  ["current", "CURRENT", () => <Current />],
  ["morning", "Morning Digest", () => <Digest key="morning" kind="morning" />],
  ["evening", "Evening Digest", () => <Digest key="evening" kind="evening" />],
  ["dashboard", "Dashboard", () => <Dashboard />],
  ["peers", "Peers", () => <Entities key="peers" page="peers" title="Peers" />],
  ["ai-providers", "AI Providers", () => <Entities key="ai" page="ai-providers" title="AI Providers" />],
  ["startups", "Startups", () => <Startups />],
  ["analysts", "Analysts", () => <Entities key="analysts" page="analysts" title="Analysts" />],
  ["themes", "Cross-Market Themes", () => <Themes />],
  ["sources", "Sources", () => <Sources />],
  ["admin", "CURRENT / Live Scan (Admin)", () => <Admin />],
];
const DEFAULT_PAGE = "admin";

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
    <main className="login">
      <h1>{t("NOMURA AI & FINTECH INTELLIGENCE")}</h1>
      <h3>{t("Log in")}</h3>
      {!meta.login_configured && <Alert level="error">{t("Login is not configured yet")} — set APP_LOGIN_PASSWORD in this project's .env file, then restart the app.</Alert>}
      <Card>
        <form onSubmit={submit}>
          <label className="field"><span>{t("Username")}</span><input value={username} onChange={(e) => setUsername(e.target.value)} autoComplete="username" /></label>
          <label className="field"><span>{t("Password")}</span><input type="password" value={password} onChange={(e) => setPassword(e.target.value)} autoComplete="current-password" /></label>
          {error && <Alert level="error">{error}</Alert>}
          <button className="button primary" disabled={!meta.login_configured}>{t("Log in")}</button>
        </form>
      </Card>
    </main>
  );
}

export default function App() {
  const [meta, setMeta] = useState(null);
  const [error, setError] = useState(null);
  const [hash, setHash] = useState(window.location.hash.slice(1));
  const [language, setLanguage] = useState(() => localStorage.getItem("ra-language") === "ja" ? "ja" : "en");
  const t = (text) => language === "ja" ? (TRANSLATIONS[text] ?? text) : text;
  const languageValue = {
    language,
    setLanguage: (next) => {
      localStorage.setItem("ra-language", next);
      setLanguage(next);
    },
    t,
  };
  const load = useCallback(() => api("/me").then((m) => { setMeta(m); setError(null); }).catch((e) => setError(e.message)), []);

  useEffect(() => {
    load();
    const onHash = () => setHash(window.location.hash.slice(1));
    window.addEventListener("hashchange", onHash);
    window.addEventListener("ra-logout", load);
    return () => { window.removeEventListener("hashchange", onHash); window.removeEventListener("ra-logout", load); };
  }, [load]);

  if (!meta) return <Language.Provider value={languageValue}><main className="login">{error ? <><Alert level="error">{t("Cannot reach the API")}: {error}</Alert><Caption>{t("Check that the backend is running on port 8000.")}</Caption></> : <Caption>{t("Loading…")}</Caption>}</main></Language.Provider>;
  if (!meta.authenticated) return <Language.Provider value={languageValue}><Login meta={meta} onDone={load} /></Language.Provider>;

  const [key, , render] = PAGES.find(([k]) => k === hash) ?? PAGES.find(([k]) => k === DEFAULT_PAGE);
  return (
    <Language.Provider value={languageValue}>
      <Meta.Provider value={meta}>
        <div className="layout">
          <nav>
            <div className="language-toggle" role="group" aria-label="Language">
              <button type="button" className={language === "en" ? "active" : ""} onClick={() => languageValue.setLanguage("en")}>English</button>
              <button type="button" className={language === "ja" ? "active" : ""} onClick={() => languageValue.setLanguage("ja")}>日本語</button>
            </div>
            {meta.auth_enabled && <button className="button" onClick={() => api("/logout", { method: "POST" }).then(load)}>{t("Log out")}</button>}
            <div className="section-label">{t("Navigation")}</div>
            {PAGES.map(([k, label]) => <a key={k} href={`#${k}`} className={k === key ? "active" : ""}>{t(label)}</a>)}
          </nav>
          <main>
            <h1>{t("NOMURA AI & FINTECH INTELLIGENCE")}</h1>
            {render()}
          </main>
        </div>
      </Meta.Provider>
    </Language.Provider>
  );
}
