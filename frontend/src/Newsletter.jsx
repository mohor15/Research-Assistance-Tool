import { useEffect, useState } from "react";
import { api, useApi } from "./api.js";
import { TranslatedMarkdown, useTranslate } from "./translate.jsx";
import { Alert, Caption, Card, Expander, Loading, useAction, useLanguage } from "./ui.jsx";

function DeliverySettings({ settings, reload }) {
  const action = useAction();
  const { t } = useLanguage();
  const [recipient, setRecipient] = useState(settings.default_recipient);
  useEffect(() => setRecipient(settings.default_recipient), [settings.default_recipient]);
  const save = (body, message) => action.run("save", async () => {
    await api("/email/settings", { method: "POST", body });
    await reload();
    return { message };
  });
  return (
    <Expander title={t("Automatic digest email delivery settings")}>
      <Caption>
        {t("Successfully generated CURRENT/Morning/Evening digests are automatically emailed to this address.")}
        {!settings.smtp_configured && ` ${t("(SMTP is not configured yet, so delivery is currently inactive.)")}`}
      </Caption>
      <p><b>{t("Current recipient")}:</b> <code>{settings.default_recipient}</code></p>
      <label className="check">
        <input type="checkbox" checked={settings.auto_delivery_enabled} onChange={(e) => save({ auto_delivery_enabled: e.target.checked }, t("Setting saved."))} />
        {t("Automatic delivery enabled")}
      </label>
      <label className="field"><span>{t("Change default recipient")}</span><input value={recipient} onChange={(e) => setRecipient(e.target.value)} /></label>
      <button className="button" onClick={() => save({ default_recipient: recipient }, `${t("Current recipient")}: ${recipient}`)}>{t("Save recipient")}</button>
      {action.notice}
    </Expander>
  );
}

function SendControls({ settings }) {
  const action = useAction();
  const { t } = useLanguage();
  const [other, setOther] = useState("");
  const send = (recipient) => action.run("send", () => api("/email/send", { method: "POST", body: { recipient } }));
  const disabled = !settings.smtp_configured || action.busy !== null;
  return (
    <>
      <h3>{t("Email this newsletter")}</h3>
      {!settings.smtp_configured && <Caption>{t("Email delivery is not configured yet (SMTP settings/credentials are missing) — sending is disabled.")}</Caption>}
      <div className="grid two">
        <div>
          <p><b>{t("Send to myself")}</b><br /><code>{settings.default_recipient}</code></p>
          <button className="button primary" disabled={disabled} onClick={() => send(null)}>{t("Send to myself")}</button>
        </div>
        <div>
          <label className="field"><span>{t("Send to someone else")}</span><input type="email" placeholder="name@example.com" value={other} onChange={(e) => setOther(e.target.value)} /></label>
          <button className="button" disabled={disabled || !other.includes("@")} onClick={() => send(other)}>{t("Send to this address")}</button>
        </div>
      </div>
      {action.notice}
    </>
  );
}

function Preview({ items, details, generated }) {
  const { t, language } = useLanguage();
  const [tr] = useTranslate();
  const today = new Date().toLocaleDateString(language === "ja" ? "ja-JP" : undefined, { year: "numeric", month: "long", day: "numeric" });
  return (
    <article className="nl-paper">
      <header className="nl-masthead">
        <div className="nl-brand">{t("AGENTIC AI")}</div>
        <div className="nl-title">{t("Research Tool")}</div>
        <div className="nl-date">{today}</div>
      </header>
      {generated ? (
        <>
          {generated.stale && <div className="alert alert-warning">{t("Selection changed since this newsletter was generated — regenerate to refresh.")}</div>}
          <div className="markdown"><TranslatedMarkdown>{generated.markdown}</TranslatedMarkdown></div>
        </>
      ) : items.length === 0 ? (
        <div className="empty-state">{t("Select one or more developments to generate a newsletter.")}</div>
      ) : (
        <>
          <div className="nl-draft-note">{t("Draft outline — press “Generate Newsletter” to write the full report.")}</div>
          {items.map((item, i) => {
            const d = details[item.id] ?? {};
            return (
              <section className="nl-story" key={item.id}>
                <div className="nl-story-num">{String(i + 1).padStart(2, "0")}</div>
                <div>
                  <h4>{tr(item.title)}</h4>
                  {d.source && <div className="nl-story-meta">{d.source}</div>}
                  {d.summary && <p>{tr(d.summary)}</p>}
                </div>
              </section>
            );
          })}
        </>
      )}
    </article>
  );
}

function Steps({ items, generated, tab, setTab, split }) {
  const { t } = useLanguage();
  const fresh = generated && !generated.stale;
  const steps = [
    ["selection", t("Select"), items.length > 0, tab === "selection"],
    ["preview", t("Generate"), Boolean(fresh), tab === "preview" && !fresh],
    ["share", t("Share"), false, tab === "preview" && Boolean(fresh)],
  ];
  return (
    <ol className="nl-steps">
      {steps.map(([key, label, done, active], i) => (
        <li key={key} className={`${done ? "done" : ""} ${active || (split && !done && i === (items.length ? (fresh ? 2 : 1) : 0)) ? "active" : ""}`}>
          <button type="button" disabled={key === "share" && !fresh} onClick={() => setTab(key === "selection" ? "selection" : "preview")}>
            <span className="step-dot">{done ? "✓" : i + 1}</span>{label}
          </button>
        </li>
      ))}
    </ol>
  );
}

export default function Newsletter({ state, refresh, details = {}, mode = "normal", setMode = () => {}, demo = false, onDemoRemove }) {
  const { t, tf, language } = useLanguage();
  const [tr] = useTranslate();
  const settings = useApi("/email/settings");
  const action = useAction();
  const [tab, setTab] = useState("selection");
  const post = (key, path, body) => demo ? (key === "remove" && onDemoRemove(body.id)) : action.run(key, async () => {
    const result = await api(path, { method: "POST", body });
    await refresh();
    if (key === "generate") setTab("preview");
    return result;
  });
  const download = (markdown) => {
    const url = URL.createObjectURL(new Blob([markdown], { type: "text/markdown" }));
    Object.assign(document.createElement("a"), { href: url, download: "agentic_ai_research_newsletter.md" }).click();
    URL.revokeObjectURL(url);
  };
  const busy = action.busy !== null;
  const split = mode !== "normal";
  const showSel = split || tab === "selection";
  const showPrev = split || tab === "preview";
  return (
    <section className={`newsletter-panel mode-${mode}`}>
      <div className="nl-header">
        <div>
          <div className="eyebrow">{t("Curated from live scans")}</div>
          <h2>{t("Newsletter")} <span className="live-dot" title={t("Live preview")} /></h2>
        </div>
        <div className="nl-window-controls">
          <button className="icon-btn" title={t(mode === "wide" ? "Shrink panel" : "Widen panel")} aria-label={t(mode === "wide" ? "Shrink panel" : "Widen panel")} onClick={() => setMode(mode === "wide" ? "normal" : "wide")}>{mode === "wide" ? "⇥" : "⇤"}</button>
          <button className="icon-btn" title={t(mode === "full" ? "Exit full screen (Esc)" : "Full screen")} aria-label={t(mode === "full" ? "Exit full screen (Esc)" : "Full screen")} onClick={() => setMode(mode === "full" ? "normal" : "full")}>{mode === "full" ? "✕" : "⤢"}</button>
        </div>
      </div>
      <Loading state={state}>
        {({ items, generated }) => (
          <>
            <Steps items={items} generated={generated} tab={tab} setTab={setTab} split={split} />
            <div className="nl-body">
              {!split && <div className="nl-tabs" role="tablist">
                <button role="tab" aria-selected={tab === "selection"} className={tab === "selection" ? "active" : ""} onClick={() => setTab("selection")}>
                  {t("Selection")} <span className="pill">{items.length}</span>
                </button>
                <button role="tab" aria-selected={tab === "preview"} className={tab === "preview" ? "active" : ""} onClick={() => setTab("preview")}>
                  {t("Preview")}{generated && !generated.stale && <span className="tab-check">✓</span>}
                </button>
              </div>}
              <div className={split ? "nl-cols" : ""}>
                {showSel && <div className="nl-col">
                  {split && <div className="nl-col-title">{t("Selection")} <span className="pill">{items.length}</span></div>}
                  {items.length === 0 ? (
                    <div className="empty-state">
                      <div className="empty-icon">📰</div>
                      <b>{t("Your newsletter is empty")}</b>
                      <p>{t("Click “+ Add to Newsletter” on any development in the feed to include it here.")}</p>
                    </div>
                  ) : items.map((item) => {
                    const d = details[item.id] ?? {};
                    return (
                      <div className="nl-item" key={item.id}>
                        <div className="nl-item-head">
                          <span className="nl-item-tags">
                            <span className={`tier tier-${item.tier.toLowerCase()}`}>{t(`Tier ${item.tier}`)}</span>
                            {d.source && <span className="nl-source">{d.source}</span>}
                          </span>
                          <button className="icon-btn sm" title={t("Remove")} aria-label={`${t("Remove")}: ${item.title}`} disabled={busy} onClick={() => post("remove", "/newsletter/toggle", { id: item.id })}>✕</button>
                        </div>
                        <b>{tr(item.title)}{item.tier === "B" && ` ${t("(awaiting analysis)")}`}</b>
                        {d.summary && <p className="nl-summary">{tr(d.summary)}</p>}
                        {(d.extra || d.points?.length > 0) && (
                          <details>
                            <summary>{t("Details")}</summary>
                            {d.points?.length > 0 && <ul className="nl-points">{d.points.slice(0, 3).map((p, i) => <li key={i}>{tr(p)}</li>)}</ul>}
                            {d.extra && <><div className="section-label">{t("Strategic implications")}</div><p>{tr(d.extra)}</p></>}
                          </details>
                        )}
                        {((item.tier === "B" && item.needs_fetch) || item.tier === "A") && (
                          <div className="nl-actions">
                            {item.tier === "B" && item.needs_fetch && <button className="button" disabled={busy} onClick={() => post("fetch", "/newsletter/fetch", { id: item.id })}>{t("Fetch full article")}</button>}
                            {item.tier === "A" && <button className="button" disabled={busy} onClick={() => post("regen", "/newsletter/regenerate", { id: item.id })}>↻ {t("Regenerate report")}</button>}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>}
                {showPrev && <div className="nl-col">
                  {split && <div className="nl-col-title">{t("Preview")}</div>}
                  <Preview items={items} details={details} generated={generated} />
                  {generated && (
                    <div className="nl-share">
                      <h3>{t("Send by email")}</h3>
                      {generated.stale
                        ? <Alert level="warning">{t("Selection changed since this newsletter was generated — regenerate before sending.")}</Alert>
                        : settings.data && <SendControls settings={settings.data} />}
                    </div>
                  )}
                </div>}
              </div>
              {settings.data ? <DeliverySettings settings={settings.data} reload={settings.reload} /> : settings.error && <Alert level="error">{t("Automatic email delivery settings are unavailable right now. Newsletter generation is unaffected.")}</Alert>}
            </div>
            <div className="nl-footer">
              {action.notice}
              {busy && <Caption><span className="spinner" />{t("Working… report generation can take a while on the local model.")}</Caption>}
              {generated && !busy && (
                <div className={`nl-ready ${generated.stale ? "stale" : ""}`}>
                  <div className="nl-ready-title">{generated.stale ? `⚠ ${t("Selection changed since this newsletter was generated — regenerate to refresh.")}` : `✓ ${t("Newsletter ready")}`}</div>
                  <div className="nl-ready-actions">
                    <a className="button primary" href={`/api/newsletter/pdf?lang=${language}`} download>⬇ PDF</a>
                    <button className="button" onClick={() => download(generated.markdown)}>⬇ Markdown</button>
                  </div>
                </div>
              )}
              <button className={`button block ${generated ? "ghost" : "primary"}`} disabled={busy || demo || items.length === 0} onClick={() => post("generate", "/newsletter/generate")}>
                {busy && action.busy === "generate" ? t("Generating…") : generated ? `↻ ${t(generated.stale ? "Regenerate (selection changed)" : "Regenerate newsletter")}` : `✦ ${t("Generate Newsletter")}`}
                {items.length > 0 && <span className="btn-count">{tf("{n} selected", { n: items.length })}</span>}
              </button>
            </div>
          </>
        )}
      </Loading>
    </section>
  );
}
