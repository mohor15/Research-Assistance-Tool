import { useEffect, useState } from "react";
import Markdown from "react-markdown";
import { api, useApi } from "./api.js";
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
        Successfully generated CURRENT/Morning/Evening digests are automatically emailed to this address.
        {!settings.smtp_configured && " (SMTP is not configured yet, so delivery is currently inactive.)"}
      </Caption>
      <p><b>{t("Current recipient")}:</b> <code>{settings.default_recipient}</code></p>
      <label className="check">
        <input type="checkbox" checked={settings.auto_delivery_enabled} onChange={(e) => save({ auto_delivery_enabled: e.target.checked }, "Setting saved.")} />
        {t("Automatic delivery enabled")}
      </label>
      <label className="field"><span>{t("Change default recipient")}</span><input value={recipient} onChange={(e) => setRecipient(e.target.value)} /></label>
      <button className="button" onClick={() => save({ default_recipient: recipient }, `Default recipient updated to ${recipient}.`)}>{t("Save recipient")}</button>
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
      {!settings.smtp_configured && <Caption>Email delivery is not configured yet (SMTP settings/credentials are missing) — sending is disabled.</Caption>}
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

export default function Newsletter({ state, refresh }) {
  const { t } = useLanguage();
  const settings = useApi("/email/settings");
  const action = useAction();
  const post = (key, path, body) => action.run(key, async () => {
    const result = await api(path, { method: "POST", body });
    await refresh();
    return result;
  });
  const download = (markdown) => {
    const url = URL.createObjectURL(new Blob([markdown], { type: "text/markdown" }));
    Object.assign(document.createElement("a"), { href: url, download: "nomura_newsletter.md" }).click();
    URL.revokeObjectURL(url);
  };
  const busy = action.busy !== null;
  return (
    <section>
      <hr />
      <h2>{t("Newsletter")}</h2>
      {settings.data ? <DeliverySettings settings={settings.data} reload={settings.reload} /> : settings.error && <Alert level="error">Automatic email delivery settings are unavailable right now. Newsletter generation is unaffected.</Alert>}
      <Loading state={state}>
        {({ items, generated }) => (
          <>
            <p><b>{items.length} {t("event(s) selected")}</b></p>
            <Caption>{items.length ? t("Selected developments will be used to generate the newsletter.") : t("Select one or more developments to generate a newsletter.")}</Caption>
            {items.map((item) => (
              <div className="selection-row" key={item.id}>
                <span className={`tier tier-${item.tier.toLowerCase()}`}>Tier {item.tier}</span>
                <span className="grow">{item.title}{item.tier === "B" && " (awaiting analysis)"}</span>
                {item.tier === "B" && item.needs_fetch && <button className="button" disabled={busy} onClick={() => post("fetch", "/newsletter/fetch", { id: item.id })}>{t("Fetch full article")}</button>}
                {item.tier === "A" && <button className="button" disabled={busy} onClick={() => post("regen", "/newsletter/regenerate", { id: item.id })}>{t("Regenerate report")}</button>}
                <button className="button" disabled={busy} onClick={() => post("remove", "/newsletter/toggle", { id: item.id })}>{t("Remove")}</button>
              </div>
            ))}
            {items.length > 0 && <button className="button primary" disabled={busy} onClick={() => post("generate", "/newsletter/generate")}>{t("Generate Newsletter")}</button>}
            {busy && <Caption>Working… report generation can take a while on the local model.</Caption>}
            {action.notice}
            {generated && (
              <>
                <Card className="markdown"><Markdown>{generated.markdown}</Markdown></Card>
                <div className="card-actions">
                  <button className="button" onClick={() => download(generated.markdown)}>{t("Download newsletter (.md)")}</button>
                  <a className="button" href="/api/newsletter/pdf" download>{t("Download newsletter (.pdf)")}</a>
                </div>
                {generated.stale
                  ? <Caption>Selection changed since this newsletter was generated — regenerate before sending.</Caption>
                  : settings.data && <SendControls settings={settings.data} />}
              </>
            )}
          </>
        )}
      </Loading>
    </section>
  );
}
