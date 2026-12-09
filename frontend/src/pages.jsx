import { useContext, useEffect, useState } from "react";
import { useApi } from "./api.js";
import { RUN_ICON } from "./Admin.jsx";
import { DigestEvent, EventPicker, EventsTable, score } from "./events.jsx";
import { Alert, Caption, Card, Expander, Link, Loading, Meta, Metrics, Select, Table, useFormat, useLanguage } from "./ui.jsx";

const HEALTH = {
  RUNNING: ["🟢", "RUNNING"],
  STALE: ["🔴", "STALE — heartbeat is older than expected; the scheduler process may have stopped"],
  NOT_CONFIRMED: ["⚪", "NOT CONFIRMED — no scheduler heartbeat has ever been recorded against this database"],
};

export function Dashboard() {
  const fmt = useFormat();
  const { t } = useLanguage();
  const { event_types } = useContext(Meta);
  const [f, setF] = useState({ days: "30", company: "", event_type: "", min_relevance: 0, min_confidence: 0 });
  const [query, setQuery] = useState(f);
  useEffect(() => { const t = setTimeout(() => setQuery(f), 300); return () => clearTimeout(t); }, [f]);
  const state = useApi(`/dashboard?${new URLSearchParams(query)}`);
  const [kept, setKept] = useState(null);
  useEffect(() => { if (state.data) setKept(state.data); }, [state.data]);
  const set = (k) => (v) => setF((x) => ({ ...x, [k]: v }));
  const slider = (key, label) => (
    <label className="field"><span>{label}: {Number(f[key]).toFixed(2)}</span><input type="range" min="0" max="1" step="0.05" value={f[key]} onChange={(e) => set(key)(e.target.value)} /></label>
  );
  return (
    <>
      <h2>{t("Dashboard")}</h2>
      <Loading state={{ data: state.data ?? kept, error: state.error }}>
        {({ scheduler: s, last_run: run, latest, by_event_type, by_company, high_relevance, filtered }) => {
          const [icon, label] = HEALTH[s.health] ?? ["⚪", s.health];
          return (
            <>
              <Card>
                <b>{t("Operational status")}</b>
                <p>{icon} <b>{t("Scheduler")}:</b> {t(label)}</p>
                <div className="grid small">
                  {[["Last heartbeat", s.last_heartbeat_at], ["Next Morning run", s.next_morning_run_at], ["Next Evening run", s.next_evening_run_at], ["Scheduler started", s.started_at]].map(([k, v]) => <div key={k}><Caption>{t(k)}</Caption>{fmt.time(v)}</div>)}
                </div>
                <Caption>{s.last_scheduled_run_id ? `Last scheduled run: ${s.last_scheduled_digest_type} · ${s.last_scheduled_status} · finished ${fmt.time(s.last_scheduled_finished_at)}` : "No scheduled run has ever completed against this database."}</Caption>
                {s.health !== "RUNNING" && <Alert level="warning">If a digest page shows 'No operational digest', check here first: with the scheduler not running or stale, the pipeline likely never executed for that period.</Alert>}
              </Card>
              <Card>
                {run ? <><p>{RUN_ICON[run.status] ?? "⚪"} <b>{t("Last run")}:</b> {run.status} — finished {fmt.time(run.finished_at)}</p><Caption>run_id={run.run_id} · events_formed={run.counts.events_formed ?? "n/a"}</Caption></> : <Alert level="warning">No pipeline run has completed yet.</Alert>}
                <Caption>To run a new analysis now: <code>python -m research_assistant.scheduling.cli --digest-type manual</code></Caption>
              </Card>
              <h3>{t("Latest Intelligence")}</h3><EventsTable rows={latest} />
              <h3>{t("Market Activity")}</h3>
              <div className="grid two">
                <div><b>{t("By event type")}</b><Table rows={by_event_type} columns={[["event_type", t("Event type")], ["event_count", t("Events")]]} /></div>
                <div><b>{t("By company")}</b><Table rows={by_company} columns={[["company", t("Company")], ["event_count", t("Events")]]} /></div>
              </div>
              <h3>{t("High-Relevance Events")}</h3><EventsTable rows={high_relevance} />
              <h3>{t("Filtered Events")}</h3>
              <Card>
                <div className="grid">
                  <Select label={t("Date range (days)")} value={f.days} onChange={set("days")} options={["7", "30", "90"]} />
                  <label className="field"><span>{t("Company contains")}</span><input value={f.company} onChange={(e) => set("company")(e.target.value)} /></label>
                  <Select label={t("Event type")} value={f.event_type} onChange={set("event_type")} options={[["", t("Any")], ...event_types.map((v) => [v, t(v)])]} />
                  {slider("min_relevance", t("Minimum relevance"))}
                  {slider("min_confidence", t("Minimum confidence"))}
                </div>
              </Card>
              <EventsTable rows={filtered} />
              <h3>{t("Event Detail")}</h3><EventPicker summaries={filtered.length ? filtered : latest} />
            </>
          );
        }}
      </Loading>
    </>
  );
}

export function Digest({ kind }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const state = useApi(`/digest/${kind}`);
  const name = t(kind === "morning" ? "Morning Digest" : "Evening Digest");
  return (
    <>
      <h2>{name}</h2>
      <Loading state={state}>
        {({ digest, events, expected_start, expected_end }) => !digest ? (
          <Alert>{t("No operational digest")} {fmt.time(expected_start)} – {fmt.time(expected_end)}。</Alert>
        ) : (
          <>
            <Caption>Generated {fmt.time(digest.generated_at)} — period {fmt.time(digest.period_start)} to {fmt.time(digest.period_end)}</Caption>
            <h3>{t("Themes")}</h3>
            {digest.themes.map((t) => <p key={t.label}><b>{t.label}</b> — {t.description} ({t.event_ids.length} event(s))</p>)}
            <h3>{t("Events")}</h3>
            {events.map((d) => <DigestEvent key={d.event.id} detail={d} />)}
          </>
        )}
      </Loading>
    </>
  );
}

export function Startups() {
  const state = useApi("/startups");
  const { t } = useLanguage();
  return (
    <>
      <h2>{t("Startups")}</h2>
      <Loading state={state}>{(rows) => <><EventsTable rows={rows} /><EventPicker summaries={rows} /></>}</Loading>
    </>
  );
}

// Same status icons as the Streamlit page, keyed by the status text from the API.
const statusIcon = (status) => (/failed/i.test(status) ? "🔴" : /^recent/i.test(status) ? "🟢" : "⚪");

export function Entities({ page, title }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const [days, setDays] = useState("7");
  const state = useApi(`/entities/${page}?days=${days}`);
  return (
    <>
      <h2>{t(title)}</h2>
      <Caption>{t("Every configured entity is always shown here, whether or not it has recent qualifying developments.")}</Caption>
      <Select label={t("Historical lookback (days)")} value={days} onChange={setDays} options={["7", "30", "90"]} />
      <Loading state={state}>
        {({ since, until, entities }) => (
          <>
            <Caption>Articles published: {fmt.time(since)} – {fmt.time(until)} (a rolling historical lookback, independent of the Morning/Evening digest period).</Caption>
            {entities.map((e) => {
              const dev = e.latest_development;
              const failed = /failed/i.test(e.status);
              return (
                <Card key={e.name}>
                  <div className="card-head">
                    <h3>{statusIcon(e.status)} {e.name}</h3>
                    {e.official_url ? <Link url={e.official_url}>{t("Official source")}</Link> : <span className="caption">{t("No official source configured")}</span>}
                  </div>
                  <Metrics items={[["Articles retrieved", e.articles_retrieved], ["Relevant items", e.relevant_items], ["Events", e.event_count]]} />
                  {failed ? <Alert level="error">{t("Status")}: {e.status}. {t("Reason")}: {e.source_failure_reason ?? t("unknown")}</Alert>
                    : <Alert level={dev ? "success" : "info"}>{t("Status")}: {e.status}</Alert>}
                  {!failed && dev && (
                    <>
                      <p><b>{t("Latest")}:</b> {dev.canonical_title}</p>
                      <Caption>{fmt.date(e.latest_timestamp) ?? "date unknown"} · relevance {score(dev.relevance_score)} · confidence {score(dev.confidence_score)}</Caption>
                      {e.latest_article_url && <Link url={e.latest_article_url}>{t("Open article")}</Link>}
                    </>
                  )}
                  {e.articles.length > 0 && (
                    <Expander title={`${t("All")} ${e.articles.length} ${t("article(s) published in this historical lookback")}`}>
                      {e.articles.map((a) => (
                        <div key={a.article_id}>
                          <p><b><Link url={a.url}>{a.title || a.url}</Link></b></p>
                          <Caption>{[fmt.date(a.publication_date) ?? "date unknown", a.status, a.event_relevance_score != null && `relevance ${score(a.event_relevance_score)}`, a.event_confidence_score != null && `confidence ${score(a.event_confidence_score)}`].filter(Boolean).join(" · ")}</Caption>
                        </div>
                      ))}
                    </Expander>
                  )}
                </Card>
              );
            })}
          </>
        )}
      </Loading>
    </>
  );
}

export function Sources() {
  const state = useApi("/sources");
  const { t } = useLanguage();
  return (
    <>
      <h2>{t("Sources")}</h2>
      <Loading state={state}>
        {(categories) => categories.map(({ category, sources }) => (
          <Card key={category}>
            <h3>{category}</h3>
            {sources.map((s) => (
              <div key={s.name}>
                <p><b>{s.name}</b></p>
                <ul>{s.urls.map((url) => <li key={url}><Link url={url}>{url}</Link></li>)}</ul>
              </div>
            ))}
          </Card>
        ))}
      </Loading>
    </>
  );
}

export function Themes() {
  const state = useApi("/themes");
  const { t } = useLanguage();
  return (
    <>
      <h2>{t("Cross-Market Themes")}</h2>
      <Loading state={state}>
        {({ has_digests, themes }) => !has_digests ? <Alert>No digests have been generated yet.</Alert>
          : themes.map((t) => <p key={t.label}><b>{t.label}</b> — {t.description} ({t.event_ids.length} event(s))</p>)}
      </Loading>
    </>
  );
}
