import { useContext, useEffect, useMemo, useState } from "react";
import { useApi } from "./api.js";
import { RUN_ICON } from "./Admin.jsx";
import { DigestEvent, EventPicker, EventsTable, score } from "./events.jsx";
import { Alert, BarList, Caption, Card, Dot, Expander, Kpi, Link, Loading, Meta, Metric, PageHeader, Segmented, Select, titleCase, useFormat, useLanguage } from "./ui.jsx";

const HEALTH = {
  RUNNING: ["success", "RUNNING", "Healthy"],
  STALE: ["danger", "STALE — heartbeat is older than expected; the scheduler process may have stopped", "Attention"],
  NOT_CONFIRMED: ["neutral", "NOT CONFIRMED — no scheduler heartbeat has ever been recorded against this database", "Unknown status"],
};

export function Dashboard() {
  const fmt = useFormat();
  const { t, tf } = useLanguage();
  const { event_types } = useContext(Meta);
  const initial = { days: "30", company: "", event_type: "", min_relevance: 0, min_confidence: 0 };
  const [f, setF] = useState(initial);
  const [query, setQuery] = useState(f);
  useEffect(() => { const id = setTimeout(() => setQuery(f), 300); return () => clearTimeout(id); }, [f]);
  const state = useApi(`/dashboard?${new URLSearchParams(query)}`);
  const [kept, setKept] = useState(null);
  useEffect(() => { if (state.data) setKept(state.data); }, [state.data]);
  const set = (k) => (v) => setF((x) => ({ ...x, [k]: v }));
  const slider = (key, label) => (
    <label className="field"><span>{label}: {Number(f[key]).toFixed(2)}</span><input type="range" min="0" max="1" step="0.05" value={f[key]} onChange={(e) => set(key)(e.target.value)} /></label>
  );
  return (
    <>
      <PageHeader title={t("Dashboard")} subtitle={t("Operational health, market activity and event drill-down")} />
      <Loading state={{ data: state.data ?? kept, error: state.error }}>
        {({ scheduler: s, last_run: run, latest, by_event_type, by_company, high_relevance, filtered }) => {
          const [tone, label, short] = HEALTH[s.health] ?? ["neutral", s.health, s.health];
          return (
            <>
              <div className="kpi-row">
                <Kpi label={t("Scheduler health")} tone={tone} value={t(short)} hint={`${t("Last heartbeat")}: ${fmt.time(s.last_heartbeat_at)}`} />
                <Kpi label={t("Events tracked")} value={latest.length} hint={t("Latest Intelligence")} />
                <Kpi label={t("High-Relevance Events")} value={high_relevance.length} />
                <Kpi label={t("Last run")} tone={run?.status === "success" ? "success" : run?.status === "failed" ? "danger" : "neutral"} value={run ? t(run.status) : "—"} hint={run ? fmt.time(run.finished_at) : t("No pipeline run has completed yet.")} />
              </div>

              <Card>
                <div className="card-head"><b>{t("Operational status")}</b><span className="caption">{t(label)}</span></div>
                <div className="grid small">
                  {[["Last heartbeat", s.last_heartbeat_at], ["Next Morning run", s.next_morning_run_at], ["Next Evening run", s.next_evening_run_at], ["Scheduler started", s.started_at]].map(([k, v]) => <div key={k}><Caption>{t(k)}</Caption><b>{fmt.time(v)}</b></div>)}
                </div>
                <Caption>{s.last_scheduled_run_id ? `${t("Last scheduled run")}: ${s.last_scheduled_digest_type} · ${s.last_scheduled_status} · ${t("finished")} ${fmt.time(s.last_scheduled_finished_at)}` : t("No scheduled run has ever completed against this database.")}</Caption>
                {s.health !== "RUNNING" && <Alert level="warning">{t("If a digest page shows 'No operational digest', check here first: with the scheduler not running or stale, the pipeline likely never executed for that period.")}</Alert>}
                {run && <Caption>{RUN_ICON[run.status] ?? "⚪"} run_id={run.run_id} · events_formed={run.counts.events_formed ?? "n/a"}</Caption>}
                <Caption>{t("To run a new analysis now:")} <code>python -m research_assistant.scheduling.cli --digest-type manual</code></Caption>
              </Card>

              <h3>{t("Market Activity")}</h3>
              <div className="grid two">
                <Card><b>{t("By event type")}</b><BarList empty={t("empty")} rows={by_event_type.map((r) => [t(titleCase(r.event_type)), r.event_count])} /></Card>
                <Card><b>{t("By company")}</b><BarList empty={t("empty")} rows={by_company.map((r) => [r.company, r.event_count])} /></Card>
              </div>

              <h3>{t("Latest Intelligence")}</h3><EventsTable rows={latest} />
              <h3>{t("High-Relevance Events")}</h3><EventsTable rows={high_relevance} />

              <div className="section-row"><h3>{t("Filtered Events")}</h3><button className="button" onClick={() => setF(initial)}>{t("Reset")}</button></div>
              <Card className="toolbar">
                <div className="grid">
                  <label className="field"><span>{t("Date range (days)")}</span><Segmented label={t("Date range (days)")} value={f.days} onChange={set("days")} options={["7", "30", "90"].map((d) => [d, tf("{n} days", { n: d })])} /></label>
                  <label className="field"><span>{t("Company contains")}</span><input value={f.company} onChange={(e) => set("company")(e.target.value)} placeholder="…" /></label>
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
  const { t, tf } = useLanguage();
  const state = useApi(`/digest/${kind}`);
  const name = t(kind === "morning" ? "Morning Digest" : "Evening Digest");
  return (
    <>
      <PageHeader title={name} subtitle={t("Morning and evening digests")} />
      <Loading state={state}>
        {({ digest, events, expected_start, expected_end }) => !digest ? (
          <div className="empty-state">{t("No operational digest")} {fmt.time(expected_start)} – {fmt.time(expected_end)}。</div>
        ) : (
          <>
            <div className="meta-strip">
              <div><span>{t("Generated")}</span><b>{fmt.time(digest.generated_at)}</b></div>
              <div><span>{t("Period")}</span><b>{fmt.time(digest.period_start)} {t("to")} {fmt.time(digest.period_end)}</b></div>
              <div><span>{t("Events")}</span><b>{events.length}</b></div>
            </div>
            {digest.themes.length > 0 && (
              <>
                <h3>{t("Themes in this digest")}</h3>
                <div className="theme-grid">
                  {digest.themes.map((th) => (
                    <div className="theme-card" key={th.label}>
                      <b>{t(th.label)}</b>
                      <p>{t(th.description)}</p>
                      <span className="pill">{tf("{n} event(s)", { n: th.event_ids.length })}</span>
                    </div>
                  ))}
                </div>
              </>
            )}
            <h3>{t("Key developments")}</h3>
            {events.map((d, i) => <DigestEvent key={d.event.id} detail={d} index={i} />)}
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
      <PageHeader title={t("Startups")} subtitle={t("Funding rounds and early-stage companies")} />
      <Loading state={state}>{(rows) => <><EventsTable rows={rows} /><h3>{t("Event Detail")}</h3><EventPicker summaries={rows} /></>}</Loading>
    </>
  );
}

const statusTone = (status) => (/failed/i.test(status) ? "danger" : /^recent/i.test(status) ? "success" : "neutral");

export function Entities({ page, title, subtitle }) {
  const fmt = useFormat();
  const { t, tf } = useLanguage();
  const [days, setDays] = useState("7");
  const [q, setQ] = useState("");
  const state = useApi(`/entities/${page}?days=${days}`);
  return (
    <>
      <PageHeader title={t(title)} subtitle={subtitle ? t(subtitle) : undefined}>
        <Segmented label={t("Lookback")} value={days} onChange={setDays} options={["7", "30", "90"].map((d) => [d, tf("{n} days", { n: d })])} />
      </PageHeader>
      <Loading state={state}>
        {({ since, until, entities }) => {
          const withDev = entities.filter((e) => e.latest_development).length;
          const failed = entities.filter((e) => /failed/i.test(e.status)).length;
          const shown = entities.filter((e) => e.name.toLowerCase().includes(q.toLowerCase()));
          return (
            <>
              <div className="kpi-row">
                <Kpi label={t("Coverage")} value={`${entities.length} ${t("entities")}`} />
                <Kpi label={t("With developments")} tone="success" value={withDev} />
                <Kpi label={t("Source issues")} tone={failed ? "danger" : "neutral"} value={failed} />
              </div>
              <div className="toolbar-row">
                <input className="search" type="search" placeholder={t("Search entities")} value={q} onChange={(e) => setQ(e.target.value)} />
                <Caption>{t("Articles published")}: {fmt.time(since)} – {fmt.time(until)} {t("(a rolling historical lookback, independent of the Morning/Evening digest period)")}</Caption>
              </div>
              <Caption>{t("Every configured entity is always shown here, whether or not it has recent qualifying developments.")}</Caption>
              {shown.length === 0 && <div className="empty-state">{t("No matches")}</div>}
              <div className="entity-grid">
                {shown.map((e) => {
                  const dev = e.latest_development;
                  const isFailed = /failed/i.test(e.status);
                  return (
                    <Card key={e.name} className="entity-card">
                      <div className="card-head">
                        <h3><Dot tone={statusTone(e.status)} /> {e.name}</h3>
                        {e.official_url ? <Link url={e.official_url}>{t("Official source")} ↗</Link> : <span className="caption">{t("No official source configured")}</span>}
                      </div>
                      <div className="mini-stats">
                        <Metric label={t("Articles retrieved")} value={e.articles_retrieved} />
                        <Metric label={t("Relevant items")} value={e.relevant_items} />
                        <Metric label={t("Events")} value={e.event_count} />
                      </div>
                      {isFailed ? <Alert level="error">{t("Status")}: {e.status}. {t("Reason")}: {e.source_failure_reason ?? t("unknown")}</Alert>
                        : <Alert level={dev ? "success" : "info"}>{t("Status")}: {e.status}</Alert>}
                      {!isFailed && dev && (
                        <div className="latest-dev">
                          <div className="section-label">{t("Latest")}</div>
                          <b>{t(dev.canonical_title)}</b>
                          <Caption>{fmt.date(e.latest_timestamp) ?? t("date unknown")} · {t("relevance")} {score(dev.relevance_score)} · {t("confidence")} {score(dev.confidence_score)}</Caption>
                          {e.latest_article_url && <Link url={e.latest_article_url}>{t("Open article")} ↗</Link>}
                        </div>
                      )}
                      {e.articles.length > 0 && (
                        <Expander title={`${t("All")} ${e.articles.length} ${t("article(s) published in this historical lookback")}`}>
                          {e.articles.map((a) => (
                            <div key={a.article_id} className="evidence">
                              <p><b><Link url={a.url}>{t(a.title) || a.url}</Link></b></p>
                              <Caption>{[fmt.date(a.publication_date) ?? t("date unknown"), a.status, a.event_relevance_score != null && `${t("relevance")} ${score(a.event_relevance_score)}`, a.event_confidence_score != null && `${t("confidence")} ${score(a.event_confidence_score)}`].filter(Boolean).join(" · ")}</Caption>
                            </div>
                          ))}
                        </Expander>
                      )}
                    </Card>
                  );
                })}
              </div>
            </>
          );
        }}
      </Loading>
    </>
  );
}

const hue = (text) => [...text].reduce((h, c) => (h * 31 + c.charCodeAt(0)) % 360, 7);
const domain = (url) => url.replace(/^https?:\/\/(www\.)?/, "").replace(/\/$/, "");

export function Sources() {
  const state = useApi("/sources");
  const { t, tf } = useLanguage();
  const [q, setQ] = useState("");
  const filtered = useMemo(() => (state.data ?? []).map((c) => ({ ...c, sources: c.sources.filter((s) => `${s.name} ${s.urls.join(" ")}`.toLowerCase().includes(q.toLowerCase())) })).filter((c) => c.sources.length), [state.data, q]);
  return (
    <>
      <PageHeader title={t("Sources")} subtitle={t("Every monitored publication and feed")}>
        <input className="search" type="search" placeholder={t("Search sources")} value={q} onChange={(e) => setQ(e.target.value)} />
      </PageHeader>
      <Loading state={state}>
        {(categories) => (
          <>
            <Caption>{tf("{n} sources across {m} categories", { n: categories.reduce((n, c) => n + c.sources.length, 0), m: categories.length })}</Caption>
            {filtered.length === 0 && <div className="empty-state">{t("No matches")}</div>}
            {filtered.map(({ category, sources }) => (
              <section key={category} className="source-category">
                <h3>{t(category)} <span className="pill">{sources.length}</span></h3>
                <div className="source-grid">
                  {sources.map((s) => (
                    <div className="card source-card" key={s.name} style={{ "--hue": hue(s.name) }}>
                      <div className="source-head">
                        <span className="source-avatar">{s.name.trim().charAt(0).toUpperCase()}</span>
                        <div className="source-title">
                          <b>{s.name}</b>
                          <span className="caption">{s.urls.length} {t(s.urls.length === 1 ? "link" : "links")}</span>
                        </div>
                      </div>
                      <ul className="source-links">
                        {s.urls.map((url) => (
                          <li key={url}><Link url={url}><span className="source-domain">{domain(url)}</span><span className="source-arrow">↗</span></Link></li>
                        ))}
                      </ul>
                    </div>
                  ))}
                </div>
              </section>
            ))}
          </>
        )}
      </Loading>
    </>
  );
}

export function Themes() {
  const state = useApi("/themes");
  const { t, tf } = useLanguage();
  return (
    <>
      <PageHeader title={t("Cross-Market Themes")} subtitle={t("Themes across all generated digests")} />
      <Loading state={state}>
        {({ has_digests, themes }) => !has_digests ? <div className="empty-state">{t("No digests have been generated yet.")}</div>
          : <div className="theme-grid wide">{themes.map((th) => (
            <div className="theme-card" key={th.label}>
              <b>{t(th.label)}</b>
              <p>{t(th.description)}</p>
              <span className="pill">{tf("{n} event(s)", { n: th.event_ids.length })}</span>
            </div>
          ))}</div>}
      </Loading>
    </>
  );
}
