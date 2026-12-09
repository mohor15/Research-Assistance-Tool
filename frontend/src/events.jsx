import { useState } from "react";
import { useApi } from "./api.js";
import { Alert, Badge, Caption, Expander, Link, Loading, Select, Table, titleCase, useFormat, useLanguage } from "./ui.jsx";

export const score = (v) => (typeof v === "number" ? v.toFixed(2) : "n/a");

function Meter({ label, value }) {
  const pct = typeof value === "number" ? Math.max(0, Math.min(1, value)) * 100 : 0;
  return (
    <div className="meter">
      <div className="meter-head"><span>{label}</span><b>{score(value)}</b></div>
      <div className="meter-track"><div className="meter-fill" style={{ width: `${pct}%` }} /></div>
    </div>
  );
}

export function EventsTable({ rows }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  return (
    <Table
      rows={rows}
      columns={[
        ["canonical_title", t("Title"), (v) => <b className="cell-title">{t(v)}</b>],
        ["primary_company", t("Company")],
        ["event_type", t("Event type"), (v) => v ? <Badge>{t(titleCase(v))}</Badge> : ""],
        ["event_date", t("Event date"), (v) => fmt.date(v) ?? ""],
        ["relevance_score", t("Relevance"), (v) => <span className="pill">{score(v)}</span>],
        ["confidence_score", t("Confidence"), (v) => <span className="pill">{score(v)}</span>],
      ]}
    />
  );
}

export function EventPicker({ summaries }) {
  const [chosen, setChosen] = useState("");
  const { t } = useLanguage();
  if (!summaries.length) return <Alert>{t("No events match the current filters.")}</Alert>;
  const id = summaries.some((s) => s.id === chosen) ? chosen : summaries[0].id;
  return (
    <>
      <Select
        label={t("Select an event for detail")} value={id} onChange={setChosen}
        options={summaries.map((s) => [s.id, `${t(s.canonical_title)} — ${s.primary_company}`])}
      />
      <EventDetail id={id} />
    </>
  );
}

function EventDetail({ id }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const state = useApi(`/events/${encodeURIComponent(id)}`);
  return (
    <Loading state={state}>
      {({ event, research_items, report, evidence }) => (
        <div className="detail">
          <div className="detail-main">
            <div className="card detail-head">
              <div className="eyebrow">{event.primary_company}</div>
              <h3>{t(event.canonical_title)}</h3>
              <div className="badges">
                <Badge>{t(titleCase(event.event_type ?? "unclassified"))}</Badge>
                <Badge variant="date">{fmt.date(event.event_date) ?? t("date unknown")}</Badge>
              </div>
              {event.description && <p>{t(event.description)}</p>}
              {event.related_companies.length > 0 && <p className="caption"><b>{t("Related companies")}:</b> {event.related_companies.join(", ")}</p>}
            </div>

            <div className="card">
              <b>{t("Generated report")}</b>
              {!report && <Alert>{t("No report has been generated for this event yet.")}</Alert>}
              {report?.kind === "failure" && <Alert level="warning">{t("Report generation failed")}: {report.reason} — {report.detail}</Alert>}
              {report?.kind === "report" && (
                <div className="report">
                  <section><div className="section-label">{t("Opening context")}</div><p>{t(report.opening_context)}</p></section>
                  <section><div className="section-label">{t("Details")}</div><p>{t(report.details.narrative)}</p></section>
                  <section><div className="section-label">{t("Strategic implications")}</div><p>{t(report.strategic_implications)}</p></section>
                  <section className="report-callout"><div className="section-label">{t("Opportunity for Nomura")}</div><p>{t(report.nomura_opportunity)}</p></section>
                </div>
              )}
            </div>

            <Expander title={t("Source evidence")}>
              {evidence.map((e, i) => (
                <div key={i} className="evidence">
                  <p><b>{e.publisher || t("unknown publisher")}</b> — {e.title || e.source_url}</p>
                  <Caption>{e.source_type}/{e.source_priority} · {fmt.date(e.publication_date) ?? t("date unknown")} · <Link url={e.source_url}>{e.source_url}</Link></Caption>
                  <p className="prewrap">{e.content}</p>
                </div>
              ))}
            </Expander>
          </div>

          <aside className="detail-side">
            <div className="card">
              <Meter label={t("Relevance score")} value={event.relevance_score} />
              <Meter label={t("Confidence score")} value={event.confidence_score} />
            </div>
            <div className="card">
              <b>{t("Sources")}</b>
              <ul className="plain-list">{[event.primary_source, ...event.secondary_sources].map((s, i) => (
                <li key={i}><span className="caption">{s.source_type}/{s.source_priority} · {s.publisher || t("unknown")}</span><br /><Link url={s.url}>{s.url}</Link></li>
              ))}</ul>
              <div className="section-label">{t("Linked research items")}</div>
              <ul className="plain-list">{research_items.map((r, i) => <li key={i}><span className="pill">{r.agent}</span> <Link url={r.url}>{r.title || r.url}</Link></li>)}</ul>
            </div>
            <Expander title={t("Scoring breakdown")}><pre>{JSON.stringify(event.scoring_breakdown, null, 2)}</pre></Expander>
            <Expander title={t("Cluster provenance")}><pre>{JSON.stringify(event.cluster_metadata, null, 2)}</pre></Expander>
          </aside>
        </div>
      )}
    </Loading>
  );
}

export function DigestEvent({ detail, index }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const { event, report } = detail;
  const source = event.primary_source;
  return (
    <article className="digest-event card">
      <div className="digest-event-head">
        {index != null && <span className="digest-num">{String(index + 1).padStart(2, "0")}</span>}
        <div>
          <h3>{t(event.canonical_title)}</h3>
          <div className="badges">
            {event.primary_company && <Badge variant="source">{event.primary_company}</Badge>}
            {event.event_type && <Badge>{t(titleCase(event.event_type))}</Badge>}
            {event.event_date && <Badge variant="date">{fmt.date(event.event_date)}</Badge>}
            <Badge variant="score">{t("relevance")} {score(event.relevance_score)}</Badge>
            <Badge variant="score">{t("confidence")} {score(event.confidence_score)}</Badge>
          </div>
        </div>
      </div>
      {report?.kind === "report" && (
        <>
          <p>{t(report.opening_context)}</p>
          <div className="summary-box"><b>{t("Why it matters")}:</b> {t(report.strategic_implications)}</div>
        </>
      )}
      {report?.kind === "failure" && <Caption>{t("No generated summary available for this event (report generation failed).")}</Caption>}
      {source?.url && <p className="caption">{t("Source")}: <Link url={source.url}>{source.publisher || event.primary_company} ↗</Link></p>}
    </article>
  );
}
