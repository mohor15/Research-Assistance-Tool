import { useState } from "react";
import { useApi } from "./api.js";
import { Alert, Caption, Expander, Link, Loading, Metric, Select, Table, useFormat, useLanguage } from "./ui.jsx";

export const score = (v) => (typeof v === "number" ? v.toFixed(2) : "n/a");

export function EventsTable({ rows }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  return (
    <Table
      rows={rows}
      columns={[
        ["canonical_title", t("Title")],
        ["primary_company", t("Company")],
        ["event_type", t("Event type")],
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
        options={summaries.map((s) => [s.id, `${s.canonical_title} — ${s.primary_company}`])}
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
        <div>
          <h3>{event.canonical_title}</h3>
          <Caption>{event.primary_company} · {t(event.event_type ?? "unclassified")} · {fmt.date(event.event_date) ?? t("date unknown")}</Caption>
          <div className="grid two">
            <Metric label={t("Relevance score")} value={score(event.relevance_score)} />
            <Metric label={t("Confidence score")} value={score(event.confidence_score)} />
          </div>
          {event.description && <p>{event.description}</p>}
          {event.related_companies.length > 0 && <p><b>{t("Related companies")}:</b> {event.related_companies.join(", ")}</p>}
          <Expander title={t("Scoring breakdown")}><pre>{JSON.stringify(event.scoring_breakdown, null, 2)}</pre></Expander>
          <Expander title={t("Cluster provenance")}><pre>{JSON.stringify(event.cluster_metadata, null, 2)}</pre></Expander>
          <h4>{t("Linked research items")}</h4>
          <ul>{research_items.map((r, i) => <li key={i}>[{r.agent}] <Link url={r.url}>{r.title || r.url}</Link></li>)}</ul>
          <h4>{t("Sources")}</h4>
          <ul>{[event.primary_source, ...event.secondary_sources].map((s, i) => (
            <li key={i}>({s.source_type}/{s.source_priority}) {s.publisher || "unknown"}: <Link url={s.url}>{s.url}</Link></li>
          ))}</ul>
          <h4>{t("Generated report")}</h4>
          {!report && <Alert>{t("No report has been generated for this event yet.")}</Alert>}
          {report?.kind === "failure" && <Alert level="warning">{t("Report generation failed")}: {report.reason} — {report.detail}</Alert>}
          {report?.kind === "report" && (
            <>
              <h5>{t("Opening context")}</h5><p>{report.opening_context}</p>
              <h5>{t("Details")}</h5><p>{report.details.narrative}</p>
              <h5>{t("Strategic implications")}</h5><p>{report.strategic_implications}</p>
              <h5>{t("Opportunity for Nomura")}</h5><p>{report.nomura_opportunity}</p>
            </>
          )}
          <Expander title={t("Source evidence")}>
            {evidence.map((e, i) => (
              <div key={i}>
                <p><b>{e.publisher || "unknown publisher"}</b> — {e.title || e.source_url}</p>
                <Caption>{e.source_type}/{e.source_priority} · {fmt.date(e.publication_date) ?? "date unknown"} · <Link url={e.source_url}>{e.source_url}</Link></Caption>
                <p className="prewrap">{e.content}</p>
              </div>
            ))}
          </Expander>
        </div>
      )}
    </Loading>
  );
}

export function DigestEvent({ detail }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const { event, report } = detail;
  const source = event.primary_source;
  return (
    <div className="digest-event">
      <h3>{event.canonical_title}</h3>
      <Caption>
        {[event.primary_company, event.event_type, fmt.date(event.event_date), `relevance ${score(event.relevance_score)}`, `confidence ${score(event.confidence_score)}`].filter(Boolean).join(" · ")}
      </Caption>
      {report?.kind === "report" && <><p>{report.opening_context}</p><p><b>{t("Why it matters")}:</b> {report.strategic_implications}</p></>}
      {report?.kind === "failure" && <Caption>{t("No generated summary available for this event (report generation failed).")}</Caption>}
      {source?.url && <p><b>{t("Source")}:</b> <Link url={source.url}>{source.publisher || event.primary_company}</Link></p>}
    </div>
  );
}
