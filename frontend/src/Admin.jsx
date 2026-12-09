import { useContext, useEffect, useRef, useState } from "react";
import { api, useApi } from "./api.js";
import { DigestEvent, score } from "./events.jsx";
import { Alert, Caption, Card, Dot, Expander, Link, Loading, Meta, Metrics, PageHeader, Select, Table, useAction, useFormat, useLanguage } from "./ui.jsx";

export const RUN_ICON = { success: "🟢", partial_success: "🟡", failed: "🔴" };

function LastRun({ run }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  if (!run) return <Alert>{t("No CURRENT scan has ever been run against this database.")}</Alert>;
  const c = run.counts;
  const failed = (c.deep_analysis_timeouts ?? 0) + (c.deep_analysis_failures ?? 0);
  const rows = [
    ["Retrieval & evidence", [["Sources attempted", c.sources_attempted], ["Candidates discovered", c.candidates_discovered], ["Evidence created", c.evidence_created], ["Date-qualified (hard gate)", c.current_date_qualified]]],
    ["Routing & triage (Qwen)", [["Structurally eligible", c.candidates_after_deterministic_gate], ["Sent to triage", c.candidates_sent_to_triage], ["Triage Qwen batches", c.triage_batches_attempted], ["Triage relevant winners", c.triage_relevant]]],
    ["Deep analysis (Qwen) & output", [["Deep Qwen calls attempted", c.deep_analysis_attempted], ["Deep Qwen successes", c.deep_analysis_success], ["Deep Qwen timeouts/failures", failed], ["ResearchItems created", c.research_items_total]]],
    ["Events & digest", [["Relevant developments", c.research_items_relevant], ["Events formed", c.events_formed], ["Digest-qualified events", c.digest_event_count], ["Digest status", run.digest_persistence_status]]],
  ];
  return (
    <>
      <p>{RUN_ICON[run.status] ?? "⚪"} {t("Status")}: {t(run.status)} — {t("Finished")}: {fmt.time(run.finished_at)}</p>
      <Caption>{t("Period scanned")}: {fmt.time(run.period_start)} .. {fmt.time(run.period_end)} ({t("run_id")}={run.run_id})</Caption>
      {rows.map(([title, items]) => <div key={title}><Caption>{t(title)}</Caption><Metrics items={items.map(([label, value]) => [t(label), value])} /></div>)}
      {run.diagnostics.length > 0 && (
        <Expander title={`${t("Diagnostics")} (${run.diagnostics.length})`}>
          {run.diagnostics.map((d, i) => <Caption key={i}>[{d.severity}] {d.stage}: {d.message}</Caption>)}
        </Expander>
      )}
    </>
  );
}

export default function Admin() {
  const fmt = useFormat();
  const { t } = useLanguage();
  const { current_window_hours: hours } = useContext(Meta);
  const state = useApi("/admin/current");
  const action = useAction();
  const [finished, setFinished] = useState(false);
  const [version, setVersion] = useState(0);
  const watching = useRef(false);
  const scan = state.data?.scan;
  const active = Boolean(scan && (scan.running || scan.initializing || !scan.can_launch));
  const { reload } = state;

  useEffect(() => {
    if (!scan) return undefined;
    if (scan.running || scan.initializing) { watching.current = true; setFinished(false); }
    else if (watching.current) { watching.current = false; setFinished(!scan.startup_failure); setVersion((v) => v + 1); }
    if (!active) return undefined;
    const timer = setTimeout(reload, 8000);
    return () => clearTimeout(timer);
  }, [scan, active, reload]);

  const launch = () => action.run("scan", async () => {
    const result = await api("/admin/scan", { method: "POST" });
    await reload();
    return result;
  });

  return (
    <>
      <PageHeader title={t("CURRENT / Live Scan")} subtitle={`${t("A manually-triggered, rolling scan covering")} [now - ${hours}h, now) — ${t("independent of the 08:00/20:00 scheduler")}.`}>
        {state.data && <span className="scan-state"><Dot tone={active ? "warning" : "success"} />{t(active ? "Running" : "Idle")}</span>}
        {state.data && <button className="button primary" disabled={!scan.can_launch || action.busy !== null} onClick={launch}>{t("Run Live Current Scan now")}</button>}
      </PageHeader>
      {finished && <div className="toast" onClick={() => setFinished(false)}>✅ {t("CURRENT scan finished — the digest below is up to date.")}</div>}
      <Loading state={state}>
        {({ last_run, has_digest, events }) => (
          <>
            <Card><b>{t("Last CURRENT run")}</b><LastRun run={last_run} /></Card>
            {scan.lock && (scan.lock.liveness === "dead"
              ? <Alert level="warning">{t("A previous CURRENT scan appears to have stopped")} ({t("run_id")}={scan.lock.run_id}, {t("Started")} {fmt.time(scan.lock.started_at)}). {t("Starting a new scan will reclaim it.")}</Alert>
              : <Alert level="warning">{t("CURRENT scan already running")} — {t("run_id")} = {scan.lock.run_id} ({t("Started")} {fmt.time(scan.lock.started_at)})</Alert>)}
            {scan.initializing && <Alert>{t("Scan launch is starting up — waiting for it to register...")}</Alert>}
            {scan.startup_failure && <Alert level="error">{scan.startup_failure}</Alert>}
            {action.notice}
            <h3>{t("Events in last CURRENT digest")}</h3>
            {!has_digest && <Alert>{t("No CURRENT digest has ever been persisted.")}</Alert>}
            {has_digest && events.length === 0 && <Alert>{t("No qualifying developments found")}。{t("This is a valid, successful empty result.")}</Alert>}
            {events.map((d, i) => <DigestEvent key={d.event.id} detail={d} index={i} />)}
          </>
        )}
      </Loading>
      <hr />
      <Explorer key={version} />
    </>
  );
}

function Explorer() {
  const fmt = useFormat();
  const { t } = useLanguage();
  const runs = useApi("/explorer/runs");
  const [chosen, setChosen] = useState("");
  return (
    <>
      <PageHeader title={t("CURRENT Scan Explorer")} subtitle={t("Transparent, read-only view of one CURRENT run")} />
      <Loading state={runs}>
        {(options) => {
          if (!options.length) return <Alert>{t("No CURRENT run has ever been recorded.")}</Alert>;
          const id = chosen || options[0].run_id;
          return (
            <>
              <Select label={t("CURRENT runs")} value={id} onChange={setChosen} options={options.map((r) => [r.run_id, `${fmt.time(r.started_at)} — ${t(r.status)} (${r.run_id})`])} />
              <Run key={id} id={id} />
            </>
          );
        }}
      </Loading>
    </>
  );
}

function Run({ id }) {
  const state = useApi(`/explorer/runs/${encodeURIComponent(id)}`);
  return <Loading state={state}>{(data) => <RunBody data={data} />}</Loading>;
}

function funnel(m, status, t) {
  const g = (k) => m[k] ?? "n/a";
  return [
    ["1. Discovery", [["Sources attempted", g("sources_attempted")], ["Sources failed", g("sources_failed")], ["Candidates discovered", g("candidates_discovered")], ["After dedup", g("articles_after_dedup")]]],
    ["2. Wide-lookback retention (normalize)", [["Excluded, out of lookback", g("articles_excluded_out_of_lookback")], ["...of which had a known date", g("articles_excluded_out_of_lookback_with_known_date")], ["Evidence created", g("evidence_created")]]],
    ["3. CURRENT hard date gate", [["Period candidates", g("current_period_candidates")], ["Date-qualified", g("current_date_qualified")], ["Dropped — undated", g("current_dropped_undated")], ["Dropped — stale / future", `${g("current_dropped_stale")} / ${g("current_dropped_future")}`]]],
    ["4. Routing", [["Peer", g("routed_peer")], ["AI/Technology", g("routed_ai_technology")], ["Startup/Funding", g("routed_startup_funding")], ["Unrouted", g("routed_unrouted")]]],
    ["5. Qwen triage (batched relevance screen)", [["Sent to triage", g("candidates_sent_to_triage")], ["Triage: relevant", g("triage_relevant")], ["Triage: irrelevant", g("triage_irrelevant")], ["Triage: failures", g("triage_failures")]]],
    ["6. Deep analysis (bounded budget)", [["Budget", g("deep_analysis_budget")], ["Attempted", g("deep_analysis_attempted")], ["Succeeded", g("deep_analysis_success")], ["Timeouts / failures", `${g("deep_analysis_timeouts")} / ${g("deep_analysis_failures")}`]]],
    ["7. Events & digest", [["Events formed", g("events_formed")], ["Digest events", g("digest_event_count")], ["Digest persistence status", status]]],
  ];
}

function RunBody({ data }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const m = data.metrics;
  const [filters, setFilters] = useState({ source_name: "All", category: "All", analysis_status: "All", relevance: "All", event: "All" });
  const [article, setArticle] = useState("");
  const set = (k) => (v) => setFilters((f) => ({ ...f, [k]: v }));
  const unique = (k) => ["All", ...new Set(data.articles.map((a) => a[k]))].sort();
  const rows = data.articles.filter((a) =>
    ["source_name", "category", "analysis_status"].every((k) => filters[k] === "All" || a[k] === filters[k]) &&
    (filters.relevance === "All" || (a.relevance ?? "Not analyzed") === filters.relevance) &&
    (filters.event === "All" || a.has_event === (filters.event === "Has Event")));
  const articleId = rows.some((a) => a.article_id === article) ? article : rows[0]?.article_id;

  return (
    <>
      <Caption>{data.reconstruction_note}</Caption>
      {data.counts_mismatch_warning && <Alert level="warning">{data.counts_mismatch_warning}</Alert>}
      <Caption>{t("Run ID")}: {data.run_id} · {t("Status")}: {t(data.status)} · {t("Started")}: {fmt.time(data.started_at)} · {t("Finished")}: {fmt.time(data.finished_at)} · {t("Period")}: {fmt.time(data.period_start)} .. {fmt.time(data.period_end)}</Caption>
      <Metrics items={[["Candidates discovered", m.candidates_discovered], ["Evidence created", m.evidence_created], ["Agent candidates analyzed", m.agent_candidates_analyzed], ["Relevant developments", m.research_items_relevant], ["Events formed", m.events_formed], ["Digest-qualified events", data.events.filter((e) => e.digest_qualified).length]].map(([label, value]) => [t(label), value])} />
      <h3>{t("Pipeline Funnel")}</h3>
      <Caption>{t("Pipeline funnel explanation")}</Caption>
      <ol className="funnel">{funnel(m, data.digest_persistence_status, t).map(([title, items]) => <li key={title}><b>{t(title)}</b><Metrics items={items.map(([label, value]) => [t(label), value])} /></li>)}</ol>
      {Boolean(m.current_candidates_skipped_by_budget) && <Caption>{m.current_candidates_skipped_by_budget} {t("candidate(s) skipped due to the LLM budget")}</Caption>}
      <h3>{t("Analysis coverage")}</h3>
      <Metrics items={[["Evidence items (reconstructed)", data.coverage_evidence], ["Analyzed by agents", data.coverage_analyzed], ["Rejected by an agent", data.coverage_rejected_by_agent], ["Not analyzed — reason unavailable", data.coverage_not_analyzed], ["Content unavailable", data.coverage_content_unavailable], ["Relevant", data.coverage_relevant], ["Irrelevant", data.coverage_irrelevant], ["Ambiguous", data.coverage_ambiguous]].map(([label, value]) => [t(label), value])} />
      <Caption>{t("Analysis coverage explanation")}</Caption>
      {data.budget_messages.length > 0 && <Expander title={t("Agent budget transparency")}>{data.budget_messages.map((x, i) => <Caption key={i}>{x}</Caption>)}</Expander>}

      <h3>{t("Retrieved Articles")}</h3>
      {!data.articles.length ? <Alert>{t("No articles reconstructed for this run.")}</Alert> : (
        <>
          <div className="grid">
            <Select label={t("Source")} value={filters.source_name} onChange={set("source_name")} options={unique("source_name").map((v) => [v, t(v)])} />
            <Select label={t("Agent / category")} value={filters.category} onChange={set("category")} options={unique("category").map((v) => [v, t(v)])} />
            <Select label={t("Analysis status")} value={filters.analysis_status} onChange={set("analysis_status")} options={[["All", t("All")], ["Analyzed", t("Analyzed")], ["Link-grounded", t("Link-grounded")], ["Rejected by deep analysis", t("Rejected by deep analysis")], ["Rejected by triage", t("Rejected by triage")], ["Not analyzed", t("Not analyzed")], ["Content unavailable", t("Content unavailable")]]} />
            <Select label={t("Relevance")} value={filters.relevance} onChange={set("relevance")} options={[["All", t("All")], ["Relevant", t("Relevant")], ["Irrelevant", t("Irrelevant")], ["Ambiguous", t("Ambiguous")], ["Not analyzed", t("Not analyzed")]]} />
            <Select label={t("Event status")} value={filters.event} onChange={set("event")} options={[["All", t("All")], ["Has Event", t("Has Event")], ["No Event", t("No Event")]]} />
          </div>
          <Caption>{rows.length} / {data.articles.length} {t("retrieved articles shown")}</Caption>
          <Table rows={rows} columns={[
            ["source_name", t("Source")], ["title", t("Article"), (v) => v || `(${t("untitled")})`],
            ["publication_date", t("Published"), (v) => fmt.date(v) ?? t("Unknown")], ["publication_date_precision", t("Precision")],
            ["category", t("Category")], ["analysis_status", t("Analysis status")], ["relevance", t("Relevance"), (v) => v ? t(v) : t("Not analyzed")],
            ["event_title", t("Event")], ["content_unavailable_reason", t("Content unavailable reason")],
            ["url", "URL", (v) => (v ? <Link url={v}>{t("open")} ↗</Link> : t("URL unavailable"))],
          ]} />
          {articleId && (
            <>
              <Select label={t("Open article detail")} value={articleId} onChange={setArticle} options={rows.map((a) => [a.article_id, `${a.title || a.article_id} (${a.source_name})`])} />
              <Article id={articleId} status={rows.find((a) => a.article_id === articleId).analysis_status} />
            </>
          )}
        </>
      )}

      <h3>{t("Events")}</h3>
      {!data.events.length && <Alert>{t("No events reconstructed for this run.")}</Alert>}
      {data.events.map((e) => (
        <Card key={e.event_id}>
          <p><b>{t(e.canonical_title)}</b> — {e.digest_qualified ? `✅ ${t("Digest-qualified")}` : `⛔ ${e.qualification_reason}`}</p>
          <Caption>{t("Event ID")}: {e.event_id} | {t("Type")}: {t(e.event_type ?? "n/a")} | {t("Company")}: {e.primary_company} | {t("Related")}: {e.related_companies.join(", ") || t("none")}</Caption>
          <Caption>{t("Event date")}: {fmt.date(e.event_date) ?? t("None")} | {t("is_dated_development")}: {String(e.is_dated_development)} | {t("Relevance")}: {score(e.relevance_score)} | {t("Confidence")}: {score(e.confidence_score)}</Caption>
          <Caption>{t("ResearchItems")}: {e.research_item_ids.join(", ") || t("none")} | {t("Report")}: {e.report_title ?? "n/a"}</Caption>
        </Card>
      ))}
    </>
  );
}

function Article({ id, status }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const state = useApi(`/explorer/articles/${encodeURIComponent(id)}`);
  return (
    <Loading state={state}>
      {(d) => (
        <Card>
          <b>{d.title || `(${t("untitled")})`}</b>
          <p><Link url={d.url}>{d.url || t("URL unavailable")}</Link></p>
          <Caption>{t("Source")}: {d.source_name} | {t("Category")}: {d.category} | {t("Published")}: {fmt.date(d.publication_date) ?? t("Unknown")} ({d.publication_date_precision}) | {t("Retrieved")}: {fmt.time(d.retrieved_at)}</Caption>
          <Caption>{t("Clean text available")}: {String(d.clean_text_available)} | {t("Evidence ID")}: {d.evidence_id ?? "n/a"} | {t("ResearchItem ID")}: {d.research_item_id ?? "n/a"} | {t("Event ID")}: {d.event_id ?? "n/a"}</Caption>
          {d.agent ? (
            <>
              {d.grounding_type === "link" && <Alert>🔗 <b>{t("Link-grounded")}</b> — {t("Relevant development identified from title and metadata only")}</Alert>}
              <p><b>{t("Agent")}:</b> {d.agent} — <b>{t("Relevance")}:</b> {d.relevance ? t(d.relevance) : d.relevance}</p>
              <p>{t("Reason")}: {d.relevance_reason}</p>
              <p>{t("is_dated_development")}: {String(d.is_dated_development)} — {t("rationale")}: {d.development_date_rationale ?? "n/a"}</p>
            </>
          ) : !d.evidence_id ? <Alert level="warning">{t("Discovered, but article content could not be retrieved")} ({d.content_unavailable_reason ?? t("unknown")}).</Alert>
            : status === "Rejected by deep analysis" ? <Alert level="warning">{t("An agent ran deep analysis and judged this candidate not relevant.")}</Alert>
            : status === "Rejected by triage" ? <Alert level="warning">{t("Triage judged this candidate not relevant.")}</Alert>
            : <Alert>{t("Reason/stage unavailable for this article")}</Alert>}
        </Card>
      )}
    </Loading>
  );
}
