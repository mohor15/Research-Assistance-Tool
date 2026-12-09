import { useEffect, useMemo, useState } from "react";
import { api, useApi } from "./api.js";
import Newsletter from "./Newsletter.jsx";
import { DEMO, DEMO_JA } from "./demoData.js";
import { seedTranslations, useTranslate } from "./translate.jsx";
import { Badge, Caption, Card, Dot, Kpi, Link, Loading, PageHeader, Segmented, safeUrl, titleCase, useAction, useFormat, useLanguage } from "./ui.jsx";

const BANNERS = {
  failed: "The latest live scan did not produce a new available snapshot. Showing the most recent available intelligence.",
  no_qualifying_events: "Latest scan completed but did not produce qualifying developments. Showing the most recent available intelligence.",
  no_qualifying_events_incomplete_analysis:
    "Latest scan found candidates worth a closer look, but specialist analysis could not finish assessing them this run (model timeout/failure). They remain queued for a later scan. Showing the most recent available intelligence.",
};
const TIER_B_STATUS = {
  pending_deep_analysis_budget: "Awaiting specialist analysis (deep-analysis budget not yet reached)",
  pending_retry: "Awaiting specialist analysis (previous attempt timed out or failed; eligible for retry)",
};
const SCANNING = "A new live scan is currently running. Results will appear here when the scan completes successfully.";

function CardActions({ url, label, selected, onToggle, busy }) {
  const { t } = useLanguage();
  return (
    <div className="card-actions feed-actions">
      {safeUrl(url) ? <Link className="button" url={url}>{t(label)} ↗</Link> : <Caption>{t("No source link available")}</Caption>}
      <button className={selected ? "button" : "button primary"} disabled={busy} onClick={onToggle}>
        {selected ? `✓ ${t("Added to Newsletter")}` : `+ ${t("Add to Newsletter")}`}
      </button>
    </div>
  );
}

function Ring({ value }) {
  const pct = Math.round((value ?? 0) * 100);
  const tone = pct >= 80 ? "high" : pct >= 60 ? "mid" : "low";
  return <div className={`ring ring-${tone}`} style={{ "--p": pct }} title={`${pct}%`}><span>{pct}</span></div>;
}

function TierACard({ card, ...actions }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const [tr] = useTranslate();
  return (
    <Card className={`feed-card ${card.is_selected ? "selected" : ""}`}>
      <div className="feed-head">
        <Ring value={card.relevance_score} />
        <div className="feed-title">
          <div className="badges">
            <span className="tier tier-a">{t("Tier A")}</span>
            {card.event_type && <Badge>{t(titleCase(card.event_type))}</Badge>}
            {card.is_link_only && <Badge variant="link">{t("LINK-GROUNDED")}</Badge>}
            {card.event_date && <Badge variant="date">{fmt.date(card.event_date)}</Badge>}
            {card.source_publisher && <Badge variant="source">{card.source_publisher}</Badge>}
          </div>
          <h3>{tr(card.canonical_title)}</h3>
        </div>
      </div>
      {card.is_link_only && (
        <Caption>{t("Article content was unavailable for automated retrieval")}{t("; this development was identified from its title and publication metadata only — no claim below is based on reading the article body.")}</Caption>
      )}
      {card.opening_context && <p className="lead-text">{tr(card.opening_context)}</p>}
      {(card.strategic_implications || card.nomura_opportunity) && (
        <div className="insights">
          {card.strategic_implications && <div className="insight"><div className="section-label">{t("Strategic implications")}</div><p>{tr(card.strategic_implications)}</p></div>}
          {card.nomura_opportunity && <div className="insight insight-accent"><div className="section-label">{t("Opportunity for Nomura")}</div><p>{tr(card.nomura_opportunity)}</p></div>}
        </div>
      )}
      {card.related_companies.length > 0 && <div className="chips">{card.related_companies.map((c) => <span className="chip" key={c}>{c}</span>)}</div>}
      <CardActions url={card.source_url} label={card.source_link_label} selected={card.is_selected} {...actions} />
    </Card>
  );
}

function TierBCard({ article, ...actions }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const [tr] = useTranslate();
  const confidence = article.triage_confidence_label;
  return (
    <Card className={`feed-card feed-card-b ${article.is_selected ? "selected" : ""}`}>
      <div className="badges">
        <span className="tier tier-b">{t("Tier B")}</span>
        <Badge variant="link">{t(TIER_B_STATUS[article.status] ?? "Awaiting specialist analysis")}</Badge>
        {confidence && <Badge variant="score">{t("Triage confidence")} {confidence}</Badge>}
        {article.publication_date && <Badge variant="date">{fmt.date(article.publication_date)}</Badge>}
        {article.publisher && <Badge variant="source">{article.publisher}</Badge>}
      </div>
      <h3>{tr(article.title) || article.url}</h3>
      {article.excerpt && <p className="lead-text">{tr(article.excerpt)}</p>}
      {article.key_points.length > 0 && (
        <div className="key-points-box"><div className="section-label">{t("Key points from the article")}</div><ul>{article.key_points.map((p, i) => <li key={i}>{tr(p)}</li>)}</ul></div>
      )}
      {confidence && <Caption>{t("Triage confidence reflects a preliminary relevance screen, not factual accuracy.")}</Caption>}
      <CardActions url={article.url} label="Read Original" selected={article.is_selected} {...actions} />
    </Card>
  );
}

export default function Current() {
  const fmt = useFormat();
  const { t, tf } = useLanguage();
  const state = useApi("/current");
  const newsletter = useApi("/newsletter");
  const action = useAction();
  const [mode, setMode] = useState("normal");
  const [demo, setDemo] = useState(false);
  const [demoSel, setDemoSel] = useState([]);
  useEffect(() => { if (demo) seedTranslations(DEMO_JA); }, [demo]);
  const { reload } = state;
  const scanning = state.data?.view.is_newer_scan_running;

  useEffect(() => {
    if (!scanning) return undefined;
    const timer = setInterval(reload, 8000);
    return () => clearInterval(timer);
  }, [scanning, reload]);

  useEffect(() => {
    if (mode !== "full") return undefined;
    const onKey = (e) => e.key === "Escape" && setMode("normal");
    document.body.classList.add("no-scroll");
    window.addEventListener("keydown", onKey);
    return () => { window.removeEventListener("keydown", onKey); document.body.classList.remove("no-scroll"); };
  }, [mode]);

  const refresh = () => Promise.all([state.reload(), newsletter.reload()]);
  const toggle = (id) => demo ? setDemoSel((sel) => (sel.includes(id) ? sel.filter((x) => x !== id) : [...sel, id])) : action.run(id, async () => {
    await api("/newsletter/toggle", { method: "POST", body: { id } });
    await refresh();
  });

  const data = demo ? {
    ...DEMO,
    view: { ...DEMO.view, events: DEMO.view.events.map((e) => ({ ...e, is_selected: demoSel.includes(e.event_id) })) },
    tier_b: DEMO.tier_b.map((a) => ({ ...a, is_selected: demoSel.includes(a.selection_id) })),
  } : state.data;
  const demoItems = demoSel.map((id) => {
    const e = DEMO.view.events.find((x) => x.event_id === id);
    return e ? { id, tier: "A", title: e.canonical_title } : { id, tier: "B", title: DEMO.tier_b.find((a) => a.selection_id === id)?.title ?? id };
  });
  const nlState = demo ? { data: { items: demoItems, generated: null }, error: null } : newsletter;

  const details = {};
  for (const c of data?.view.events ?? []) {
    details[c.event_id] = { summary: c.opening_context, extra: c.strategic_implications, source: c.source_publisher, url: c.source_url, date: c.event_date, score: c.relevance_score };
  }
  for (const a of data?.tier_b ?? []) {
    details[a.selection_id] = { summary: a.excerpt, points: a.key_points, source: a.publisher, url: a.url, date: a.publication_date };
  }

  const [tab, setTab] = useState("all");
  const [q, setQ] = useState("");
  const [sort, setSort] = useState("relevance");
  const [selOnly, setSelOnly] = useState(false);
  const view = useMemo(() => {
    const match = (text) => !q || text.toLowerCase().includes(q.toLowerCase());
    const events = (data?.view.events ?? [])
      .filter((c) => match(`${c.canonical_title} ${c.opening_context ?? ""} ${c.source_publisher ?? ""} ${c.related_companies.join(" ")}`) && (!selOnly || c.is_selected))
      .sort((a, b) => sort === "date" ? String(b.event_date ?? "").localeCompare(String(a.event_date ?? "")) : b.relevance_score - a.relevance_score);
    const tierB = (data?.tier_b ?? [])
      .filter((a) => match(`${a.title ?? ""} ${a.excerpt ?? ""} ${a.publisher ?? ""}`) && (!selOnly || a.is_selected))
      .sort((a, b) => sort === "date" ? String(b.publication_date ?? "").localeCompare(String(a.publication_date ?? "")) : 0);
    return { events, tierB };
  }, [data, q, sort, selOnly]);
  const selectedCount = (data?.view.events ?? []).filter((c) => c.is_selected).length + (data?.tier_b ?? []).filter((a) => a.is_selected).length;

  return (
    <div className={`current-grid mode-${mode}`}>
      <div className="current-main">
      <PageHeader title={`${t("CURRENT")} — ${t("Latest Intelligence")}`} subtitle={t("Live scan results, curated into a newsletter")}>
        {data?.has_snapshot && <span className="scan-state"><Dot tone={data.view.is_newer_scan_running ? "warning" : "success"} />{t(data.view.is_newer_scan_running ? "Scan in progress" : "Up to date")}</span>}
      </PageHeader>
      {action.notice}
      {demo && <div className="alert alert-info demo-banner">
        <span>{t("Sample preview")} — fictional example data, no live scan or LLM required. {t("Generation is disabled.")}</span>
        <button className="button" onClick={() => { setDemo(false); setDemoSel([]); }}>{t("Exit sample")}</button>
      </div>}
      <Loading state={demo ? { data, error: null } : state}>
        {({ has_snapshot, view: v, tier_b, tier_b_omitted }) => (
          <>
            {!has_snapshot ? (
              <div className="empty-hero">
                <div className="empty-icon">⚡</div>
                <h3>{t("No Current Intelligence Available")}</h3>
                <p>{t("No completed CURRENT live scan has produced qualifying intelligence yet.")}</p>
                <button className="button primary" onClick={() => setDemo(true)}>{t("Preview with sample data")}</button>
                <Caption>{t("Please check back after the next administrative live scan.")}</Caption>
                {v.is_newer_scan_running && <Caption>{t(SCANNING)}</Caption>}
              </div>
            ) : (
              <>
                <div className="scan-banner">
                  <div>
                    <div className="eyebrow">{t("Latest Available Intelligence")}</div>
                    {v.finished_at && <div className="scan-time">{t("Last completed live scan")}: <b>{fmt.time(v.finished_at)}</b></div>}
                  </div>
                  {(v.is_newer_scan_running || BANNERS[v.latest_attempt_outcome]) && (
                    <p className="scan-note">{t(v.is_newer_scan_running ? SCANNING : BANNERS[v.latest_attempt_outcome])}</p>
                  )}
                </div>
                <div className="kpi-row kpi-compact">
                  <Kpi label={t("Relevant Articles")} value={v.relevant_count} />
                  <Kpi label={t("Events")} value={v.event_count} />
                  <Kpi label={t("Sources")} value={v.source_count} />
                  <Kpi label={t("Link-only Developments")} value={v.link_only_count} />
                </div>

                <div className="feed-toolbar">
                  <Segmented label="Tier" value={tab} onChange={setTab} options={[["all", `${t("All")} · ${view.events.length + view.tierB.length}`], ["A", `${t("Tier A")} · ${view.events.length}`], ["B", `${t("Tier B")} · ${view.tierB.length}`]]} />
                  <input className="search" type="search" placeholder={t("Search developments")} value={q} onChange={(e) => setQ(e.target.value)} />
                  <Segmented label={t("Sort by")} value={sort} onChange={setSort} options={[["relevance", t("Relevance")], ["date", t("Newest")]]} />
                  <label className="check toggle"><input type="checkbox" checked={selOnly} onChange={(e) => setSelOnly(e.target.checked)} />{t("Selected only")} <span className="pill">{selectedCount}</span></label>
                </div>

                {tab !== "B" && (
                  <>
                    <h3 className="feed-heading"><span className="tier tier-a">{t("Tier A")}</span> {t("Relevant Developments")}</h3>
                    {view.events.length === 0 && <div className="empty-state">{t("No items match your filters")}</div>}
                    {view.events.map((card) => (
                      <TierACard key={card.event_id} card={card} busy={action.busy === card.event_id} onToggle={() => toggle(card.event_id)} />
                    ))}
                  </>
                )}
              </>
            )}
            {has_snapshot && tab !== "A" && (
              <>
                <h3 className="feed-heading"><span className="tier tier-b">{t("Tier B")}</span> {t("Relevant articles awaiting analysis")}</h3>
                {tier_b.length === 0 ? (
                  <Caption>{t("No articles currently awaiting specialist analysis for the latest scan.")}</Caption>
                ) : (
                  <Caption>{tf("{n} article(s) passed relevance triage this run but have not yet completed specialist analysis (deep-analysis budget, timeout, or a recoverable failure) — shown here as retrieved, with no generated assessment.", { n: tier_b.length })}</Caption>
                )}
                {tier_b.length > 0 && view.tierB.length === 0 && <div className="empty-state">{t("No items match your filters")}</div>}
                {view.tierB.map((article) => (
                  <TierBCard key={article.article_id} article={article} busy={action.busy === article.selection_id} onToggle={() => toggle(article.selection_id)} />
                ))}
                {tier_b_omitted > 0 && <Caption>{tf("({n} candidate(s) were eligible but omitted — no usable retrieved text or source URL.)", { n: tier_b_omitted })}</Caption>}
              </>
            )}
          </>
        )}
      </Loading>
      </div>
      <aside className="current-side">
        <Newsletter demo={demo} onDemoRemove={toggle} state={nlState} refresh={demo ? () => {} : refresh} details={details} mode={mode} setMode={setMode} />
      </aside>
    </div>
  );
}
