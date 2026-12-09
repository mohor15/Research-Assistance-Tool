import { useEffect } from "react";
import { api, useApi } from "./api.js";
import Newsletter from "./Newsletter.jsx";
import { Badge, Caption, Card, Link, Loading, Metrics, SectionLabel, safeUrl, titleCase, useAction, useFormat, useLanguage } from "./ui.jsx";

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
    <div className="card-actions">
      {safeUrl(url) ? <Link className="button" url={url}>{t(label)} ↗</Link> : <Caption>{t("No source link available")}</Caption>}
      <button className={selected ? "button" : "button primary"} disabled={busy} onClick={onToggle}>
        {selected ? `✓ ${t("Added to Newsletter")}` : `+ ${t("Add to Newsletter")}`}
      </button>
    </div>
  );
}

function TierACard({ card, ...actions }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  return (
    <Card>
      <b>{card.canonical_title}</b>
      <div className="badges">
        <Badge variant="score">Score {(card.relevance_score * 100).toFixed(0)}</Badge>
        {card.event_type && <Badge>{titleCase(card.event_type)}</Badge>}
        {card.is_link_only && <Badge variant="link">{t("LINK-GROUNDED")}</Badge>}
        {card.source_publisher && <Badge variant="source">Source: {card.source_publisher}</Badge>}
        {card.event_date && <Badge variant="date">{fmt.date(card.event_date)}</Badge>}
      </div>
      {card.is_link_only && (
        <Caption>{t("Article content was unavailable for automated retrieval")}; this development was identified from its title and publication metadata only — no claim below is based on reading the article body.</Caption>
      )}
      {card.opening_context && <div className="summary-box">{card.opening_context}</div>}
      {card.strategic_implications && <><SectionLabel>{t("Strategic implications")}</SectionLabel><p>{card.strategic_implications}</p></>}
      {card.nomura_opportunity && <><SectionLabel>{t("Opportunity for Nomura")}</SectionLabel><p>{card.nomura_opportunity}</p></>}
      {card.related_companies.length > 0 && <Caption>Related: {card.related_companies.join(", ")}</Caption>}
      <hr />
      <CardActions url={card.source_url} label={card.source_link_label} selected={card.is_selected} {...actions} />
    </Card>
  );
}

function TierBCard({ article, ...actions }) {
  const fmt = useFormat();
  const { t } = useLanguage();
  const confidence = article.triage_confidence_label;
  return (
    <Card>
      <b>{article.title || article.url}</b>
      <div className="badges">
        <Badge variant="link">{t(TIER_B_STATUS[article.status] ?? "Awaiting specialist analysis")}</Badge>
        {article.publisher && <Badge variant="source">Source: {article.publisher}</Badge>}
        {confidence && <Badge variant="score">Triage confidence {confidence}</Badge>}
        {article.publication_date && <Badge variant="date">{fmt.date(article.publication_date)}</Badge>}
      </div>
      {confidence && <Caption>{t("Triage confidence reflects a preliminary relevance screen, not factual accuracy.")}</Caption>}
      {article.key_points.length > 0 && (
        <>
          <SectionLabel>{t("Key points from the article")}</SectionLabel>
          <div className="key-points-box"><ul>{article.key_points.map((p, i) => <li key={i}>{p}</li>)}</ul></div>
        </>
      )}
      {article.excerpt && <div className="summary-box">{article.excerpt}</div>}
      <hr />
      <CardActions url={article.url} label="Read Original" selected={article.is_selected} {...actions} />
    </Card>
  );
}

export default function Current() {
  const fmt = useFormat();
  const { t } = useLanguage();
  const state = useApi("/current");
  const newsletter = useApi("/newsletter");
  const action = useAction();
  const { reload } = state;
  const scanning = state.data?.view.is_newer_scan_running;

  useEffect(() => {
    if (!scanning) return undefined;
    const timer = setInterval(reload, 8000);
    return () => clearInterval(timer);
  }, [scanning, reload]);

  const refresh = () => Promise.all([state.reload(), newsletter.reload()]);
  const toggle = (id) => action.run(id, async () => {
    await api("/newsletter/toggle", { method: "POST", body: { id } });
    await refresh();
  });

  return (
    <>
      <h2>{t("CURRENT")} — {t("Latest Intelligence")}</h2>
      {action.notice}
      <Loading state={state}>
        {({ has_snapshot, view, tier_b, tier_b_omitted }) => (
          <>
            {!has_snapshot ? (
              <Card>
                <h3>{t("No Current Intelligence Available")}</h3>
                <p>No completed CURRENT live scan has produced qualifying intelligence yet.</p>
                <Caption>Please check back after the next administrative live scan.</Caption>
                {view.is_newer_scan_running && <Caption>{SCANNING}</Caption>}
              </Card>
            ) : (
              <>
                <div className="eyebrow">{t("Latest Available Intelligence")}</div>
                {view.finished_at && <h3>{t("Last completed live scan")}: {fmt.time(view.finished_at)}</h3>}
                {view.is_newer_scan_running
                  ? <Caption>{t(SCANNING)}</Caption>
                  : BANNERS[view.latest_attempt_outcome] && <Caption>{t(BANNERS[view.latest_attempt_outcome])}</Caption>}
                <Metrics boxed items={[[t("Relevant Articles"), view.relevant_count], [t("Events"), view.event_count], [t("Sources"), view.source_count], [t("Link-only Developments"), view.link_only_count]]} />
                <h3><span className="tier tier-a">{t("Tier A")}</span> {t("Relevant Developments")}</h3>
                {view.events.map((card) => (
                  <TierACard key={card.event_id} card={card} busy={action.busy === card.event_id} onToggle={() => toggle(card.event_id)} />
                ))}
              </>
            )}
            <hr />
            <h3><span className="tier tier-b">{t("Tier B")}</span> {t("Relevant articles awaiting analysis")}</h3>
            {tier_b.length === 0 ? (
              <Caption>No articles currently awaiting specialist analysis for the latest scan.</Caption>
            ) : (
              <Caption>{tier_b.length} article(s) passed relevance triage this run but have not yet completed specialist analysis (deep-analysis budget, timeout, or a recoverable failure) — shown here as retrieved, with no generated assessment.</Caption>
            )}
            {tier_b.map((article) => (
              <TierBCard key={article.article_id} article={article} busy={action.busy === article.selection_id} onToggle={() => toggle(article.selection_id)} />
            ))}
            {tier_b_omitted > 0 && <Caption>({tier_b_omitted} candidate(s) were eligible but omitted — no usable retrieved text or source URL.)</Caption>}
          </>
        )}
      </Loading>
      <Newsletter state={newsletter} refresh={refresh} />
    </>
  );
}
