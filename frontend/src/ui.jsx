import { createContext, useContext, useState } from "react";
import { EXTRA_TRANSLATIONS } from "./i18nExtra.js";

export const Meta = createContext({ timezone: "Asia/Kolkata" });
export const Language = createContext({ language: "en", setLanguage: () => {}, t: (text) => text, tf: (text) => text });

const BASE_TRANSLATIONS = {
  "Score": "スコア",
  "Triage confidence": "トリアージ信頼度",
  "Sample preview": "サンプルプレビュー",
  "Generation is disabled.": "生成機能は無効です。",
  "Exit sample": "サンプルを終了",
  "Preview with sample data": "サンプルデータでプレビュー",
  "Selection": "選択",
  "Preview": "プレビュー",
  
  "Log in": "ログイン",
  "Username": "ユーザー名",
  "Password": "パスワード",
  "Navigation": "ナビゲーション",
  "Log out": "ログアウト",
  "Loading…": "読み込み中…",
  "CURRENT": "現在",
  "Morning Digest": "朝のダイジェスト",
  "Evening Digest": "夕方のダイジェスト",
  "Dashboard": "ダッシュボード",
  "Peers": "ピア企業",
  "AI Providers": "AIプロバイダー",
  "Startups": "スタートアップ",
  "Analysts": "アナリスト",
  "Cross-Market Themes": "市場横断テーマ",
  "Sources": "ソース",
  "CURRENT / Live Scan (Admin)": "現在 / ライブスキャン（管理）",
  "Latest Intelligence": "最新のインテリジェンス",
  "Newsletter": "ニュースレター",
  "Dashboard": "ダッシュボード",
  "Morning Digest": "朝のダイジェスト",
  "Evening Digest": "夕方のダイジェスト",
  "Startups": "スタートアップ",
  "Peers": "ピア企業",
  "AI Providers": "AIプロバイダー",
  "Analysts": "アナリスト",
  "Cross-Market Themes": "市場横断テーマ",
  "Sources": "ソース",
  "Loading…": "読み込み中…",
  "empty": "ありません",
  "Title": "タイトル",
  "Company": "企業",
  "Event type": "イベント種類",
  "Event date": "イベント日",
  "Relevance": "関連度",
  "Confidence": "確信度",
  "Select an event for detail": "詳細を表示するイベントを選択",
  "No events match the current filters.": "現在のフィルターに一致するイベントはありません。",
  "Select an event for detail": "詳細を表示するイベントを選択",
  "Cannot reach the API": "APIに接続できません",
  "Check that the backend is running on port 8000.": "バックエンドがポート8000で起動していることを確認してください。",
  "Login is not configured yet": "ログインがまだ設定されていません",
  "English": "英語",
  "Japanese": "日本語",
  "Language": "言語",
  "Operational status": "運用ステータス",
  "Scheduler": "スケジューラ",
  "Last heartbeat": "最終ハートビート",
  "Next Morning run": "次回の朝の実行",
  "Next Evening run": "次回の夕方の実行",
  "Scheduler started": "スケジューラ開始時刻",
  "Last run": "前回の実行",
  "Latest Intelligence": "最新のインテリジェンス",
  "Market Activity": "市場活動",
  "By event type": "イベント種類別",
  "By company": "企業別",
  "Events": "イベント",
  "High-Relevance Events": "関連度の高いイベント",
  "Filtered Events": "絞り込み済みイベント",
  "Date range (days)": "期間（日数）",
  "Company contains": "企業名に含む文字",
  "Any": "すべて",
  "Minimum relevance": "最小関連度",
  "Minimum confidence": "最小確信度",
  "Event Detail": "イベント詳細",
  "Themes": "テーマ",
  "No operational digest": "運用ダイジェストがありません:",
  "Every configured entity is always shown here, whether or not it has recent qualifying developments.":
    "最近の対象となる動向があるかどうかにかかわらず、設定済みのすべての企業がここに表示されます。",
  "Historical lookback (days)": "過去の参照期間（日）",
  "Articles published": "公開された記事",
  "Articles retrieved": "取得した記事",
  "Relevant items": "関連項目",
  "Official source": "公式ソース",
  "No official source configured": "公式ソースが設定されていません",
  "Status": "ステータス",
  "Reason": "理由",
  "unknown": "不明",
  "Latest": "最新",
  "date unknown": "日付不明",
  "Open article": "記事を開く",
  "All": "すべて",
  "article(s) published in this historical lookback": "件の記事（この参照期間内）",
  "No digests have been generated yet.": "ダイジェストはまだ生成されていません。",
  "Relevance score": "関連度スコア",
  "Confidence score": "確信度スコア",
  "Related companies": "関連企業",
  "unclassified": "未分類",
  "Scoring breakdown": "スコア内訳",
  "Cluster provenance": "クラスター出典",
  "Linked research items": "関連調査項目",
  "Sources": "ソース",
  "Generated report": "生成レポート",
  "No report has been generated for this event yet.": "このイベントのレポートはまだ生成されていません。",
  "Report generation failed": "レポート生成に失敗しました",
  "Opening context": "冒頭の背景",
  "Details": "詳細",
  "Strategic implications": "戦略的な示唆",
  "Opportunity for Nomura": "野村への機会",
  "Source evidence": "ソース証拠",
  "unknown publisher": "発行元不明",
  "Why it matters": "重要な理由",
  "Source": "ソース",
  "No generated summary available for this event (report generation failed).":
    "このイベントには生成済みの要約がありません（レポート生成に失敗しました）。",
  "Relevant Developments": "関連する動向",
  "Relevant Articles": "関連記事",
  "Link-only Developments": "リンクのみの動向",
  "A new live scan is currently running. Results will appear here when the scan completes successfully.":
    "新しいライブスキャンを実行中です。スキャンが正常に完了すると結果が表示されます。",
  "The latest live scan did not produce a new available snapshot. Showing the most recent available intelligence.":
    "最新のライブスキャンでは利用可能な新しいスナップショットが生成されませんでした。直近の利用可能なインテリジェンスを表示しています。",
  "Latest scan completed but did not produce qualifying developments. Showing the most recent available intelligence.":
    "最新のスキャンは完了しましたが、対象となる動向が生成されませんでした。直近の利用可能なインテリジェンスを表示しています。",
  "Latest scan found candidates worth a closer look, but specialist analysis could not finish assessing them this run (model timeout/failure). They remain queued for a later scan. Showing the most recent available intelligence.":
    "最新のスキャンでは詳しい確認に値する候補が見つかりましたが、今回の専門家分析が完了しませんでした（モデルのタイムアウトまたは失敗）。候補は次回以降のスキャンに残っています。直近の利用可能なインテリジェンスを表示しています。",
  "Relevant articles awaiting analysis": "分析待ちの関連記事",
  "LINK-GROUNDED": "リンクに基づく情報",
  "Article content was unavailable for automated retrieval": "記事本文を自動取得できませんでした",
  "Link-only Developments": "リンクのみの動向",
  "Tier A": "ティアA",
  "Tier B": "ティアB",
  "Read Original": "原文を読む",
  "Added to Newsletter": "ニュースレターに追加済み",
  "Add to Newsletter": "ニュースレターに追加",
  "No source link available": "ソースリンクはありません",
  "Article content was unavailable for automated retrieval": "記事本文を自動取得できませんでした",
  "Awaiting specialist analysis": "専門家による分析待ち",
  "Awaiting specialist analysis (deep-analysis budget not yet reached)": "専門家による分析待ち（詳細分析の予算上限に未到達）",
  "Awaiting specialist analysis (previous attempt timed out or failed; eligible for retry)": "専門家による分析待ち（前回の試行がタイムアウトまたは失敗。再試行可能）",
  "Key points from the article": "記事の要点",
  "Triage confidence": "一次スクリーニングの確信度",
  "Triage confidence reflects a preliminary relevance screen, not factual accuracy.":
    "一次スクリーニングの確信度は、事実の正確性ではなく予備的な関連度判定を示します。",
  "No Current Intelligence Available": "現在のインテリジェンスはありません",
  "Latest Available Intelligence": "最新の利用可能なインテリジェンス",
  "Last completed live scan": "最終完了ライブスキャン",
  "Fetch full article": "記事全文を取得",
  "Regenerate report": "レポートを再生成",
  "Remove": "削除",
  "Generate Newsletter": "ニュースレターを生成",
  "Download newsletter (.md)": "ニュースレターをダウンロード（.md）",
  "Download newsletter (.pdf)": "ニュースレターをダウンロード（.pdf）",
  "Working": "処理中",
  "Setting saved.": "設定を保存しました。",
  "Automatic digest email delivery settings": "ダイジェストメール配信設定",
  "Current recipient": "現在の宛先",
  "Change default recipient": "デフォルトの宛先を変更",
  "Save recipient": "宛先を保存",
  "Automatic delivery enabled": "自動配信を有効にする",
  "Email this newsletter": "このニュースレターをメール送信",
  "Send to myself": "自分に送信",
  "Send to someone else": "他の人に送信",
  "Send to this address": "この宛先に送信",
  "Selected developments will be used to generate the newsletter.":
    "選択した動向をニュースレター生成に使用します。",
  "Select one or more developments to generate a newsletter.":
    "ニュースレターを生成するには、1件以上の動向を選択してください。",
  "event(s) selected": "件のイベントを選択中",
  "Selection changed since this newsletter was generated": "ニュースレター生成後に選択内容が変更されています",
  "Run Live Current Scan now": "現在のライブスキャンを今すぐ実行",
  "CURRENT / Live Scan": "現在 / ライブスキャン",
  "CURRENT Scan Explorer": "現在のスキャンエクスプローラー",
  "Last CURRENT run": "前回の現在スキャン",
  "Events in last CURRENT digest": "前回の現在ダイジェストのイベント",
  "Retrieved Articles": "取得済み記事",
  "Pipeline Funnel": "処理パイプライン",
  "Analysis coverage": "分析対象範囲",
  "Run ID": "実行ID",
  "Started": "開始",
  "Finished": "終了",
  "Period": "期間",
  "Source": "ソース",
  "Category": "カテゴリ",
  "Published": "公開日",
  "Retrieved": "取得日時",
  "Unknown": "不明",
  "Search": "検索",
  "Filter": "絞り込み",
  "Email this newsletter": "このニュースレターをメール送信",
  "Send to myself": "自分に送信",
  "Send to someone else": "他の人に送信",
  "Send to this address": "この宛先に送信",
  "Selected developments will be used to generate the newsletter.": "選択した動向をニュースレター生成に使用します。",
  "Select one or more developments to generate a newsletter.": "ニュースレターを生成するには、1件以上の動向を選択してください。",
  "event(s) selected": "件のイベントを選択中",
  "Fetch full article": "記事全文を取得",
  "Regenerate report": "レポートを再生成",
  "Remove": "削除",
  "Generate Newsletter": "ニュースレターを生成",
  "Diagnostics": "診断",
  "No CURRENT scan has ever been run against this database.": "このデータベースでは現在スキャンが一度も実行されていません。",
  "Period scanned": "スキャン期間",
  "run_id": "実行ID",
  "Retrieval & evidence": "取得と証拠",
  "Sources attempted": "試行したソース",
  "Candidates discovered": "検出した候補",
  "Evidence created": "作成した証拠",
  "Date-qualified (hard gate)": "日付適合（厳格ゲート）",
  "Routing & triage (Qwen)": "ルーティングと一次スクリーニング（Qwen）",
  "Structurally eligible": "構造上の対象",
  "Sent to triage": "一次スクリーニング送信",
  "Triage Qwen batches": "一次スクリーニングのQwenバッチ",
  "Triage relevant winners": "一次スクリーニングの関連候補",
  "Deep analysis (Qwen) & output": "詳細分析（Qwen）と出力",
  "Deep Qwen calls attempted": "詳細分析のQwen呼び出し試行",
  "Deep Qwen successes": "詳細分析の成功",
  "Deep Qwen timeouts/failures": "詳細分析のタイムアウト/失敗",
  "ResearchItems created": "作成した調査項目",
  "Events & digest": "イベントとダイジェスト",
  "Digest-qualified events": "ダイジェスト対象イベント",
  "Digest status": "ダイジェストステータス",
  "A manually-triggered, rolling scan covering": "手動実行のローリングスキャン対象",
  "independent of the 08:00/20:00 scheduler": "08:00/20:00スケジューラとは独立",
  "CURRENT scan finished — the digest below is up to date.": "現在のスキャンが完了しました。以下のダイジェストは最新です。",
  "A previous CURRENT scan appears to have stopped": "以前の現在スキャンが停止した可能性があります",
  "Starting a new scan will reclaim it.": "新しいスキャンを開始するとロックが再取得されます。",
  "CURRENT scan already running": "現在スキャンは実行中です",
  "Scan launch is starting up — waiting for it to register...": "スキャンの起動を開始しました。登録を待っています...",
  "No CURRENT digest has ever been persisted.": "現在ダイジェストは保存されていません。",
  "No qualifying developments found": "対象となる動向は見つかりませんでした",
  "This is a valid, successful empty result.": "これは有効な成功結果で、該当件数は0件です。",
  "Transparent, read-only view of one CURRENT run": "1回の現在スキャンの取得記事と形成イベントを示す読み取り専用ビュー",
  "No CURRENT run has ever been recorded.": "現在スキャンの実行記録はありません。",
  "CURRENT runs": "現在スキャンの実行",
  "success": "成功",
  "partial_success": "部分的成功",
  "failed": "失敗",
  "Candidates discovered": "検出した候補",
  "Evidence created": "作成した証拠",
  "Agent candidates analyzed": "エージェントが分析した候補",
  "Relevant developments": "関連する動向",
  "Events formed": "形成されたイベント",
  "Pipeline Funnel": "処理パイプライン",
  "Pipeline funnel explanation": "各段階で候補がどこで除外されたかを、この実行に保存されたカウンターで確認できます。「n/a」はゼロではなく、この実行がカウンター導入前であることを示します。",
  "candidate(s) skipped due to the LLM budget": "件の候補が日付ゲートを通過しましたが、LLMバッチ/予算上限により今回の一次スクリーニングに送信されませんでした。",
  "Analysis coverage": "分析対象範囲",
  "Analysis coverage explanation": "エージェントによる却下とは、一次スクリーニングまたは詳細分析を実行し、候補が無関係と判断したことを示します。未分析とは証拠はあるが処理停止理由の記事単位記録がない状態です。",
  "Agent budget transparency": "エージェント予算の透明性",
  "No articles reconstructed for this run.": "この実行の取得記事を再構成できませんでした。",
  "Agent / category": "エージェント / カテゴリ",
  "Analysis status": "分析ステータス",
  "Analyzed": "分析済み",
  "Link-grounded": "リンクに基づく",
  "Rejected by deep analysis": "詳細分析で却下",
  "Rejected by triage": "一次スクリーニングで却下",
  "Not analyzed": "未分析",
  "Content unavailable": "本文なし",
  "Relevant": "関連",
  "Irrelevant": "無関係",
  "Ambiguous": "曖昧",
  "Has Event": "イベントあり",
  "No Event": "イベントなし",
  "Event status": "イベントステータス",
  "retrieved articles shown": "件の取得記事を表示",
  "Article": "記事",
  "untitled": "無題",
  "Precision": "精度",
  "Event": "イベント",
  "Content unavailable reason": "本文取得不可の理由",
  "open": "開く",
  "URL unavailable": "URLなし",
  "Open article detail": "記事詳細を開く",
  "No events reconstructed for this run.": "この実行のイベントを再構成できませんでした。",
  "Digest-qualified": "ダイジェスト対象",
  "Event ID": "イベントID",
  "Type": "種類",
  "Related": "関連",
  "none": "なし",
  "None": "なし",
  "is_dated_development": "日付付きの動向",
  "ResearchItems": "調査項目",
  "Report": "レポート",
  "Clean text available": "整形済み本文あり",
  "Evidence ID": "証拠ID",
  "ResearchItem ID": "調査項目ID",
  "Link-grounded": "リンクに基づく",
  "Relevant development identified from title and metadata only": "タイトルとメタデータのみから関連する動向を特定しました。記事本文は利用できません。",
  "Agent": "エージェント",
  "rationale": "根拠",
  "Discovered, but article content could not be retrieved": "検出済みですが、記事本文を取得できませんでした",
  "An agent ran deep analysis and judged this candidate not relevant.": "エージェントが詳細分析を実行し、この候補は無関係と判断しました。",
  "Triage judged this candidate not relevant.": "一次スクリーニングでこの候補は無関係と判断されました。",
  "Reason/stage unavailable for this article": "この記事の理由または処理段階を特定できません。証拠はありますが調査項目が生成されていません。",
  "1. Discovery": "1. 検出",
  "2. Wide-lookback retention (normalize)": "2. 広範な参照期間の保持（正規化）",
  "Excluded, out of lookback": "除外 — 参照期間外",
  "...of which had a known date": "うち既知の日付あり",
  "3. CURRENT hard date gate": "3. 現在スキャンの厳格な日付ゲート",
  "Period candidates": "期間内候補",
  "Date-qualified": "日付適合",
  "Dropped — undated": "除外 — 日付なし",
  "Dropped — stale / future": "除外 — 古い / 将来",
  "4. Routing": "4. ルーティング",
  "Peer": "ピア企業",
  "AI/Technology": "AI・テクノロジー",
  "Startup/Funding": "スタートアップ・資金調達",
  "Unrouted": "ルーティングなし",
  "5. Qwen triage (batched relevance screen)": "5. Qwen一次スクリーニング（バッチ関連度判定）",
  "Triage: relevant": "一次スクリーニング: 関連",
  "Triage: irrelevant": "一次スクリーニング: 無関係",
  "Triage: failures": "一次スクリーニング: 失敗",
  "6. Deep analysis (bounded budget)": "6. 詳細分析（予算上限あり）",
  "Budget": "予算",
  "Attempted": "試行",
  "Succeeded": "成功",
  "Timeouts / failures": "タイムアウト / 失敗",
  "7. Events & digest": "7. イベントとダイジェスト",
  "Digest events": "ダイジェストイベント",
  "Digest persistence status": "ダイジェスト保存ステータス",
  "Evidence items (reconstructed)": "証拠項目（再構成）",
  "Analyzed by agents": "エージェントによる分析",
  "Rejected by an agent": "エージェントによる却下",
  "Not analyzed — reason unavailable": "未分析 — 理由不明",
  "n/a": "なし",
};

export const TRANSLATIONS = { ...BASE_TRANSLATIONS, ...EXTRA_TRANSLATIONS };

export function useLanguage() {
  return useContext(Language);
}

export function useFormat() {
  const { timezone: timeZone } = useContext(Meta);
  const { language } = useContext(Language);
  const parse = (v) => (v ? new Date(v) : null);
  return {
    time: (v) => parse(v)?.toLocaleString(language === "ja" ? "ja-JP" : "en-US", {
      timeZone, month: "short", day: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit", timeZoneName: "short",
    }) ?? "—",
    // Calendar day in the configured timezone, as YYYY-MM-DD.
    date: (v) => parse(v)?.toLocaleDateString(language === "ja" ? "ja-JP" : "en-CA", { timeZone }) ?? null,
  };
}

export const titleCase = (s) => (s ?? "").replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

// Article URLs come from scraped pages, so only plain web links are ever rendered.
export const safeUrl = (url) => (/^https?:\/\//i.test(url ?? "") ? url : null);

export function Link({ url, children, className }) {
  const href = safeUrl(url);
  if (!href) return <span className={className}>{children}</span>;
  return <a className={className} href={href} target="_blank" rel="noopener noreferrer">{children}</a>;
}

export const Badge = ({ variant = "muted", children }) => <span className={`badge badge-${variant}`}>{children}</span>;
export const Card = ({ children, className = "" }) => <div className={`card ${className}`}>{children}</div>;
export const Alert = ({ level = "info", children }) => <div className={`alert alert-${level}`}>{children}</div>;
export const Caption = ({ children }) => <p className="caption">{children}</p>;
export const SectionLabel = ({ children }) => <div className="section-label">{children}</div>;

export function PageHeader({ title, subtitle, children }) {
  return (
    <div className="page-header">
      <div>
        <h2>{title}</h2>
        {subtitle && <p className="page-sub">{subtitle}</p>}
      </div>
      {children && <div className="page-actions">{children}</div>}
    </div>
  );
}

/** Segmented control: options are [value, label]. */
export function Segmented({ value, onChange, options, label }) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map(([v, text]) => (
        <button key={v} type="button" className={String(v) === String(value) ? "active" : ""} onClick={() => onChange(v)}>{text}</button>
      ))}
    </div>
  );
}

/** Horizontal bar list: rows of [label, value]. */
export function BarList({ rows, empty }) {
  const max = Math.max(1, ...rows.map(([, v]) => v));
  if (!rows.length) return <Caption>{empty}</Caption>;
  return (
    <ul className="bar-list">
      {rows.map(([label, value]) => (
        <li key={label}>
          <span className="bar-label" title={label}>{label}</span>
          <span className="bar-track"><span className="bar-fill" style={{ width: `${(value / max) * 100}%` }} /></span>
          <span className="bar-value">{value}</span>
        </li>
      ))}
    </ul>
  );
}

export function Kpi({ label, value, hint, tone }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{tone && <Dot tone={tone} />}{value ?? "n/a"}</div>
      {hint && <div className="kpi-hint">{hint}</div>}
    </div>
  );
}

export const Dot = ({ tone = "neutral" }) => <span className={`dot dot-${tone}`} aria-hidden="true" />;

export function Metric({ label, value }) {
  return (
    <div className="metric">
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value ?? "n/a"}</div>
    </div>
  );
}

export const Metrics = ({ items, boxed }) => (
  <div className="grid metrics">
    {items.map(([label, value]) =>
      boxed ? <Card key={label}><Metric label={label} value={value} /></Card> : <Metric key={label} label={label} value={value} />,
    )}
  </div>
);

export function Expander({ title, children }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="expander" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary>{title}</summary>
      {open && <div className="expander-body">{children}</div>}
    </details>
  );
}

export function Loading({ state, children }) {
  const { t } = useLanguage();
  if (state.data === null) return state.error ? <Alert level="error">{state.error}</Alert> : <Caption>{t("Loading…")}</Caption>;
  return <>{state.error && <Alert level="error">{state.error}</Alert>}{children(state.data)}</>;
}

/** Runs an action with a busy flag and shows its outcome. */
export function useAction() {
  const [busy, setBusy] = useState(null);
  const [notice, setNotice] = useState(null);
  const run = async (key, fn) => {
    setBusy(key);
    setNotice(null);
    try {
      const result = await fn();
      if (result?.message) setNotice({ level: result.level ?? "success", message: result.message });
      else if (result?.warning) setNotice({ level: "warning", message: result.warning });
    } catch (error) {
      setNotice({ level: "error", message: error.message });
    } finally {
      setBusy(null);
    }
  };
  return { busy, run, notice: notice && <Alert level={notice.level}>{notice.message}</Alert> };
}

export function Table({ rows, columns, empty = "empty" }) {
  const { t } = useLanguage();
  const [sort, setSort] = useState(null);
  if (!rows.length) return <Caption>{t(empty)}</Caption>;
  const cols = columns ?? Object.keys(rows[0]).map((k) => [k, k]);
  const sorted = sort
    ? [...rows].sort((a, b) => sort.dir * String(a[sort.key] ?? "").localeCompare(String(b[sort.key] ?? ""), undefined, { numeric: true }))
    : rows;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>{cols.map(([key, label]) => (
            <th key={key} onClick={() => setSort((s) => ({ key, dir: s?.key === key ? -s.dir : 1 }))}>
              {label}{sort?.key === key ? (sort.dir > 0 ? " ↑" : " ↓") : ""}
            </th>
          ))}</tr>
        </thead>
        <tbody>
          {sorted.map((row, i) => (
            <tr key={row.id ?? i}>{cols.map(([key, , render]) => (
              <td key={key}>{render ? render(row[key], row) : Array.isArray(row[key]) ? row[key].join(", ") : String(row[key] ?? "")}</td>
            ))}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Select({ label, value, onChange, options }) {
  return (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map((o) => {
          const [v, text] = Array.isArray(o) ? o : [o, o];
          return <option key={v} value={v}>{text}</option>;
        })}
      </select>
    </label>
  );
}
