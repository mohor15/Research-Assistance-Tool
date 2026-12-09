// Clearly-fictional sample content so the Current tab (and its Japanese view)
// can be previewed without a live scan or a running LLM. Never sent to the API.
export const DEMO = {
  has_snapshot: true,
  view: {
    finished_at: new Date().toISOString(),
    is_newer_scan_running: false,
    latest_attempt_outcome: "ok",
    relevant_count: 3, event_count: 2, source_count: 2, link_only_count: 0,
    events: [
      {
        event_id: "demo-a1", is_selected: false, is_link_only: false, relevance_score: 0.91,
        event_type: "partnership", source_publisher: "Example Wire", event_date: new Date().toISOString().slice(0, 10),
        source_url: "https://example.com/a1", source_link_label: "Read Original",
        canonical_title: "Example Bank launches AI assistant for corporate clients",
        opening_context: "Example Bank announced a generative-AI assistant that helps corporate treasury teams analyse cash positions and draft payment instructions.",
        strategic_implications: "Peers may accelerate AI-assisted treasury offerings, raising client expectations for faster, conversational cash-management services.",
        nomura_opportunity: "Potential to compare Nomura's institutional client tooling and identify gaps in AI-assisted workflow support.",
        related_companies: ["Example Bank"],
      },
      {
        event_id: "demo-a2", is_selected: false, is_link_only: false, relevance_score: 0.84,
        event_type: "funding", source_publisher: "Sample Finance Daily", event_date: new Date().toISOString().slice(0, 10),
        source_url: "https://example.com/a2", source_link_label: "Read Original",
        canonical_title: "Sample Fintech raises Series B to expand fraud-detection platform",
        opening_context: "Sample Fintech secured new funding to scale its machine-learning fraud-detection platform across Asia.",
        strategic_implications: "Continued investor appetite for risk-and-compliance AI suggests growing demand from regulated institutions.",
        nomura_opportunity: "Possible partnership or benchmarking opportunity in the compliance technology space.",
        related_companies: ["Sample Fintech"],
      },
    ],
  },
  tier_b: [
    {
      article_id: "demo-b1", selection_id: "tier_b:demo-b1", is_selected: false, status: "pending_retry",
      title: "Demo Analytics publishes outlook on AI adoption in capital markets",
      publisher: "Demo Analytics", publication_date: new Date().toISOString().slice(0, 10),
      triage_confidence_label: "Medium", url: "https://example.com/b1",
      key_points: ["Adoption is highest in research and compliance workflows.", "Data quality remains the main barrier to scaling."],
      excerpt: "A new report surveys how capital-markets firms are deploying AI across front- and back-office functions.",
    },
  ],
  tier_b_omitted: 0,
};

export const DEMO_JA = {
  "Example Bank launches AI assistant for corporate clients": "エグザンプル銀行、法人顧客向けAIアシスタントを発表",
  "Example Bank announced a generative-AI assistant that helps corporate treasury teams analyse cash positions and draft payment instructions.": "エグザンプル銀行は、法人財務チームの資金ポジション分析や支払指示書の作成を支援する生成AIアシスタントを発表しました。",
  "Peers may accelerate AI-assisted treasury offerings, raising client expectations for faster, conversational cash-management services.": "同業他社がAI活用型トレジャリー・サービスの提供を加速させる可能性があり、顧客は、より迅速で対話型のキャッシュマネジメント・サービスを期待するようになります。",
  "Potential to compare Nomura's institutional client tooling and identify gaps in AI-assisted workflow support.": "野村の機関投資家向けツールを比較し、AI支援ワークフローにおける不足点を特定する機会となり得ます。",
  "Sample Fintech raises Series B to expand fraud-detection platform": "サンプル・フィンテック、不正検知プラットフォーム拡大のためシリーズBで資金調達",
  "Sample Fintech secured new funding to scale its machine-learning fraud-detection platform across Asia.": "サンプル・フィンテックは、機械学習を用いた不正検知プラットフォームをアジア全域に展開するための新たな資金を調達しました。",
  "Continued investor appetite for risk-and-compliance AI suggests growing demand from regulated institutions.": "リスク・コンプライアンス分野のAIに対する投資家の関心が続いていることは、規制対象の金融機関からの需要拡大を示唆しています。",
  "Possible partnership or benchmarking opportunity in the compliance technology space.": "コンプライアンス・テクノロジー分野での提携またはベンチマーキングの機会が考えられます。",
  "Demo Analytics publishes outlook on AI adoption in capital markets": "デモ・アナリティクス、資本市場におけるAI導入の見通しを公表",
  "Adoption is highest in research and compliance workflows.": "導入率が最も高いのは、リサーチおよびコンプライアンス業務です。",
  "Data quality remains the main barrier to scaling.": "データ品質が、拡大に向けた最大の障壁であり続けています。",
  "A new report surveys how capital-markets firms are deploying AI across front- and back-office functions.": "新しいレポートは、資本市場の各社がフロントおよびバックオフィス業務全般でAIをどのように展開しているかを調査しています。",
};
