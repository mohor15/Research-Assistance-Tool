# Approximate LLM token usage per scan

This estimate describes a **CURRENT scan** using the configured local
`qwen2.5:3b` model. It is an estimate, not measured token telemetry: the
Ollama client currently reads the generated response text but does not record
Ollama's prompt/evaluation token counters.

## Estimate

Assuming 30 articles are triaged, all 30 pass triage and receive specialist
analysis, and the scan creates 30 reportable Tier-A events:

| Work | Approximate input tokens | Approximate output tokens |
|---|---:|---:|
| Batched triage (10 batches of 3) | 13,000–15,000 | 900–1,800 |
| Specialist deep analysis (30 articles) | 69,000–84,000 | 9,000–21,000 |
| Tier-A report generation (30 events) | 70,000–81,000 | 9,000–21,000 |
| **Total for 30 articles** | **152,000–180,000** | **19,000–44,000** |
| **Grand total** |  | **about 171,000–224,000 tokens** |

That is roughly **5,700–7,500 tokens per fully processed article**, with a
midpoint around **6,600 tokens**. A practical rounded estimate is
**approximately 200,000 tokens for 30 fully processed articles**.

## Claude Opus 5.5 API cost estimate

Anthropic's published Claude Opus 5.5 API rates are **$4 per million input
tokens** and **$20 per million output tokens**. Applying those rates to the
token ranges above, without prompt caching:

| Usage for 30 articles | Tokens | Rate | Estimated cost |
|---|---:|---:|---:|
| Input | 152,000–180,000 | $4 / MTok | $0.61–$0.72 |
| Output | 19,000–44,000 | $20 / MTok | $0.38–$0.88 |
| **Combined** | **171,000–224,000** |  | **$0.99–$1.60** |

Using the midpoint (166,000 input and 31,500 output tokens), the estimate is
**about $1.29 per 30-article run**, or roughly **$0.043 per fully processed
article**. The combined low/high totals add the respective range endpoints;
real input and output usage may not reach those endpoints together.

**Tokenizer caveat:** Anthropic notes that Opus 5.5 uses a newer tokenizer
that produces approximately 30% more tokens for the same text than previous
Claude tokenizers (the exact change varies by content). Since the project's
token totals are character-based approximations, not counts from Claude's
tokenizer, treat the costs above as a baseline estimate. If the actual
Opus-token counts are 30% above this baseline, the illustrative range would
be about **$1.29–$2.08 per run**, with a midpoint near **$1.68**. Actual
billing requires measuring tokens with the selected model/API.

The project currently uses local Ollama, so this is a **what-if API cost**,
not the current scan's bill. API pricing excludes applicable taxes and any
account-specific discounts. Prompt caching is not assumed.

## How this is estimated

- Triage handles up to three candidates per call and includes up to 600
  characters of evidence per candidate. Its system prompt is about 3,200
  characters.
- Specialist analysis includes an agent-specific system prompt of about
  4,500–6,200 characters and caps evidence text at 4,000 characters per
  article.
- Tier-A report generation has an approximately 8,700-character system
  prompt and a shorter prompt built from event and extracted facts.
- Character counts are converted using a rough English-text approximation
  of four characters per token. Actual tokenization varies by text,
  language, model, and article length. Generated JSON sizes are also
  estimated rather than measured.
- Ollama receives each response schema through its `format` field. The
  schema-constrained decoding overhead is not represented as a separate
  token count here.

The estimate assumes one deep-analysis call and one report call for every
article. In practice, triage rejects many articles, and reports are generated
for events rather than directly for every article, so real totals are often
lower. Articles longer than the configured evidence cap do not increase the
deep-analysis prompt proportionally. Other run types and Tier-B reports have
different call patterns.

## Is this on the high end?

**By token volume alone, around 200,000 tokens for this 30-article,
three-stage workload is moderate—not unusually high for a multi-step
analysis pipeline.** It is not a small workload, but the per-article estimate
is within a plausible range for triage, detailed extraction, and report
generation.

**For this project’s local CPU inference, the workload is comparatively
heavy in runtime.** The configuration documents roughly 7–10 generated
tokens per second on the measured CPU setup, and specialist calls run
sequentially. The estimated 19,000–44,000 generated tokens alone would
correspond to roughly 30–105 minutes at that rate if generation were
continuous; actual elapsed time depends on prompt evaluation, model
load/cache, timeouts, and which articles reach each stage. The configured
deep-analysis time budget also bounds how many candidates can finish in one
CURRENT scan.

So the useful distinction is: **moderate token volume, but potentially high
wall-clock cost on CPU**. For a cloud API, monetary cost depends on the
provider's input/output rates; for the configured local Ollama model, there
is no per-token API charge.

## Code references

- Evidence truncation for specialist analysis:
  [`agents/base.py`](../src/research_assistant/agents/base.py)
- Batched triage prompt and snippet limit:
  [`agents/triage.py`](../src/research_assistant/agents/triage.py)
- Tier-A report prompts and generation:
  [`agents/report.py`](../src/research_assistant/agents/report.py)
- Ollama request construction and response handling:
  [`llm/client.py`](../src/research_assistant/llm/client.py)
- Model and CURRENT scan limits:
  [`settings.yaml`](../config/settings.yaml)
- Official Claude API pricing:
  [Anthropic model pricing](https://platform.claude.com/docs/en/about-claude/pricing)
