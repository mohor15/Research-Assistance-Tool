"""CURRENT deep analysis bounded by time instead of a fixed count."""

from research_assistant.models.enums import AgentName
from research_assistant.pipeline.nodes import _alternate_domains, _run_current_deep_analysis

from tests.pipeline.test_current_llm_funnel import D, _triage_candidate, make_item


class _Agent:
    def analyze(self, article, evidence, *, llm_client=None):
        return make_item(article.id, company="X", title=article.title, publication_date=D)


def _run(count, *, time_budget_seconds, seconds_per_call=100):
    winners = [(_triage_candidate(f"c{i}"), None) for i in range(count)]
    diagnostics, calls = [], []

    class _Timed(_Agent):
        def analyze(self, article, evidence, *, llm_client=None):
            calls.append(article.id)
            return super().analyze(article, evidence)

    result = _run_current_deep_analysis(
        winners, agents={AgentName.PEER: _Timed()}, deep_client=object(), budget=count, diagnostics=diagnostics,
        time_budget_seconds=time_budget_seconds, monotonic=lambda: len(calls) * seconds_per_call,
    )
    return result, diagnostics


def test_without_a_time_budget_every_winner_is_analyzed():
    (items, metrics, exhausted, unprocessed), _ = _run(12, time_budget_seconds=None)
    assert (len(items), metrics["deep_analysis_attempted"], exhausted, unprocessed) == (12, 12, False, 0)


def test_candidates_left_when_time_runs_out_are_deferred_with_a_diagnostic():
    (items, _, exhausted, unprocessed), diagnostics = _run(12, time_budget_seconds=300)
    assert (len(items), exhausted, unprocessed) == (3, True, 9)
    skipped = [d.message for d in diagnostics if d.message.startswith("budget_skip:deep_analysis ")]
    assert len(skipped) == 9 and all("reason=deep_analysis_time_budget" in m for m in skipped)


def test_domains_alternate_while_keeping_their_own_order():
    def pair(name, agent):
        candidate = _triage_candidate(name)
        object.__setattr__(candidate, "primary_agent", agent)
        return (candidate, None)

    pairs = [pair("p1", AgentName.PEER), pair("p2", AgentName.PEER), pair("p3", AgentName.PEER),
             pair("s1", AgentName.STARTUP)]
    assert [c.candidate_id for c, _ in _alternate_domains(pairs)] == [
        pairs[0][0].candidate_id, pairs[3][0].candidate_id, pairs[1][0].candidate_id, pairs[2][0].candidate_id,
    ]
