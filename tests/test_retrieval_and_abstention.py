"""Unit tests for BM25 index, query-time title withholding, HTTP Sandbox, and HopSearchTool."""

from __future__ import annotations

import asyncio

from hopsearch_rl.data.dataset_builder import inject_missing_hop_abstentions
from hopsearch_rl.data.mock_benchmark import build_mock_corpus_and_examples
from hopsearch_rl.retrieval.index_engine import BM25Index
from hopsearch_rl.retrieval.server import RetrievalSandboxService, start_background_http_sandbox
from hopsearch_rl.verl_ext.search_tool import HopSearchTool


def test_bm25_search_and_dynamic_title_exclusion() -> None:
    passages, _ = build_mock_corpus_and_examples()
    index = BM25Index([p.to_dict() for p in passages])

    # Normal search finds Halcyon IR
    hits_normal = index.search("Halcyon IR designer Kyoto", topk=2)
    assert any(h.title == "Halcyon IR" for h in hits_normal)

    # Withheld search cleanly hides Halcyon IR while leaving global index intact
    hits_masked = index.search("Halcyon IR designer Kyoto", topk=2, exclude_titles=["Halcyon IR"])
    assert all(h.title != "Halcyon IR" for h in hits_masked)

    # Global index remains untouched for subsequent requests
    hits_after = index.search("Halcyon IR designer Kyoto", topk=2)
    assert any(h.title == "Halcyon IR" for h in hits_after)


def test_http_sandbox_and_verl_search_tool_session_isolation() -> None:
    passages, _ = build_mock_corpus_and_examples()
    index = BM25Index([p.to_dict() for p in passages])
    service = RetrievalSandboxService(index=index, default_topk=2)
    httpd, base_url = start_background_http_sandbox(service)

    try:
        tool = HopSearchTool(config={"retrieval_service_url": f"{base_url}/retrieve", "topk": 2})

        async def _run_sessions() -> tuple[str, str]:
            # Trajectory A: answerable session (nothing withheld)
            await tool.create("traj_answerable", create_kwargs={"withheld_titles": []})
            # Trajectory B: abstention session (withholds "Halcyon IR")
            await tool.create("traj_abstain", create_kwargs={"withheld_titles": ["Halcyon IR"]})

            resp_a, _, _ = await tool.execute("traj_answerable", {"query": "Halcyon IR designer"})
            resp_b, _, _ = await tool.execute("traj_abstain", {"query": "Halcyon IR designer"})

            await tool.release("traj_answerable")
            await tool.release("traj_abstain")
            return resp_a.text, resp_b.text

        obs_a, obs_b = asyncio.run(_run_sessions())
        assert "Title: Halcyon IR" in obs_a
        assert "Title: Halcyon IR" not in obs_b
        assert service.get_stats()["total_queries"] == 2
    finally:
        httpd.shutdown()


def test_inject_missing_hop_abstentions_deterministic() -> None:
    _, examples = build_mock_corpus_and_examples()
    answerable_only = [e for e in examples if e.answerable]
    mixed = inject_missing_hop_abstentions(answerable_only, abstention_ratio=0.4, seed=123)
    unanswerable = [e for e in mixed if not e.answerable]
    assert len(unanswerable) >= 1
    for ex in unanswerable:
        assert len(ex.withheld_titles) == 1
        assert ex.withheld_titles[0] == ex.supporting_titles[-1]
