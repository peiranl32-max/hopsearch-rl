"""Asynchronous SearchTool plugin for `verl` 0.5.x (`sglang` multi-turn rollout).

Matches `verl.tools.base_tool.BaseTool` exact contract:
- `async def create(self, instance_id: Optional[str] = None, **kwargs) -> str`
- `async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[str, float, dict]`
- `async def release(self, instance_id: str, **kwargs) -> None`
"""

from __future__ import annotations

import json
from typing import Any
import urllib.request
import uuid

try:
    from verl.tools.base_tool import BaseTool  # type: ignore[import-not-found]
except ImportError:
    class BaseTool:  # type: ignore[no-redef]
        def __init__(self, config: dict[str, Any], tool_schema: Any = None) -> None:
            self.config = config
            self.tool_schema = tool_schema


class HopSearchTool(BaseTool):
    """Stateful trajectory-isolated search tool connecting `verl` rollouts to Retrieval Sandbox."""

    def __init__(self, config: dict[str, Any], tool_schema: Any = None) -> None:
        if tool_schema is None:
            from types import SimpleNamespace
            tool_schema = SimpleNamespace(
                function=SimpleNamespace(name="search"),
                model_dump=lambda **_: {"type": "function", "function": {"name": "search"}},
            )
        super().__init__(config, tool_schema)
        self.retrieval_url: str = config.get("retrieval_service_url", "http://127.0.0.1:8000/retrieve")
        self.topk: int = int(config.get("topk", 3))
        self.timeout_s: float = float(config.get("timeout", 15.0))
        self._sessions: dict[str, dict[str, Any]] = {}

    async def create(self, instance_id: str | None = None, **kwargs: Any) -> str:
        """Initialize isolated trajectory state and return `instance_id` string."""
        if instance_id is None:
            instance_id = str(uuid.uuid4())
        create_kwargs = kwargs.get("create_kwargs", kwargs)
        withheld = list(create_kwargs.get("withheld_titles", []))
        self._sessions[instance_id] = {
            "withheld_titles": withheld,
            "queries": [],
        }
        return instance_id

    def _sync_http_retrieve(self, query: str, withheld_titles: list[str]) -> str:
        payload = json.dumps(
            {
                "queries": [query],
                "topk": self.topk,
                "exclude_titles": [withheld_titles] if withheld_titles else None,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.retrieval_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        formatted = data.get("formatted_observations", [])
        return formatted[0] if formatted else "<information>No relevant documents found.</information>"

    async def execute(
        self,
        instance_id: str,
        parameters: dict[str, Any] | str,
        **kwargs: Any,
    ) -> tuple[str, float, dict[str, Any]]:
        """Execute search query and return `(response_str, step_reward, metrics)`."""
        session = self._sessions.setdefault(instance_id, {"withheld_titles": [], "queries": []})
        if isinstance(parameters, str):
            try:
                parameters = json.loads(parameters)
            except json.JSONDecodeError:
                parameters = {"query": parameters}

        query = str(parameters.get("query", "")).strip() if isinstance(parameters, dict) else ""
        if not query:
            return "<information>Error: empty search query.</information>", 0.0, {"empty_query": 1}

        session["queries"].append(query)
        try:
            obs_text = self._sync_http_retrieve(query, session["withheld_titles"])
            return obs_text, 0.0, {"search_ok": 1}
        except Exception as exc:  # noqa: BLE001
            return f"<information>Search service error: {type(exc).__name__}</information>", 0.0, {"search_error": 1}

    async def release(self, instance_id: str, **kwargs: Any) -> None:
        self._sessions.pop(instance_id, None)
