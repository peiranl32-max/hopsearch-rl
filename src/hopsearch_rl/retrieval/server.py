"""HTTP Retrieval Sandbox compatible with Search-R1 & `verl` asynchronous `SearchTool`.

Provides:
- `POST /retrieve`: Batch or single-query retrieval returning Search-R1 compatible JSON
  plus formatted `<information>...</information>` blocks.
- `GET /health` and `GET /stats`: Observability endpoints tracking QPS, total queries, and latency.
- Dual runtime: Uses `FastAPI` + `uvicorn` when `fastapi` is installed (cloud production),
  and includes a thread-safe `ThreadingHTTPServer` fallback so local tests run with zero extra pip installs.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Sequence

from hopsearch_rl.retrieval.index_engine import BM25Index, format_hits_as_observation


class RetrievalSandboxService:
    """Core thread-safe stateful wrapper around the retrieval index with telemetry counters."""

    def __init__(self, index: BM25Index, default_topk: int = 3) -> None:
        self.index = index
        self.default_topk = default_topk
        self._lock = threading.Lock()
        self.total_requests = 0
        self.total_queries = 0
        self.total_latency_ms = 0.0

    def handle_retrieve(self, payload: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        topk = int(payload.get("topk", self.default_topk))
        topk = max(1, min(topk, 20))

        if "queries" in payload:
            queries = [str(q) for q in payload["queries"]]
        elif "query" in payload:
            queries = [str(payload["query"])]
        else:
            raise ValueError("Payload must include 'queries' (list[str]) or 'query' (str).")

        raw_excl = payload.get("exclude_titles")
        if raw_excl and isinstance(raw_excl, list) and raw_excl and isinstance(raw_excl[0], list):
            excl_per_q: Sequence[Sequence[str]] | None = raw_excl
        elif raw_excl and isinstance(raw_excl, list):
            excl_per_q = [raw_excl for _ in queries]
        else:
            excl_per_q = None

        batch_hits = self.index.batch_search(queries, topk=topk, exclude_titles_per_query=excl_per_q)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with self._lock:
            self.total_requests += 1
            self.total_queries += len(queries)
            self.total_latency_ms += elapsed_ms

        return {
            "result": [[h.to_search_r1_dict() for h in hits] for hits in batch_hits],
            "formatted_observations": [format_hits_as_observation(hits) for hits in batch_hits],
            "latency_ms": round(elapsed_ms, 3),
        }

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            avg_ms = (self.total_latency_ms / self.total_requests) if self.total_requests else 0.0
            return {
                "status": "ok",
                "num_docs": self.index.num_docs,
                "total_requests": self.total_requests,
                "total_queries": self.total_queries,
                "avg_request_latency_ms": round(avg_ms, 3),
            }


def create_fastapi_app(service: RetrievalSandboxService):
    """Create FastAPI app for high-concurrency cloud rollout serving with uvicorn."""
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="HopSearch-RL Retrieval Sandbox", version="0.1.0")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "num_docs": service.index.num_docs}

    @app.get("/stats")
    async def stats() -> dict[str, Any]:
        return service.get_stats()

    @app.post("/retrieve")
    async def retrieve(payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return service.handle_retrieve(payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


def start_background_http_sandbox(
    service: RetrievalSandboxService,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, str]:
    """Start lightweight zero-dependency HTTP server in a daemon thread (ideal for tests & local runs)."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/stats"):
                body = json.dumps(service.get_stats()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404, "Not Found")

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/retrieve":
                self.send_error(404, "Not Found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            try:
                payload = json.loads(raw) if raw else {}
                resp = service.handle_retrieve(payload)
                code = 200
            except Exception as exc:  # noqa: BLE001
                resp = {"error": str(exc)}
                code = 400
            body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return  # keep test output clean

    httpd = ThreadingHTTPServer((host, port), _Handler)
    bound_host, bound_port = httpd.server_address
    base_url = f"http://{bound_host}:{bound_port}"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, base_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Start HopSearch-RL Retrieval Sandbox HTTP Server.")
    parser.add_argument("--corpus-path", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    index = BM25Index.from_jsonl(args.corpus_path)
    service = RetrievalSandboxService(index=index, default_topk=args.topk)

    try:
        import uvicorn

        app = create_fastapi_app(service)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    except ImportError:
        httpd, url = start_background_http_sandbox(service, host=args.host, port=args.port)
        print(f"Started stdlib Retrieval Sandbox at {url} ({index.num_docs} docs). Press Ctrl+C to stop.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            httpd.shutdown()


if __name__ == "__main__":
    main()
