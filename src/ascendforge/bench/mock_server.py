"""Built-in lightweight HTTP SSE Mock Server for local offline verification of `ascendforge bench` & LLM API."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
from typing import Any


class MockAscendServingServer:
    """Simulates both an OpenAI `/v1/completions` SSE inference server and `/v1/chat/completions` diagnostic LLM."""

    def __init__(
        self,
        base_ttft_ms: float = 25.0,
        base_tpot_ms: float = 4.0,
        contention_tpot_ms_per_req: float = 0.25,
    ) -> None:
        self.base_ttft_ms = base_ttft_ms
        self.base_tpot_ms = base_tpot_ms
        self.contention_tpot_ms_per_req = contention_tpot_ms_per_req
        self._lock = threading.Lock()
        self._active = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8", errors="replace"))

                # Mock diagnostic LLM API (non-streaming chat completion)
                if self.path.endswith("/chat/completions") and not req.get("stream", False):
                    diag_json = {
                        "overall_status": "PARTIAL_GAP",
                        "executive_summary": "模拟 LLM API 拆解：高并发下 TPOT 随并发上升略高于预期，主要受 Decode 带宽与通信排队影响。",
                        "root_cause_tree": [
                            {
                                "dimension": "DECODE_BW_BOUND",
                                "severity": "P0",
                                "hypothesis": "高并发下每步权重与稀疏 KV 搬运时间重叠不足导致 TPOT 抬升。",
                                "evidence": ["实测高并发 TPOT 随并发线性增长"],
                                "verification_method": "用 msprof 检查 MatMul MTE2 占比与 HCCL AlltoAll 重叠率。",
                            }
                        ],
                        "sim_vs_real_attribution": [
                            "真实服务调度队列存在轻度排队延迟，建议回填实测校准系数到 AscendForge。"
                        ],
                        "prioritized_action_plan": [
                            {
                                "priority": 1,
                                "action": "在 Atlas A3 16 Die 上开启 --enable-two-batch-overlap 与 MTP(NEXTN)。",
                                "expected_impact": "TPOT 预计下降 35%，吞吐提升 1.6x。",
                                "config_diff": "--speculative-algorithm NEXTN --enable-two-batch-overlap",
                            }
                        ],
                        "next_commands": ["ascendforge calibrate --exp baseline --msprof ./real_msprof"],
                    }
                    resp_obj = {
                        "id": "mock-llm-1",
                        "choices": [{"message": {"role": "assistant", "content": json.dumps(diag_json, ensure_ascii=False)}}],
                        "usage": {"prompt_tokens": 512, "completion_tokens": 256, "total_tokens": 768},
                    }
                    body = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                # Mock streaming SSE serving endpoint (/v1/completions or /generate)
                max_tokens = int(
                    req.get("max_tokens")
                    or req.get("sampling_params", {}).get("max_new_tokens")
                    or 16
                )
                with parent._lock:
                    parent._active += 1
                    conc_now = parent._active

                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    ttft_s = (parent.base_ttft_ms + conc_now * 1.2) / 1000.0
                    tpot_s = (parent.base_tpot_ms + conc_now * parent.contention_tpot_ms_per_req) / 1000.0
                    time.sleep(ttft_s)

                    for i in range(max_tokens):
                        if i > 0:
                            time.sleep(tpot_s)
                        chunk = {"choices": [{"text": f"t{i} "}]}
                        if i == max_tokens - 1:
                            chunk["usage"] = {"completion_tokens": max_tokens}
                        line = f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
                        self.wfile.write(line)
                        self.wfile.flush()

                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                finally:
                    with parent._lock:
                        parent._active = max(0, parent._active - 1)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
