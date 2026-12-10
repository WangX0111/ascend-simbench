"""Zero-dependency streaming HTTP/SSE benchmark load generator for SGLang / vLLM-Ascend / MindIE.

Supports:
  - OpenAI-compatible `/v1/completions` and `/v1/chat/completions` streaming SSE, plus SGLang `/generate`
  - Shared-prefix workload synthesis matching arbitrary context lengths (e.g. 128K/1K) and prefix hit rates
  - Automatic prefix cache warmup phase before formal SLA measurement
  - Multi-concurrency sweep (e.g. 16,64,128,256,300) to map TTFT/TPOT vs Throughput Pareto curve
  - High-precision per-request TTFT, TPOT/ITL (P50/P90/P99), E2E latency, and output throughput
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import http.client
import json
import math
from pathlib import Path
import random
import ssl
import statistics
import time
from typing import Any
from urllib.parse import urlparse


@dataclass
class BenchConfig:
    """Configuration for a real serving benchmark sweep."""

    base_url: str = "http://127.0.0.1:30000"
    endpoint: str = "/v1/completions"  # /v1/completions | /v1/chat/completions | /generate
    api_key: str = ""
    model: str = "DeepSeek-V4.1-Flash"
    input_len: int = 131072
    output_len: int = 1024
    prefix_hit_rate: float = 0.85
    num_prefix_groups: int = 8
    concurrency_levels: list[int] = field(default_factory=lambda: [32, 128, 256])
    prompts_per_level: int = 32
    warmup_prompts: int = 4
    request_timeout_s: float = 180.0
    ignore_eos: bool = True
    temperature: float = 0.0
    target_ttft_ms: float = 6000.0
    target_tpot_ms: float = 20.0
    target_throughput_tok_s: float = 14000.0
    # Optional real-environment metadata for richer LLM problem decomposition
    hardware_tag: str = "Atlas_800I_A3_910C_8Card_16Die"
    deployment_tag: str = "1P1D_4DieP_12DieD_W4A8C16"
    extra_body: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RequestMetric:
    request_id: int
    prefix_group: int
    concurrency: int
    prompt_tokens_target: int
    output_tokens_actual: int
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    itl_samples_ms: list[float] = field(default_factory=list)
    success: bool = True
    status_code: int = 200
    error: str = ""

    def to_dict(self, include_itl: bool = False) -> dict[str, Any]:
        data = asdict(self)
        if not include_itl:
            data.pop("itl_samples_ms", None)
        return data


@dataclass
class BenchPointResult:
    """Aggregated metrics for one concurrency level."""

    concurrency: int
    total_requests: int
    succeeded: int
    failed: int
    error_rate_pct: float
    wall_time_s: float
    total_output_tokens: int
    request_qps: float
    output_throughput_tok_s: float
    total_throughput_tok_s: float
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p90_ms: float
    ttft_p99_ms: float
    tpot_mean_ms: float
    tpot_p50_ms: float
    tpot_p90_ms: float
    tpot_p99_ms: float
    e2e_mean_ms: float
    e2e_p99_ms: float
    sla_ttft_pass: bool
    sla_tpot_pass: bool
    sla_throughput_pass: bool
    sla_all_pass: bool
    sample_errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchSuiteResult:
    """Full benchmark sweep result across all concurrency levels."""

    config: dict[str, Any]
    started_at: str
    points: list[BenchPointResult]
    best_point: dict[str, Any] | None
    raw_requests_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "started_at": self.started_at,
            "points": [p.to_dict() for p in self.points],
            "best_point": self.best_point,
            "raw_requests_path": self.raw_requests_path,
        }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(ordered[int(k)])
    return float(ordered[f] * (c - k) + ordered[c] * (k - f))


class SharedPrefixPromptPool:
    """Generates deterministic prompts approximating target token count & shared-prefix ratio.

    Uses ~4 chars/token English/code-like tokens so memory usage stays modest even at 128K context,
    and reuses immutable prefix strings per group so SGLang RadixAttention / APC hits reliably.
    """

    def __init__(self, input_len: int, prefix_hit_rate: float, num_groups: int, seed: int = 42) -> None:
        self.input_len = max(16, input_len)
        self.prefix_hit_rate = max(0.0, min(0.98, prefix_hit_rate))
        self.num_groups = max(1, num_groups)
        self.rng = random.Random(seed)
        self._vocab = [
            "ascend", "kernel", "matrix", "vector", "tensor", "stream", "stars", "queue",
            "memory", "cache", "prefill", "decode", "sparse", "router", "expert", "token",
            "layer", "norm", "linear", "flash", "block", "chunk", "radix", "batch",
        ]
        self.shared_tokens = int(self.input_len * self.prefix_hit_rate)
        self.unique_tokens = max(8, self.input_len - self.shared_tokens)
        self._prefixes: list[str] = [self._build_block(self.shared_tokens, g) for g in range(self.num_groups)]

    def _build_block(self, num_tokens: int, salt: int) -> str:
        if num_tokens <= 0:
            return ""
        # Build a repeatable 64-token chunk unique to `salt`, then tile cleanly for speed
        local_rng = random.Random(salt * 1009 + 17)
        chunk_words = [f"{local_rng.choice(self._vocab)}{salt}_{i}" for i in range(64)]
        chunk = " ".join(chunk_words) + " "
        reps = num_tokens // 64
        rem = num_tokens % 64
        tail = " ".join(chunk_words[:rem]) if rem > 0 else ""
        return (chunk * reps) + tail

    def make_prompt(self, req_id: int, group_id: int) -> str:
        prefix = self._prefixes[group_id % self.num_groups]
        suffix = self._build_block(self.unique_tokens, salt=10000 + req_id)
        if prefix:
            return f"{prefix}\nQuestion #{req_id}: {suffix}"
        return f"Question #{req_id}: {suffix}"


class ServingBenchmarkRunner:
    """Executes real HTTP SSE streaming benchmarks against SGLang / vLLM-Ascend / MindIE."""

    def __init__(self, config: BenchConfig) -> None:
        self.config = config
        self.parsed_url = urlparse(config.base_url)
        self.is_https = self.parsed_url.scheme.lower() == "https"
        self.host = self.parsed_url.hostname or "127.0.0.1"
        self.port = self.parsed_url.port or (443 if self.is_https else 80)
        self.base_path = self.parsed_url.path.rstrip("/")

    def _build_payload(self, prompt: str, max_tokens: int) -> dict[str, Any]:
        ep = self.config.endpoint
        if ep == "/generate":
            # SGLang native /generate streaming endpoint
            body: dict[str, Any] = {
                "text": prompt,
                "stream": True,
                "sampling_params": {
                    "max_new_tokens": max_tokens,
                    "temperature": self.config.temperature,
                    "ignore_eos": self.config.ignore_eos,
                },
            }
        elif ep.endswith("/chat/completions"):
            body = {
                "model": self.config.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": self.config.temperature,
                "stream": True,
                "ignore_eos": self.config.ignore_eos,
            }
        else:
            # OpenAI /v1/completions (preferred for exact token-length serving benchmarks)
            body = {
                "model": self.config.model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": self.config.temperature,
                "stream": True,
                "ignore_eos": self.config.ignore_eos,
            }
        if self.config.extra_body:
            body.update(self.config.extra_body)
        return body

    def _extract_chunk_text_and_usage(self, data_str: str) -> tuple[str, int | None]:
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError:
            return "", None

        usage_tokens = None
        if isinstance(obj.get("usage"), dict) and obj["usage"].get("completion_tokens"):
            usage_tokens = int(obj["usage"]["completion_tokens"])
        if isinstance(obj.get("meta_info"), dict) and obj["meta_info"].get("completion_tokens"):
            usage_tokens = int(obj["meta_info"]["completion_tokens"])

        # OpenAI /v1/completions or /v1/chat/completions
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            c0 = choices[0]
            if isinstance(c0.get("text"), str):
                return c0["text"], usage_tokens
            delta = c0.get("delta")
            if isinstance(delta, dict):
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                return str(txt), usage_tokens

        # SGLang native /generate
        if isinstance(obj.get("text"), str):
            return obj["text"], usage_tokens
        return "", usage_tokens

    def send_streaming_request(
        self,
        req_id: int,
        group_id: int,
        concurrency: int,
        prompt: str,
        max_tokens: int,
    ) -> RequestMetric:
        """Send a single streaming request and measure exact TTFT, ITL/TPOT, and E2E."""
        path = f"{self.base_path}{self.config.endpoint}"
        payload = json.dumps(self._build_payload(prompt, max_tokens)).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        conn: http.client.HTTPConnection | None = None
        t_start = time.perf_counter()
        first_token_t: float | None = None
        last_token_t: float | None = None
        chunk_count = 0
        final_usage_tokens: int | None = None
        itl_ms: list[float] = []

        try:
            if self.is_https:
                ctx = ssl.create_default_context()
                conn = http.client.HTTPSConnection(
                    self.host, self.port, timeout=self.config.request_timeout_s, context=ctx
                )
            else:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=self.config.request_timeout_s)

            conn.request("POST", path, body=payload, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read(512).decode("utf-8", errors="replace")
                return RequestMetric(
                    request_id=req_id,
                    prefix_group=group_id,
                    concurrency=concurrency,
                    prompt_tokens_target=self.config.input_len,
                    output_tokens_actual=0,
                    ttft_ms=0.0,
                    tpot_ms=0.0,
                    e2e_ms=(time.perf_counter() - t_start) * 1000.0,
                    success=False,
                    status_code=resp.status,
                    error=f"HTTP {resp.status}: {err_body.strip()}",
                )

            # Read SSE stream line-by-line
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                txt, usage_tok = self._extract_chunk_text_and_usage(data_str)
                if usage_tok is not None:
                    final_usage_tokens = usage_tok
                if txt:
                    now = time.perf_counter()
                    if first_token_t is None:
                        first_token_t = now
                    else:
                        itl_ms.append((now - last_token_t) * 1000.0)  # type: ignore[operator]
                    last_token_t = now
                    chunk_count += 1

            t_end = time.perf_counter()
            out_tokens = final_usage_tokens if (final_usage_tokens and final_usage_tokens > 0) else max(1, chunk_count)
            e2e_ms = (t_end - t_start) * 1000.0
            ttft_ms = ((first_token_t - t_start) * 1000.0) if first_token_t is not None else e2e_ms
            decode_window_ms = max(0.0, e2e_ms - ttft_ms)
            tpot_ms = (decode_window_ms / max(1, out_tokens - 1)) if out_tokens > 1 else 0.0

            return RequestMetric(
                request_id=req_id,
                prefix_group=group_id,
                concurrency=concurrency,
                prompt_tokens_target=self.config.input_len,
                output_tokens_actual=out_tokens,
                ttft_ms=round(ttft_ms, 3),
                tpot_ms=round(tpot_ms, 3),
                e2e_ms=round(e2e_ms, 3),
                itl_samples_ms=[round(x, 3) for x in itl_ms],
                success=True,
                status_code=200,
            )
        except Exception as exc:
            return RequestMetric(
                request_id=req_id,
                prefix_group=group_id,
                concurrency=concurrency,
                prompt_tokens_target=self.config.input_len,
                output_tokens_actual=0,
                ttft_ms=0.0,
                tpot_ms=0.0,
                e2e_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                success=False,
                status_code=0,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def run_suite(self, output_dir: str | Path) -> BenchSuiteResult:
        """Run warmup + multi-concurrency sweep and persist raw per-request JSONL."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        raw_jsonl = out / "bench_requests.jsonl"

        pool = SharedPrefixPromptPool(
            input_len=self.config.input_len,
            prefix_hit_rate=self.config.prefix_hit_rate,
            num_groups=self.config.num_prefix_groups,
        )

        # 1. Warmup prefix cache groups (short output to seed RadixAttention / KV Pool)
        if self.config.warmup_prompts > 0:
            warmup_conc = min(self.config.warmup_prompts, max(1, self.config.num_prefix_groups))
            with ThreadPoolExecutor(max_workers=warmup_conc) as ex:
                futs = [
                    ex.submit(
                        self.send_streaming_request,
                        req_id=-(i + 1),
                        group_id=i % self.config.num_prefix_groups,
                        concurrency=warmup_conc,
                        prompt=pool.make_prompt(req_id=-(i + 1), group_id=i % self.config.num_prefix_groups),
                        max_tokens=min(8, self.config.output_len),
                    )
                    for i in range(self.config.warmup_prompts)
                ]
                for f in as_completed(futs):
                    f.result()

        # 2. Formal concurrency sweep
        started_at = time.strftime("%Y-%m-%d %H:%M:%S")
        points: list[BenchPointResult] = []
        all_records: list[RequestMetric] = []
        req_counter = 1

        for conc in self.config.concurrency_levels:
            num_reqs = max(conc, self.config.prompts_per_level)
            prompts = []
            for idx in range(num_reqs):
                gid = idx % self.config.num_prefix_groups
                rid = req_counter
                req_counter += 1
                prompts.append((rid, gid, pool.make_prompt(rid, gid)))

            t0 = time.perf_counter()
            level_metrics: list[RequestMetric] = []
            with ThreadPoolExecutor(max_workers=conc) as ex:
                futs = [
                    ex.submit(
                        self.send_streaming_request,
                        req_id=rid,
                        group_id=gid,
                        concurrency=conc,
                        prompt=text,
                        max_tokens=self.config.output_len,
                    )
                    for rid, gid, text in prompts
                ]
                for fut in as_completed(futs):
                    level_metrics.append(fut.result())
            wall_s = max(1e-6, time.perf_counter() - t0)

            all_records.extend(level_metrics)
            ok = [m for m in level_metrics if m.success]
            bad = [m for m in level_metrics if not m.success]

            ttfts = [m.ttft_ms for m in ok]
            tpots = [m.tpot_ms for m in ok]
            e2es = [m.e2e_ms for m in ok]
            total_out_toks = sum(m.output_tokens_actual for m in ok)
            total_all_toks = total_out_toks + sum(m.prompt_tokens_target for m in ok)

            out_tps = total_out_toks / wall_s
            total_tps = total_all_toks / wall_s
            qps = len(ok) / wall_s

            ttft_mean = statistics.mean(ttfts) if ttfts else 0.0
            tpot_mean = statistics.mean(tpots) if tpots else 0.0
            e2e_mean = statistics.mean(e2es) if e2es else 0.0

            ttft_pass = bool(ok) and (ttft_mean <= self.config.target_ttft_ms)
            tpot_pass = bool(ok) and (tpot_mean <= self.config.target_tpot_ms)
            tps_pass = bool(ok) and (out_tps >= self.config.target_throughput_tok_s)

            points.append(
                BenchPointResult(
                    concurrency=conc,
                    total_requests=len(level_metrics),
                    succeeded=len(ok),
                    failed=len(bad),
                    error_rate_pct=round((len(bad) / max(1, len(level_metrics))) * 100.0, 2),
                    wall_time_s=round(wall_s, 3),
                    total_output_tokens=total_out_toks,
                    request_qps=round(qps, 3),
                    output_throughput_tok_s=round(out_tps, 2),
                    total_throughput_tok_s=round(total_tps, 2),
                    ttft_mean_ms=round(ttft_mean, 2),
                    ttft_p50_ms=round(_percentile(ttfts, 50), 2),
                    ttft_p90_ms=round(_percentile(ttfts, 90), 2),
                    ttft_p99_ms=round(_percentile(ttfts, 99), 2),
                    tpot_mean_ms=round(tpot_mean, 2),
                    tpot_p50_ms=round(_percentile(tpots, 50), 2),
                    tpot_p90_ms=round(_percentile(tpots, 90), 2),
                    tpot_p99_ms=round(_percentile(tpots, 99), 2),
                    e2e_mean_ms=round(e2e_mean, 2),
                    e2e_p99_ms=round(_percentile(e2es, 99), 2),
                    sla_ttft_pass=ttft_pass,
                    sla_tpot_pass=tpot_pass,
                    sla_throughput_pass=tps_pass,
                    sla_all_pass=(ttft_pass and tpot_pass and tps_pass and len(bad) == 0),
                    sample_errors=[m.error for m in bad[:5]],
                )
            )

        with raw_jsonl.open("w", encoding="utf-8") as f:
            for rec in all_records:
                f.write(json.dumps(rec.to_dict(include_itl=False), ensure_ascii=False) + "\n")

        # Choose best point: highest throughput among SLA-passing (or TPOT-passing, or overall)
        passing = [p for p in points if p.sla_all_pass]
        tpot_ok = [p for p in points if p.sla_tpot_pass and p.succeeded > 0]
        ranked_pool = passing or tpot_ok or points
        best = max(ranked_pool, key=lambda p: p.output_throughput_tok_s) if ranked_pool else None

        suite = BenchSuiteResult(
            config=self.config.to_dict(),
            started_at=started_at,
            points=points,
            best_point=best.to_dict() if best else None,
            raw_requests_path=str(raw_jsonl),
        )
        (out / "bench_suite_summary.json").write_text(
            json.dumps(suite.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return suite
