"""V4 RAG — OpenAI-compatible client for a local vLLM server."""

from __future__ import annotations

import atexit
import json
import os
import shlex
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Sequence
from urllib.parse import urljoin

from v1.scene import Scene
from v2.rag import SYSTEM_PROMPT, build_rag_context
from v4.config import Config


def _with_auth_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


class VLLMServerManager:
    """Lifecycle manager for a local or explicitly configured vLLM server."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.process: subprocess.Popen[bytes] | None = None
        self.log_path = os.path.join(cfg.output_dir, "vllm.log")
        atexit.register(self.close)

    @property
    def base_url(self) -> str:
        """Base URL for the OpenAI-compatible vLLM API."""
        if self.cfg.vllm_server_url is not None:
            return self.cfg.vllm_server_url.rstrip("/")
        if self.cfg.vllm_autostart:
            return f"http://{self.cfg.vllm_host}:{self.cfg.vllm_port}/v1"
        msg = (
            "vLLM RAG is disabled for this runtime profile. "
            "Start vLLM locally and set vllm_server_url, or use retrieval-only mode."
        )
        raise RuntimeError(msg)

    def _models_url(self) -> str:
        return urljoin(f"{self.base_url}/", "models")

    def _chat_url(self) -> str:
        return urljoin(f"{self.base_url}/", "chat/completions")

    def _request_json(
        self,
        url: str,
        *,
        method: str,
        payload: dict[str, Any] | None = None,
        timeout: int,
    ) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310
            url,
            data=data,
            headers=_with_auth_headers(self.cfg.vllm_api_key),
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:  # noqa: S310
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            msg = f"vLLM HTTP {exc.code} from {url}: {body[:2000]}"
            raise RuntimeError(msg) from exc
        except urllib.error.URLError as exc:
            msg = f"Failed to reach vLLM server at {url}: {exc.reason}"
            raise RuntimeError(msg) from exc

    def _server_ready(self) -> bool:
        if not self.cfg.rag_enabled:
            return False
        try:
            payload = self._request_json(self._models_url(), method="GET", timeout=5)
        except RuntimeError:
            return False

        data = payload.get("data", [])
        model_ids = {item.get("id") for item in data if isinstance(item, dict)}
        return self.cfg.llm_model_name in model_ids

    def _build_command(self) -> tuple[list[str], dict[str, str]]:
        cmd = shlex.split(self.cfg.vllm_command)
        cmd.extend(
            [
                "serve",
                self.cfg.llm_model_name,
                "--host",
                self.cfg.vllm_host,
                "--port",
                str(self.cfg.vllm_port),
                "--api-key",
                self.cfg.vllm_api_key,
                "--trust-remote-code",
                "--tensor-parallel-size",
                str(self.cfg.vllm_tensor_parallel_size),
                "--gpu-memory-utilization",
                str(self.cfg.vllm_gpu_memory_utilization),
                "--max-model-len",
                str(self.cfg.vllm_max_model_len),
                "--max-num-seqs",
                str(self.cfg.vllm_max_num_seqs),
                "--dtype",
                self.cfg.vllm_dtype,
                "--kv-cache-dtype",
                self.cfg.vllm_kv_cache_dtype,
                "--swap-space",
                str(self.cfg.vllm_swap_space),
            ]
        )
        if self.cfg.vllm_cpu_offload_gb > 0:
            cmd.extend(["--cpu-offload-gb", str(self.cfg.vllm_cpu_offload_gb)])
        if self.cfg.vllm_enable_prefix_caching:
            cmd.append("--enable-prefix-caching")
        if self.cfg.vllm_reasoning_parser:
            cmd.extend(["--reasoning-parser", self.cfg.vllm_reasoning_parser])
        if self.cfg.vllm_language_model_only:
            cmd.append("--language-model-only")
        if self.cfg.vllm_extra_args:
            cmd.extend(shlex.split(self.cfg.vllm_extra_args))

        env = os.environ.copy()
        if self.cfg.vllm_gpu_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = self.cfg.vllm_gpu_devices
        return cmd, env

    def ensure_started(self) -> None:
        """Start or validate the configured vLLM server."""
        if not self.cfg.rag_enabled:
            msg = (
                "vLLM RAG is disabled for this runtime profile. "
                "Start vLLM locally and set vllm_server_url, or use retrieval-only mode."
            )
            raise RuntimeError(msg)
        if self._server_ready():
            return
        if not self.cfg.vllm_autostart:
            msg = (
                "vLLM server is not reachable. "
                f"Expected model {self.cfg.llm_model_name} at {self.base_url}. "
                "Set vllm_autostart=True or start the server manually."
            )
            raise RuntimeError(msg)
        if self.process is not None and self.process.poll() is None:
            self._wait_until_ready()
            return

        os.makedirs(self.cfg.output_dir, exist_ok=True)
        cmd, env = self._build_command()
        log_file = open(self.log_path, "ab")  # noqa: SIM115
        self.process = subprocess.Popen(
            cmd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        self._wait_until_ready()

    def _wait_until_ready(self) -> None:
        deadline = time.time() + self.cfg.vllm_launch_timeout_sec
        while time.time() < deadline:
            if self.process is not None and self.process.poll() is not None:
                msg = f"vLLM server exited early. Check log: {self.log_path}"
                raise RuntimeError(msg)
            if self._server_ready():
                return
            time.sleep(2)
        msg = f"Timed out waiting for vLLM server. Check log: {self.log_path}"
        raise RuntimeError(msg)

    def close(self) -> None:
        """Terminate the auto-started server if this process owns it."""
        if self.process is None or self.process.poll() is not None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send a chat completion request to the configured vLLM server."""
        self.ensure_started()
        return self._request_json(
            self._chat_url(),
            method="POST",
            payload=payload,
            timeout=self.cfg.vllm_request_timeout_sec,
        )


class VLLMRAGGenerator:
    """RAG answer generator backed by a vLLM OpenAI-compatible server."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.server = VLLMServerManager(cfg)

    def is_enabled(self) -> bool:
        """Return True when RAG is configured to use a vLLM endpoint."""
        return self.cfg.rag_enabled

    def _extract_text(self, response: dict[str, Any]) -> str:
        choices = response.get("choices", [])
        if not choices:
            return ""
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
            return "".join(parts).strip()
        return str(content).strip()

    def generate(self, query: str, context: str) -> str:
        """Generate an answer via the configured vLLM server."""
        payload: dict[str, Any] = {
            "model": self.cfg.llm_model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
            ],
            "max_tokens": self.cfg.llm_max_new_tokens,
            "temperature": 0.3,
            "top_p": 0.9,
            "top_k": self.cfg.vllm_top_k,
            "presence_penalty": self.cfg.vllm_presence_penalty,
            "repetition_penalty": self.cfg.vllm_repetition_penalty,
            "chat_template_kwargs": {"enable_thinking": not self.cfg.vllm_disable_thinking},
        }
        response = self.server.chat_completion(payload)
        return self._extract_text(response)

    def answer(
        self,
        query: str,
        hits: Sequence[dict],
        all_scenes: Sequence[Scene],
    ) -> str:
        """Build context from search hits and ask vLLM for an answer."""
        ctx = build_rag_context(hits, all_scenes)
        return self.generate(query, ctx)
