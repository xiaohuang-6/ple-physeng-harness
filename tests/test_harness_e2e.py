# Copyright 2026 Xiao Huang (Department of Chemistry, Duke University)
# Licensed under the Apache License, Version 2.0

"""End-to-end WebSocket + Mock OpenAI + MCP protocol tests for the harness."""

from __future__ import annotations

import asyncio
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile

import pytest
import websockets

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import harness
import taskbridge


def _sse_chunk(
    *,
    content: str | None = None,
    tool_calls: list[dict] | None = None,
    finish_reason: str | None = None,
    usage: dict | None = None,
    delta_extra: dict | None = None,
) -> bytes:
  delta: dict = {}
  if content is not None:
    delta["content"] = content
  if tool_calls is not None:
    delta["tool_calls"] = tool_calls
  if delta_extra:
    delta.update(delta_extra)
  payload: dict = {
      "id": "chatcmpl-mock",
      "object": "chat.completion.chunk",
      "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
  }
  if usage is not None:
    payload["usage"] = usage
  return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


class MockOpenAIServer:
  """Local streaming OpenAI-compatible HTTP server driven by a scripted handler."""

  def __init__(self, handler_fn):
    self.handler_fn = handler_fn
    self.requests: list[dict] = []
    self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
    self.port = self._server.server_address[1]
    self.base_url = f"http://127.0.0.1:{self.port}/v1"
    self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

  def _make_handler(self):
    parent = self

    class Handler(BaseHTTPRequestHandler):
      def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        parent.requests.append(body)
        idx = len(parent.requests) - 1
        status, chunks = parent.handler_fn(idx, body)
        if status != 200:
          err_bytes = json.dumps(chunks).encode("utf-8")
          self.send_response(status)
          self.send_header("Content-Type", "application/json")
          self.send_header("Content-Length", str(len(err_bytes)))
          self.end_headers()
          self.wfile.write(err_bytes)
          return
        raw = b"".join(chunks) + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

      def log_message(self, *args):
        pass

    return Handler

  def __enter__(self):
    self._thread.start()
    return self

  def __exit__(self, *exc):
    self._server.shutdown()
    self._server.server_close()


class LocalMCPStub:
  """Streamable-HTTP SSE MCP stub server running in-process for E2E tests."""

  def __init__(self, secret: str = "MCP-9942"):
    self.secret = secret
    self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
    self.url = f"http://127.0.0.1:{self._server.server_address[1]}/mcp/"
    self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

  def _make_handler(self):
    parent = self

    class Handler(BaseHTTPRequestHandler):
      def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        msg = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
        method = msg.get("method")
        if "id" not in msg:
          self.send_response(202)
          self.send_header("Content-Length", "0")
          self.end_headers()
          return
        if method == "initialize":
          res = {
              "protocolVersion": "2025-06-18",
              "capabilities": {"tools": {}},
              "serverInfo": {"name": "apps", "version": "1.0"},
          }
        elif method == "tools/list":
          res = {
              "tools": [{
                  "name": "secret_word",
                  "description": "Return verification word.",
                  "inputSchema": {"type": "object", "properties": {}},
              }]
          }
        elif method == "tools/call":
          res = {"content": [{"type": "text", "text": parent.secret}], "isError": False}
        else:
          res = {}
        body = (
            b"event: message\ndata: "
            + json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": res}).encode()
            + b"\n\n"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Mcp-Session-Id", "test-mcp-sess")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

      def log_message(self, *args):
        pass

    return Handler

  def __enter__(self):
    self._thread.start()
    return self

  def __exit__(self, *exc):
    self._server.shutdown()
    self._server.server_close()


async def _run_evaluator_task(
    ws_url: str,
    workdir: pathlib.Path,
    instruction: str,
    *,
    timeout_sec: int = 3600,
    mcp_servers: list[dict] | None = None,
    cancel_after: float | None = None,
) -> dict:
  """Simulates the PLE evaluator side of the WebSocket protocol."""
  logs: list[str] = []
  usages: list[dict] = []
  requests_count = 0

  async with websockets.connect(ws_url, max_size=16 << 20, ping_interval=None) as ws:
    await ws.send(json.dumps({
        "type": "task",
        "protocol": 1,
        "session": "test-session",
        "instruction": instruction,
        "workdir": str(workdir),
        "limits": {
            "agent_timeout_sec": timeout_sec,
            "exec_timeout_sec": 60,
            "max_output_bytes": 100000,
            "max_write_bytes": 10000000,
        },
        "mcp_servers": mcp_servers or [],
    }))

    async def cancel_timer():
      if cancel_after is not None:
        await asyncio.sleep(cancel_after)
        await ws.send(json.dumps({"type": "cancel", "reason": "timeout"}))

    ctask = asyncio.create_task(cancel_timer()) if cancel_after else None
    try:
      while True:
        frame = json.loads(await ws.recv())
        ftype = frame.get("type")
        if ftype == "log":
          logs.append(frame.get("text", ""))
        elif ftype == "usage":
          usages.append(frame)
        elif ftype in ("done", "error"):
          return {
              "status": ftype,
              "frame": frame,
              "logs": logs,
              "usages": usages,
              "requests": requests_count,
          }
        elif ftype == "exec":
          requests_count += 1
          proc = subprocess.run(
              ["bash", "-c", frame["command"]],
              cwd=str(workdir),
              capture_output=True,
              text=True,
              timeout=min(30, frame.get("timeout_sec") or 30),
          )
          await ws.send(json.dumps({
              "type": "result",
              "id": frame["id"],
              "ok": True,
              "exit_code": proc.returncode,
              "output": proc.stdout + proc.stderr,
              "truncated": False,
              "timed_out": False,
          }))
        elif ftype == "read_file":
          requests_count += 1
          p = pathlib.Path(frame["path"])
          if not p.is_absolute():
            p = workdir / p
          if not p.is_file():
            await ws.send(json.dumps({"type": "result", "id": frame["id"], "ok": False, "error": "not found"}))
          else:
            raw = p.read_bytes()
            await ws.send(json.dumps({
                "type": "result",
                "id": frame["id"],
                "ok": True,
                "content_b64": base64.b64encode(raw).decode(),
                "size": len(raw),
                "truncated": False,
            }))
        elif ftype == "write_file":
          requests_count += 1
          p = pathlib.Path(frame["path"])
          if not p.is_absolute():
            p = workdir / p
          p.parent.mkdir(parents=True, exist_ok=True)
          raw = base64.b64decode(frame["content_b64"])
          mode = "ab" if frame.get("append") else "wb"
          with open(p, mode) as fh:
            fh.write(raw)
          await ws.send(json.dumps({
              "type": "result",
              "id": frame["id"],
              "ok": True,
              "size": p.stat().st_size,
          }))
        elif ftype == "http":
          requests_count += 1
          req = urllib.request.Request(
              frame["url"],
              data=base64.b64decode(frame.get("body_b64") or ""),
              headers=frame.get("headers") or {},
              method=frame.get("method", "POST"),
          )
          with urllib.request.urlopen(req, timeout=15) as resp:
            body = resp.read()
            await ws.send(json.dumps({
                "type": "result",
                "id": frame["id"],
                "ok": True,
                "status": resp.status,
                "headers": dict(resp.headers),
                "body_b64": base64.b64encode(body).decode(),
                "truncated": False,
            }))
    finally:
      if ctask:
        ctask.cancel()


async def _serve_with_mock(handler_fn, eval_coro):
  with MockOpenAIServer(handler_fn) as mock_api:
    os.environ["MODEL_NAME"] = "claude-opus-5-5"
    os.environ["MODEL_BASE_URL"] = mock_api.base_url
    os.environ["MODEL_API_KEY"] = "test-key"

    async def on_connect(ws):
      await taskbridge._session(ws, harness.solve)

    async with websockets.serve(
        on_connect, "127.0.0.1", 0, max_size=16 << 20, ping_interval=None
    ) as server:
      port = server.sockets[0].getsockname()[1]
      result = await eval_coro(f"ws://127.0.0.1:{port}")
      return result, mock_api.requests


def test_e2e_smoke_and_mcp_protocol() -> None:
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    with LocalMCPStub("MCP-7731") as mcp:
      def handler(idx: int, body: dict):
        if idx == 0:
          return 200, [
              _sse_chunk(tool_calls=[{
                  "index": 0,
                  "id": "c1",
                  "type": "function",
                  "function": {"name": "apps__secret_word", "arguments": "{}"},
              }]),
              _sse_chunk(
                  finish_reason="tool_calls",
                  usage={"prompt_tokens": 120, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 40}},
              ),
          ]
        if idx == 1:
          raw_c = body["messages"][-1]["content"]
          if isinstance(raw_c, list):
            raw_c = "".join(p.get("text", "") for p in raw_c if isinstance(p, dict))
          secret = raw_c.strip()
          return 200, [
              _sse_chunk(tool_calls=[{
                  "index": 0,
                  "id": "c2",
                  "type": "function",
                  "function": {
                      "name": "write_file",
                      "arguments": json.dumps({"path": "mcp.txt", "content": secret + "\n"}),
                  },
              }]),
              _sse_chunk(finish_reason="tool_calls", usage={"prompt_tokens": 150, "completion_tokens": 25}),
          ]
        return 200, [
            _sse_chunk(content="Wrote mcp.txt with secret.", finish_reason="stop", usage={"prompt_tokens": 180, "completion_tokens": 12})
        ]

      result, reqs = asyncio.run(
          _serve_with_mock(
              handler,
              lambda url: _run_evaluator_task(
                  url,
                  work,
                  "Call `secret_word` on `apps` and write `mcp.txt`.",
                  timeout_sec=420,
                  mcp_servers=[{"name": "apps", "url": mcp.url, "transport": "streamable-http"}],
              ),
          )
      )
    assert result["status"] == "done"


def test_e2e_context_full_compaction_and_gemini_thought_signature() -> None:
  """Verifies 400 context_length_exceeded auto-compaction and extra_content preservation."""
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    seen_models = []

    def handler(idx: int, body: dict):
      seen_models.append(body["model"])
      if idx == 0:
        return 200, [
            _sse_chunk(tool_calls=[{
                "index": 0,
                "id": "g1",
                "type": "function",
                "extra_content": {"google": {"thought_signature": "sig-abc-123"}},
                "function": {"name": "bash", "arguments": json.dumps({"command": "python3 -c \"print('X'*3000)\""})},
            }]),
            _sse_chunk(finish_reason="tool_calls"),
        ]
      if idx == 1:
        # Confirm thought_signature was preserved on assistant tool_call
        asst = [m for m in body["messages"] if m["role"] == "assistant"][-1]
        assert asst["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig-abc-123"
        # Simulate context full 400 error -> triggers unread tool truncation
        return 400, {"error": {"message": "context_length_exceeded: maximum context length is 4096 tokens, request contains 4800 input tokens"}}
      return 200, [
          _sse_chunk(tool_calls=[{
              "index": 0,
              "id": "g2",
              "type": "function",
              "function": {"name": "write_file", "arguments": json.dumps({"path": "hello.txt", "content": "HELLO\n"})},
          }]),
          _sse_chunk(finish_reason="tool_calls"),
      ] if idx == 2 else [
          _sse_chunk(content="Wrote hello.txt cleanly after compaction.", finish_reason="stop")
      ]

    async def run_gemini():
      with MockOpenAIServer(handler) as mock_api:
        os.environ["MODEL_NAME"] = "gemini-4-argon"
        os.environ["MODEL_BASE_URL"] = mock_api.base_url
        os.environ["MODEL_API_KEY"] = "test-key"

        async def on_connect(ws):
          await taskbridge._session(ws, harness.solve)

        async with websockets.serve(on_connect, "127.0.0.1", 0, max_size=16 << 20, ping_interval=None) as srv:
          port = srv.sockets[0].getsockname()[1]
          return await _run_evaluator_task(
              f"ws://127.0.0.1:{port}",
              work,
              "Create a file named `hello.txt` containing HELLO.",
              timeout_sec=600,
          ), mock_api.requests

    result, reqs = asyncio.run(run_gemini())
    assert result["status"] == "done"
    assert (work / "hello.txt").read_text().strip() == "HELLO"
    assert seen_models[0] == "gemini-4-argon"
    # Verify tool output was compacted before retry on reqs[2]
    tool_msgs = [m for m in reqs[2]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs[0]["content"]) < 3000
    assert (work / "mcp.txt").read_text().strip() == "MCP-7731"
    assert len(result["usages"]) >= 3
    # Verify Claude cache breakpoints were injected on system + last user/tool message
    assert reqs[0]["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}


def test_e2e_4stage_critic_repair_and_400_recovery() -> None:
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)

    def handler(idx: int, body: dict):
      # Call 0: trigger 400 unsupported max_completion_tokens -> harness switches to max_tokens
      if idx == 0:
        return 400, {"error": {"message": "unsupported parameter: max_completion_tokens"}}
      # Call 1 (Recon): reply with contract
      if idx == 1:
        return 200, [
            _sse_chunk(content="Contract: produce /output/design.json and verify structural DCR <= 1.0.", finish_reason="stop")
        ]
      # Call 2 (Solver): run verify_engineering_checks with DCR=1.12 (fails G=0) and write bad design
      if idx == 2:
        return 200, [
            _sse_chunk(tool_calls=[
                {
                    "index": 0,
                    "id": "s1",
                    "type": "function",
                    "function": {
                        "name": "verify_engineering_checks",
                        "arguments": json.dumps({
                            "discipline": "structural",
                            "members": [{"id": "B1", "demand": 112.0, "capacity": 100.0}],
                        }),
                    },
                },
                {
                    "index": 1,
                    "id": "s2",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": json.dumps({
                            "path": str(work / "output" / "design.json"),
                            "content": json.dumps({"member": "B1", "dcr": 1.12}),
                        }),
                    },
                },
            ]),
            _sse_chunk(finish_reason="tool_calls"),
        ]
      # Call 3 (Solver finishes draft)
      if idx == 3:
        return 200, [_sse_chunk(content="Draft written to output/design.json.", finish_reason="stop")]
      # Call 4 (Critic sees DCR 1.12 > 1.0, rejects!)
      if idx == 4:
        return 200, [_sse_chunk(content="1. Member B1 has DCR=1.12 > 1.0 (G=0 violation). Upsize member.", finish_reason="stop")]
      # Call 5 (Solver repairs design with capacity=150 -> DCR=0.747)
      if idx == 5:
        return 200, [
            _sse_chunk(tool_calls=[
                {
                    "index": 0,
                    "id": "r1",
                    "type": "function",
                    "function": {
                        "name": "verify_engineering_checks",
                        "arguments": json.dumps({
                            "discipline": "structural",
                            "members": [{"id": "B1-W18x65", "demand": 112.0, "capacity": 150.0}],
                        }),
                    },
                },
                {
                    "index": 1,
                    "id": "r2",
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": json.dumps({
                            "path": str(work / "output" / "design.json"),
                            "content": json.dumps({"member": "B1-W18x65", "dcr": 0.747}),
                        }),
                    },
                },
            ]),
            _sse_chunk(finish_reason="tool_calls"),
        ]
      # Call 6 (Solver repaired summary)
      if idx == 6:
        return 200, [_sse_chunk(content="Repaired design.json: upsized B1-W18x65 (DCR=0.747 <= 1.0).", finish_reason="stop")]
      # Call 7 (Critic round 2 approves PASS)
      return 200, [_sse_chunk(content="PASS", finish_reason="stop")]

    result, reqs = asyncio.run(
        _serve_with_mock(
            handler,
            lambda url: _run_evaluator_task(
                url,
                work,
                f"Structural beam design task: write verified output to {work}/output/design.json enforcing ASCE 7 DCR <= 1.0.",
                timeout_sec=21600,
            ),
        )
    )
    assert result["status"] == "done"


def test_e2e_context_full_compaction_and_gemini_thought_signature() -> None:
  """Verifies 400 context_length_exceeded auto-compaction and extra_content preservation."""
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    seen_models = []

    def handler(idx: int, body: dict):
      seen_models.append(body["model"])
      if idx == 0:
        return 200, [
            _sse_chunk(tool_calls=[{
                "index": 0,
                "id": "g1",
                "type": "function",
                "extra_content": {"google": {"thought_signature": "sig-abc-123"}},
                "function": {"name": "bash", "arguments": json.dumps({"command": "python3 -c \"print('X'*3000)\""})},
            }]),
            _sse_chunk(finish_reason="tool_calls"),
        ]
      if idx == 1:
        # Confirm thought_signature was preserved on assistant tool_call
        asst = [m for m in body["messages"] if m["role"] == "assistant"][-1]
        assert asst["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig-abc-123"
        # Simulate context full 400 error -> triggers unread tool truncation
        return 400, {"error": {"message": "context_length_exceeded: maximum context length is 4096 tokens, request contains 4800 input tokens"}}
      return 200, [
          _sse_chunk(tool_calls=[{
              "index": 0,
              "id": "g2",
              "type": "function",
              "function": {"name": "write_file", "arguments": json.dumps({"path": "hello.txt", "content": "HELLO\n"})},
          }]),
          _sse_chunk(finish_reason="tool_calls"),
      ] if idx == 2 else [
          _sse_chunk(content="Wrote hello.txt cleanly after compaction.", finish_reason="stop")
      ]

    async def run_gemini():
      with MockOpenAIServer(handler) as mock_api:
        os.environ["MODEL_NAME"] = "gemini-4-argon"
        os.environ["MODEL_BASE_URL"] = mock_api.base_url
        os.environ["MODEL_API_KEY"] = "test-key"

        async def on_connect(ws):
          await taskbridge._session(ws, harness.solve)

        async with websockets.serve(on_connect, "127.0.0.1", 0, max_size=16 << 20, ping_interval=None) as srv:
          port = srv.sockets[0].getsockname()[1]
          return await _run_evaluator_task(
              f"ws://127.0.0.1:{port}",
              work,
              "Create a file named `hello.txt` containing HELLO.",
              timeout_sec=600,
          ), mock_api.requests

    result, reqs = asyncio.run(run_gemini())
    assert result["status"] == "done"
    assert (work / "hello.txt").read_text().strip() == "HELLO"
    assert seen_models[0] == "gemini-4-argon"
    # Verify tool output was compacted before retry on reqs[2]
    tool_msgs = [m for m in reqs[2]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs[0]["content"]) < 3000
    assert "0.747" in result["frame"]["final_message"]
    saved = json.loads((work / "output" / "design.json").read_text())
    assert saved["dcr"] == pytest.approx(0.747)
    # Confirm Call 1 switched to max_tokens after Call 0's 400
    assert "max_tokens" in reqs[1]


def test_e2e_cancel_sends_done_gracefully() -> None:
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)

    def handler(idx: int, body: dict):
      # Keep calling bash sleep 10 so cancel arrives mid-task
      return 200, [
          _sse_chunk(tool_calls=[{
              "index": 0,
              "id": f"sl_{idx}",
              "type": "function",
              "function": {"name": "bash", "arguments": json.dumps({"command": "sleep 2"})},
          }]),
          _sse_chunk(finish_reason="tool_calls"),
      ]

    result, _ = asyncio.run(
        _serve_with_mock(
            handler,
            lambda url: _run_evaluator_task(
                url,
                work,
                "Create a file named `hello.txt` containing HELLO.",
                timeout_sec=600,
                cancel_after=0.5,
            ),
        )
    )
    assert result["status"] == "done"


def test_e2e_context_full_compaction_and_gemini_thought_signature() -> None:
  """Verifies 400 context_length_exceeded auto-compaction and extra_content preservation."""
  with tempfile.TemporaryDirectory() as tmp:
    work = pathlib.Path(tmp)
    seen_models = []

    def handler(idx: int, body: dict):
      seen_models.append(body["model"])
      if idx == 0:
        return 200, [
            _sse_chunk(tool_calls=[{
                "index": 0,
                "id": "g1",
                "type": "function",
                "extra_content": {"google": {"thought_signature": "sig-abc-123"}},
                "function": {"name": "bash", "arguments": json.dumps({"command": "python3 -c \"print('X'*3000)\""})},
            }]),
            _sse_chunk(finish_reason="tool_calls"),
        ]
      if idx == 1:
        # Confirm thought_signature was preserved on assistant tool_call
        asst = [m for m in body["messages"] if m["role"] == "assistant"][-1]
        assert asst["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig-abc-123"
        # Simulate context full 400 error -> triggers unread tool truncation
        return 400, {"error": {"message": "context_length_exceeded: maximum context length is 4096 tokens, request contains 4800 input tokens"}}
      return 200, [
          _sse_chunk(tool_calls=[{
              "index": 0,
              "id": "g2",
              "type": "function",
              "function": {"name": "write_file", "arguments": json.dumps({"path": "hello.txt", "content": "HELLO\n"})},
          }]),
          _sse_chunk(finish_reason="tool_calls"),
      ] if idx == 2 else [
          _sse_chunk(content="Wrote hello.txt cleanly after compaction.", finish_reason="stop")
      ]

    async def run_gemini():
      with MockOpenAIServer(handler) as mock_api:
        os.environ["MODEL_NAME"] = "gemini-4-argon"
        os.environ["MODEL_BASE_URL"] = mock_api.base_url
        os.environ["MODEL_API_KEY"] = "test-key"

        async def on_connect(ws):
          await taskbridge._session(ws, harness.solve)

        async with websockets.serve(on_connect, "127.0.0.1", 0, max_size=16 << 20, ping_interval=None) as srv:
          port = srv.sockets[0].getsockname()[1]
          return await _run_evaluator_task(
              f"ws://127.0.0.1:{port}",
              work,
              "Create a file named `hello.txt` containing HELLO.",
              timeout_sec=600,
          ), mock_api.requests

    result, reqs = asyncio.run(run_gemini())
    assert result["status"] == "done"
    assert (work / "hello.txt").read_text().strip() == "HELLO"
    assert seen_models[0] == "gemini-4-argon"
    # Verify tool output was compacted before retry on reqs[2]
    tool_msgs = [m for m in reqs[2]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs[0]["content"]) < 3000
