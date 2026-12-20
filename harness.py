# Copyright 2026 Xiao Huang (Department of Chemistry, Duke University)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Constraint-first Physical Engineering Agent Harness for PLE-Bench.

Implements a 4-stage engineering workflow over the `taskbridge` WebSocket
serve protocol:
  1. Recon & Contract Extraction (deliverable paths, formats, governing codes,
     hard constraints G, optimization objective O).
  2. Budget-Aware Engineering Solver with deterministic Pint/SymPy dimensional
     checks, domain hard-constraint verification, and container deliverable audit.
  3. Deterministic Pre-Critic Deliverable Probe (existence, non-zero size,
     ZIP/Office/PDF/IFC/JSON/Python integrity).
  4. Independent Clean-Context Critic & Repair Loop (enforces G = 1 before
     delivering final summary).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import posixpath
import re
import sys
import types
from typing import Any

import openai

import models_config
import pe_solvers
import pe_verify
import taskbridge

TOOL_RESULT_CHARS = 30_000
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128
KEEP_RECENT_RESULTS = 12
FINISH_MARGIN_SEC = 180
MIN_OUTPUT = 1024
UNREAD_KEEP = 600
CONTEXT_MARGIN = 1024
RETRY_WAITS = (5, 15, 30, 60, 120)

# Threshold below which a task uses streamlined single-loop + deterministic check
# (e.g. kit check smoke/MCP tasks) instead of spawning separate Recon/Critic turns.
FAST_TASK_TIMEOUT_SEC = 900

CONTEXT_FULL = re.compile(
    r"context.?(length|window|size|limit)|maximum context|too many"
    r" tokens|prompt is too long|maximum prompt length"
    r"|(input|prompt|request|messages?)\b[^.]{0,40}(too long|exceed)"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
WINDOW_RE = re.compile(
    r"maximum context length (?:is |of )?(\d+)"
    r"|context (?:window|length|size)(?: limit)?(?: is| of)? (\d+)"
    r"|tokens? > (\d+) maximum|maximum number of tokens allowed \((\d+)\)"
    r"|maximum prompt length is (\d+)",
    re.I,
)
PROMPT_RE = re.compile(
    r"(\d+) input tokens|(\d+) in the messages|prompt is too long: (\d+)"
    r"|input token count \((\d+)\)|request contains (\d+) tokens",
    re.I,
)
UNSUPPORTED = re.compile(
    r"unsupported|unrecogni[sz]ed|unknown|not supported|does not support|not"
    r" (allowed|permitted)|extra (inputs|fields)|unexpected",
    re.I,
)
RESPONSES_ONLY = re.compile(
    r"/v1/responses|not supported.{0,80} in /v1/chat/completions"
)
BAD_REQUEST = frozenset({
    "invalid_request_error",
    "context_length_exceeded",
    "invalid_value",
    "invalid_prompt",
})
CALL_FIELDS = {"index", "id", "type", "function"}
FUNCTION_FIELDS = {"name", "arguments"}
DELTA_FIELDS = {
    "role",
    "content",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
    "annotations",
    "reasoning_content",
    "reasoning",
}

_DISCIPLINE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "structural": (
        "structural", "beam", "column", "truss", "diaphragm", "shear wall",
        "seismic", "wind load", "asce 7", "aisc", "aci 318", "roof deck",
        "moment", "eor", "footing rebar", "connection",
    ),
    "civil": (
        "civil", "geotechnical", "foundation", "pier", "settlement", "clay",
        "bearing capacity", "compaction", "shoring", "excavation", "spillway",
        "stormwater", "manning", "grading", "drainage", "site layout", "earthwork",
    ),
    "electrical": (
        "electrical", "voltage drop", "ampacity", "cable", "conduit", "duct bank",
        "feeder", "nec", "transformer", "switchgear", "solar", "pv", "interconnection",
        "backfeed", "energization", "division 26", "kv", "kva", "takeoff",
    ),
    "mechanical": (
        "mechanical", "hvac", "chilled water", "cooling", "mep", "clash",
        "busway", "cable tray", "piping", "sprinkler", "fire", "les", "fds",
        "mesh resolution", "heat rejection", "life-cycle", "passivation", "cfm", "gpm",
    ),
}

_PATH_RE = re.compile(
    r"(?:^|[\s`\"'(])((?:/(?:app|filesystem|workspace|tmp)/[A-Za-z0-9._/\-]+)|"
    r"(?:[A-Za-z0-9_\-]+\.(?:zip|py|ifc|docx|xlsx|pptx|pdf|md|txt|csv|json|yaml|yml)))"
)


class OutOfTime(Exception):
  """Raised when retrying a failed model call would exceed the step budget."""


class CutOff(asyncio.TimeoutError):
  """Raised when a streamed reply hits its step or task reserve deadline."""


class StreamBadRequest(openai.OpenAIError):
  """Raised when an SSE stream reports a non-retryable 400-equivalent error."""


class StreamCut(openai.OpenAIError):
  """Raised when an SSE stream ends prematurely without a finish reason."""


@dataclasses.dataclass
class DeliverableContract:
  """Structured engineering specification extracted from the task prompt."""

  discipline: str
  target_paths: list[str]
  required_formats: list[str]
  hard_constraints_hint: str
  is_simple_task: bool


def extract_contract(instruction: str, workdir: str) -> DeliverableContract:
  """Extracts discipline classification, target paths, and complexity hints."""
  low = instruction.lower()
  scores = {
      disc: sum(1 for kw in kws if kw in low)
      for disc, kws in _DISCIPLINE_KEYWORDS.items()
  }
  best_disc = max(scores, key=lambda k: scores[k])
  if scores[best_disc] == 0:
    best_disc = "general"

  raw_paths: list[str] = []
  for match in _PATH_RE.findall(instruction):
    p = match.strip().rstrip(".,:;)")
    if p and p not in raw_paths:
      raw_paths.append(p)

  resolved: list[str] = []
  for p in raw_paths:
    full = p if p.startswith("/") else posixpath.join(workdir, p)
    if full not in resolved:
      resolved.append(full)

  exts: list[str] = []
  for p in resolved:
    _, ext = posixpath.splitext(p.lower())
    if ext and ext not in exts:
      exts.append(ext)

  is_simple = (
      len(instruction) <= 500
      and best_disc == "general"
      and len(resolved) <= 1
      and not any(
          ext in (".zip", ".ifc", ".docx", ".xlsx", ".pptx", ".pdf")
          for ext in exts
      )
  )
  hints = {
      "structural": "Verify LRFD/ASD load combinations, DCR <= 1.0, deflection limits, and diaphragm shear continuity.",
      "civil": "Verify bearing/shoring factor of safety, settlement bounds, Manning/hydraulic capacity, and freeboard.",
      "electrical": "Verify 3-phase/1-phase current, NEC temp+fill derated ampacity, <=3%/5% voltage drop, and AIC rating.",
      "mechanical": "Verify energy/mass balance (500*GPM*dT / 1.08*CFM*dT), zero 3D MEP clashes, and FDS D*/dx & CFL bounds.",
      "general": "Verify all equations, units, file formats, and numerical constraints programmatically.",
  }
  return DeliverableContract(
      discipline=best_disc,
      target_paths=resolved,
      required_formats=exts,
      hard_constraints_hint=hints[best_disc],
      is_simple_task=is_simple,
  )


def _tool_spec(
    name: str, description: str, required: list[str], **properties: Any
) -> dict[str, Any]:
  """Builds an OpenAI function-tool definition dictionary."""
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": properties,
              "required": required,
          },
      },
  }


BASE_TOOLS: list[dict[str, Any]] = [
    _tool_spec(
        "bash",
        "Run a bash command inside the task container (starts in workdir; files persist, cd/env do not).",
        ["command"],
        command={"type": "string"},
        timeout_sec={"type": "integer", "description": "Timeout in seconds (default 120)."},
    ),
    _tool_spec(
        "read_file",
        "Read a UTF-8 text file from the task container.",
        ["path"],
        path={"type": "string"},
    ),
    _tool_spec(
        "write_file",
        "Create, overwrite, or append to a file in the task container.",
        ["path", "content"],
        path={"type": "string"},
        content={"type": "string"},
        append={"type": "boolean"},
    ),
    _tool_spec(
        "edit_file",
        "Replace exact text in an existing file inside the task container.",
        ["path", "old_text", "new_text"],
        path={"type": "string"},
        old_text={"type": "string"},
        new_text={"type": "string"},
        replace_all={"type": "boolean"},
    ),
    _tool_spec(
        "verify_units_and_equations",
        "Check engineering unit conversions and dimensional/numerical consistency of algebraic equations using Pint and SymPy.",
        [],
        conversions={
            "type": "array",
            "description": "List of {name, from_value, from_unit, to_unit, expected_value, rel_tol}",
            "items": {"type": "object"},
        },
        equations={
            "type": "array",
            "description": "List of {name, lhs, rhs, variables: {name: {value, unit}}, rel_tol}",
            "items": {"type": "object"},
        },
    ),
    _tool_spec(
        "verify_engineering_checks",
        "Run deterministic hard-constraint checks (G=1 vs G=0) for structural, civil, electrical, or mechanical designs.",
        ["discipline"],
        discipline={"type": "string", "enum": ["structural", "civil", "electrical", "mechanical"]},
        members={"type": "array", "items": {"type": "object"}},
        diaphragms={"type": "array", "items": {"type": "object"}},
        foundations={"type": "array", "items": {"type": "object"}},
        spillways={"type": "array", "items": {"type": "object"}},
        shoring={"type": "array", "items": {"type": "object"}},
        circuits={"type": "array", "items": {"type": "object"}},
        thermal_loops={"type": "array", "items": {"type": "object"}},
        mep_elements={"type": "array", "items": {"type": "object"}},
        allowed_pairs={"type": "array", "items": {"type": "array"}},
        default_clearance={"type": "number"},
        fire_cfd={"type": "array", "items": {"type": "object"}},
    ),
    _tool_spec(
        "verify_deliverables",
        "Inspect deliverable files or folders in the task container for existence, non-zero size, ZIP/Office/PDF/IFC/JSON/Python integrity.",
        ["paths"],
        paths={"type": "array", "items": {"type": "string"}},
    ),
    _tool_spec(
        "solve_structural_fea",
        "Solve 2D/3D direct-stiffness FEA truss or 2D Euler-Bernoulli frame/beam (displacements, reactions, equilibrium residual, Euler buckling, AISC H1-1 DCR, deflection, fundamental frequency).",
        ["nodes", "elements"],
        mode={"type": "string", "enum": ["truss2d", "truss3d", "frame2d"]},
        nodes={"type": "array", "items": {"type": "object"}},
        elements={"type": "array", "items": {"type": "object"}},
        min_natural_freq_hz={"type": "number"},
        max_nodal_disp={"type": "number"},
    ),
    _tool_spec(
        "solve_circuit_mna",
        "Solve DC or AC complex-phasor circuits via Modified Nodal Analysis (node voltages, KCL balance, branch currents/power, voltage drop, Thevenin bolted short-circuit current vs AIC).",
        ["components"],
        freq_hz={"type": "number"},
        components={"type": "array", "items": {"type": "object"}},
        bus_checks={"type": "array", "items": {"type": "object"}},
    ),
    _tool_spec(
        "solve_fluid_thermal",
        "Verify Colebrook-White multi-loop pipe networks (mass + energy conservation, pressure, velocity), heat exchangers (1st/2nd Law, LMTD, UA, S_gen>=0), and compressible isentropic flow.",
        [],
        pipe_network={"type": "object"},
        heat_exchangers={"type": "array", "items": {"type": "object"}},
        compressible={"type": "array", "items": {"type": "object"}},
    ),
    _tool_spec(
        "solve_geotech_hydro",
        "Verify Vesic/Meyerhof bearing capacity, Rankine retaining wall overturning/sliding/kern stability, Bishop simplified circular slope stability, and Manning normal/critical open-channel depth.",
        [],
        bearing_footings={"type": "array", "items": {"type": "object"}},
        retaining_walls={"type": "array", "items": {"type": "object"}},
        bishop_slopes={"type": "array", "items": {"type": "object"}},
        open_channels={"type": "array", "items": {"type": "object"}},
    ),
    _tool_spec(
        "verify_cad_tolerances",
        "Verify 3D rotated OBB clearances (exact 15-axis SAT) and GD&T worst-case / RSS / Cpk / MMC true-position tolerance stackups.",
        [],
        obb_elements={"type": "array", "items": {"type": "object"}},
        default_clearance={"type": "number"},
        allowed_pairs={"type": "array", "items": {"type": "array"}},
        tolerance_stackups={"type": "array", "items": {"type": "object"}},
        true_positions={"type": "array", "items": {"type": "object"}},
    ),
]

READ_ONLY_TOOL_NAMES = frozenset({
    "bash",
    "read_file",
    "verify_units_and_equations",
    "verify_engineering_checks",
    "verify_deliverables",
    "solve_structural_fea",
    "solve_circuit_mna",
    "solve_fluid_thermal",
    "solve_geotech_hydro",
    "verify_cad_tolerances",
    "mcp_find",
})

VERIFIER_TOOL_NAMES = frozenset({
    "verify_units_and_equations",
    "verify_engineering_checks",
    "verify_deliverables",
    "solve_structural_fea",
    "solve_circuit_mna",
    "solve_fluid_thermal",
    "solve_geotech_hydro",
    "verify_cad_tolerances",
})

MCP_INDEX_TOOLS: list[dict[str, Any]] = [
    _tool_spec(
        "mcp_find",
        "Search task MCP tools by name or keywords and return schemas.",
        ["query"],
        query={"type": "string"},
    ),
    _tool_spec(
        "mcp_call",
        "Invoke one of the task's MCP tools.",
        ["tool", "arguments"],
        tool={"type": "string"},
        arguments={"type": "object"},
    ),
]


def clip(text: str, limit: int = TOOL_RESULT_CHARS) -> str:
  """Clips long text in the middle to preserve head and tail diagnostics."""
  if len(text) <= limit:
    return text
  head = limit * 2 // 3
  return (
      f"{text[:head]}\n[... {len(text) - limit} characters cut ...]\n"
      f"{text[-(limit - head):]}"
  )


def visible(text: str) -> str:
  """Strips `<think>...</think>` blocks from model text output."""
  return re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S).strip()


def parse_arguments(call: dict[str, Any]) -> dict[str, Any] | str:
  """Normalizes tool-call JSON arguments or returns a repair message."""
  def reject(const: str) -> None:
    raise ValueError(f"{const} is not valid JSON")

  try:
    args = json.loads(call["arguments"] or "{}", parse_constant=reject)
    if not isinstance(args, dict):
      raise ValueError("arguments must be a JSON object")
    call["arguments"] = (
        json.dumps(args, ensure_ascii=False)
        .encode("utf-8", "replace")
        .decode("utf-8")
    )
    return args
  except ValueError as exc:
    call["arguments"] = "{}"
    return f"error: invalid tool arguments ({exc}); send valid JSON object"


def unique_name(name: str, taken: Any) -> str:
  """Ensures unique function names within OpenAI's 64-character limit."""
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def _extra_fields(part: Any, known: set[str]) -> dict[str, Any]:
  fields = getattr(part, "model_extra", None) or {}
  return {k: v for k, v in fields.items() if k not in known and v is not None}


def _thinking_blocks(
    blocks: list[dict[str, Any]], new: list[Any]
) -> list[dict[str, Any]]:
  """Accumulates streamed Anthropic thinking_blocks preserving signatures."""
  out = [dict(b) for b in blocks]
  for b in new:
    if not isinstance(b, dict):
      continue
    last = out[-1] if out else None
    if (
        last is None
        or last.get("signature")
        or last.get("data")
        or b.get("data")
        or last.get("type") != b.get("type")
    ):
      out.append(dict(b))
      continue
    last["thinking"] = (last.get("thinking") or "") + (b.get("thinking") or "")
    if b.get("signature"):
      last["signature"] = b["signature"]
  return out


def _merged(old: Any, new: Any, key: str = "") -> Any:
  if key == "thinking_blocks" and isinstance(new, list):
    return _thinking_blocks(old if isinstance(old, list) else [], new)
  if isinstance(old, dict) and isinstance(new, dict):
    return {**old, **{k: _merged(old.get(k), v, k) for k, v in new.items()}}
  if isinstance(old, list) and isinstance(new, list):
    return old + new
  return new


def _signed(block: Any) -> bool:
  return isinstance(block, dict) and bool(
      block.get("signature") or block.get("data")
  )


def _drop_unsigned_thinking(message: dict[str, Any]) -> dict[str, Any]:
  if isinstance(message.get("thinking_blocks"), list):
    message["thinking_blocks"] = [
        b for b in message["thinking_blocks"] if _signed(b)
    ]
  fields = message.get("provider_specific_fields")
  if isinstance(fields, dict) and isinstance(fields.get("thinking_blocks"), list):
    message["provider_specific_fields"] = {
        **fields,
        "thinking_blocks": [b for b in fields["thinking_blocks"] if _signed(b)],
    }
  return message


def response_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """Converts Chat Completions history to Responses API input items."""
  items: list[dict[str, Any]] = []
  for m in messages:
    if m["role"] == "tool":
      items.append({
          "type": "function_call_output",
          "call_id": m["tool_call_id"],
          "output": m["content"],
      })
    elif m["role"] != "assistant":
      items.append({"role": m["role"], "content": m["content"]})
    elif "output_items" in m:
      calls = iter(m.get("tool_calls") or [])
      for item in m["output_items"]:
        call = next(calls, None) if item.get("type") == "function_call" else None
        if call:
          item = {
              **item,
              "call_id": call["id"],
              "name": call["function"]["name"],
              "arguments": call["function"]["arguments"],
          }
        items.append(item)
    else:
      if m.get("content"):
        items.append({"role": "assistant", "content": m["content"]})
      items.extend(
          {
              "type": "function_call",
              "call_id": c["id"],
              "name": c["function"]["name"],
              "arguments": c["function"]["arguments"],
          }
          for c in m.get("tool_calls") or []
      )
  return items


def chat_usage(usage: Any) -> Any:
  """Adapts Responses API usage into Chat Completions shape."""
  if usage is None:
    return None
  details = getattr(usage, "input_tokens_details", None)
  return types.SimpleNamespace(
      prompt_tokens=usage.input_tokens or 0,
      completion_tokens=usage.output_tokens or 0,
      prompt_tokens_details=types.SimpleNamespace(
          cached_tokens=getattr(details, "cached_tokens", 0) or 0
      ),
  )


class Reply:
  """Accumulates streamed completions and provider metadata (signatures/extra)."""

  def __init__(self) -> None:
    self.text = ""
    self.reasoning = ""
    self.calls: dict[int, dict[str, Any]] = {}
    self.usage: Any = None
    self.finish: str | None = None
    self.extra: dict[str, Any] = {}
    self._by_index: dict[int, int] = {}
    self._by_id: dict[str, int] = {}
    self._last: int | None = None

  def add_call(self, part: Any) -> None:
    index = getattr(part, "index", None)
    call_id = getattr(part, "id", None) or ""
    function = getattr(part, "function", None)
    name = (getattr(function, "name", None) or "") if function else ""
    key = self._by_index.get(index) if index is not None else None
    if key is not None and call_id and self.calls[key]["id"] not in ("", call_id):
      key = None
    if key is not None and not call_id and name and self._another_call(self.calls[key], name):
      key = None
    if key is None and call_id:
      key = self._by_id.get(call_id)
    if (
        key is None
        and index is None
        and not call_id
        and self._last is not None
        and not (name and self._another_call(self.calls[self._last], name))
    ):
      key = self._last
    if key is None:
      key = len(self.calls)
      self.calls[key] = {
          "id": "",
          "name": "",
          "arguments": "",
          "extra": {},
          "function_extra": {},
      }
    if index is not None:
      self._by_index[index] = key
    if call_id:
      self._by_id[call_id] = key
    call = self.calls[key]
    call["id"] = call["id"] or call_id
    call["name"] = call["name"] or name
    call["arguments"] += (getattr(function, "arguments", None) or "") if function else ""
    call["extra"] = _merged(call["extra"], _extra_fields(part, CALL_FIELDS))
    if function:
      call["function_extra"] = _merged(
          call["function_extra"], _extra_fields(function, FUNCTION_FIELDS)
      )
    self._last = key

  @staticmethod
  def _another_call(call: dict[str, Any], name: str) -> bool:
    if not call["name"]:
      return False
    if name != call["name"]:
      return True
    try:
      return isinstance(json.loads(call["arguments"]), dict)
    except ValueError:
      return False

  def message(self) -> dict[str, Any]:
    msg: dict[str, Any] = {
        **self.extra,
        "role": "assistant",
        "content": self.text or None,
    }
    if self.calls:
      msg["tool_calls"] = [
          {
              **c["extra"],
              "id": c["id"],
              "type": "function",
              "function": {
                  **c["function_extra"],
                  "name": c["name"],
                  "arguments": c["arguments"],
              },
          }
          for c in self.calls.values()
      ]
    if self.reasoning:
      msg["reasoning_content"] = self.reasoning
    return _drop_unsigned_thinking(msg)


def stream_error(error: Any) -> openai.OpenAIError:
  """Classifies an in-stream error object as bad-request or retryable cut."""
  def field(name: str) -> Any:
    return error.get(name) if isinstance(error, dict) else getattr(error, name, None)

  message = str(field("message") or "")
  named = {field("type"), field("code")} & BAD_REQUEST
  if named or CONTEXT_FULL.search(message):
    return StreamBadRequest(message)
  return StreamCut(f"stream error: {message}")


class MCPServer(taskbridge.MCPClient):
  """Task MCP server client returning text tool output."""

  def __init__(self, session: taskbridge.Session, spec: dict[str, Any]):
    super().__init__(session, spec["url"], client="pele-physeng-harness")
    self.name = spec["name"]
    self.tools: list[dict[str, Any]] = []

  async def start(self) -> None:
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name: str, arguments: dict[str, Any]) -> str:
    result = await self.call_tool(name, arguments)
    parts: list[str] = []
    content = result.get("content") if isinstance(result.get("content"), list) else []
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind == "resource":
        parts.append(json.dumps(item.get("resource"))[:TOOL_RESULT_CHARS])
      elif kind == "resource_link":
        parts.append(json.dumps(item)[:TOOL_RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


@dataclasses.dataclass
class BudgetStats:
  """Tracks token usage, reference cost, and phase allocations."""

  total_input_tokens: int = 0
  total_output_tokens: int = 0
  total_cache_read_tokens: int = 0
  calls: int = 0
  estimated_cost_usd: float = 0.0

  def record(
      self,
      profile: models_config.ModelProfile,
      input_tokens: int,
      output_tokens: int,
      cache_read_tokens: int,
  ) -> None:
    self.calls += 1
    self.total_input_tokens += input_tokens
    self.total_output_tokens += output_tokens
    self.total_cache_read_tokens += cache_read_tokens
    self.estimated_cost_usd += models_config.estimate_cost_usd(
        profile, input_tokens, output_tokens, cache_read_tokens
    )


class ToolExecutor:
  """Executes container, MCP, and built-in physical-engineering verification tools."""

  def __init__(self, session: taskbridge.Session, finish_margin: float):
    self.session = session
    self.finish_margin = finish_margin
    self.mcp: dict[str, tuple[MCPServer, dict[str, Any]]] = {}
    self.written_paths: list[str] = []
    self.tool_counts: dict[str, int] = {}
    self.gate_history: list[dict[str, Any]] = []
    self._last_verdict_failed: bool = False

  def _resolve(self, path: str) -> str:
    return (
        path
        if path.startswith("/")
        else posixpath.join(self.session.workdir, path)
    )

  async def connect_mcp(self) -> tuple[str, list[dict[str, Any]]]:
    """Connects to task MCP servers and returns `(prompt_section, extra_tools)`."""
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        raw_name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(raw_name, self.mcp)] = (server, t)
      await self.session.log(
          f"MCP server {server.name}: {len(server.tools)} tools"
      )
    if not self.mcp:
      return "", []
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {
                        k: v
                        for k, v in (t.get("inputSchema") or {}).items()
                        if k != "$schema"
                    }
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if (
        len(json.dumps(functions)) <= DIRECT_MCP_CHARS
        and len(BASE_TOOLS) + len(functions) <= MAX_TOOLS
    ):
      return "\nTask MCP tools are bound directly as `<server>__<tool>` functions.", functions
    servers: dict[str, list[str]] = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    catalog = "\n".join(f"{s}: {', '.join(names)}" for s, names in servers.items())
    return (
        "\nTask MCP tools are indexed; call `mcp_find` then `mcp_call`:\n" + catalog,
        list(MCP_INDEX_TOOLS),
    )

  def _find_mcp(self, query: str) -> str:
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item: tuple[str, tuple[MCPServer, dict[str, Any]]]) -> int:
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (
          (query == name) * 100
          + sum(w in name.lower() for w in words) * 3
          + sum(w in text for w in words)
      )

    best = [
        item
        for item in sorted(self.mcp.items(), key=score, reverse=True)[:8]
        if score(item) > 0
    ]
    if not best:
      return f"no MCP tool matches {query!r}"
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters: "
        f"{json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > TOOL_RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  async def verify_deliverables_in_container(self, paths: list[str]) -> dict[str, Any]:
    """Probes `paths` inside the task container for presence and format validity."""
    resolved = [self._resolve(p) for p in paths if isinstance(p, str) and p.strip()]
    if not resolved:
      return {"ok": True, "checked": 0, "results": []}
    cmd = pe_verify.build_container_probe_script(resolved)
    res = await self.session.exec(cmd, timeout_sec=60)
    if res.get("exit_code") != 0:
      return {
          "ok": False,
          "error": f"probe failed (exit {res.get('exit_code')}): {res.get('output', '')[:500]}",
      }
    try:
      items = json.loads((res.get("output") or "").strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
      return {"ok": False, "error": f"could not parse probe output: {exc}"}
    all_ok = all(item.get("ok") for item in items)
    return {"ok": all_ok, "checked": len(items), "results": items}

  async def run(self, name: str, args: dict[str, Any]) -> str:
    """Dispatches a single tool call and returns clipped string output."""
    self.tool_counts[name] = self.tool_counts.get(name, 0) + 1
    await self.session.log(f"{name} {json.dumps(args)[:350]}")
    try:
      if name == "mcp_call":
        target = str(args.get("tool", ""))
        inner_args = args.get("arguments") or {}
        if isinstance(inner_args, str):
          inner_args = json.loads(inner_args)
        if target not in self.mcp:
          return f"error: no MCP tool named {target!r}; use mcp_find"
        server, tool_def = self.mcp[target]
        return clip(await server.call(tool_def["name"], inner_args))
      if name in self.mcp:
        server, tool_def = self.mcp[name]
        return clip(await server.call(tool_def["name"], args))
      if name == "mcp_find":
        return self._find_mcp(str(args.get("query", "")))
      if name == "bash":
        cap = int(self.session.limits.get("exec_timeout_sec") or 600)
        left = self.session.time_left()
        if left is not None:
          cap = min(cap, max(1, int(left - self.finish_margin)))
        t_sec = taskbridge.positive_int(args.get("timeout_sec"), 120, cap)
        res = await self.session.exec(args["command"], t_sec)
        note = " (timed out)" if res.get("timed_out") else ""
        return clip(
            f"exit code {res['exit_code']}{note}\n{res['output'] or '(no output)'}"
        )
      if name == "read_file":
        rpath = self._resolve(args["path"])
        data = await self.session.read_file(rpath)
        if b"\0" in data[:8192]:
          return (
              f"{args['path']} is binary ({len(data)} bytes); inspect via bash"
              " (python3, unzip -l, etc.)"
          )
        return clip(data.decode("utf-8", "replace") or "(empty file)")
      if name == "write_file":
        wpath = self._resolve(args["path"])
        size = await self.session.write_file(
            wpath, args["content"], append=bool(args.get("append", False))
        )
        if wpath not in self.written_paths:
          self.written_paths.append(wpath)
        return f"{args['path']} now holds {size} bytes"
      if name == "edit_file":
        epath = self._resolve(args["path"])
        text = (await self.session.read_file(epath)).decode("utf-8")
        old_text, new_text = args["old_text"], args["new_text"]
        replace_all = bool(args.get("replace_all", False))
        count = text.count(old_text) if old_text else 0
        if count == 0:
          return f"error: old_text not found in {args['path']}"
        if count > 1 and not replace_all:
          return (
              f"error: old_text occurs {count} times in {args['path']}; add"
              " context or set replace_all=true"
          )
        await self.session.write_file(
            epath, text.replace(old_text, new_text, -1 if replace_all else 1)
        )
        if epath not in self.written_paths:
          self.written_paths.append(epath)
        return f"replaced {count if replace_all else 1} occurrence(s) in {args['path']}"
      if name == "verify_units_and_equations":
        res_obj = pe_verify.verify_units_and_equations(args)
        self._record_gate(name, res_obj)
        return clip(json.dumps(res_obj, indent=2))
      if name == "verify_engineering_checks":
        res_obj = pe_verify.verify_engineering_checks(args)
        self._record_gate(name, res_obj)
        return clip(json.dumps(res_obj, indent=2))
      if name == "solve_structural_fea":
        res_obj = pe_solvers.solve_structural_fea(args)
        self._record_gate(name, res_obj)
        return clip(json.dumps(res_obj, indent=2))
      if name == "solve_circuit_mna":
        res_obj = pe_solvers.solve_circuit_mna(args)
        self._record_gate(name, res_obj)
        return clip(json.dumps(res_obj, indent=2))
      if name == "solve_fluid_thermal":
        res_obj = pe_solvers.solve_fluid_thermal(args)
        self._record_gate(name, res_obj)
        return clip(json.dumps(res_obj, indent=2))
      if name == "solve_geotech_hydro":
        res_obj = pe_solvers.solve_geotech_hydro(args)
        self._record_gate(name, res_obj)
        return clip(json.dumps(res_obj, indent=2))
      if name == "verify_cad_tolerances":
        res_obj = pe_solvers.verify_cad_tolerances(args)
        self._record_gate(name, res_obj)
        return clip(json.dumps(res_obj, indent=2))
      if name == "verify_deliverables":
        report = await self.verify_deliverables_in_container(
            list(args.get("paths") or [])
        )
        self._record_gate(name, report)
        return clip(json.dumps(report, indent=2))
      return f"error: unknown tool {name!r}"
    except (
        taskbridge.TaskError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def _record_gate(self, tool_name: str, result: dict[str, Any]) -> None:
    passed = bool(result.get("passed", result.get("ok", True)))
    g_val = int(result.get("G", 1 if passed else 0))
    failed = (not passed) or (g_val == 0)
    self._last_verdict_failed = failed
    failures = result.get("hard_failures") or result.get("errors") or []
    if not failures and result.get("error"):
      failures = [str(result["error"])]
    self.gate_history.append({
        "tool": tool_name,
        "G": g_val,
        "passed": passed,
        "failures": list(failures)[:6],
    })


class ModelConversation:
  """Handles streaming model calls, retries, parameter adaptation, and compaction."""

  def __init__(
      self,
      session: taskbridge.Session,
      client: openai.AsyncOpenAI,
      profile: models_config.ModelProfile,
      stats: BudgetStats,
      compact_at_override: int | None = None,
      max_output_override: int | None = None,
  ):
    self.session = session
    self.client = client
    self.profile = profile
    self.stats = stats
    self.output_ceiling = max_output_override or profile.max_output_tokens
    self.max_output = self.output_ceiling
    self.context_window: int | None = profile.context_window
    self._compact_override = compact_at_override
    self.prompt_tokens = 0
    self.token_limit = "max_completion_tokens"
    self.responses = profile.supports_responses_api
    self.effort_enabled = profile.supports_reasoning_effort
    self.messages: list[dict[str, Any]] = []

  def compact_at(self) -> int:
    base = self._compact_override or self.profile.default_compact_at
    if not self.context_window:
      return base
    room = min(self.output_ceiling, self.context_window // 2)
    return max(
        self.context_window // 4,
        min(base, self.context_window - room - CONTEXT_MARGIN),
    )

  def estimate_prompt_tokens(self) -> int:
    return (
        sum(
            len(json.dumps({k: v for k, v in m.items() if k != "output_items"}))
            for m in self.messages
        )
        // 4
    )

  def output_limit(self) -> int:
    if not self.context_window:
      return self.output_ceiling
    room = self.context_window - self.prompt_tokens - CONTEXT_MARGIN
    return max(MIN_OUTPUT, min(self.output_ceiling, room))

  def _unread(self) -> list[dict[str, Any]]:
    last = max(
        (n for n, m in enumerate(self.messages) if m["role"] == "assistant"),
        default=0,
    )
    return [m for m in self.messages[last:] if m["role"] == "tool"]

  async def compact(self, force: bool = False) -> bool:
    """Truncates old tool outputs, then summarizes earlier turns if still full."""
    unread = {id(m) for m in self._unread()}
    results = [(n, m) for n, m in enumerate(self.messages) if m["role"] == "tool"]
    cuts: list[int] = []
    size = max(self.estimate_prompt_tokens(), self.prompt_tokens if force else 0)
    target = results if force else results[:-KEEP_RECENT_RESULTS]
    for n, m in target:
      if force and self.context_window and size <= self.compact_at():
        break
      if len(m.get("content") or "") > 600 and id(m) not in unread:
        size -= (len(m["content"]) - 400) // 4
        m["content"] = (
            m["content"][:400]
            + "\n[... truncated to save context; re-run tool if needed ...]"
        )
        cuts.append(n)
    if cuts:
      await self.session.log(f"context: pruned {len(cuts)} old tool outputs")
      self.prompt_tokens = self.estimate_prompt_tokens()
      if not force or self.prompt_tokens <= self.compact_at():
        return True

    cut = len(self.messages) - 6
    while cut > 3 and self.messages[cut]["role"] == "tool":
      cut -= 1
    if cut < 10:
      return bool(cuts)
    summary_prompt = {
        "role": "user",
        "content": (
            "Summarize engineering state so far before older turns are removed: "
            "list target deliverable paths, verified physical numbers/units, "
            "constraint check results (G=1 vs gaps), and exact next steps."
        ),
    }
    try:
      notes = await self._stream_once(
          self.messages[:cut] + [summary_prompt],
          tools=[],
          tool_choice="none",
          reserve=FINISH_MARGIN_SEC,
          effort="low",
      )
    except (openai.APIError, StreamCut, asyncio.TimeoutError):
      return bool(cuts)
    await self._record_usage(notes)
    text = visible(notes.text)
    if not text:
      return bool(cuts)
    self.messages = (
        self.messages[:2]
        + [{
            "role": "user",
            "content": f"Compacted engineering state notes:\n{text}",
        }]
        + self.messages[cut:]
    )
    self.prompt_tokens = self.estimate_prompt_tokens()
    await self.session.log(f"context: summarized {cut - 2} earlier messages")
    return True

  def _cut_unread(self) -> bool:
    unread = [m for m in self._unread() if len(m["content"]) > 2 * UNREAD_KEEP]
    if not unread:
      return False
    share = None
    if self.context_window:
      rest = (
          self.estimate_prompt_tokens()
          - sum(len(m["content"]) for m in unread) // 4
      )
      share = (self.compact_at() - rest) * 4 // len(unread)
    for m in unread:
      size = len(m["content"])
      keep = size // 2 if share is None or share >= size - 100 else share
      m["content"] = clip(m["content"], max(UNREAD_KEEP, keep))
    self.prompt_tokens = self.estimate_prompt_tokens()
    return True

  def _learn_context(self, error: str) -> bool:
    window, prompt = WINDOW_RE.search(error), PROMPT_RE.search(error)
    if window:
      self.context_window = int(next(g for g in window.groups() if g))
    if prompt:
      self.prompt_tokens = int(next(g for g in prompt.groups() if g))
    return bool(prompt and self.context_window)

  async def _remedy(self, error: str) -> bool:
    if CONTEXT_FULL.search(error):
      sent = self.max_output
      measured = self._learn_context(error)
      room = (
          self.context_window - self.prompt_tokens - CONTEXT_MARGIN
          if self.context_window
          else None
      )
      if measured and room is not None and room >= MIN_OUTPUT and self.output_limit() < sent:
        return True
      return bool(
          await self.compact(force=True)
          or (not measured and self.output_limit() < sent)
          or self._cut_unread()
      )
    if not self.responses and RESPONSES_ONLY.search(error):
      self.responses = True
      return True
    if (
        self.token_limit == "max_completion_tokens"
        and "max_completion_tokens" in error
        and UNSUPPORTED.search(error)
    ):
      self.token_limit = "max_tokens"
      return True
    if self.effort_enabled and re.search(r"reasoning[._]effort", error):
      self.effort_enabled = False
      return True
    if not UNSUPPORTED.search(error) and re.search(
        r"max_?(completion_)?tokens|maxOutputTokens|output tokens", error, re.I
    ):
      new = max(MIN_OUTPUT, self.max_output // 2)
      if new < self.max_output:
        self.output_ceiling = new
        return True
    return False

  async def _record_usage(self, reply: Reply) -> None:
    if reply.usage is None:
      self.prompt_tokens = self.estimate_prompt_tokens()
      return
    in_tok = int(getattr(reply.usage, "prompt_tokens", 0) or 0)
    out_tok = int(getattr(reply.usage, "completion_tokens", 0) or 0)
    details = getattr(reply.usage, "prompt_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0)
    self.prompt_tokens = in_tok
    self.stats.record(self.profile, in_tok, out_tok, cached)
    await self.session.usage(self.profile.model_id, in_tok, out_tok, cached)

  async def _stream_once(
      self,
      messages: list[dict[str, Any]],
      tools: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      effort: str | None,
      head: str | None = None,
  ) -> Reply:
    left = self.session.time_left()
    self.max_output = self.output_limit()
    reply = Reply()
    effort_kw = {"reasoning_effort": effort} if (effort and self.effort_enabled) else {}

    async def read_stream() -> None:
      if self.responses:
        stream = await self.client.responses.create(
            model=self.profile.model_id,
            input=response_input(messages),
            tools=[
                {"type": "function", **t["function"], "strict": False}
                for t in tools
            ],
            tool_choice=tool_choice,
            stream=True,
            store=False,
            include=["reasoning.encrypted_content"],
            max_output_tokens=self.max_output,
            **({"reasoning": {"effort": effort}} if effort_kw else {}),
        )
        async for event in stream:
          kind = getattr(event, "type", "")
          if kind == "response.output_text.delta":
            reply.text += event.delta or ""
          elif kind in ("error", "response.failed"):
            raise stream_error(
                getattr(getattr(event, "response", None), "error", None) or event
            )
          elif kind in ("response.completed", "response.incomplete"):
            done = event.response
            items = [i.model_dump(exclude_none=True) for i in done.output or []]
            reply.extra = {"output_items": items}
            reply.text = "".join(
                part.get("text", "")
                for item in items
                if item.get("type") == "message"
                for part in item.get("content") or []
                if part.get("type") == "output_text"
            )
            for item in items:
              if item.get("type") == "function_call":
                reply.calls[len(reply.calls)] = {
                    "id": item.get("call_id") or "",
                    "name": item.get("name") or "",
                    "arguments": item.get("arguments") or "",
                    "extra": {},
                    "function_extra": {},
                }
            reply.usage = chat_usage(done.usage)
            reason = getattr(done.incomplete_details, "reason", None)
            reply.finish = (
                ("tool_calls" if reply.calls else "stop")
                if kind == "response.completed"
                else (reason if reason == "content_filter" else "length")
            )
        return

      kwargs: dict[str, Any] = {
          "model": self.profile.model_id,
          "messages": models_config.apply_cache_breakpoints(messages, self.profile),
          "stream": True,
          "stream_options": {"include_usage": True},
          **effort_kw,
          self.token_limit: self.max_output,
      }
      if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = (
            "auto"
            if (self.profile.forbids_forced_tool_choice and tool_choice not in ("auto", "none"))
            else tool_choice
        )
      stream = await self.client.chat.completions.create(**kwargs)
      async for chunk in stream:
        reply.usage = chunk.usage or reply.usage
        if not chunk.choices:
          continue
        delta = chunk.choices[0].delta
        reply.finish = chunk.choices[0].finish_reason or reply.finish
        reply.text += delta.content or ""
        reply.reasoning += (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "reasoning", None)
            or ""
        )
        reply.extra = _merged(reply.extra, _extra_fields(delta, DELTA_FIELDS))
        for part in delta.tool_calls or []:
          reply.add_call(part)

    timeout = None if left is None else max(1.0, left - reserve)
    try:
      await asyncio.wait_for(read_stream(), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
      if head is not None:
        self.session.final_message = (
            visible(head + reply.text) or self.session.final_message
        )
      if isinstance(exc, asyncio.CancelledError):
        raise
      raise CutOff() from None
    except openai.APIError as exc:
      said = {
          "message": getattr(exc, "message", None) or str(exc),
          "type": getattr(exc, "type", None),
          "code": getattr(exc, "code", None),
      }
      if isinstance(exc, openai.APIStatusError) or isinstance(
          stream_error(said), StreamCut
      ):
        raise
      raise StreamBadRequest(said["message"]) from exc

    for n, call in reply.calls.items():
      call["id"] = call["id"] or f"call_{n}_{len(messages)}"
      call["name"] = call["name"].split("<|")[0].strip()
    return reply

  async def complete(
      self,
      tools: list[dict[str, Any]],
      tool_choice: str,
      reserve: float,
      effort: str | None,
      head: str | None = None,
  ) -> Reply:
    """Completes a streamed turn with 400 remediation and transient retries."""
    waits = iter(RETRY_WAITS)
    while True:
      try:
        reply = await self._stream_once(
            self.messages, tools, tool_choice, reserve, effort, head
        )
        if reply.finish is None:
          raise StreamCut("stream ended without finish_reason")
        await self._record_usage(reply)
        return reply
      except openai.APIStatusError as exc:
        if exc.status_code == 400 and await self._remedy(str(exc)):
          continue
        if not (exc.status_code in (408, 409, 429) or exc.status_code >= 500):
          raise
        failure = exc
      except StreamBadRequest as exc:
        if await self._remedy(str(exc)):
          continue
        raise
      except (openai.APIError, StreamCut) as exc:
        failure = exc
      wait = next(waits, None)
      if wait is None:
        raise failure
      left = self.session.time_left()
      if left is not None and left - wait < reserve:
        raise OutOfTime(str(failure)[:300]) from failure
      await self.session.log(
          f"model retry in {wait}s ({type(failure).__name__}: {str(failure)[:200]})"
      )
      await asyncio.sleep(wait)


RECON_PROMPT = """You are a senior physical-engineering lead preparing an execution plan in an isolated Linux container (workdir: {workdir}, no internet).{mcp_note}
Inspect workspace files with your read-only tools (`bash`, `read_file`, `mcp_find`/`mcp_call` if relevant) without modifying any deliverables.
Output a concise, explicit Engineering Contract:
1. Exact deliverable path(s) and required file format(s) (`.zip`, `.ifc`, `.docx`, `.xlsx`, `.pdf`, `.py`, `.md`, etc.).
2. Governing engineering codes, assumptions, and input data files discovered.
3. Hard safety/feasibility constraints (G=1 requirements: e.g. DCR <= 1.0, FS, voltage drop, zero 3D clashes, mesh D*/dx).
4. Optimization objective (O) and exact deterministic checks to run before finishing."""

SOLVER_PROMPT = """You are a licensed-grade physical engineering agent working inside an isolated Linux container (workdir: {workdir}, no internet).{mcp_note}
Discipline focus: {discipline}. {constraint_hint}

Engineering protocol:
- Inspect input files completely before computing. Never invent or guess file data.
- Perform ALL calculations in Python (`bash`) and deterministic physics tools, never by hand. Check units explicitly with `verify_units_and_equations`.
- Use first-principles deterministic solvers whenever applicable: `solve_structural_fea` (truss/frame FEA, buckling, AISC H1-1, modal), `solve_circuit_mna` (DC/AC MNA, power flow, Thevenin SCC/AIC), `solve_fluid_thermal` (Colebrook pipe networks, 1st/2nd-Law HX, compressible), `solve_geotech_hydro` (Vesic bearing, retaining wall, Bishop slope, Manning normal/critical depth), `verify_cad_tolerances` (3D SAT OBB clash, GD&T stackup/Cpk/MMC), and `verify_engineering_checks`.
- Generate binary/Office/PDF/IFC/ZIP deliverables programmatically using Python libraries so files are valid and readable.
- Put deliverables at the EXACT paths requested; run `verify_deliverables` on every target path before finishing.
- Never ignore a `[DETERMINISTIC GATE ALERT: G=0 ...]` banner: repair every violation until `G=1`.
- You have ~{minutes} minutes. When complete, reply without tool calls: list every deliverable path, format, and key verified results."""

CRITIC_PROMPT = """You are an independent QA reviewer inspecting an engineering deliverable in an isolated Linux container (workdir: {workdir}).
Read-only tools only: do NOT create or modify any file.
Check every deliverable against the task prompt, Engineering Contract, and Deterministic Physics Gate Audit:
1. Run `verify_deliverables` on every expected path (confirm existence, non-zero size, valid ZIP/Office/PDF/IFC/JSON/Python syntax).
2. Re-read generated reports/code and independently recompute key quantities using `bash`, `verify_units_and_equations`, `verify_engineering_checks`, and the first-principles solvers (`solve_structural_fea`, `solve_circuit_mna`, `solve_fluid_thermal`, `solve_geotech_hydro`, `verify_cad_tolerances`).
3. Enforce hard safety constraints (G = 1) FIRST, then completeness (p = 1) and optimization (O).
If every check holds, reply with the single word PASS and nothing else.
Otherwise reply with a numbered list of concrete, actionable gaps to fix."""


class PhysicalEngineeringHarness:
  """Orchestrates Recon, Budget-Aware Solve, Deterministic Probe, and Critic Repair."""

  def __init__(
      self,
      session: taskbridge.Session,
      client: openai.AsyncOpenAI | None = None,
      *,
      model_name: str | None = None,
      budget_profile: str | None = None,
      max_fix_rounds: int | None = None,
      reasoning_override: str | None = None,
      compact_at_override: int | None = None,
      max_output_override: int | None = None,
  ):
    self.session = session
    self.model_name = model_name or os.environ.get("MODEL_NAME", "claude-opus-5-5")
    self.profile = models_config.resolve_profile(self.model_name)
    self.budget_profile = budget_profile or os.environ.get("BUDGET_PROFILE", "balanced")
    self.max_fix_rounds = (
        int(os.environ.get("MAX_FIX_ROUNDS", "2"))
        if max_fix_rounds is None
        else max_fix_rounds
    )
    self.reasoning_override = (
        os.environ.get("REASONING_EFFORT", "")
        if reasoning_override is None
        else reasoning_override
    )
    self.compact_at_override = compact_at_override or (
        int(os.environ["COMPACT_AT_TOKENS"])
        if os.environ.get("COMPACT_AT_TOKENS")
        else None
    )
    self.max_output_override = max_output_override or (
        int(os.environ["MAX_OUTPUT_TOKENS"])
        if os.environ.get("MAX_OUTPUT_TOKENS")
        else None
    )
    self.client = client or openai.AsyncOpenAI(
        base_url=os.environ.get("MODEL_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
        api_key=os.environ.get("MODEL_API_KEY") or os.environ.get("OPENAI_API_KEY") or "none",
        max_retries=0,
        timeout=900,
    )
    self.stats = BudgetStats()
    left = session.time_left()
    self.total_budget_sec = left
    self.finish_margin = (
        FINISH_MARGIN_SEC
        if left is None
        else min(FINISH_MARGIN_SEC, max(left, 0.0) / 4.0)
    )
    self.executor = ToolExecutor(session, self.finish_margin)

  def _make_conv(self) -> ModelConversation:
    return ModelConversation(
        self.session,
        self.client,
        self.profile,
        self.stats,
        compact_at_override=self.compact_at_override,
        max_output_override=self.max_output_override,
    )

  async def _run_loop(
      self,
      conv: ModelConversation,
      tools: list[dict[str, Any]],
      reserve: float,
      phase: str,
      *,
      record_final: bool = False,
  ) -> str:
    nudges, head = 0, ""
    while True:
      left = self.session.time_left()
      if left is not None and left < reserve:
        return await self._wrap_up(conv, "Time budget for this stage is reached.")
      effort = models_config.phase_effort(
          phase, self.profile, self.budget_profile, self.reasoning_override
      )
      if (
          not self.reasoning_override
          and effort in ("max", "high")
          and left is not None
          and self.total_budget_sec
          and self.total_budget_sec > FAST_TASK_TIMEOUT_SEC
          and (left / self.total_budget_sec) < 0.15
          and phase == "solve"
      ):
        effort = models_config.clamp_effort("medium", self.profile)
      try:
        reply = await conv.complete(tools, "auto", reserve, effort, head=head)
      except (OutOfTime, CutOff):
        return await self._wrap_up(conv, "Time limit approaching.")

      args_list = [parse_arguments(call) for call in reply.calls.values()]
      if reply.text or reply.calls:
        conv.messages.append(reply.message())
      text = visible(head + reply.text)
      if record_final and text:
        self.session.final_message = text

      if not reply.calls:
        if visible(reply.text) and reply.finish == "length":
          nudges, head = 0, head + reply.text
          conv.messages.append({
              "role": "user",
              "content": (
                  "Output reached token limit; continue and put long outputs "
                  "in files with write_file."
              ),
          })
          continue
        if visible(reply.text) or nudges >= 2:
          return text or self.session.final_message
        nudges += 1
        conv.messages.append({
            "role": "user",
            "content": "Continue the task and reply with your final summary when done.",
        })
        continue

      nudges, head = 0, ""
      batch_gate_failures: list[str] = []
      for call, args in zip(reply.calls.values(), args_list):
        self.executor._last_verdict_failed = False
        result = (
            await self.executor.run(call["name"], args)
            if isinstance(args, dict)
            else args
        )
        if call["name"] in VERIFIER_TOOL_NAMES and self.executor._last_verdict_failed:
          batch_gate_failures.append(call["name"])
        conv.messages.append(
            {"role": "tool", "tool_call_id": call["id"], "content": result}
        )
      if batch_gate_failures:
        conv.messages[-1]["content"] += (
            f"\n[DETERMINISTIC GATE ALERT: G=0 detected in {', '.join(batch_gate_failures)}"
            " during this turn — MUST repair violations before finalizing]"
        )
      left = self.session.time_left()
      if left is not None:
        conv.messages[-1]["content"] += f"\n[{int(left // 60)} minutes left]"
      if conv.prompt_tokens > conv.compact_at():
        await conv.compact()

  async def _wrap_up(self, conv: ModelConversation, reason: str) -> str:
    conv.messages.append({
        "role": "user",
        "content": (
            f"{reason} Stop tool calls and reply immediately with your final"
            " summary: deliverable paths, formats, and key verified numbers."
        ),
    })
    left = self.session.time_left()
    reserve = (
        0.0 if left is None else max(0.0, left - max(5.0, taskbridge.time_share(left, 30) or 5.0))
    )
    effort = models_config.phase_effort(
        "summarize", self.profile, self.budget_profile, self.reasoning_override
    )
    try:
      reply = await conv.complete([], "none", reserve, effort, head="")
      text = visible(reply.text)
    except (CutOff, OutOfTime, openai.APIError):
      text = ""
    return text or self.session.final_message

  async def run(self) -> str:
    """Executes the full physical engineering harness pipeline."""
    mcp_note, mcp_tools = await self.executor.connect_mcp()
    all_tools = list(BASE_TOOLS) + mcp_tools
    read_only_tools = [
        t for t in all_tools if t["function"]["name"] in READ_ONLY_TOOL_NAMES
    ]

    contract = extract_contract(self.session.instruction, self.session.workdir)
    total = self.session.time_left()
    fast_mode = contract.is_simple_task or (
        total is not None and total <= FAST_TASK_TIMEOUT_SEC
    )
    minutes = "unlimited" if total is None else str(int(total // 60))

    plan_text = ""
    if not fast_mode:
      recon_reserve = (total * 0.90) if total is not None else 0.0
      recon_conv = self._make_conv()
      recon_conv.messages = [
          {
              "role": "system",
              "content": RECON_PROMPT.format(
                  workdir=self.session.workdir, mcp_note=mcp_note
              ),
          },
          {"role": "user", "content": self.session.instruction},
      ]
      plan_text = await self._run_loop(
          recon_conv, read_only_tools, recon_reserve, "recon", record_final=False
      )
      await self.session.log(f"contract/plan: {plan_text[:600]}")

    solver_reserve = (
        self.finish_margin
        if fast_mode
        else (max(self.finish_margin, total * 0.25) if total is not None else 0.0)
    )
    solver_conv = self._make_conv()
    solver_prompt = SOLVER_PROMPT.format(
        workdir=self.session.workdir,
        mcp_note=mcp_note,
        discipline=contract.discipline,
        constraint_hint=contract.hard_constraints_hint,
        minutes=minutes,
    )
    user_body = self.session.instruction
    if plan_text:
      user_body += f"\n\n## Engineering Contract & Plan\n{plan_text}"
    elif contract.target_paths:
      user_body += (
          "\n\n## Detected Target Path(s)\n"
          + "\n".join(f"- {p}" for p in contract.target_paths)
      )
    solver_conv.messages = [
        {"role": "system", "content": solver_prompt},
        {"role": "user", "content": user_body},
    ]
    summary = await self._run_loop(
        solver_conv, all_tools, solver_reserve, "solve", record_final=True
    )

    candidate_paths = list(
        dict.fromkeys(self.executor.written_paths or contract.target_paths)
    )
    probe = await self.executor.verify_deliverables_in_container(candidate_paths)
    if fast_mode and not probe.get("ok", True):
      left = self.session.time_left()
      if left is None or left - self.finish_margin > 30:
        solver_conv.messages.append({
            "role": "user",
            "content": (
                "Deliverable probe reported issue(s):\n"
                f"{json.dumps(probe, indent=2)}\n"
                "Fix the deliverable file(s) and reply with your summary."
            ),
        })
        summary = (
            await self._run_loop(
                solver_conv, all_tools, self.finish_margin, "repair", record_final=True
            )
            or summary
        )
    if not fast_mode and self.max_fix_rounds > 0:
      for round_idx in range(self.max_fix_rounds):
        left = self.session.time_left()
        critic_reserve = (
            max(self.finish_margin, total * 0.12) if total is not None else 0.0
        )
        if left is not None and left - critic_reserve < 120:
          break
        critic_conv = self._make_conv()
        recent_gates = self.executor.gate_history[-8:]
        critic_user = (
            f"## Original Task\n{self.session.instruction}\n\n"
            f"## Engineering Contract\n{plan_text or '(none)'}\n\n"
            f"## Deterministic Deliverable Probe\n{json.dumps(probe, indent=2)}\n\n"
            f"## Deterministic Physics Gate Audit\n{json.dumps(recent_gates, indent=2)}\n\n"
            f"## Engineer Summary\n{summary}"
        )
        critic_conv.messages = [
            {
                "role": "system",
                "content": CRITIC_PROMPT.format(workdir=self.session.workdir),
            },
            {"role": "user", "content": critic_user},
        ]
        verdict = await self._run_loop(
            critic_conv, read_only_tools, critic_reserve, "verify", record_final=False
        )
        await self.session.log(f"critic round {round_idx + 1}: {verdict[:600]}")
        if verdict.strip("*_. \r\n\t").upper() in ("", "PASS") and probe.get("ok", True):
          break

        left = self.session.time_left()
        if left is not None and left - self.finish_margin < 120:
          break
        solver_conv.messages.append({
            "role": "user",
            "content": (
                "An independent QA reviewer + deliverable probe found these gaps:\n"
                f"{verdict}\n\nDeliverable probe:\n{json.dumps(probe, indent=2)}\n\n"
                "Fix every gap, re-verify deliverables, and reply with your updated summary."
            ),
        })
        summary = (
            await self._run_loop(
                solver_conv, all_tools, self.finish_margin, "repair", record_final=True
            )
            or summary
        )
        candidate_paths = list(
            dict.fromkeys(contract.target_paths + self.executor.written_paths)
        )
        probe = await self.executor.verify_deliverables_in_container(candidate_paths)

    await self.session.log(
        f"done: calls={self.stats.calls} in={self.stats.total_input_tokens} "
        f"out={self.stats.total_output_tokens} cache={self.stats.total_cache_read_tokens} "
        f"est_usd=${self.stats.estimated_cost_usd:.4f} tools={self.executor.tool_counts}"
    )
    return summary or self.session.final_message or "Completed engineering task."


async def solve(session: taskbridge.Session) -> str:
  """Official taskbridge handler entrypoint for one WebSocket task session."""
  print(
      f"task: workdir={session.workdir} model={os.environ.get('MODEL_NAME', 'unset')} "
      f"mcp={len(session.mcp_servers)}",
      file=sys.stderr,
      flush=True,
  )
  return await PhysicalEngineeringHarness(session).run()
