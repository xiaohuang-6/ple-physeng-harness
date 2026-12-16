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

"""Model capability profiles, request normalization, and budget-routing presets.

Supports all eleven Google-sponsored `google-cloud/<id>` competition models as
well as OpenAI/Anthropic/Gemini/OpenAI-compatible models used in local tests.
"""

from __future__ import annotations

import dataclasses
from typing import Any


@dataclasses.dataclass(frozen=True)
class ModelProfile:
  """Capabilities, constraints, and reference cost weights for a foundation model."""

  model_id: str
  family: str  # "anthropic" | "gemini" | "openai"
  context_window: int
  max_output_tokens: int
  default_compact_at: int
  max_effort: str  # highest reasoning_effort value accepted by gateway
  supports_reasoning_effort: bool = True
  supports_responses_api: bool = False
  needs_explicit_cache_markers: bool = False
  forbids_sampling_params: bool = False
  forbids_forced_tool_choice: bool = False
  forbids_thinking_budget: bool = False
  # Reference relative cost weights ($ per 1M input / output tokens) used ONLY
  # for internal budget-routing heuristics and offline simulation accounting.
  ref_input_per_mtok: float = 2.0
  ref_output_per_mtok: float = 10.0


# Profiles for all 11 official google-cloud models listed in docs/models.md.
GOOGLE_CLOUD_PROFILES: dict[str, ModelProfile] = {
    "claude-opus-5-5": ModelProfile(
        model_id="claude-opus-5-5",
        family="anthropic",
        context_window=200_000,
        max_output_tokens=32_000,
        default_compact_at=150_000,
        max_effort="max",
        needs_explicit_cache_markers=True,
        forbids_sampling_params=True,
        forbids_forced_tool_choice=True,
        ref_input_per_mtok=5.0,
        ref_output_per_mtok=25.0,
    ),
    "gemini-4-argon": ModelProfile(
        model_id="gemini-4-argon",
        family="gemini",
        context_window=1_048_576,
        max_output_tokens=65_536,
        default_compact_at=280_000,
        max_effort="high",
        forbids_thinking_budget=True,
        ref_input_per_mtok=2.5,
        ref_output_per_mtok=12.0,
    ),
    "gemini-4-carbon": ModelProfile(
        model_id="gemini-4-carbon",
        family="gemini",
        context_window=1_048_576,
        max_output_tokens=65_536,
        default_compact_at=280_000,
        max_effort="high",
        forbids_thinking_budget=True,
        ref_input_per_mtok=1.25,
        ref_output_per_mtok=6.0,
    ),
    "gemini-4-neon": ModelProfile(
        model_id="gemini-4-neon",
        family="gemini",
        context_window=1_048_576,
        max_output_tokens=65_536,
        default_compact_at=280_000,
        max_effort="high",
        forbids_thinking_budget=True,
        ref_input_per_mtok=1.75,
        ref_output_per_mtok=8.5,
    ),
    "gemini-4-hydrogen": ModelProfile(
        model_id="gemini-4-hydrogen",
        family="gemini",
        context_window=1_048_576,
        max_output_tokens=65_536,
        default_compact_at=280_000,
        max_effort="high",
        forbids_thinking_budget=True,
        ref_input_per_mtok=0.60,
        ref_output_per_mtok=3.0,
    ),
    "gemini-3.8-flash": ModelProfile(
        model_id="gemini-3.8-flash",
        family="gemini",
        context_window=1_048_576,
        max_output_tokens=32_768,
        default_compact_at=240_000,
        max_effort="high",
        forbids_thinking_budget=True,
        ref_input_per_mtok=0.30,
        ref_output_per_mtok=1.50,
    ),
    "gemini-3.1-pro-preview": ModelProfile(
        model_id="gemini-3.1-pro-preview",
        family="gemini",
        context_window=1_048_576,
        max_output_tokens=32_768,
        default_compact_at=240_000,
        max_effort="high",
        forbids_thinking_budget=True,
        ref_input_per_mtok=1.50,
        ref_output_per_mtok=7.50,
    ),
    "gpt-oss-120b": ModelProfile(
        model_id="gpt-oss-120b",
        family="openai",
        context_window=131_072,
        max_output_tokens=32_000,
        default_compact_at=90_000,
        max_effort="high",
        ref_input_per_mtok=0.45,
        ref_output_per_mtok=1.80,
    ),
    "glm-5.2": ModelProfile(
        model_id="glm-5.2",
        family="openai",
        context_window=131_072,
        max_output_tokens=16_384,
        default_compact_at=95_000,
        max_effort="max",
        ref_input_per_mtok=0.60,
        ref_output_per_mtok=2.40,
    ),
    "gemma-4-26b": ModelProfile(
        model_id="gemma-4-26b",
        family="openai",
        context_window=131_072,
        max_output_tokens=16_384,
        default_compact_at=90_000,
        max_effort="high",
        supports_reasoning_effort=False,
        ref_input_per_mtok=0.20,
        ref_output_per_mtok=0.80,
    ),
    "llama-4-maverick": ModelProfile(
        model_id="llama-4-maverick",
        family="openai",
        context_window=131_072,
        max_output_tokens=16_384,
        default_compact_at=90_000,
        max_effort="high",
        supports_reasoning_effort=False,
        ref_input_per_mtok=0.25,
        ref_output_per_mtok=0.90,
    ),
}

# Budget profiles control effort routing per harness phase.
BUDGET_PROFILES: dict[str, dict[str, str]] = {
    "low_cost": {
        "recon": "low",
        "plan": "medium",
        "solve": "medium",
        "verify": "high",
        "repair": "high",
        "summarize": "low",
    },
    "balanced": {
        "recon": "medium",
        "plan": "high",
        "solve": "high",
        "verify": "max",
        "repair": "max",
        "summarize": "low",
    },
    "max_accuracy": {
        "recon": "high",
        "plan": "max",
        "solve": "max",
        "verify": "max",
        "repair": "max",
        "summarize": "medium",
    },
}

_EFFORT_ORDER = ("low", "medium", "high", "max")


def resolve_profile(model_name: str) -> ModelProfile:
  """Resolves a `ModelProfile` from `MODEL_NAME` with sensible family fallbacks."""
  raw = (model_name or "").strip()
  bare = raw.split("/", 1)[-1]
  if bare in GOOGLE_CLOUD_PROFILES:
    return GOOGLE_CLOUD_PROFILES[bare]
  low = bare.lower()
  if "claude" in low:
    return dataclasses.replace(GOOGLE_CLOUD_PROFILES["claude-opus-5-5"], model_id=bare)
  if "gemini" in low:
    return dataclasses.replace(GOOGLE_CLOUD_PROFILES["gemini-4-argon"], model_id=bare)
  if "gpt-6" in low:
    return ModelProfile(
        model_id=bare,
        family="openai",
        context_window=200_000,
        max_output_tokens=32_000,
        default_compact_at=140_000,
        max_effort="max",
        supports_responses_api=True,
    )
  if "glm" in low or "deepseek-v4" in low:
    return dataclasses.replace(GOOGLE_CLOUD_PROFILES["glm-5.2"], model_id=bare)
  return ModelProfile(
      model_id=bare or "unknown",
      family="openai",
      context_window=131_072,
      max_output_tokens=16_384,
      default_compact_at=90_000,
      max_effort="high",
  )


def clamp_effort(requested: str, profile: ModelProfile) -> str | None:
  """Clamps `requested` reasoning effort to what `profile` accepts."""
  if not profile.supports_reasoning_effort:
    return None
  req = requested.lower()
  if req not in _EFFORT_ORDER:
    req = profile.max_effort
  max_idx = _EFFORT_ORDER.index(profile.max_effort)
  req_idx = min(_EFFORT_ORDER.index(req), max_idx)
  return _EFFORT_ORDER[req_idx]


def phase_effort(
    phase: str,
    profile: ModelProfile,
    budget_mode: str = "balanced",
    override: str = "",
) -> str | None:
  """Selects reasoning effort for `phase` under `budget_mode` and model cap."""
  if override:
    return clamp_effort(override, profile)
  table = BUDGET_PROFILES.get(budget_mode, BUDGET_PROFILES["balanced"])
  requested = table.get(phase, profile.max_effort)
  return clamp_effort(requested, profile)


def apply_cache_breakpoints(
    messages: list[dict[str, Any]], profile: ModelProfile
) -> list[dict[str, Any]]:
  """Adds ephemeral cache breakpoints on the system prompt and newest message for Claude."""
  if not profile.needs_explicit_cache_markers or not messages:
    return messages
  out = list(messages)
  for idx in {0, len(out) - 1}:
    msg = out[idx]
    content = msg.get("content")
    if isinstance(content, str) and content:
      out[idx] = {
          **msg,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    elif isinstance(content, list) and content:
      parts = [dict(p) if isinstance(p, dict) else p for p in content]
      if isinstance(parts[-1], dict) and "cache_control" not in parts[-1]:
        parts[-1]["cache_control"] = {"type": "ephemeral"}
      out[idx] = {**msg, "content": parts}
    else:
      out[idx] = {**msg, "cache_control": {"type": "ephemeral"}}
  return out


def estimate_cost_usd(
    profile: ModelProfile,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
) -> float:
  """Computes reference USD cost using `profile` weights (with 90% cache discount)."""
  cached = min(max(cache_read_tokens, 0), max(input_tokens, 0))
  uncached = max(0, input_tokens - cached)
  return (
      uncached * profile.ref_input_per_mtok / 1_000_000.0
      + cached * (0.10 * profile.ref_input_per_mtok) / 1_000_000.0
      + max(0, output_tokens) * profile.ref_output_per_mtok / 1_000_000.0
  )
