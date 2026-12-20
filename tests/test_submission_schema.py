# Copyright 2026 Xiao Huang (Department of Chemistry, Duke University)
# Licensed under the Apache License, Version 2.0

"""Tests for official google-research/ple submission schema and file invariants."""

from __future__ import annotations

import pathlib
import py_compile
import re
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
STARTER_ROOT = pathlib.Path("/tmp/kaggle_data_pele/starter")

OFFICIAL_GOOGLE_CLOUD_MODELS = {
    "google-cloud/gemini-4-argon",
    "google-cloud/gemini-4-carbon",
    "google-cloud/gemini-4-neon",
    "google-cloud/gemini-4-hydrogen",
    "google-cloud/gemini-3.8-flash",
    "google-cloud/gemini-3.1-pro-preview",
    "google-cloud/claude-opus-5-5",
    "google-cloud/gpt-oss-120b",
    "google-cloud/glm-5.2",
    "google-cloud/gemma-4-26b",
    "google-cloud/llama-4-maverick",
}


def test_submission_yaml_schema() -> None:
  spec_path = REPO_ROOT / "submission.yaml"
  assert spec_path.is_file()
  raw = spec_path.read_text(encoding="utf-8")
  data = yaml.safe_load(raw)
  assert isinstance(data, dict)
  assert re.fullmatch(r"[a-z0-9][a-z0-9-]{1,38}", data["name"])
  assert data["model_api"] in OFFICIAL_GOOGLE_CLOUD_MODELS
  assert "{src}/serve.py" in data["serve"]
  for k, v in (data.get("env") or {}).items():
    assert isinstance(v, str), f"env.{k} must be a quoted string"

  if (STARTER_ROOT / "kit" / "spec.py").is_file():
    sys.path.insert(0, str(STARTER_ROOT))
    from kit import spec as kit_spec  # type: ignore

    problems = kit_spec.validate(data)
    assert problems == [], f"kit spec.validate reported problems: {problems}"
    parsed = kit_spec.load(REPO_ROOT)
    assert parsed.name == data["name"]
    assert kit_spec.local_only(parsed.model) == ""


def test_required_files_and_lf_endings() -> None:
  for name in (
      "LICENSE",
      "README.md",
      "submission.yaml",
      "requirements.txt",
      "taskbridge.py",
      "models_config.py",
      "pe_verify.py",
      "pe_solvers.py",
      "harness.py",
      "serve.py",
  ):
    path = REPO_ROOT / name
    assert path.is_file(), f"missing required file: {name}"
    raw = path.read_bytes()
    assert b"\r\n" not in raw, f"CRLF line ending found in {name}"
    if name.endswith(".py"):
      py_compile.compile(str(path), doraise=True)


def test_license_is_apache_2() -> None:
  text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
  assert "Apache License" in text
  assert "Version 2.0, January 2004" in text


def test_no_leaked_secrets() -> None:
  key_re = re.compile(
      rb"(?<![A-Za-z0-9])(?:sk-(?:ant-|proj-)?|AIza|gh[pousr]_|hf_|xox[baprs]-)"
      rb"(?=[A-Za-z0-9_-]{20,})(?=.*[A-Z])(?=.*[a-z])(?=.*[0-9])[A-Za-z0-9_-]{20,}"
  )
  for path in REPO_ROOT.rglob("*"):
    if path.is_dir() or ".git" in path.parts or "__pycache__" in path.parts:
      continue
    if path.suffix in (".png", ".jpg", ".pyc"):
      continue
    data = path.read_bytes()
    assert not key_re.search(data), f"potential secret key token in {path}"
    assert b"-----BEGIN " + b"RSA PRIVATE KEY-----" not in data, f"private key header in {path}"
    assert b"-----BEGIN " + b"PRIVATE KEY-----" not in data, f"private key header in {path}"
