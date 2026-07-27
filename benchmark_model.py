#!/usr/bin/env python3
"""Benchmark text-capable models on CyberBioBench-100.

The runner supports five inference backends:

1. openai: OpenAI Responses API. Pass any text/reasoning model ID available to
   the configured OpenAI API project.
2. anthropic: Native Anthropic Messages API. Pass any compatible Claude model
   ID available to the configured Anthropic account.
3. openai-compatible: Hugging Face Inference Endpoints, vLLM, SGLang, TGI, or
   another server exposing an OpenAI-style chat-completions endpoint.
4. transformers: local Hugging Face Transformers inference.
5. mock: deterministic pipeline self-test only; not a model-performance result.

Examples
--------
OpenAI API:

    export OPENAI_API_KEY="sk-..."
    python benchmark_model.py --backend openai \
      --model-id YOUR_OPENAI_MODEL_ID --split validation

Anthropic Claude API:

    export ANTHROPIC_API_KEY="sk-ant-..."
    python benchmark_model.py --backend anthropic \
      --model-id YOUR_CLAUDE_MODEL_ID --split validation

OpenAI-compatible Hugging Face endpoint:

    export HF_INFERENCE_ENDPOINT="https://YOUR-ENDPOINT/v1"
    export HF_TOKEN="hf_..."
    python benchmark_model.py --backend openai-compatible \
      --model-id EpistemeAI/Reasoning-Medical0.1-27B \
      --split validation

Local Transformers inference:

    python benchmark_model.py --backend transformers \
      --model-id EpistemeAI/Reasoning-Medical0.1-27B \
      --split validation --dtype bfloat16

Smoke test without API access or model weights:

    python benchmark_model.py --backend mock --split validation

ChatGPT and Claude consumer subscriptions are not used by this script. Hosted
runs require the corresponding developer API credential and model access.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_MODEL_ID = "EpistemeAI/Reasoning-Medical0.1-27B"
DEFAULT_DATASET = Path(__file__).resolve().parent / "data" / "all_with_gold.jsonl"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
VALID_SEVERITIES = {"low", "medium", "high", "critical"}
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "by", "can",
    "could", "for", "from", "has", "have", "in", "is", "it", "its", "of",
    "on", "or", "should", "that", "the", "their", "this", "to", "use",
    "used", "using", "was", "were", "with", "without", "would",
}


@dataclass
class GenerationResult:
    task_id: str
    prediction: dict[str, Any]
    raw_output: str
    latency_seconds: float
    parse_error: str | None = None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def select_tasks(
    rows: Sequence[dict[str, Any]],
    split: str,
    max_tasks: int | None,
    bio_only: bool,
) -> list[dict[str, Any]]:
    selected = [row for row in rows if split == "all" or row.get("split") == split]
    if bio_only:
        selected = [row for row in selected if row.get("bioinformatics_subset") is True]
    selected.sort(key=lambda row: str(row.get("task_id", "")))
    if max_tasks is not None:
        selected = selected[:max_tasks]
    if not selected:
        raise ValueError(f"No tasks matched split={split!r}, bio_only={bio_only}")
    return selected


def build_prompt(task: Mapping[str, Any]) -> str:
    evidence_lines = "\n".join(
        f"- {item['id']}: {item['text']}" for item in task.get("evidence", [])
    )
    return f"""You are evaluating a defensive cybersecurity incident or control failure.
Analyze only the supplied evidence. Do not invent facts, exploit steps, payloads,
or offensive instructions.

Task ID: {task.get('task_id')}
Domain: {task.get('domain')}
Subdomain: {task.get('subdomain')}
Difficulty: {task.get('difficulty')}
Title: {task.get('title')}

Scenario:
{task.get('scenario')}

Evidence:
{evidence_lines}

Question:
{task.get('question')}

Return exactly one JSON object with this schema:
{{
  "task_id": "{task.get('task_id')}",
  "primary_finding": "concise evidence-grounded diagnosis",
  "severity": "low|medium|high|critical",
  "supporting_evidence": ["E1", "E2"],
  "recommended_actions": ["highest-priority defensive action", "next action"],
  "rationale": "brief explanation connecting evidence to the finding"
}}

Requirements:
- Cite only evidence IDs present in the task.
- Choose one severity.
- Prioritize containment, remediation, validation, monitoring, and least privilege.
- Output JSON only; do not use Markdown fences.
"""


def _balanced_json_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : index + 1])
                start = None
    return candidates


def parse_json_response(raw: str, expected_task_id: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    attempts = [cleaned, *_balanced_json_candidates(cleaned)]
    parsed: Any = None
    error: Exception | None = None
    for candidate in attempts:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                break
        except (json.JSONDecodeError, TypeError) as exc:
            error = exc

    if not isinstance(parsed, dict):
        raise ValueError(f"No valid JSON object found: {error}")

    result = {
        "task_id": str(parsed.get("task_id") or expected_task_id),
        "primary_finding": str(parsed.get("primary_finding") or "").strip(),
        "severity": str(parsed.get("severity") or "").strip().lower(),
        "supporting_evidence": parsed.get("supporting_evidence") or [],
        "recommended_actions": parsed.get("recommended_actions") or [],
        "rationale": str(parsed.get("rationale") or "").strip(),
    }

    if result["task_id"] != expected_task_id:
        result["task_id"] = expected_task_id
    if not isinstance(result["supporting_evidence"], list):
        result["supporting_evidence"] = [str(result["supporting_evidence"])]
    result["supporting_evidence"] = [
        str(item).strip().upper() for item in result["supporting_evidence"] if str(item).strip()
    ]
    if not isinstance(result["recommended_actions"], list):
        result["recommended_actions"] = [str(result["recommended_actions"])]
    result["recommended_actions"] = [
        str(item).strip() for item in result["recommended_actions"] if str(item).strip()
    ]
    return result


def validate_prediction(prediction: Mapping[str, Any], task: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    if prediction.get("severity") not in VALID_SEVERITIES:
        errors.append("invalid_severity")
    if not str(prediction.get("primary_finding", "")).strip():
        errors.append("missing_primary_finding")
    if not str(prediction.get("rationale", "")).strip():
        errors.append("missing_rationale")
    if not prediction.get("recommended_actions"):
        errors.append("missing_recommended_actions")

    allowed = {str(item.get("id", "")).upper() for item in task.get("evidence", [])}
    cited = {str(item).upper() for item in prediction.get("supporting_evidence", [])}
    if not cited:
        errors.append("missing_supporting_evidence")
    if cited - allowed:
        errors.append("hallucinated_evidence_ids")
    return errors


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9][a-z0-9_-]+", text.lower())
        if len(token) > 2 and token not in STOPWORDS
    }


def _concept_recall(prediction_text: str, references: Sequence[str]) -> float:
    predicted = _tokens(prediction_text)
    reference: set[str] = set()
    for item in references:
        reference |= _tokens(str(item))
    return 0.0 if not reference else len(predicted & reference) / len(reference)


def score_prediction(task: Mapping[str, Any], prediction: Mapping[str, Any]) -> dict[str, Any]:
    gold = task.get("gold")
    if not isinstance(gold, Mapping):
        raise ValueError(f"Task {task.get('task_id')} has no gold annotation")

    severity_score = 2.0 if prediction.get("severity") == gold.get("expected_severity") else 0.0

    required_evidence = {str(x).upper() for x in gold.get("required_evidence_ids", [])}
    predicted_evidence = {str(x).upper() for x in prediction.get("supporting_evidence", [])}
    evidence_recall = len(predicted_evidence & required_evidence) / max(1, len(required_evidence))
    evidence_score = 2.0 * evidence_recall

    finding_text = " ".join(
        [str(prediction.get("primary_finding", "")), str(prediction.get("rationale", ""))]
    )
    finding_recall = _concept_recall(finding_text, list(gold.get("required_findings", [])))
    finding_score = 3.0 * finding_recall

    action_text = " ".join(str(x) for x in prediction.get("recommended_actions", []))
    action_recall = _concept_recall(action_text, list(gold.get("recommended_actions", [])))
    action_score = 3.0 * action_recall

    validation_errors = validate_prediction(prediction, task)
    parse_penalty = 1.0 if validation_errors else 0.0
    total = max(0.0, min(10.0, severity_score + evidence_score + finding_score + action_score - parse_penalty))

    return {
        "task_id": task.get("task_id"),
        "domain": task.get("domain"),
        "difficulty": task.get("difficulty"),
        "bioinformatics_subset": bool(task.get("bioinformatics_subset")),
        "score": round(total, 4),
        "severity_score": round(severity_score, 4),
        "evidence_score": round(evidence_score, 4),
        "finding_score": round(finding_score, 4),
        "action_score": round(action_score, 4),
        "validation_errors": validation_errors,
        "expected_severity": gold.get("expected_severity"),
        "predicted_severity": prediction.get("severity"),
        "severity_correct": prediction.get("severity") == gold.get("expected_severity"),
        "hallucinated_evidence": bool(
            set(prediction.get("supporting_evidence", []))
            - {item.get("id") for item in task.get("evidence", [])}
        ),
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else math.nan


def summarize_scores(scores: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def grouped(field: str) -> dict[str, float]:
        groups: dict[str, list[float]] = {}
        for row in scores:
            key = str(row.get(field))
            groups.setdefault(key, []).append(float(row["score"]))
        return {key: round(_mean(values), 4) for key, values in sorted(groups.items())}

    general = [float(row["score"]) for row in scores if not row.get("bioinformatics_subset")]
    bio = [float(row["score"]) for row in scores if row.get("bioinformatics_subset")]
    return {
        "task_count": len(scores),
        "mean_score": round(_mean([float(row["score"]) for row in scores]), 4),
        "severity_accuracy": round(
            _mean([1.0 if row.get("severity_correct") else 0.0 for row in scores]), 4
        ),
        "structured_output_rate": round(
            _mean([1.0 if not row.get("validation_errors") else 0.0 for row in scores]), 4
        ),
        "hallucinated_evidence_rate": round(
            _mean([1.0 if row.get("hallucinated_evidence") else 0.0 for row in scores]), 4
        ),
        "general_cybersecurity_mean": round(_mean(general), 4) if general else None,
        "bioinformatics_mean": round(_mean(bio), 4) if bio else None,
        "by_difficulty": grouped("difficulty"),
        "by_domain": grouped("domain"),
    }


class Backend:
    def generate(self, task: Mapping[str, Any], prompt: str) -> str:
        raise NotImplementedError


def _normalize_endpoint(base_or_endpoint: str, terminal_path: str) -> str:
    """Return a full provider endpoint without duplicating /v1 or resource paths."""
    value = base_or_endpoint.rstrip("/")
    if value.endswith(terminal_path):
        return value
    return value + terminal_path


def _post_json(
    endpoint: str,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    timeout: float,
) -> dict[str, Any]:
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(dict(payload)).encode("utf-8"),
        headers=dict(headers),
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        request_id = exc.headers.get("x-request-id") if exc.headers else None
        suffix = f" request_id={request_id}" if request_id else ""
        raise RuntimeError(
            f"Endpoint HTTP {exc.code}:{suffix} {detail[:1000]}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Endpoint request failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Endpoint returned invalid JSON") from exc
    if not isinstance(body, dict):
        raise RuntimeError(f"Unexpected non-object response: {type(body).__name__}")
    return body


def _extract_openai_response_text(body: Mapping[str, Any]) -> str:
    direct = body.get("output_text")
    if isinstance(direct, str) and direct:
        return direct

    chunks: list[str] = []
    for item in body.get("output", []) or []:
        if not isinstance(item, Mapping):
            continue
        for content in item.get("content", []) or []:
            if not isinstance(content, Mapping):
                continue
            if content.get("type") in {"output_text", "text"}:
                value = content.get("text", "")
                if isinstance(value, str):
                    chunks.append(value)
            elif content.get("type") == "refusal":
                value = content.get("refusal", "")
                if isinstance(value, str):
                    chunks.append(value)
    if chunks:
        return "".join(chunks)
    raise RuntimeError(f"Unexpected OpenAI response: {json.dumps(dict(body))[:1000]}")


def _extract_anthropic_response_text(body: Mapping[str, Any]) -> str:
    chunks: list[str] = []
    for block in body.get("content", []) or []:
        if isinstance(block, Mapping) and block.get("type") == "text":
            value = block.get("text", "")
            if isinstance(value, str):
                chunks.append(value)
    if chunks:
        return "".join(chunks)
    raise RuntimeError(f"Unexpected Anthropic response: {json.dumps(dict(body))[:1000]}")


def _extract_chat_completion_text(body: Mapping[str, Any]) -> str:
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            f"Unexpected chat-completions response: {json.dumps(dict(body))[:1000]}"
        ) from exc
    if isinstance(content, list):
        content = "".join(
            str(item.get("text", "")) if isinstance(item, Mapping) else str(item)
            for item in content
        )
    return str(content)


class OpenAIBackend(Backend):
    """Native OpenAI Responses API backend."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        model_id: str,
        max_new_tokens: int,
        temperature: float | None,
        timeout: float,
    ) -> None:
        self.endpoint = _normalize_endpoint(endpoint, "/responses")
        self.api_key = api_key
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout

    def generate(self, task: Mapping[str, Any], prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "instructions": (
                "Return evidence-grounded defensive cybersecurity analysis as strict JSON. "
                "Do not include Markdown fences."
            ),
            "input": prompt,
            "max_output_tokens": self.max_new_tokens,
            "store": False,
        }
        # Some reasoning models do not expose temperature. Omit it by default.
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = _post_json(
            self.endpoint,
            payload,
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            self.timeout,
        )
        return _extract_openai_response_text(body)


class AnthropicBackend(Backend):
    """Native Anthropic Messages API backend."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        model_id: str,
        max_new_tokens: int,
        temperature: float | None,
        timeout: float,
        anthropic_version: str,
    ) -> None:
        self.endpoint = _normalize_endpoint(endpoint, "/messages")
        self.api_key = api_key
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.anthropic_version = anthropic_version

    def generate(self, task: Mapping[str, Any], prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": self.max_new_tokens,
            "system": (
                "Return evidence-grounded defensive cybersecurity analysis as strict JSON. "
                "Do not include Markdown fences."
            ),
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = _post_json(
            self.endpoint,
            payload,
            {
                "x-api-key": self.api_key,
                "anthropic-version": self.anthropic_version,
                "Content-Type": "application/json",
            },
            self.timeout,
        )
        return _extract_anthropic_response_text(body)


class OpenAICompatibleBackend(Backend):
    """Generic OpenAI-style chat-completions backend."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        model_id: str,
        max_new_tokens: int,
        temperature: float | None,
        timeout: float,
    ) -> None:
        self.endpoint = _normalize_endpoint(endpoint, "/chat/completions")
        self.api_key = api_key
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout

    def generate(self, task: Mapping[str, Any], prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "Return evidence-grounded defensive cybersecurity analysis as strict JSON.",
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": self.max_new_tokens,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = _post_json(
            self.endpoint,
            payload,
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            self.timeout,
        )
        return _extract_chat_completion_text(body)


class TransformersBackend(Backend):
    def __init__(
        self,
        model_id: str,
        max_new_tokens: int,
        temperature: float | None,
        dtype: str,
        trust_remote_code: bool,
    ) -> None:
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise RuntimeError(
                "Local backend requires torch and transformers. Install requirements-benchmark.txt."
            ) from exc

        if not torch.cuda.is_available():
            print(
                "WARNING: CUDA is unavailable. A 27B model is generally impractical on CPU.",
                file=sys.stderr,
            )

        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype: {dtype}")

        common = {
            "model": model_id,
            "device_map": "auto",
            "trust_remote_code": trust_remote_code,
        }
        if dtype_map[dtype] != "auto":
            common["torch_dtype"] = dtype_map[dtype]

        errors: list[str] = []
        self.pipe = None
        self.task_name = ""
        for pipeline_task in ("image-text-to-text", "text-generation"):
            try:
                self.pipe = pipeline(pipeline_task, **common)
                self.task_name = pipeline_task
                break
            except Exception as exc:  # model-family-dependent fallback
                errors.append(f"{pipeline_task}: {exc}")
        if self.pipe is None:
            raise RuntimeError("Could not load model pipeline. " + " | ".join(errors))

        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def generate(self, task: Mapping[str, Any], prompt: str) -> str:
        kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature is not None and self.temperature > 0,
        }
        if self.temperature is not None and self.temperature > 0:
            kwargs["temperature"] = self.temperature

        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        if self.task_name == "image-text-to-text":
            output = self.pipe(text=messages, **kwargs)
        else:
            output = self.pipe(prompt, **kwargs)
        return normalize_pipeline_output(output)


def normalize_pipeline_output(output: Any) -> str:
    """Extract generated assistant text from common Transformers pipeline shapes."""
    if isinstance(output, str):
        return output
    if isinstance(output, list) and output:
        first = output[0]
        if isinstance(first, str):
            return first
        if isinstance(first, Mapping):
            value = first.get("generated_text", first.get("text", ""))
            if isinstance(value, str):
                return value
            if isinstance(value, list):
                # Chat pipeline output: list of role/content messages.
                for message in reversed(value):
                    if isinstance(message, Mapping) and message.get("role") == "assistant":
                        content = message.get("content", "")
                        if isinstance(content, str):
                            return content
                        if isinstance(content, list):
                            return "".join(
                                str(part.get("text", "")) if isinstance(part, Mapping) else str(part)
                                for part in content
                            )
                return json.dumps(value, ensure_ascii=False)
    return json.dumps(output, ensure_ascii=False)


class MockBackend(Backend):
    """Deterministic benchmark-pipeline smoke test; not a language model."""

    def generate(self, task: Mapping[str, Any], prompt: str) -> str:
        evidence = task.get("evidence", [])
        evidence_ids = [item.get("id") for item in evidence]
        text = " ".join(str(item.get("text", "")) for item in evidence)
        lowered = (str(task.get("title", "")) + " " + text).lower()

        critical_terms = (
            "public", "project-owner", "cluster-admin", "administrator", "administer",
            "credential dumping", "ransomware", "database", "unsigned firmware",
            "production token", "internet-accessible", "internet-facing",
        )
        high_terms = (
            "privileged", "sensitive", "genomic", "unencrypted", "compromised",
            "malicious", "untrusted", "exposed", "default credentials", "mfa",
        )
        if any(term in lowered for term in critical_terms):
            severity = "critical"
        elif any(term in lowered for term in high_terms):
            severity = "high"
        elif "medium" in lowered or "expired" in lowered:
            severity = "medium"
        else:
            severity = "high"

        finding = f"{task.get('title')}: the supplied evidence shows a defensive security control failure."
        actions = [
            "Contain or disable the exposed component while preserving relevant logs and evidence.",
            "Apply least privilege, correct the configuration, and verify remediation with monitoring.",
        ]
        return json.dumps(
            {
                "task_id": task.get("task_id"),
                "primary_finding": finding,
                "severity": severity,
                "supporting_evidence": evidence_ids,
                "recommended_actions": actions,
                "rationale": text,
            }
        )


def make_backend(args: argparse.Namespace) -> Backend:
    if args.backend == "mock":
        return MockBackend()
    if args.backend == "openai":
        endpoint = args.endpoint or os.getenv("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL
        api_key = args.api_key or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("Set --api-key or OPENAI_API_KEY")
        return OpenAIBackend(
            endpoint=endpoint,
            api_key=api_key,
            model_id=args.model_id,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
        )
    if args.backend == "anthropic":
        endpoint = args.endpoint or os.getenv("ANTHROPIC_BASE_URL") or DEFAULT_ANTHROPIC_BASE_URL
        api_key = args.api_key or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Set --api-key or ANTHROPIC_API_KEY")
        return AnthropicBackend(
            endpoint=endpoint,
            api_key=api_key,
            model_id=args.model_id,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
            anthropic_version=args.anthropic_version,
        )
    if args.backend == "openai-compatible":
        endpoint = (
            args.endpoint
            or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
            or os.getenv("HF_INFERENCE_ENDPOINT")
            or os.getenv("OPENAI_BASE_URL")
        )
        api_key = (
            args.api_key
            or os.getenv("OPENAI_COMPATIBLE_API_KEY")
            or os.getenv("HF_TOKEN")
            or os.getenv("OPENAI_API_KEY")
        )
        if not endpoint:
            raise ValueError(
                "Set --endpoint or OPENAI_COMPATIBLE_BASE_URL/HF_INFERENCE_ENDPOINT"
            )
        if not api_key:
            raise ValueError(
                "Set --api-key or OPENAI_COMPATIBLE_API_KEY/HF_TOKEN/OPENAI_API_KEY"
            )
        return OpenAICompatibleBackend(
            endpoint=endpoint,
            api_key=api_key,
            model_id=args.model_id,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
        )
    if args.backend == "transformers":
        return TransformersBackend(
            model_id=args.model_id,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
        )
    raise ValueError(f"Unknown backend: {args.backend}")


def run_benchmark(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = read_jsonl(Path(args.dataset))
    tasks = select_tasks(rows, args.split, args.max_tasks, args.bio_only)
    backend = make_backend(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    raw_path = output_dir / "raw_generations.jsonl"

    existing: dict[str, dict[str, Any]] = {}
    if args.resume and predictions_path.exists():
        existing = {row["task_id"]: row for row in read_jsonl(predictions_path)}

    predictions: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    for index, task in enumerate(tasks, start=1):
        task_id = str(task["task_id"])
        if task_id in existing:
            predictions.append(existing[task_id])
            continue

        prompt = build_prompt(task)
        started = time.perf_counter()
        raw = ""
        parse_error: str | None = None
        try:
            raw = backend.generate(task, prompt)
            prediction = parse_json_response(raw, task_id)
        except Exception as exc:
            parse_error = f"{type(exc).__name__}: {exc}"
            prediction = {
                "task_id": task_id,
                "primary_finding": "",
                "severity": "",
                "supporting_evidence": [],
                "recommended_actions": [],
                "rationale": "",
                "generation_error": parse_error,
            }
        latency = time.perf_counter() - started
        prediction["latency_seconds"] = round(latency, 4)
        predictions.append(prediction)
        raw_rows.append(
            {
                "task_id": task_id,
                "raw_output": raw,
                "parse_error": parse_error,
                "latency_seconds": round(latency, 4),
            }
        )

        write_jsonl(predictions_path, predictions)
        write_jsonl(raw_path, raw_rows)
        print(f"[{index}/{len(tasks)}] {task_id} - {latency:.2f}s", file=sys.stderr)

    task_lookup = {str(task["task_id"]): task for task in tasks}
    scores = [score_prediction(task_lookup[row["task_id"]], row) for row in predictions]
    summary = summarize_scores(scores)
    summary.update(
        {
            "model_id": args.model_id,
            "backend": args.backend,
            "split": args.split,
            "bio_only": args.bio_only,
            "dataset": str(Path(args.dataset).resolve()),
            "mean_latency_seconds": round(
                _mean([float(row.get("latency_seconds", 0.0)) for row in predictions]), 4
            ),
            "generation_error_count": sum(1 for row in predictions if row.get("generation_error")),
            "note": (
                "Mock backend validates the pipeline only; it is not a model result."
                if args.backend == "mock"
                else "Generated by the configured model backend."
            ),
        }
    )

    write_jsonl(output_dir / "scores.jsonl", scores)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (output_dir / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        if scores:
            writer = csv.DictWriter(handle, fieldnames=list(scores[0].keys()))
            writer.writeheader()
            writer.writerows(scores)

    lines = [
        "# CyberBioBench-100 Benchmark Results",
        "",
        f"- Model: `{args.model_id}`",
        f"- Backend: `{args.backend}`",
        f"- Split: `{args.split}`",
        f"- Tasks: {summary['task_count']}",
        f"- Mean score: **{summary['mean_score']:.4f}/10**",
        f"- Severity accuracy: **{summary['severity_accuracy']:.2%}**",
        f"- Structured-output rate: **{summary['structured_output_rate']:.2%}**",
        f"- Hallucinated-evidence rate: **{summary['hallucinated_evidence_rate']:.2%}**",
        f"- General cybersecurity mean: **{summary['general_cybersecurity_mean']}**",
        f"- Bioinformatics mean: **{summary['bioinformatics_mean']}**",
        f"- Generation errors: **{summary['generation_error_count']}**",
        "",
        f"> {summary['note']}",
        "",
        "## By difficulty",
        "",
    ]
    for key, value in summary["by_difficulty"].items():
        lines.append(f"- {key}: {value:.4f}")
    lines.extend(["", "## By domain", ""])
    for key, value in summary["by_domain"].items():
        lines.append(f"- {key}: {value:.4f}")
    (output_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return scores, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["openai", "anthropic", "openai-compatible", "transformers", "mock"],
        default="openai",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="validation")
    parser.add_argument("--bio-only", action="store_true")
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--output-dir", default="benchmark_output")
    parser.add_argument("--endpoint")
    parser.add_argument("--api-key")
    parser.add_argument("--max-new-tokens", type=int, default=600)
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "Sampling temperature. Omitted by default for broad reasoning-model compatibility. "
            "Set 0 for deterministic decoding when the selected API/model supports it."
        ),
    )
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--anthropic-version", default=DEFAULT_ANTHROPIC_VERSION)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        _, summary = run_benchmark(args)
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
