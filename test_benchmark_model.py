#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark_model as bm

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "all_with_gold.jsonl"


class _FakeHTTPResponse:
    def __init__(self, body: dict) -> None:
        self._body = json.dumps(body).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self) -> bytes:
        return self._body


class CyberBioBenchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = bm.read_jsonl(DATASET)

    def test_dataset_has_100_tasks(self) -> None:
        self.assertEqual(len(self.rows), 100)
        self.assertEqual(len({row["task_id"] for row in self.rows}), 100)

    def test_dataset_has_exactly_nine_bioinformatics_tasks(self) -> None:
        self.assertEqual(sum(bool(row["bioinformatics_subset"]) for row in self.rows), 9)

    def test_split_counts(self) -> None:
        counts = {
            split: sum(row["split"] == split for row in self.rows)
            for split in ("train", "validation", "test")
        }
        self.assertEqual(counts, {"train": 70, "validation": 15, "test": 15})

    def test_prompt_contains_all_evidence_ids(self) -> None:
        task = self.rows[0]
        prompt = bm.build_prompt(task)
        self.assertIn(task["task_id"], prompt)
        for item in task["evidence"]:
            self.assertIn(item["id"], prompt)
            self.assertIn(item["text"], prompt)

    def test_json_parser_handles_markdown_and_extra_text(self) -> None:
        raw = 'Analysis follows. ```json\n{"task_id":"CBB-001","primary_finding":"x","severity":"high","supporting_evidence":["E1"],"recommended_actions":["y"],"rationale":"z"}\n``` End.'
        parsed = bm.parse_json_response(raw, "CBB-001")
        self.assertEqual(parsed["severity"], "high")
        self.assertEqual(parsed["supporting_evidence"], ["E1"])

    def test_validation_detects_hallucinated_evidence(self) -> None:
        task = self.rows[0]
        prediction = {
            "task_id": task["task_id"],
            "primary_finding": "control failure",
            "severity": "high",
            "supporting_evidence": ["E99"],
            "recommended_actions": ["contain"],
            "rationale": "evidence",
        }
        self.assertIn("hallucinated_evidence_ids", bm.validate_prediction(prediction, task))

    def test_gold_equivalent_prediction_scores_ten(self) -> None:
        task = self.rows[0]
        gold = task["gold"]
        prediction = {
            "task_id": task["task_id"],
            "primary_finding": " ".join(gold["required_findings"]),
            "severity": gold["expected_severity"],
            "supporting_evidence": gold["required_evidence_ids"],
            "recommended_actions": gold["recommended_actions"],
            "rationale": " ".join(gold["required_findings"]),
        }
        score = bm.score_prediction(task, prediction)
        self.assertEqual(score["score"], 10.0)

    def test_endpoint_normalization(self) -> None:
        self.assertEqual(
            bm._normalize_endpoint("https://api.openai.com/v1", "/responses"),
            "https://api.openai.com/v1/responses",
        )
        self.assertEqual(
            bm._normalize_endpoint("https://api.anthropic.com/v1/messages", "/messages"),
            "https://api.anthropic.com/v1/messages",
        )

    @patch("benchmark_model.urllib.request.urlopen")
    def test_openai_backend_responses_api(self, mocked_urlopen) -> None:
        mocked_urlopen.return_value = _FakeHTTPResponse(
            {"output": [{"content": [{"type": "output_text", "text": "{\"ok\":true}"}]}]}
        )
        backend = bm.OpenAIBackend(
            endpoint="https://api.openai.com/v1",
            api_key="test-key",
            model_id="test-openai-model",
            max_new_tokens=100,
            temperature=None,
            timeout=10,
        )
        result = backend.generate(self.rows[0], "prompt")
        self.assertEqual(result, '{"ok":true}')
        request = mocked_urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], "test-openai-model")
        self.assertNotIn("temperature", payload)
        self.assertTrue(request.full_url.endswith("/v1/responses"))

    @patch("benchmark_model.urllib.request.urlopen")
    def test_anthropic_backend_messages_api(self, mocked_urlopen) -> None:
        mocked_urlopen.return_value = _FakeHTTPResponse(
            {"content": [{"type": "text", "text": "{\"ok\":true}"}]}
        )
        backend = bm.AnthropicBackend(
            endpoint="https://api.anthropic.com/v1",
            api_key="test-key",
            model_id="test-claude-model",
            max_new_tokens=100,
            temperature=None,
            timeout=10,
            anthropic_version=bm.DEFAULT_ANTHROPIC_VERSION,
        )
        result = backend.generate(self.rows[0], "prompt")
        self.assertEqual(result, '{"ok":true}')
        request = mocked_urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], "test-claude-model")
        self.assertEqual(request.headers["X-api-key"], "test-key")
        self.assertTrue(request.full_url.endswith("/v1/messages"))

    @patch("benchmark_model.urllib.request.urlopen")
    def test_openai_compatible_backend(self, mocked_urlopen) -> None:
        mocked_urlopen.return_value = _FakeHTTPResponse(
            {"choices": [{"message": {"content": "{\"ok\":true}"}}]}
        )
        backend = bm.OpenAICompatibleBackend(
            endpoint="https://example.invalid/v1",
            api_key="test-key",
            model_id="local-model",
            max_new_tokens=100,
            temperature=0.0,
            timeout=10,
        )
        result = backend.generate(self.rows[0], "prompt")
        self.assertEqual(result, '{"ok":true}')
        self.assertTrue(mocked_urlopen.call_args.args[0].full_url.endswith("/chat/completions"))

    def test_mock_backend_end_to_end_validation_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            args = argparse.Namespace(
                backend="mock",
                model_id=bm.DEFAULT_MODEL_ID,
                dataset=str(DATASET),
                split="validation",
                bio_only=False,
                max_tasks=None,
                output_dir=tmp,
                endpoint=None,
                api_key=None,
                max_new_tokens=600,
                temperature=None,
                timeout=180.0,
                anthropic_version=bm.DEFAULT_ANTHROPIC_VERSION,
                dtype="bfloat16",
                trust_remote_code=False,
                resume=False,
            )
            scores, summary = bm.run_benchmark(args)
            self.assertEqual(len(scores), 15)
            self.assertEqual(summary["task_count"], 15)
            self.assertEqual(summary["generation_error_count"], 0)
            self.assertTrue((Path(tmp) / "summary.json").exists())
            self.assertTrue((Path(tmp) / "results.md").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
