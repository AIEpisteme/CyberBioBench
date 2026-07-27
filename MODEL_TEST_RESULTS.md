# Multi-Provider Model Test Results

## Supported model providers

The benchmark runner now supports:

- Native OpenAI Responses API: `--backend openai`
- Native Anthropic Messages API: `--backend anthropic`
- Generic OpenAI-compatible chat-completions endpoints: `--backend openai-compatible`
- Local Hugging Face Transformers: `--backend transformers`
- Deterministic benchmark-pipeline self-test: `--backend mock`

A user supplies the exact text-capable model ID available to the relevant API
account through `--model-id`.

## What was executed

The updated benchmark harness was validated in the available runtime on
July 27, 2026. No OpenAI or Anthropic API credentials were available, so no
paid hosted-model inference was performed.

### Automated tests

- Tests executed: 12
- Tests passed: 12
- Tests failed: 0
- Dataset tasks validated: 100
- General cybersecurity tasks: 91
- Bioinformatics-security tasks: 9
- Dataset splits: 70 train / 15 validation / 15 test

Provider-specific tests validate:

- OpenAI Responses endpoint construction, request payload, and output parsing
- Anthropic Messages endpoint construction, headers, request payload, and text parsing
- Generic OpenAI-compatible chat-completions parsing
- Omission of `temperature` by default for broader reasoning-model compatibility
- Dataset integrity, prompt construction, strict JSON recovery, evidence validation,
  scoring correctness, and end-to-end benchmark execution

### End-to-end mock validation

The mock backend validates the pipeline only. It is not a result from OpenAI,
Claude, or `EpistemeAI/Reasoning-Medical0.1-27B`.

- Validation tasks: 15
- Mean score: 6.4466 / 10
- Severity accuracy: 66.67%
- Structured-output rate: 100.00%
- Hallucinated-evidence rate: 0.00%
- General cybersecurity mean: 6.4070 / 10
- Bioinformatics mean: 7.0000 / 10
- Generation errors: 0

## OpenAI example

```bash
export OPENAI_API_KEY="sk-..."

python benchmark_model.py \
  --backend openai \
  --model-id YOUR_OPENAI_MODEL_ID \
  --split validation \
  --output-dir results/openai-model
```

## Anthropic Claude example

```bash
export ANTHROPIC_API_KEY="sk-ant-..."

python benchmark_model.py \
  --backend anthropic \
  --model-id YOUR_CLAUDE_MODEL_ID \
  --split validation \
  --output-dir results/claude-model
```

## OpenAI-compatible endpoint example

```bash
export OPENAI_COMPATIBLE_BASE_URL="https://YOUR-ENDPOINT/v1"
export OPENAI_COMPATIBLE_API_KEY="YOUR_TOKEN"

python benchmark_model.py \
  --backend openai-compatible \
  --model-id YOUR_MODEL_ID \
  --split validation
```

Hugging Face environment aliases remain supported:

```bash
export HF_INFERENCE_ENDPOINT="https://YOUR-ENDPOINT/v1"
export HF_TOKEN="hf_..."
```

## Important limitation

ChatGPT and Claude consumer subscriptions are separate from developer API
access. The benchmark needs the corresponding API credential, billing access,
and permission to invoke the selected model ID.

## Generated outputs

Every benchmark run creates:

- `predictions.jsonl`
- `raw_generations.jsonl`
- `scores.jsonl`
- `scores.csv`
- `summary.json`
- `results.md`
