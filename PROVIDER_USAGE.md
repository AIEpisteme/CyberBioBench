# Provider Usage Guide

CyberBioBench-100 can benchmark any compatible **text-generating model ID**
available through the configured provider account.

## OpenAI

Set an OpenAI API key and pass the model ID available to your API project:

```bash
export OPENAI_API_KEY="sk-..."

python benchmark_model.py \
  --backend openai \
  --model-id YOUR_OPENAI_MODEL_ID \
  --split validation \
  --output-dir results/openai-model
```

The native OpenAI adapter uses the Responses API. You can override the base URL:

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

## Anthropic Claude

```bash
export ANTHROPIC_API_KEY="sk-ant-..."

python benchmark_model.py \
  --backend anthropic \
  --model-id YOUR_CLAUDE_MODEL_ID \
  --split validation \
  --output-dir results/claude-model
```

The native Claude adapter uses the Messages API. Optional overrides:

```bash
export ANTHROPIC_BASE_URL="https://api.anthropic.com/v1"
python benchmark_model.py --backend anthropic \
  --model-id YOUR_CLAUDE_MODEL_ID \
  --anthropic-version 2023-06-01
```

## OpenAI-compatible servers

Use this for Hugging Face Inference Endpoints, vLLM, SGLang, TGI gateways,
or another server exposing `/chat/completions`:

```bash
export OPENAI_COMPATIBLE_BASE_URL="https://YOUR-SERVER/v1"
export OPENAI_COMPATIBLE_API_KEY="YOUR_TOKEN"

python benchmark_model.py \
  --backend openai-compatible \
  --model-id YOUR_MODEL_ID \
  --split validation
```

Hugging Face aliases are also recognized:

```bash
export HF_INFERENCE_ENDPOINT="https://YOUR-ENDPOINT/v1"
export HF_TOKEN="hf_..."
```

## Important distinction

A ChatGPT or Claude consumer subscription is not an API credential. Hosted
benchmarking requires provider API access, billing, and permission to use the
selected model ID.

## Temperature compatibility

The runner omits `temperature` unless explicitly supplied. This improves
compatibility with reasoning models that do not expose that parameter.

```bash
python benchmark_model.py --backend openai \
  --model-id YOUR_OPENAI_MODEL_ID --temperature 0
```
