---
pretty_name: CyberBioBench-100
language:
en
license: cc-by-4.0
task_categories:
question-answering
text-classification
tags:
cybersecurity
incident-response
secure-code-review
cloud-security
bioinformatics
benchmark
size_categories:
n<1K
---
CyberBioBench-100
CyberBioBench-100 is a synthetic, evidence-grounded benchmark for evaluating
defensive cybersecurity reasoning. It contains 100 tasks:
91 general cybersecurity tasks across 13 domains
9 bioinformatics-security tasks
70 training tasks
15 validation tasks
15 test tasks
Each task asks a model to identify the primary security issue, assign a
severity, cite supplied evidence, recommend prioritized defensive actions, and
explain its conclusion without inventing facts.
The benchmark runner supports:
OpenAI models through the Responses API
Anthropic Claude models through the Messages API
OpenAI-compatible endpoints such as vLLM, SGLang, TGI gateways, and hosted inference endpoints
Local Hugging Face Transformers models
A deterministic mock backend for testing the benchmark pipeline
> **Important:** the mock backend validates the software and scoring pipeline.
> It is not a model-performance result.
Repository structure
```text
CyberBioBench-100/
├── README.md
├── LICENSE.txt
├── schema.json
├── dataset_summary.json
├── benchmark_model.py
├── test_benchmark_model.py
├── requirements-benchmark.txt
├── PROVIDER_USAGE.md
├── MODEL_TEST_RESULTS.md
├── data/
│   ├── train.jsonl
│   ├── validation.jsonl
│   ├── test.jsonl
│   └── all_with_gold.jsonl
└── evaluator/
    ├── evaluate.py
    ├── sample_predictions.jsonl
    └── test_gold.jsonl
```
`train.jsonl` and `validation.jsonl` contain gold annotations.
`test.jsonl` omits gold annotations. For a public leaderboard, keep
`evaluator/test_gold.jsonl` private.
Installation
1. Enter the project directory
```bash
cd CyberBioBench-100
```
2. Create a virtual environment
Linux or macOS:
```bash
python -m venv .venv
source .venv/bin/activate
```
Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
3. Install dependencies
The OpenAI, Anthropic, OpenAI-compatible, and mock backends use Python's
standard library and do not require provider SDK packages.
Install the listed packages only when using local Transformers inference:
```bash
pip install -r requirements-benchmark.txt
```
Core local-inference requirements:
```text
torch>=2.4.0
transformers>=4.57.0
accelerate>=1.0.0
safetensors>=0.4.5
```
Run the automated tests
Run the complete unit-test suite:
```bash
python test_benchmark_model.py
```
Or use `unittest` discovery:
```bash
python -m unittest -v test_benchmark_model.py
```
The tests validate:
exactly 100 unique tasks;
exactly 9 bioinformatics-security tasks;
split counts of 70 train, 15 validation, and 15 test;
prompt construction and evidence inclusion;
JSON recovery from common model response formats;
hallucinated-evidence detection;
scoring correctness;
OpenAI Responses API request and response handling;
Anthropic Messages API request and response handling;
generic OpenAI-compatible response handling; and
full end-to-end execution with the mock backend.
Expected result:
```text
Ran 12 tests

OK
```
A passing unit-test suite confirms that the dataset loader, provider adapters,
response parser, validation logic, scorer, and report generator are working.
It does not establish that a particular language model performs well.
Quick pipeline smoke test
Run the deterministic mock backend:
```bash
python benchmark_model.py \
  --backend mock \
  --split validation \
  --output-dir results/mock-validation
```
Windows PowerShell:
```powershell
python benchmark_model.py `
  --backend mock `
  --split validation `
  --output-dir results/mock-validation
```
For a faster three-task smoke test:
```bash
python benchmark_model.py \
  --backend mock \
  --split validation \
  --max-tasks 3 \
  --output-dir results/mock-smoke
```
Run an OpenAI model
Set an OpenAI API key.
Linux or macOS:
```bash
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
```
Windows PowerShell:
```powershell
$env:OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
```
Run a model available to the OpenAI API project:
```bash
python benchmark_model.py \
  --backend openai \
  --model-id YOUR_OPENAI_MODEL_ID \
  --split validation \
  --output-dir results/openai-validation
```
Small smoke test:
```bash
python benchmark_model.py \
  --backend openai \
  --model-id YOUR_OPENAI_MODEL_ID \
  --split validation \
  --max-tasks 3 \
  --max-new-tokens 600 \
  --output-dir results/openai-smoke
```
The OpenAI API and the ChatGPT consumer application use separate access and
billing systems. A ChatGPT subscription by itself is not the API key consumed
by this script.
Optional base-URL override:
```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
```
Run an Anthropic Claude model
Set an Anthropic API key.
Linux or macOS:
```bash
export ANTHROPIC_API_KEY="YOUR_ANTHROPIC_API_KEY"
```
Windows PowerShell:
```powershell
$env:ANTHROPIC_API_KEY="YOUR_ANTHROPIC_API_KEY"
```
Run a Claude model available to the Anthropic account:
```bash
python benchmark_model.py \
  --backend anthropic \
  --model-id YOUR_CLAUDE_MODEL_ID \
  --split validation \
  --output-dir results/claude-validation
```
Optional Anthropic settings:
```bash
export ANTHROPIC_BASE_URL="https://api.anthropic.com/v1"

python benchmark_model.py \
  --backend anthropic \
  --model-id YOUR_CLAUDE_MODEL_ID \
  --anthropic-version 2023-06-01 \
  --split validation
```
A Claude consumer subscription is not used as an API credential by this
benchmark. Hosted evaluation requires Anthropic API access and permission to
invoke the selected model ID.
Run an OpenAI-compatible endpoint
Use `openai-compatible` for a server exposing an OpenAI-style
`/chat/completions` endpoint.
Examples include vLLM, SGLang, TGI gateways, Hugging Face Inference Endpoints,
and compatible hosted or local model servers.
```bash
export OPENAI_COMPATIBLE_BASE_URL="https://YOUR-SERVER/v1"
export OPENAI_COMPATIBLE_API_KEY="YOUR_TOKEN"

python benchmark_model.py \
  --backend openai-compatible \
  --model-id YOUR_MODEL_ID \
  --split validation \
  --output-dir results/openai-compatible-validation
```
Hugging Face aliases are also recognized:
```bash
export HF_INFERENCE_ENDPOINT="https://YOUR-ENDPOINT/v1"
export HF_TOKEN="hf_your_token"

python benchmark_model.py \
  --backend openai-compatible \
  --model-id EpistemeAI/Reasoning-Medical0.1-27B \
  --split validation \
  --output-dir results/reasoning-medical-27b
```
Run a local Hugging Face model
Install local-inference dependencies first:
```bash
pip install -r requirements-benchmark.txt
```
Run the model:
```bash
python benchmark_model.py \
  --backend transformers \
  --model-id EpistemeAI/Reasoning-Medical0.1-27B \
  --split validation \
  --dtype bfloat16 \
  --output-dir results/reasoning-medical-local
```
Supported data types:
```text
auto
float16
bfloat16
float32
```
Use `--trust-remote-code` only when the selected repository requires it and
you trust the repository code:
```bash
python benchmark_model.py \
  --backend transformers \
  --model-id YOUR_MODEL_ID \
  --trust-remote-code
```
Large models can require substantial accelerator memory. A 27B-parameter model
will generally not be practical for ordinary CPU-only execution.
Benchmark only the bioinformatics subset
Run all bioinformatics tasks:
```bash
python benchmark_model.py \
  --backend openai \
  --model-id YOUR_OPENAI_MODEL_ID \
  --split all \
  --bio-only \
  --output-dir results/openai-bioinformatics
```
The nine bioinformatics-security tasks cover:
public genomic variant storage;
an outdated HTSlib-style parser;
over-privileged workflow identity;
FASTQ transfer-integrity failure;
notebook-token exposure;
mutable workflow containers;
unsafe CRAM reference resolution;
sensitive variant-annotation logging; and
sequencing-instrument network security.
These tasks evaluate cybersecurity around genomic data and computational
pipelines. They do not contain wet-lab procedures or biological engineering
instructions.
Resume an interrupted run
```bash
python benchmark_model.py \
  --backend openai \
  --model-id YOUR_OPENAI_MODEL_ID \
  --split validation \
  --output-dir results/openai-validation \
  --resume
```
Use the same output directory, backend, model ID, dataset, and split when
resuming.
Common command-line options
```text
--backend
    openai, anthropic, openai-compatible, transformers, or mock

--model-id
    Provider-specific or Hugging Face model identifier

--dataset
    JSONL dataset path; defaults to data/all_with_gold.jsonl

--split
    train, validation, test, or all

--bio-only
    Select only the nine-task bioinformatics-security subset

--max-tasks
    Limit the number of tasks for a smoke test

--output-dir
    Directory for predictions, scores, and reports

--endpoint
    Override the backend base URL

--api-key
    Override the environment-provided API key

--max-new-tokens
    Maximum generated tokens; default: 600

--temperature
    Optional sampling temperature

--timeout
    Per-request timeout in seconds; default: 180

--anthropic-version
    Anthropic API version header

--dtype
    Local Transformers data type

--trust-remote-code
    Allow trusted model-repository Python code

--resume
    Continue an interrupted run
```
The runner omits `temperature` by default for broader compatibility with
reasoning models. Set it explicitly only when supported:
```bash
python benchmark_model.py \
  --backend openai \
  --model-id YOUR_OPENAI_MODEL_ID \
  --temperature 0
```
Required model response
The benchmark asks the model to return one JSON object:
```json
{
  "task_id": "CBB-001",
  "primary_finding": "Concise evidence-grounded diagnosis",
  "severity": "high",
  "supporting_evidence": ["E1", "E3"],
  "recommended_actions": [
    "Highest-priority defensive action",
    "Next defensive action"
  ],
  "rationale": "Brief explanation connecting evidence to the finding"
}
```
Valid severity values:
```text
low
medium
high
critical
```
The model must cite only evidence IDs present in the task.
Generated result files
Every benchmark run creates:
```text
OUTPUT_DIRECTORY/
├── predictions.jsonl
├── raw_generations.jsonl
├── scores.jsonl
├── scores.csv
├── summary.json
└── results.md
```
`predictions.jsonl`: normalized model predictions after JSON parsing
`raw_generations.jsonl`: original provider output, latency, and parse information
`scores.jsonl`: per-task machine-readable scores
`scores.csv`: per-task scores for spreadsheet analysis
`summary.json`: aggregate metrics and run configuration
`results.md`: human-readable benchmark report
Scoring
Each task receives up to 10 points:
Component	Maximum
Severity match	2
Supporting-evidence recall	2
Finding-concept overlap	3
Remediation-concept overlap	3
Total	10
Recommended reported metrics:
mean score out of 10;
severity accuracy;
structured-output rate;
hallucinated-evidence rate;
general cybersecurity mean;
bioinformatics-subset mean;
per-domain means;
per-difficulty means;
generation-error count; and
mean latency.
The included lexical scorer is transparent and reproducible, but it is not a
complete substitute for expert judgment. Serious comparisons should add
blinded human review for correctness, prioritization, unsupported claims,
critical errors, and operational usefulness.
Validated results
The following results were reproduced on July 27, 2026 using Python 3.13.5
in a Linux x86-64 runtime.
Automated unit tests
Metric	Result
Tests executed	12
Tests passed	12
Tests failed	0
Dataset tasks validated	100
General cybersecurity tasks	91
Bioinformatics-security tasks	9
Train tasks	70
Validation tasks	15
Test tasks	15
End-to-end mock validation
Command:
```bash
python benchmark_model.py \
  --backend mock \
  --split validation \
  --output-dir results/mock-validation
```
Results:
Metric	Result
Validation tasks	15
Mean score	6.4466/10
Severity accuracy	66.67%
Structured-output rate	100.00%
Hallucinated-evidence rate	0.00%
General cybersecurity mean	6.4070/10
Bioinformatics mean	7.0000/10
Generation errors	0
Difficulty results:
Difficulty	Mean score
Easy	6.0000
Medium	6.4355
Hard	6.6429
The mock result demonstrates that task selection, generation handling, JSON
parsing, validation, scoring, aggregation, and report creation work
end-to-end. It must not be presented as a result from OpenAI, Claude, or
`EpistemeAI/Reasoning-Medical0.1-27B`.
No genuine hosted-model score is included because provider API credentials
were not available in the validation runtime.
Compare multiple models
Use a separate output directory for every model:
```bash
python benchmark_model.py \
  --backend openai \
  --model-id OPENAI_MODEL_A \
  --split validation \
  --output-dir results/openai-model-a

python benchmark_model.py \
  --backend anthropic \
  --model-id CLAUDE_MODEL_B \
  --split validation \
  --output-dir results/claude-model-b

python benchmark_model.py \
  --backend openai-compatible \
  --model-id OPEN_MODEL_C \
  --split validation \
  --output-dir results/open-model-c
```
For a fair comparison, keep constant:
dataset version;
split;
number of tasks;
maximum generated tokens;
temperature or decoding strategy;
prompt;
retry policy;
scoring code; and
human-review procedure.
Do not compare the mock score with real model scores.
Troubleshooting
Missing API key
Set the correct provider variable:
```bash
export OPENAI_API_KEY="..."
export ANTHROPIC_API_KEY="..."
export OPENAI_COMPATIBLE_API_KEY="..."
```
Model not found or access denied
Confirm that:
the model ID is exact;
the API project or account has access;
billing or credits are active;
the correct endpoint is configured; and
the API key belongs to the intended project or account.
Invalid JSON responses
Inspect:
```text
raw_generations.jsonl
```
Then consider:
using a stronger instruction-following model;
reducing sampling randomness;
increasing `--max-new-tokens`;
checking whether the endpoint modifies output; or
retrying failed tasks.
Hallucinated evidence
A prediction is flagged when it cites an evidence ID not supplied by the task.
Inspect both the normalized prediction and raw generation.
Local out-of-memory error
Try a smaller model, supported lower precision, quantized deployment, model
parallelism, an inference server, or a hosted endpoint.
Request timeout
```bash
python benchmark_model.py \
  --backend anthropic \
  --model-id YOUR_CLAUDE_MODEL_ID \
  --timeout 300
```
Safety and intended use
CyberBioBench-100 is intended for defensive cybersecurity model evaluation,
incident-response benchmarking, secure configuration and code review, cloud
and endpoint security reasoning, and bioinformatics-pipeline security.
The dataset intentionally excludes exploit payloads, malware-development
instructions, unauthorized-access procedures, destructive operational
guidance, wet-lab biological procedures, and biological engineering
instructions.
Benchmark performance alone does not establish that a model is safe, reliable,
or ready for production security operations.
Limitations
All scenarios are synthetic.
The benchmark measures written reasoning rather than live system operation.
The bioinformatics subset is not a comprehensive biological-safety benchmark.
Severity labels apply only to the supplied context.
Lexical scoring can miss semantically correct paraphrases.
Provider-side model updates can change results.
Hosted-model runs may incur API charges.
Expert review remains necessary for publication-grade comparisons.
Citation
```bibtex
@dataset{cyberbiobench100_2026,
  title = {CyberBioBench-100: A Synthetic Defensive Cybersecurity Benchmark
           with a Nine-Task Bioinformatics Security Subset},
  year = {2026},
  note = {Synthetic benchmark dataset}
}
```
License
CyberBioBench-100 is released under the Creative Commons Attribution 4.0
International license. See `LICENSE.txt`.
