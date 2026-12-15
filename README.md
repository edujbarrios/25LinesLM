# 25LinesLM

**Build. Train. Generate. In 25 lines of Python.**

A CPU-first, configurable decoder-only Transformer language model trained from scratch under an extreme source-code budget. An open experiment in software architecture, data efficiency and resource-constrained language modeling.

[Core implementation](src/lineslm/core.py) · [Architecture](docs/ARCHITECTURE.md) · [Model card](MODEL_CARD.md) · [Dataset](datasets/geo/README.md)

## The 25-line contract

The core includes byte encoding, embeddings, causal attention, feed-forward blocks, weight tying, next-byte loss, optimizer updates and autoregressive generation. No pretrained weights, full Transformer imports, external neural helpers or remote inference. PyTorch provides the underlying tensor and neural primitives. Data preparation, testing, persistence, CLI orchestration and HTTP serving are intentionally outside the budget. The core uses long expressions to satisfy the physical line limit.

## Quickstart (CPU)

Python 3.10+. Install the CPU build of PyTorch for your platform (the command below is suitable for Linux/Windows).

```bash
git clone https://github.com/edujbarrios/25LinesLM.git
cd 25LinesLM
python -m venv .venv
# Activate the virtual environment before installing:
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[api,dev]"
python -m pytest
python experiments/train_geo.py
```

On macOS use the standard PyTorch distribution if a CPU-index wheel is unavailable. The project is not yet published on PyPI.

## Train your own model

```python
import torch
from lineslm import LM

torch.manual_seed(42)
torch.set_num_threads(2)
model = LM(d=32, h=4, n=2, c=64, f=2)
model.fit(["wifi >network\n", "invoice >billing\n"], steps=400)
print(model.generate("wifi >", steps=16))
```

Training takes newline-terminated text records, not a directory or dataset service. Each must fit in c+1 UTF-8 bytes; NUL is reserved for padding. Nonempty prompts are required. The model generates bytes, not subword tokens.

## Geo: first research task

The Geo experiment uses eight country facts with Spanish question templates, including countries with multiple IANA time-zone identifiers. It generates 112 training examples and evaluates 8 seen and 24 held-out-template prompts. The result file records every response, exact match, time, seed, parameter count and corpus hash. This is a factual-memory and paraphrase experiment, not a general-purpose chatbot. A lookup table is a stronger practical baseline for this specific task.

`python experiments/train_geo.py --steps 1100 --seed 42` writes `runs/geo/{corpus.txt,geo.pt,results.json}`. The trained weights can be regenerated locally; no checkpoint is embedded in the source tree. A [historical local prototype run](results/geo-prototype.json) using the identical core achieved 8/8 exact matches on seen prompts and 10/24 on held-out templates (54,912 parameters; 7,308 training bytes; 21.99 s on 3 CPU threads). All responses, including failures, are recorded. These numbers are not a CI result and do not establish factual reliability.

## Local API

```bash
python -m uvicorn lineslm.api:app_factory --factory --host 127.0.0.1 --port 8000
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
response = client.chat.completions.create(
    model="25lineslm-geo",
    messages=[{"role": "user", "content": "Capital de España?"}],
    temperature=0,
    max_tokens=64,
)
print(response.choices[0].message.content)
```

Target output format: `Madrid|+34|Europe/Madrid,Africa/Ceuta,Atlantic/Canary`. Actual output depends on the checkpoint. The adapter implements GET /v1/models and POST /v1/chat/completions (single user message, greedy, non-streaming). max_tokens counts bytes; the API does not provide authentication, conversation memory, tools or factual verification. Keep it bound to loopback. It does not call OpenAI.

## Project layout

- src/lineslm/core.py — entire 25-line neural core
- src/lineslm/api.py — local HTTP adapter
- configs/ — architecture presets
- datasets/ — source facts and provenance
- experiments/ — deterministic-seed training and evaluation
- tests/ — physical line budget, causal mask, learning, API contract
- docs/ — methodology and design contract

## License

MIT for project software; see [LICENSE](LICENSE). See the [dataset card](datasets/geo/README.md) for CC0 and source attribution. The model card documents the intended licensing of project-trained weights. Dependencies retain their own licenses.
