# 25LinesLM

**Build, train and run a language model from scratch in just 25 lines of Python.**

25LinesLM is an open-source, configurable decoder-only Transformer trained entirely on CPU. [The 25-line core](src/lineslm/core.py) contains UTF-8 byte encoding, architecture, next-byte training with AdamW and autoregressive generation. No pretrained weights, prebuilt Transformer models or retrieval at inference. Dataset preparation, checkpoint storage, evaluation and HTTP serving are outside the 25-line limit.

## 1. Geo dataset

[Geo World](datasets/geo/facts.json) is an open geographic training dataset created by [Eduardo J. Barrios](https://github.com/edujbarrios) for 25LinesLM, by compiling and transforming openly licensed geographic and time-zone data. It covers 197 countries/entities: 193 UN members, two UN observers, Taiwan and Kosovo. It includes English country and capital names, international calling codes and IANA time zones with UTC offsets.

| Country | Capital | Code | Time zones and offsets (January / July 2026) |
|---|---|---|---|
| Spain | Madrid | +34 | Africa/Ceuta, Europe/Madrid: UTC+01:00 / UTC+02:00; Atlantic/Canary: UTC+00:00 / UTC+01:00 |
| India | New Delhi | +91 | Asia/Kolkata: UTC+05:30 |
| Nepal | Kathmandu | +977 | Asia/Kathmandu: UTC+05:45 |
| Japan | Tokyo | +81 | Asia/Tokyo: UTC+09:00 |

Each JSON value contains three pipe-separated fields: capital(s), calling code and offset groups.

```json
{
  "Spain": "Madrid|+34|UTC+01:00/UTC+02:00:Africa/Ceuta,Europe/Madrid;UTC+00:00/UTC+01:00:Atlantic/Canary",
  "India": "New Delhi|+91|UTC+05:30:Asia/Kolkata",
  "Nepal": "Kathmandu|+977|UTC+05:45:Asia/Kathmandu"
}
```

Offsets are evaluated on January 15 and July 15, 2026, at 12:00 UTC. When the offsets differ, both are shown in that order; otherwise one is shown. A group can contain several zones with identical offset pairs. These are snapshots, not a live clock or exhaustive daylight-saving rules. See the [dataset card](datasets/geo/README.md) for sources, scope, schema, licensing and regeneration.

The [training script](experiments/train_geo.py) produces 14 question templates per country, using the same full answer after the > separator:

```text
Capital of Spain? >Madrid|+34|UTC+01:00/UTC+02:00:Africa/Ceuta,Europe/Madrid;UTC+00:00/UTC+01:00:Atlantic/Canary
What is the capital of India? >New Delhi|+91|UTC+05:30:Asia/Kolkata
```

| Dataset | Size |
|---|---:|
| Country/entity profiles | 197 |
| Country-to-zone assignments | 353 |
| Training records | 2,758 |
| Training corpus | 243,297 bytes |
| Longest training record | 800 bytes |
| Seen evaluation prompts available | 197 |
| Held-out wording prompts available | 591 |

## 2. Train on CPU

Python 3.10+ and PyTorch:

```bash
git clone https://github.com/edujbarrios/25LinesLM.git
cd 25LinesLM
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python experiments/train_geo.py
```

On macOS, use the standard PyTorch distribution if a CPU-index wheel is unavailable.

| Setting | Default |
|---|---:|
| Embedding dimension / heads / blocks | 96 / 4 / 2 |
| Context / FFN expansion | 800 bytes / 2 |
| Trainable parameters | 251,136 |
| Steps / batch size | 4,000 / 12 |
| Learning rate / seed / CPU threads | 0.003 → 0.0015 / 42 / 2 |
| Embedding initialization | Normal, std 0.1 |
| Objective | Answer-only next-byte prediction |

The model starts from random weights. Smaller embedding initialization stabilizes tied output logits, length-bucketed batches avoid padding every record to 800 bytes, and cross-entropy supervises only the answer bytes and terminating newline. AdamW is reset every 500 steps, with learning rate 0.003 for the first 2,000 steps and 0.0015 for the next 2,000. The full neural core remains 25 physical lines. The selected configuration is the best of the two optimized training budgets evaluated on this benchmark, not a globally optimal configuration.

```bash
python experiments/train_geo.py --steps 4000 --batch 12 --threads 2
# Evaluate every country (slower):
python experiments/train_geo.py --eval-countries 0
```

The default evaluation is an eight-country subset (8 seen and 24 held-out questions). Full evaluation tests 197 seen and 591 held-out questions. Both splits contain facts learned during training; the held-out split tests new wording, not new countries. The script writes `runs/geo/corpus.txt`, `geo.pt` (weights and configuration), and `results.json` (all evaluated outputs, exact-match scores, timing and corpus hash).

## 3. Run inference

```python
import torch
from lineslm import LM

checkpoint = torch.load("runs/geo/geo.pt", map_location="cpu", weights_only=True)
model = LM(**checkpoint["config"])
model.load_state_dict(checkpoint["state_dict"])
model.eval()
print(model.generate("Capital of Japan? >", steps=128))
```

Observed output from the selected checkpoint (other runs may vary):

```text
Tokyo|+81|UTC+09:00:Asia/Tokyo
```

For countries with many zones, allow up to 768 generated bytes.

### OpenAI-compatible local API

After training, install the API dependencies and the OpenAI Python client, then start the server:

```bash
python -m pip install -e ".[api]"
python -m pip install openai
python -m uvicorn lineslm.api:app_factory --factory --host 127.0.0.1 --port 8000
```

In a separate terminal, run the following Python example:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local",
)

response = client.chat.completions.create(
    model="25lineslm-geo",
    messages=[
        {"role": "user", "content": "Capital of Japan?"}
    ],
    temperature=0,
    max_tokens=128,
)

print(response.choices[0].message.content)
```

Observed output from the selected checkpoint (other runs may vary):

```text
Tokyo|+81|UTC+09:00:Asia/Tokyo
```

Actual output depends on the trained checkpoint. The adapter exposes `GET /v1/models` and `POST /v1/chat/completions`, supporting a single user message, greedy generation and non-streaming responses. `max_tokens` counts UTF-8 bytes; use up to 768 for long country profiles. The SDK connects only to the local server: no OpenAI account or real API key is required. The server has no authentication and should remain bound to loopback.

## Benchmark

The optimized model was trained **from scratch on CPU** using the unchanged 197-country corpus and evaluated on the same 788 prompts as the original baseline. The [benchmark directory](25LinesLM_Bench/README.md) contains the protocol, recorded metrics and scripts.

| Run | Parameters | Steps | Full profile (788) | Capital (788) | Held-out loss (nats/byte) |
|---|---:|---:|---:|---:|---:|
| Original baseline | 88,704 | 4,000 | 0/788 (0.00%) | 0/788 (0.00%) | 1.4450 |
| Optimized (selected) | 251,136 | 4,000 | 430/788 (54.57%) | 497/788 (63.07%) | 0.5389 |
| Extended training | 251,136 | 6,000 | 399/788 (50.63%) | 491/788 (62.31%) | 0.5488 |

### Selected checkpoint — 4,000 steps

| Metric | Seen (197) | Held-out wording (591) | Overall (788) |
|---|---:|---:|---:|
| Exact full profile | 167/197 (84.77%) | 263/591 (44.50%) | 430/788 (54.57%) |
| Capital | 177/197 (89.85%) | 320/591 (54.15%) | 497/788 (63.07%) |
| Calling code | 177/197 (89.85%) | 331/591 (56.01%) | 508/788 (64.47%) |
| IANA zone set | 172/197 (87.31%) | 308/591 (52.12%) | 480/788 (60.91%) |
| UTC offset-pair set | 179/197 (90.86%) | 355/591 (60.07%) | 534/788 (67.77%) |
| Zone-to-offset mapping | 172/197 (87.31%) | 302/591 (51.10%) | 474/788 (60.15%) |
| Syntactically valid profile | 194/197 (98.48%) | 550/591 (93.06%) | 744/788 (94.42%) |

| Computational metric | Measured value |
|---|---:|
| CPU training time (2 threads) | 115.56 s |
| Full benchmark time (3 threads, original evaluator) | 18.68 s |
| Benchmark peak process RSS | 319.01 MiB |
| Trainable parameters | 251,136 |
| Core implementation | 25 physical lines |
| Training answer-byte loss | 0.2757 nats/byte |
| Held-out answer-byte loss | 0.5389 nats/byte |
| Held-out byte perplexity | 1.7141 |

A cached benchmark independently reproduced all 788 original-evaluator outputs byte-for-byte. The 6,000-step continuation reduced training loss but worsened held-out generation; therefore the 4,000-step checkpoint is selected. Training times across the historical baseline and optimized run are not a controlled hardware comparison.

Examples of actual correct generations from the selected checkpoint:

```text
Capital of Japan? >Tokyo|+81|UTC+09:00:Asia/Tokyo
Capital of Nepal? >Kathmandu|+977|UTC+05:45:Asia/Kathmandu
Capital of India? >New Delhi|+91|UTC+05:30:Asia/Kolkata
```

All countries occur in training. Held-out prompts test new wording, not unseen facts. Because both budgets were compared on the same held-out split, the reported selected score is descriptive, not an independent final-test estimate. The model still makes factual errors, especially for complex profiles and novel wording. Lower teacher-forced loss does not guarantee correct free generation.

Reproduce:

```bash
python experiments/train_geo.py --steps 4000 --batch 12 --threads 2
python 25LinesLM_Bench/benchmark.py --output runs/bench
python 25LinesLM_Bench/loss.py --output runs/bench/loss.json
```

## License

[MIT](LICENSE) for code. [ODbL 1.0](datasets/geo/LICENSE-ODbL.md) for the derived Geo database; see [dataset attribution](datasets/geo/README.md) and [model card](MODEL_CARD.md). All source data and training instructions are public.
