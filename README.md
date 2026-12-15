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

The [training script](experiments/train_geo.py) produces 34 question templates per country (14 original plus 20 additional paraphrases), using the same full answer after the > separator:

```text
Capital of Spain? >Madrid|+34|UTC+01:00/UTC+02:00:Africa/Ceuta,Europe/Madrid;UTC+00:00/UTC+01:00:Atlantic/Canary
What is the capital of India? >New Delhi|+91|UTC+05:30:Asia/Kolkata
```

| Dataset | Size |
|---|---:|
| Country/entity profiles | 197 |
| Country-to-zone assignments | 353 |
| Training records | 6,698 |
| Training corpus | 635,161 bytes |
| Longest training record | 818 bytes |
| Seen evaluation prompts available | 197 |
| Held-out wording prompts available | 591 |
| Additional wording test prompts | 591 |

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
| Context / FFN expansion | 832 bytes / 2 |
| Trainable parameters | 254,208 |
| Steps / batch size | 5,000 / 16 |
| Learning rate / seed / CPU threads | 0.003 → 0.0015 → 0.00075 / 42 / 3 |
| Embedding initialization | Normal, std 0.1 |
| Objective | Answer-only next-byte prediction |

The augmented profile starts from random weights and uses the same 25-line core: length-bucketed dynamic padding, small random embeddings, answer-only loss and AdamW. Training uses 34 English templates per country, batch 16 and context 832, with AdamW reset every 500 steps. Learning rates are 0.003 for steps 1–2,000, 0.0015 for 2,001–4,000 and 0.00075 for 4,001–5,000. The 5,000-step checkpoint was selected using the existing 788-prompt benchmark. The original 14-template profile remains available via `--profile original`.

```bash
python experiments/train_geo.py --profile augmented --steps 5000 --batch 16 --threads 3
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

## Final benchmark

The selected augmented 5,000-step checkpoint was trained from scratch on CPU and evaluated using the original non-cached evaluator. All 197 countries remain in training; the 788 benchmark prompts are unchanged and the 591 held-out prompts are excluded from training. Sixteen direct-core decoding checks passed.

**Exact full-profile accuracy improved from 54.57% (430/788) to 76.27% (601/788), a gain of 21.70 percentage points.** Held-out wording improved from 44.50% to 70.39%, with only 1.22% more trainable parameters.

| Metric | Seen (197) | Held-out wording (591) | Overall (788) |
|---|---:|---:|---:|
| Exact full profile | 185/197 (93.91%) | 416/591 (70.39%) | 601/788 (76.27%) |
| Capital | 192/197 (97.46%) | 446/591 (75.47%) | 638/788 (80.96%) |
| Calling code | 192/197 (97.46%) | 453/591 (76.65%) | 645/788 (81.85%) |
| IANA zone set | 185/197 (93.91%) | 426/591 (72.08%) | 611/788 (77.54%) |
| UTC offset-pair set | 187/197 (94.92%) | 446/591 (75.47%) | 633/788 (80.33%) |
| Zone-to-offset mapping | 185/197 (93.91%) | 423/591 (71.57%) | 608/788 (77.16%) |
| Syntactically valid profile | 194/197 (98.48%) | 564/591 (95.43%) | 758/788 (96.19%) |

| Training and evaluation | Measured value |
|---|---:|
| Trainable parameters | 254,208 |
| CPU training time (3 threads) | 259.25 s |
| Full benchmark time (3 threads) | 33.51 s |
| Benchmark peak process RSS | 332.05 MiB |
| Training answer-byte loss | 0.2395 nats/byte |
| Held-out answer-byte loss | 0.3316 nats/byte |
| Held-out byte perplexity | 1.3933 |
| Core implementation | 25 physical lines |

### Additional wording test

Three additional templates (591 prompts) were fixed before this training experiment and not used for checkpoint selection. Both checkpoints were evaluated on these new prompts, using the same scoring rules. Exact accuracy improved from **0/591 to 227/591 (38.41%)**.

| Metric | Previous checkpoint | Augmented checkpoint |
|---|---:|---:|
| Exact full profile | 0/591 (0.00%) | 227/591 (38.41%) |
| Capital | 3/591 (0.51%) | 285/591 (48.22%) |
| Calling code | 15/591 (2.54%) | 293/591 (49.58%) |
| IANA zone set | 0/591 (0.00%) | 251/591 (42.47%) |
| UTC offset-pair set | 46/591 (7.78%) | 303/591 (51.27%) |
| Zone-to-offset mapping | 0/591 (0.00%) | 248/591 (41.96%) |
| Syntactically valid profile | 362/591 (61.25%) | 536/591 (90.69%) |

The model still makes factual errors, especially on unfamiliar phrasing and long profiles. The 788-prompt benchmark is a selection set, not an independent test; the additional test is independent of checkpoint selection but still uses countries seen during training. Results represent one training seed, not a multi-seed average.

See [benchmark documentation](25LinesLM_Bench/README.md), [training metadata](25LinesLM_Bench/results/augmented-5000/training.json), [final results](25LinesLM_Bench/results/augmented-5000/summary.json), [loss results](25LinesLM_Bench/results/augmented-5000/loss.json) and [additional wording test](25LinesLM_Bench/results/augmented-5000/blind.json).

```bash
python experiments/train_geo.py --profile augmented --steps 5000 --batch 16 --threads 3
python 25LinesLM_Bench/benchmark.py --output runs/bench
python 25LinesLM_Bench/loss.py --output runs/bench/loss.json --threads 3
python 25LinesLM_Bench/blind_bench.py --checkpoint runs/geo/geo.pt --corpus runs/geo/corpus.txt --output runs/blind
```

## License

[MIT](LICENSE) for code. [ODbL 1.0](datasets/geo/LICENSE-ODbL.md) for the derived Geo database; see [dataset attribution](datasets/geo/README.md) and [model card](MODEL_CARD.md). All source data and training instructions are public.
