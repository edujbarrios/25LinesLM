# 25LinesLM

**Build, train and run a language model from scratch in just 25 lines of Python.**

25LinesLM is an open-source, configurable decoder-only Transformer trained entirely on CPU. Its first experiment, **Geo**, learns to generate the capital, international calling code and time zones of a country from a tiny dataset.

The [25-line core](src/lineslm/core.py) contains UTF-8 byte encoding, model architecture, next-byte training with AdamW and autoregressive generation. It uses PyTorch primitives, but no pretrained weights or prebuilt Transformer models. Dataset preparation, checkpoint storage, evaluation and HTTP serving are outside the 25-line limit.

## 1. Geo dataset

The source dataset is [datasets/geo/facts.json](datasets/geo/facts.json). It contains eight countries, with country names, capital labels and questions in English.

| Country | Capital | Calling code | IANA time zones |
|---|---|---|---|
| Spain | Madrid | +34 | Europe/Madrid, Africa/Ceuta, Atlantic/Canary |
| Portugal | Lisbon | +351 | Europe/Lisbon, Atlantic/Madeira, Atlantic/Azores |
| Ecuador | Quito | +593 | America/Guayaquil, Pacific/Galapagos |
| New Zealand | Wellington | +64 | Pacific/Auckland, Pacific/Chatham |
| Japan | Tokyo | +81 | Asia/Tokyo |
| Italy | Rome | +39 | Europe/Rome |
| India | New Delhi | +91 | Asia/Kolkata |
| Colombia | Bogota | +57 | America/Bogota |

Each JSON key is a country name. Its value is a string containing three pipe-separated fields: capital, calling code and comma-separated IANA time-zone identifiers.

```json
{
  "Spain": "Madrid|+34|Europe/Madrid,Africa/Ceuta,Atlantic/Canary",
  "Ecuador": "Quito|+593|America/Guayaquil,Pacific/Galapagos"
}
```

The [training script](experiments/train_geo.py) turns each fact into 14 different English questions with the same complete answer. Each training record has the format:

```text
question >capital|calling_code|timezone1,timezone2,...
```

For example:

```text
Capital of Spain? >Madrid|+34|Europe/Madrid,Africa/Ceuta,Atlantic/Canary
Facts about Ecuador? >Quito|+593|America/Guayaquil,Pacific/Galapagos
```

Each record ends with a newline. The model learns to generate the complete country profile after the question and the greater-than separator, even when the question asks about only one field.

| Dataset split | Examples | Purpose |
|---|---:|---|
| Training (8 countries × 14 templates) | 112 | Learn country facts and question patterns |
| Seen-prompt evaluation | 8 | Measure recall of training examples |
| Held-out evaluation (8 countries × 3 different templates) | 24 | Measure generalization to new question wording |

The training corpus is **7,278 UTF-8 bytes** (approximately 7.3 KB). The held-out templates are not included in training. All eight countries are known to the model; this does not evaluate unseen countries.

Sources: CountryInfo, English capital labels and IANA identifiers obtained through pytz. See the [dataset card](datasets/geo/README.md) for provenance and licensing. Several IANA zones may share the same UTC offset; dependent territories are not exhaustively represented.

## 2. Train Geo on CPU

Requires Python 3.10+ and PyTorch. From the repository root:

```bash
git clone https://github.com/edujbarrios/25LinesLM.git
cd 25LinesLM
python -m venv .venv
# Activate: source .venv/bin/activate (Linux/macOS)
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python experiments/train_geo.py
```

On macOS, use the standard PyTorch distribution if a CPU-index wheel is unavailable.

The default experiment uses [configs/geo.json](configs/geo.json):

| Setting | Value |
|---|---:|
| Embedding dimension (d) | 48 |
| Attention heads (h) | 4 |
| Transformer blocks (n) | 2 |
| Context length (c) | 96 bytes |
| Feed-forward expansion (f) | 2 |
| Trainable parameters | 54,912 |
| Training steps | 1,100 |
| Batch size | 12 |
| Learning rate | 0.003 |
| Random seed | 42 |
| CPU threads | 3 |

The model starts with randomly initialized weights. It encodes each record as UTF-8 bytes, pads records to a fixed length, predicts the next byte using causal attention and updates its weights using cross-entropy loss and AdamW. Padding is ignored by the loss.

To change the training budget:

```bash
python experiments/train_geo.py --steps 1100 --batch 12 --lr 0.003 --seed 42 --threads 3
```

Use a different JSON architecture configuration with the optional `--config` argument. The embedding dimension must be divisible by the number of attention heads, and the context must accommodate the training records.

Training creates three files in `runs/geo/`:

| File | Contents |
|---|---|
| corpus.txt | Generated training records |
| geo.pt | Architecture configuration and trained weights |
| results.json | Evaluation outputs, exact-match metrics, configuration, runtime and corpus hash |

## 3. Run inference

Load the checkpoint generated in the previous step:

```python
import torch
from lineslm import LM

checkpoint = torch.load("runs/geo/geo.pt", map_location="cpu", weights_only=True)
model = LM(**checkpoint["config"])
model.load_state_dict(checkpoint["state_dict"])
model.eval()

print(model.generate("Capital of Spain? >", steps=64))
```

Expected output:

```text
Madrid|+34|Europe/Madrid,Africa/Ceuta,Atlantic/Canary
```

The answer is generated from learned weights, without querying the dataset, a search engine or a remote API.

For optional local OpenAI-style HTTP inference, install the API extra and start the server after training:

```bash
python -m pip install -e ".[api]"
python -m uvicorn lineslm.api:app_factory --factory --host 127.0.0.1 --port 8000
```

Use model ID `25lineslm-geo` with `POST /v1/chat/completions`, a single user message, temperature 0 and a maximum of 64 generated bytes. The local adapter supports a limited, non-streaming subset of the OpenAI API and does not call OpenAI.

## 4. Experimental results

The English dataset must be trained from scratch. Run the training command above to generate fresh metrics in `runs/geo/results.json`; the [Geo workflow](https://github.com/edujbarrios/25LinesLM/actions/workflows/geo.yml) also runs the experiment and produces downloadable artifacts.

Exact match requires all three fields of the answer to match the reference string. The earlier Spanish-language prototype is preserved in [Git history](https://github.com/edujbarrios/25LinesLM/blob/0a8f90847dd9af3e93c311af1da5cd8c8fdcd282/results/geo-prototype.json), but its scores do not apply to this English dataset.

The model can hallucinate or produce malformed answers on new prompts. It is an educational experiment, not an authoritative geographic service.

## License

[MIT](LICENSE) for project code. See the [dataset card](datasets/geo/README.md) and [model card](MODEL_CARD.md) for data and model licensing, sources and limitations. Third-party dependencies retain their respective licenses.
