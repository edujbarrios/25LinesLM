# 25LinesLM Bench

## Final reproducibility run

[Final measured results](results/final/summary.json) — repeated the selected 4,000-step checkpoint using the non-cached evaluator, 3 CPU threads, batch 32, 768-byte generation cap. All 788 predictions match the previous run byte-for-byte; 16 direct-core checks passed. Evaluation took 13.29 seconds, with peak process RSS 327,196 KiB. No retraining was performed in this repetition.

| Metric | Seen (197) | Held-out wording (591) | Overall (788) |
|---|---:|---:|---:|
| Exact full profile | 167/197 (84.77%) | 263/591 (44.50%) | 430/788 (54.57%) |
| Capital | 177/197 (89.85%) | 320/591 (54.15%) | 497/788 (63.07%) |
| Calling code | 177/197 (89.85%) | 331/591 (56.01%) | 508/788 (64.47%) |
| IANA zone set | 172/197 (87.31%) | 308/591 (52.12%) | 480/788 (60.91%) |
| UTC offset-pair set | 179/197 (90.86%) | 355/591 (60.07%) | 534/788 (67.77%) |
| Zone-to-offset mapping | 172/197 (87.31%) | 302/591 (51.10%) | 474/788 (60.15%) |
| Syntactically valid profile | 194/197 (98.48%) | 550/591 (93.06%) | 744/788 (94.42%) |

The full prediction CSV can be regenerated with the command below. Its SHA-256 is `78f0880abd0ca3e40dbc0a1ec8bec5b8fe1cb0a7d77058c0126ae663d2a5f84d`. The run verifies reproducibility, not independent generalization.

## Optimized Geo World experiment (selected)

Same Geo World corpus and same 788 prompts. The optimized model is initialized from scratch with 96-dimensional embeddings, 4 attention heads, 2 blocks, FFN expansion 2, context 800, batch 12, seed 42 and 2 CPU threads. Embeddings use random normal std 0.1; records are grouped by length and dynamically padded, and loss is masked before the > separator. AdamW resets every 500 steps. Learning rates: 0.003 for steps 1–2,000, 0.0015 for steps 2,001–4,000. The continuation uses 0.00075 through step 6,000 and resets RNG to 43 before the third phase. No previous baseline weights are loaded.

| Run | Parameters | Steps | Full profile (788) | Capital (788) | Held-out loss (nats/byte) |
|---|---:|---:|---:|---:|---:|
| Original baseline | 88,704 | 4,000 | 0/788 (0.00%) | 0/788 (0.00%) | 1.4450 |
| Optimized (selected) | 251,136 | 4,000 | 430/788 (54.57%) | 497/788 (63.07%) | 0.5389 |
| Extended training | 251,136 | 6,000 | 399/788 (50.63%) | 491/788 (62.31%) | 0.5488 |

| Metric | Seen (197) | Held-out wording (591) | Overall (788) |
|---|---:|---:|---:|
| Exact full profile | 167/197 (84.77%) | 263/591 (44.50%) | 430/788 (54.57%) |
| Capital | 177/197 (89.85%) | 320/591 (54.15%) | 497/788 (63.07%) |
| Calling code | 177/197 (89.85%) | 331/591 (56.01%) | 508/788 (64.47%) |
| IANA zone set | 172/197 (87.31%) | 308/591 (52.12%) | 480/788 (60.91%) |
| UTC offset-pair set | 179/197 (90.86%) | 355/591 (60.07%) | 534/788 (67.77%) |
| Zone-to-offset mapping | 172/197 (87.31%) | 302/591 (51.10%) | 474/788 (60.15%) |
| Syntactically valid profile | 194/197 (98.48%) | 550/591 (93.06%) | 744/788 (94.42%) |

The 4,000-step run took 115.56 s; the 6,000-step continuation took 174.76 s total, on an Intel Xeon Platinum 8573C with PyTorch 2.10.0+cpu. The original batched evaluator took 18.68 s for the selected checkpoint and the optional evaluation-only KV cache took 6.14 s; the entire prediction CSVs were identical (SHA-256 recorded). The extended checkpoint used the cached evaluator with 16 direct-generation equivalence checks. Timings are local measurements, not directly comparable with the historical GitHub training host.

Artifacts and metrics: [4,000 steps](results/optimized-4000/summary.json) ([training](results/optimized-4000/training.json), [loss](results/optimized-4000/loss.json)); [6,000 steps](results/optimized-6000/summary.json) ([training](results/optimized-6000/training.json), [loss](results/optimized-6000/loss.json)). Each summary records the corpus/checkpoint and full prediction CSV hashes. The scripts regenerate all 788 raw predictions.

```bash
python experiments/train_geo.py --steps 4000 --batch 12 --threads 2
python 25LinesLM_Bench/benchmark.py --output runs/bench
python 25LinesLM_Bench/loss.py --output runs/bench/loss.json
# Optional acceleration; core and API do not import the cache:
python 25LinesLM_Bench/benchmark.py --cached --output runs/bench-cached
# Reproduce the extended run separately:
python experiments/train_geo.py --steps 6000 --batch 12 --threads 2 --output runs/geo-6000
```

The two budgets were compared on the same held-out wording split, so the selected score is not an independent final-test estimate. All countries appear in training. The model remains experimental.

## Historical baseline (48 dimensions)

Reproducible CPU benchmark of the Geo World v1 checkpoint. No external lookup or retrieval during model generation.

## Recorded run

- [Training workflow](https://github.com/edujbarrios/25LinesLM/actions/runs/49533977112), commit `68d980f094653ebf4f9a02c3e181a083db1e05b9`.
- [Checkpoint, corpus and original 32-prompt evaluation artifact](https://github.com/edujbarrios/25LinesLM/actions/runs/49533977112/artifacts/16876927602) (GitHub artifacts can expire).
- Core blob: `5d441982a0ee16f1e8a4bc5afe8edecd6d5225bf`; 25 physical lines.
- Training: seed 42, 4,000 steps, batch size 4, AdamW learning rate 0.003, CPU only, PyTorch 2.15.0+cpu.
- Full benchmark: same checkpoint, PyTorch 2.10.0+cpu, 3 CPU threads, Intel Xeon Platinum 8573C evaluation host. Training and evaluation occurred on different machines/environments.
- Training time 241.667947411 s; evaluation time 147.322928049 s. Evaluation peak process RSS 379,488 KiB (370.59 MiB; includes Python/PyTorch runtime, not training memory).
- The randomly initialized loss baseline is a fresh seed-42 instance on the evaluation runtime; not an archived pre-training checkpoint. No claim of identical initial numerical weights across PyTorch versions.

## Protocol

197 country profiles, one seen question and three held-out wording templates per country: 788 greedy generations. All countries appear in training. Each generation is capped at 768 bytes. The evaluator batches right-padded causal forward passes and stops at newline; the public core returns the same prefix before newline. This acceleration exists only in benchmark infrastructure, not in the model or API. Four prompts were checked against direct core.generate (96 generated bytes); all matched. The reference corpus is read for prompt construction and scoring only, never provided to model generation.

Full-profile exact match is strict string equality. Capital and calling code are scored individually from the first two pipe-separated fields. Zone sets ignore ordering; offset-pair sets compare January/July pairs, regardless of zone assignment; zone-to-offset mapping requires all zone/pair associations. Valid format checks the expected syntax, not the truth or existence of a geographic identifier. Zone precision and recall are macro-averaged per question. Teacher-forced answer loss includes the terminating newline, excludes prompt and padding, and uses reference previous bytes; lower loss does not imply reliable free generation.

| Metric | Seen (197) | Held-out wording (591) | Overall (788) |
|---|---:|---:|---:|
| Exact full profile | 0/197 (0.00%) | 0/591 (0.00%) | 0/788 (0.00%) |
| Capital | 0/197 (0.00%) | 0/591 (0.00%) | 0/788 (0.00%) |
| Calling code | 1/197 (0.51%) | 12/591 (2.03%) | 13/788 (1.65%) |
| IANA zone set | 0/197 (0.00%) | 0/591 (0.00%) | 0/788 (0.00%) |
| UTC offset-pair set | 12/197 (6.09%) | 37/591 (6.26%) | 49/788 (6.22%) |
| Zone-to-offset mapping | 0/197 (0.00%) | 0/591 (0.00%) | 0/788 (0.00%) |
| Syntactically valid profile | 156/197 (79.19%) | 512/591 (86.63%) | 668/788 (84.77%) |

| Answer-byte metric | Random initialization | Trained checkpoint |
|---|---:|---:|
| Training loss (nats/byte) | 31.9166 | 1.3389 |
| Held-out wording loss (nats/byte) | 31.9734 | 1.4450 |
| Training byte perplexity | 7.2644e13 | 3.8148 |
| Held-out wording byte perplexity | 7.6887e13 | 4.2420 |
| Held-out bits per byte | 46.1278 | 2.0847 |

## Results files

- [training.json](results/training.json): training configuration, time and artifact provenance.
- [summary.json](results/summary.json): full 788-prompt aggregate counts, environment and checkpoint/corpus hashes.
- [loss.json](results/loss.json): teacher-forced training and held-out losses.
- [details.json](results/details.json): per-template metrics, representative raw predictions and SHA-256 of the full CSV produced by the recorded benchmark.

## Reproduce

From the repository root, install the CPU version of PyTorch and this project as described in the main README. To reproduce the historical baseline, check out its recorded commit before training, or extract the checkpoint and corpus from the linked Actions artifact into `runs/geo/`. The benchmark is tested on Linux (process RSS uses the POSIX resource module).

```bash
python 25LinesLM_Bench/benchmark.py --output runs/bench
python 25LinesLM_Bench/loss.py --output runs/bench/loss.json
```

The evaluator writes summary.json and the complete 788-row predictions.csv (prompt, expected answer, actual output and per-case metrics). loss.py writes loss.json. The complete CSV is generated by the script; the recorded aggregate results and examples are versioned here. Small numerical differences or generation differences can occur on different PyTorch versions or CPUs.

## Interpretation

0/788 exact profiles and 0/788 correct capitals: the baseline is inadequate for reliable factual question answering. Improved teacher-forced loss and syntactic format accuracy show that some statistical structure has been learned; they are not evidence of factual retrieval. Further experiments should test larger capacity, longer training and different corpus/context designs, with several random seeds and lookup baselines.

## Licensing

Benchmark code: MIT. Reference facts in the evaluation output derive from Geo World v1 (ODbL 1.0, attribution to mledoze/countries and IANA tzdb; see [dataset card](../datasets/geo/README.md)). Geo World dataset creator: Eduardo J. Barrios.
