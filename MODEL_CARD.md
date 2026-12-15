# 25LinesLM-Geo World (experimental)

- Architecture: decoder-only, byte-level Transformer; 48-dimensional embeddings, 4 heads, 2 blocks, 800-byte context, FFN expansion 2; 88,704 trainable parameters.
- Training: random initialization, CPU, AdamW, autoregressive next-byte loss; 2,758 English records from 197 country/entity profiles. Initial default: 4,000 steps, batch 4, seed 42.
- Data: country names, capitals, international calling codes, IANA zones and January/July 2026 UTC offset snapshots. See the dataset card for sources, geographic scope and ODbL license.
- Evaluation: default eight-country subset; full evaluation includes 197 seen and 591 held-out-wording prompts. Exact match requires every field. No unseen-country generalization claim.
- Results: not yet measured for the worldwide snapshot. Previous prototype scores do not apply.
- Intended use: educational and resource-constrained language modeling research. Not intended for navigation, emergency services, timekeeping or authoritative geographic decisions. It can hallucinate, mix countries and produce incorrect or malformed answers.
- Reproducibility: public source facts, builder, architecture, seed, training and evaluation. Train to generate weights; results depend on hardware and PyTorch version.
- Licensing: MIT for project code; ODbL 1.0 for derived Geo database. Project-generated weights are intended to be openly distributed with attribution to the training dataset and its terms. Third-party dependencies and source data retain their terms.
