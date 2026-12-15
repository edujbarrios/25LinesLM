# 25LinesLM-Geo (experimental)

- Architecture: decoder-only, byte-level Transformer; 48-dimensional embeddings, 4 heads, 2 blocks, 96-byte context, FFN expansion 2.
- Training: randomly initialized on CPU, AdamW, autoregressive next-byte loss; 112 English examples generated from 8 country records.
- Intended use: educational and resource-constrained language modeling research.
- Not intended for: navigation, emergency services, timekeeping or authoritative geographic decisions. It can hallucinate, mix countries, and emit malformed UTF-8 or incorrect facts.
- Evaluation: exact match on one seen template and three held-out templates per country. The same facts are present in both splits. No unseen-country generalization claim.
- Reproducibility: configuration, seed, source facts, corpus generator, evaluation script and dependency information are public. Run the experiment to create the weights and full results. Timings and exact outputs can vary by hardware and PyTorch version. The earlier Spanish prototype scores do not apply to the English dataset; train again to obtain English weights and metrics.
- Licensing: MIT for project code; the project intends to distribute its own generated model weights under MIT and the original dataset selection/templates under CC0. Third-party dependencies and source data retain their terms.
