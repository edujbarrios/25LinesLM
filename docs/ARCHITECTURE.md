# Architecture and challenge contract

The entire neural path lives in src/lineslm/core.py: exactly one dependency import, learned byte and position embeddings, N pre-normalized decoder blocks, causal multi-head attention, residual connections, GELU feed-forward layers, a final normalization, tied vocabulary projection, AdamW next-byte training, and greedy autoregressive generation.

The physical line count includes the import and class/method definitions. There is no generated code, dynamic evaluation, imported full Transformer, pretrained weight or hidden neural helper. PyTorch supplies tensor operations, autograd, layer primitives and the optimizer. This is from-scratch *training*, not a from-scratch tensor library. Some lines are deliberately long and the generation loop has an inline body: this is a code-budget experiment, not a recommended general-purpose coding style.

Configuration is constructor injection of embedding dimension d, attention heads h, depth n, context c and FFN expansion f. Blocks compose PyTorch modules rather than introducing artificial abstraction layers. The core expects valid inputs: positive dimensions, d divisible by h, nonempty UTF-8 prompts, nonempty training records no longer than c+1 bytes, and no NUL bytes (reserved padding). Newline terminates the returned answer; the loop still runs for the requested number of bytes. The core is designed for CPU with PyTorch's default CPU device; moving the model to GPU is not supported.

External code is permitted only for validation, data preparation, orchestration, evaluation, checkpoint I/O and serving. It must not implement learned layers, loss, tokenization or decoding on behalf of the core. The HTTP adapter uses dependency injection and invokes generate directly, without accessing country facts.

Evaluation: exact string match on seen and withheld question templates. Same countries in both; no claim of generalization to new countries. Future studies should compare factual retrieval baselines and measure RAM, latency and variation across random seeds.
