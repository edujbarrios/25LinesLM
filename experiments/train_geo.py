"""Reproduce the tiny geographic knowledge experiment."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import torch
from lineslm import LM

ROOT = Path(__file__).resolve().parents[1]
TRAIN = [
    "Capital of {}? >",
    "Facts about {}? >",
    "Profile of {}? >",
    "Info on {}? >",
    "What is the capital of {}? >",
    "What is {}'s capital? >",
    "Tell me the capital of {} >",
    "Information about {} >",
    "What do you know about {}? >",
    "Give me the facts about {} >",
    "Calling code of {}? >",
    "Time zones in {}? >",
    "Capital and code of {} >",
    "{}: capital, code, time zones >",
]
HELD_OUT = ["Tell me about {} >","Which code does {} use? >","Capital and time zones of {} >"]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/geo.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/geo")
    args = parser.parse_args()
    if min(args.steps, args.threads, args.batch) < 1 or args.lr <= 0:
        parser.error("steps, threads, batch and lr must be positive")
    facts = json.loads((ROOT / "datasets/geo/facts.json").read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    records = [t.format(name) + answer + "\n" for name, answer in facts.items() for t in TRAIN]
    if any(len(r.encode()) > config["c"] + 1 for r in records):
        parser.error("context is too short for the training records")
    args.output.mkdir(parents=True, exist_ok=True)
    corpus = "".join(records).encode()
    (args.output / "corpus.txt").write_bytes(corpus)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = LM(**config).cpu()
    start = time.perf_counter()
    model.fit(records, steps=args.steps, batch=args.batch, lr=args.lr)
    elapsed = time.perf_counter() - start
    model.eval()
    torch.save({"config": config, "state_dict": model.state_dict()}, args.output / "geo.pt")
    result = {
        "dataset_language": "en", "config": config, "seed": args.seed, "steps": args.steps, "batch": args.batch,
        "lr": args.lr, "threads": args.threads, "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": elapsed, "records": len(records), "corpus_bytes": len(corpus),
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "torch": torch.__version__, "platform": platform.platform(), "splits": {},
    }
    for group, templates in [("seen", TRAIN[:1]), ("held_out_templates", HELD_OUT)]:
        rows = []
        for template in templates:
            for name, answer in facts.items():
                prompt = template.format(name)
                output = model.generate(prompt, steps=64)
                rows.append({"prompt": prompt, "expected": answer, "output": output, "exact": output == answer})
        result["splits"][group] = {"correct": sum(r["exact"] for r in rows), "total": len(rows), "rows": rows}
    (args.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: v[m] for m in ("correct", "total")} for k, v in result["splits"].items()}, indent=2))

if __name__ == "__main__":
    main()
