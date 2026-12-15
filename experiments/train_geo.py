"""Reproduce the worldwide geographic knowledge experiment."""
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

EXTRA = [
    "Tell me the main facts about {} >",
    "Describe {} >",
    "A geographic overview of {} >",
    "Give the country profile for {} >",
    "What are the geographic details of {}? >",
    "What is the dialing prefix for {}? >",
    "Which international calling code is used in {}? >",
    "What telephone code belongs to {}? >",
    "What is the country code for {}? >",
    "Give the capital and local time zones for {} >",
    "Capital plus time zones in {} >",
    "Name the capital city and time zones of {} >",
    "What are the time zones and capital of {}? >",
    "{} country profile >",
    "{} geographical facts >",
    "{} capital city and dialing prefix >",
    "For {}, what is its capital? >",
    "For {}, give the country details >",
    "Show the time zones of {} >",
    "Where is the capital city of {}? >"
]
BLIND = [
    "Could you give me a geographic profile for {}? >",
    "List the capital city, dialing prefix and local time zones for {} >",
    "For {}, provide the main geographic facts >"
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["original", "augmented"], default="augmented")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--eval-countries", type=int, default=8, help="0 evaluates every country; default is an 8-country smoke subset")
    parser.add_argument("--max-new-bytes", type=int, default=768)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/geo")
    args = parser.parse_args()
    augmented = args.profile == "augmented"
    args.steps = args.steps if args.steps is not None else (5000 if augmented else 4000)
    args.batch = args.batch if args.batch is not None else (16 if augmented else 12)
    args.threads = args.threads if args.threads is not None else (3 if augmented else 2)
    args.config = args.config or ROOT / "configs" / ("geo-augmented.json" if augmented else "geo.json")
    if min(args.steps, args.threads, args.batch, args.max_new_bytes) < 1 or args.lr <= 0 or args.eval_countries < 0:
        parser.error("steps, threads, batch, max-new-bytes and lr must be positive; eval-countries cannot be negative")
    facts = json.loads((ROOT / "datasets/geo/facts.json").read_text(encoding="utf-8"))
    config = json.loads(args.config.read_text(encoding="utf-8"))
    records = [t.format(name) + answer + "\n" for name, answer in facts.items() for t in TRAIN]
    if augmented:
        records += [t.format(name) + answer + "\n" for name, answer in facts.items() for t in EXTRA]
    prompts = {r.split(">", 1)[0] + ">" for r in records}
    assert not any(t.format(name) in prompts for name in facts for t in HELD_OUT + BLIND)
    if any(len(r.encode()) > config["c"] + 1 for r in records):
        parser.error("context is too short for the training records")
    args.output.mkdir(parents=True, exist_ok=True)
    corpus = "".join(records).encode()
    (args.output / "corpus.txt").write_bytes(corpus)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model = LM(**config).cpu()
    start = time.perf_counter()
    # Each 500-step phase starts a fresh AdamW optimizer. Only the weights persist.
    # The 6000-step comparison uses a separately seeded third phase.
    phases = []
    for offset in range(0, args.steps, 500):
        if offset == 4000 and not augmented:
            torch.manual_seed(args.seed + 1)
        rate = args.lr * (1 if offset < 2000 else .5 if offset < 4000 else .25)
        count = min(500, args.steps - offset)
        model.fit(records, steps=count, batch=args.batch, lr=rate, separator=ord(">"))
        phases.append({"start_step": offset + 1, "steps": count, "lr": rate})
    elapsed = time.perf_counter() - start
    model.eval()
    torch.save({"config": config, "state_dict": model.state_dict()}, args.output / "geo.pt")
    result = {
        "training_profile": args.profile, "training_templates": len(TRAIN) + (len(EXTRA) if augmented else 0), "dataset_language": "en", "dataset_version": "geo-world-v1", "offset_reference_dates": ["2026-01-15", "2026-07-15"], "max_new_bytes": args.max_new_bytes, "config": config, "seed": args.seed, "steps": args.steps, "batch": args.batch,
        "lr": args.lr, "phases": phases, "optimizer_reset_every": 500, "answer_separator": 62, "phase_3_seed": args.seed + 1 if args.steps > 4000 and not augmented else None, "threads": args.threads, "parameters": sum(p.numel() for p in model.parameters()),
        "train_seconds": elapsed, "records": len(records), "corpus_bytes": len(corpus),
        "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
        "torch": torch.__version__, "platform": platform.platform(), "splits": {},
    }
    preferred = ["Spain", "Portugal", "India", "Nepal", "Australia", "Russia", "United States", "Japan"]
    names = list(dict.fromkeys([name for name in preferred if name in facts] + list(facts)))
    evaluation_names = names[:args.eval_countries] if args.eval_countries else names
    result["evaluation_countries"] = evaluation_names
    for group, templates in [("seen", TRAIN[:1]), ("held_out_templates", HELD_OUT)]:
        rows = []
        for template in templates:
            for name in evaluation_names:
                answer = facts[name]
                prompt = template.format(name)
                output = model.generate(prompt, steps=args.max_new_bytes)
                rows.append({"prompt": prompt, "expected": answer, "output": output, "exact": output == answer})
        result["splits"][group] = {"correct": sum(r["exact"] for r in rows), "total": len(rows), "rows": rows}
    (args.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: v[m] for m in ("correct", "total")} for k, v in result["splits"].items()}, indent=2))

if __name__ == "__main__":
    main()
