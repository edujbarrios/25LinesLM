"""Evaluate all Geo country profiles using greedy generation, without retrieval."""
import argparse
import csv
import hashlib
import json
import platform
import re
import resource
import statistics
import time
from pathlib import Path
import torch
try:
    from lineslm import LM
except ModuleNotFoundError:
    from core import LM

SEEN = "Capital of {}? >"
HELD = ["Tell me about {} >", "Which code does {} use? >", "Capital and time zones of {} >"]
GROUP = re.compile(r"(UTC[+-]\d{2}:\d{2})(/UTC[+-]\d{2}:\d{2})?:(.+)")


def parse_zones(value):
    pairs = {}
    for group in value.split(";"):
        m = GROUP.fullmatch(group)
        if not m:
            return {}
        offsets = (m[1], m[2][1:] if m[2] else m[1])
        for zone in m[3].split(","):
            if not re.fullmatch(r"[A-Za-z_+\-]+(?:/[A-Za-z0-9_+\-]+)+", zone) or zone in pairs:
                return {}
            pairs[zone] = offsets
    return pairs


def score(expected, output):
    ec, ep, ez = expected.split("|")
    fields = output.split("|")
    oc, op, oz = (fields + [""] * 3)[:3]
    e, o = parse_zones(ez), parse_zones(oz)
    common = set(e) & set(o)
    return dict(exact=output == expected, capital=oc == ec, calling_code=op == ep,
                zones=bool(o) and set(e) == set(o), offsets=bool(o) and set(e.values()) == set(o.values()),
                zone_offset_pairs=bool(o) and e == o,
                valid_format=len(fields) == 3 and bool(oc) and bool(re.fullmatch(r"\+\d{1,3}", op)) and bool(o),
                zone_recall=len(common) / len(e), zone_precision=len(common) / len(o) if o else 0)


@torch.inference_mode()
def generate_batch(model, prompts, max_bytes):
    """Right-pad causal inputs and stop at LF, which core.generate discards."""
    sequences = [list(p.encode()) for p in prompts]
    outputs = [bytearray() for _ in prompts]
    active = list(range(len(prompts)))
    for _ in range(max_bytes):
        if not active:
            break
        windows = [sequences[i][-model.pos.num_embeddings:] for i in active]
        lengths = [len(w) for w in windows]
        size = max(lengths)
        x = torch.tensor([w + [0] * (size - len(w)) for w in windows])
        next_ids = model(x)[torch.arange(len(active)), torch.tensor(lengths)-1].argmax(-1).tolist()
        remaining = []
        for i, token in zip(active, next_ids):
            if token != 10:
                sequences[i].append(token)
                outputs[i].append(token)
                remaining.append(i)
        active = remaining
    return [bytes(o).decode(errors="replace") for o in outputs]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("runs/geo/geo.pt"))
    p.add_argument("--corpus", type=Path, default=Path("runs/geo/corpus.txt"))
    p.add_argument("--output", type=Path, default=Path("25LinesLM_Bench/results"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-new-bytes", type=int, default=768)
    p.add_argument("--cached", action="store_true", help="Use evaluation-only KV cache after equivalence checks")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = LM(**ck["config"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    facts = {}
    corpus = args.corpus.read_bytes()
    for line in corpus.decode().splitlines():
        if line.startswith("Capital of ") and "? >" in line:
            name, expected = line[len("Capital of "):].split("? >", 1)
            facts[name] = expected
    assert len(facts) == 197
    cases = [("seen" if i == 0 else "held_out", name, template.format(name), answer) for i, template in enumerate([SEEN] + HELD) for name, answer in facts.items()]
    checks = [SEEN.format(name) for name in ("Spain", "India", "United States", "Nepal", "Japan", "Brazil", "France", "Russia", "Australia", "Canada", "Mexico", "Portugal", "Italy", "Germany", "China", "Ecuador")]
    decode = generate_batch
    if args.cached:
        from cached_bench import cached_generate
        decode = cached_generate
    assert decode(model, checks, 96) == [model.generate(p, steps=96) for p in checks]
    rows = []
    start = time.perf_counter()
    for j in range(0, len(cases), args.batch):
        block = cases[j:j+args.batch]
        outputs = decode(model, [c[2] for c in block], args.max_new_bytes)
        rows.extend(dict(split=c[0], country=c[1], prompt=c[2], expected=c[3], output=o, **score(c[3], o)) for c, o in zip(block, outputs))
        print(f"{len(rows)}/{len(cases)}", flush=True)
    elapsed = time.perf_counter() - start
    summary = {}
    keys = ["exact", "capital", "calling_code", "zones", "offsets", "zone_offset_pairs", "valid_format"]
    for split in ("seen", "held_out", "all"):
        subset = [r for r in rows if split == "all" or r["split"] == split]
        summary[split] = dict(total=len(subset), **{k: sum(r[k] for r in subset) for k in keys},
                              mean_zone_recall=statistics.mean(r["zone_recall"] for r in subset),
                              mean_zone_precision=statistics.mean(r["zone_precision"] for r in subset))
    result = dict(config=ck["config"], parameters=sum(p.numel() for p in model.parameters()),
                  corpus_sha256=hashlib.sha256(corpus).hexdigest(), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                  torch=torch.__version__, platform=platform.platform(), threads=args.threads, batch=args.batch, max_new_bytes=args.max_new_bytes,
                  evaluation_seconds=elapsed, peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  decoding_equivalence_checks=len(checks), cached=args.cached, summary=summary)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
    with (args.output / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
