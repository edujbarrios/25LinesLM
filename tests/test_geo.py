import json
import re
from pathlib import Path

from experiments.train_geo import TRAIN, HELD_OUT, EXTRA, BLIND

ROOT = Path(__file__).resolve().parents[1]

def test_world_geo_snapshot():
    facts = json.loads((ROOT / "datasets/geo/facts.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "configs/geo.json").read_text())
    assert len(facts) == 197
    assert len(TRAIN) == 14 and len(HELD_OUT) == 3
    assert not set(TRAIN) & set(HELD_OUT)
    records = [t.format(name) + value + "\n" for name, value in facts.items() for t in TRAIN]
    assert len(records) == 2758
    assert len("".join(records).encode()) == 243297
    assert max(map(lambda s: len(s.encode()), records)) == 800
    assert all(len(s.encode()) <= config["c"] + 1 for s in records)
    count = 0
    for value in facts.values():
        capital, code, groups = value.split("|")
        assert capital and re.fullmatch(r"\+\d{1,3}", code)
        assigned = []
        for group in groups.split(";"):
            match = re.fullmatch(r"(UTC[+-]\d{2}:\d{2})(/UTC[+-]\d{2}:\d{2})?:(.+)", group)
            assert match
            assigned.extend(match.group(3).split(","))
        assert len(assigned) == len(set(assigned))
        count += len(assigned)
    assert count == 353
    assert "UTC+05:45:Asia/Kathmandu" in facts["Nepal"]
    assert "UTC+00:00/UTC+01:00:Atlantic/Canary" in facts["Spain"]


def test_augmented_geo_corpus():
    import hashlib
    facts = json.loads((ROOT / "datasets/geo/facts.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "configs/geo-augmented.json").read_text())
    records = [t.format(name) + value + "\n" for templates in (TRAIN, EXTRA) for name, value in facts.items() for t in templates]
    assert len(set(TRAIN + EXTRA)) == 34
    assert not set(TRAIN + EXTRA) & set(HELD_OUT + BLIND)
    assert len(records) == 6698
    assert len("".join(records).encode()) == 635161
    assert hashlib.sha256("".join(records).encode()).hexdigest() == "6e6a80e1da0a72be0ad9f5cd33f5789f830a5a9d7510d8773caad0dd4c20a014"
    assert max(len(r.encode()) for r in records) == 818
    assert all(len(r.encode()) <= config["c"] + 1 for r in records)
