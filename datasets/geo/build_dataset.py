"""Rebuild the public Geo snapshot from pinned open data; not needed to train."""
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

import pytz

SOURCE = "https://raw.githubusercontent.com/mledoze/countries/f25f71e68111ea6f28144aa7dd83a56685419057/countries.json"
DATES = [datetime(2026, 1, 15, 12, tzinfo=timezone.utc), datetime(2026, 7, 15, 12, tzinfo=timezone.utc)]
OUTPUT = Path(__file__).with_name("facts.json")

def utc_offset(zone, instant):
    minutes = int(instant.astimezone(pytz.timezone(zone)).utcoffset().total_seconds() // 60)
    hours, remainder = divmod(abs(minutes), 60)
    return f"UTC{'-' if minutes < 0 else '+'}{hours:02d}:{remainder:02d}"

def build(countries):
    if pytz.OLSON_VERSION != "2026b":
        raise RuntimeError("Install pytz==2026.2 to reproduce the pinned IANA snapshot")
    facts = {}
    selected = [c for c in countries if c["unMember"] or c["cca2"] in {"PS", "VA", "TW", "XK"}]
    for country in sorted(selected, key=lambda c: c["name"]["common"]):
        code = country["cca2"]
        zones = ["Europe/Belgrade"] if code == "XK" else sorted(pytz.country_timezones[code])
        groups = {}
        for zone in zones:
            first, second = (utc_offset(zone, day) for day in DATES)
            label = first if first == second else first + "/" + second
            groups.setdefault(label, []).append(zone)
        root = country["idd"]["root"]
        calling = "+39" if code == "VA" else root if root in {"+1", "+7"} else root + country["idd"]["suffixes"][0]
        capitals = "/".join(country["capital"])
        facts[country["name"]["common"]] = "|".join([capitals, calling, ";".join(k + ":" + ",".join(v) for k, v in groups.items())])
    if len(facts) != 197:
        raise ValueError("Unexpected country count")
    return facts

if __name__ == "__main__":
    with urlopen(SOURCE, timeout=60) as response:
        facts = build(json.load(response))
    OUTPUT.write_text(json.dumps(facts, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(facts)} country profiles to {OUTPUT}")
