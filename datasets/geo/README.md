# Geo World v1

**Dataset creator:** [Eduardo J. Barrios (edujbarrios)](https://github.com/edujbarrios).

Geo World was created for 25LinesLM by compiling and transforming openly licensed source data into a compact, reproducible language-model training dataset. The original source providers retain their attribution and applicable licenses.

The open dataset contains 197 English-language country/entity profiles: 193 UN member states, the Holy See (Vatican City) and Palestine (UN observers), plus Taiwan and Kosovo. This is a practical dataset scope, not a statement on recognition. Dependent territories are not included as separate profiles, and overseas zones listed under other territory codes are not included in the parent country's record.

## Format

`country: "capital(s)|calling_code|offset:zone1,zone2;offset:zone3"`

Offsets are **snapshots at 12:00 UTC on 2026-01-15 and 2026-07-15**, in that order. If equal, one offset is shown. If different, the offsets are separated by a slash. These are not exhaustive annual transitions or live offsets. IANA identifiers sharing the same pair are grouped, with commas between identifiers and semicolons between groups. Multiple capitals from the source are separated by a slash. Calling codes are E.164 country codes (shared +1 and +7 are not expanded to area codes); Vatican City uses +39. Kosovo uses Europe/Belgrade as a time-rule proxy because the pinned IANA country table has no XK entry. The source's capital labels are retained, including diacritics; they are not a political endorsement. Some jurisdictions have disputed or changing capital designations.

## Sources and license

- Country names, capitals, calling codes and UN membership: [mledoze/countries, pinned commit](https://github.com/mledoze/countries/tree/f25f71e68111ea6f28144aa7dd83a56685419057), licensed under ODbL 1.0.
- Zone mapping: [IANA tzdb 2026b zone.tab](https://github.com/eggert/tz/blob/2026b/zone.tab), via pytz 2026.2. Offsets computed with the same pinned tzdb. IANA data are public domain.
- The derived facts.json database is distributed under [ODbL 1.0](LICENSE-ODbL.md), with attribution to mledoze/countries and contributors. Code remains MIT. Do not remove attribution when redistributing the database or generated corpus. The project's original question templates remain CC0 to the extent contributors hold the rights.

Rebuild the snapshot (internet required only for rebuilding, not training):

```bash
python -m pip install pytz==2026.2
python datasets/geo/build_dataset.py
```

The default augmented profile generates 34 English templates per entity (6,698 training examples). The original 14-template corpus (2,758 training examples) remains reproducible with `--profile original`. Three different templates per entity provide 591 potential held-out prompts, and one seen template provides 197 recall prompts. An additional three templates (591 prompts) are reserved for the additional wording test, excluded from training and checkpoint selection. The default experiment evaluates an eight-country subset to limit CPU cost; use --eval-countries 0 for full evaluation. Same facts across all splits; this tests wording, not unseen countries.

The snapshot has 353 country-to-zone assignments (including the Kosovo proxy), 635,161 UTF-8 training bytes in the augmented profile, and a longest training record of 818 bytes (original profile: 243,297 bytes and 800-byte longest record) including the newline. Not an authoritative geographic or timekeeping reference.
