# Geo v0.2 (English)

Eight country records: capital (English label), international telephone calling code and selected IANA country time-zone identifiers. Values are factual; the original selection, formatting and question templates are dedicated to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) to the extent rights are held by project contributors. No third-party software is relicensed.

Provenance: the initial facts were assembled using [CountryInfo](https://github.com/porimol/countryinfo) for calling codes, English capital labels and [pytz](https://pypi.org/project/pytz/) 2026.2 country_timezones for IANA identifiers. See also [IANA tz database](https://www.iana.org/time-zones). This snapshot is committed rather than downloaded at runtime. Third-party sources retain their respective licenses.

The training script generates 14 English prompt templates per country (112 records); three different English templates per country are held out (24 evaluation examples). The corpus contains 7,278 UTF-8 bytes. Country and capital labels use ASCII English spellings; IANA identifiers remain unchanged. The held-out split tests wording, not unseen geographic facts. No data are retrieved during model inference. A country can have multiple IANA zones with the same current UTC offset; dependent territories are not exhaustively represented. This is not a trusted geographic reference.

Format: `question >capital|calling code|zone1,zone2,...\n`. The output is intentionally compact.
