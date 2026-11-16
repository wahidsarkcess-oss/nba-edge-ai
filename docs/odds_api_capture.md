# The Odds API: capture, validation and confirmed import (Phase E5b)

> **Status:** no genuine provider response has been seen yet; every test uses synthetic responses and mocked HTTP.
> E5c added an HTTPS transport and the guarded `odds-api-capture-once` command (below). Neither has made a real
> request. They stay inert without the explicit approval flag and the key variable.

## Workflow

```
capture()  (library only, injected transport)  ->  <id>.response.json + <id>.meta.json
odds-api-validate <id>.meta.json               ->  <id>.validation.json   (read-only)
odds-api-import <id>.meta.json --report <id>.validation.json --confirm <sha[:12]>   (writes, needs approval)
odds-api-quota                                 ->  credit ledger status (read-only)
```

Run the CLI as `python -m nba_edge.totals.cli <command> …`. Set `NBA_EDGE_DB_PATH` to pick the database.

## Capture file format

Captures live in `NBA_EDGE_ODDS_CAPTURE_DIR` (default `<project>/data/odds_captures/the_odds_api/`, git-ignored).
Each capture consists of two files:

| File | Content |
|---|---|
| `<capture_id>.response.json` | response bytes exactly as received |
| `<capture_id>.meta.json` | `schema` `nba_edge.odds_api_capture`, `schema_version` 1, `capture_id`, `provider`, `endpoint` (`GET /v4/sports/basketball_nba/odds`), `request` (parameters), `redacted_params` (names only), `retrieved_at_utc`, `http_status`, `quota_headers` (only `x-requests-remaining/used/last`), `raw_file`, `raw_sha256`, `raw_size_bytes`, `transport` |

- **Capture ID:** `oddsapi_<retrieval time YYYYMMDDTHHMMSSZ>_<first 12 hex of raw sha256>`. It uses safe characters
  only, so it can't be used for path traversal.
- **No overwriting:** files are created exclusively. An existing capture is never overwritten (`CaptureConflict`).
- **Integrity:** validation recomputes the hash. Metadata whose hash or size disagrees with the raw file is rejected.
  So is a renamed file, or a `raw_file` pointing elsewhere.

## Validation rules

| Area | Rules |
|---|---|
| File | metadata schema; capture_id, file names and raw sha256/size agree; provider; endpoint; HTTP 200; quota headers only |
| Request | `sport=basketball_nba`, `markets=totals`, `oddsFormat=decimal`, `dateFormat=iso`; regions **or** bookmakers (not both); known regions; no credential-like names |
| Retrieval time | explicit timezone; not in the future |
| Content | E5a adapter rules (see below) |
| Per (event, bookmaker) | bookmaker requested and titled; provider timestamp checks (see below); shared E1 pair rules (line 150–300 in 0.5 steps, decimal price ≤ 10, overround 1.00–1.15); mapped to a stored fixture by the existing `map_event` (orientation, ±3 h tipoff, ambiguity); retrieved before tipoff |

**E5a adapter rules:**
- NBA only, full-game totals only.
- Exactly one Over and one Under on one line.
- Decimal prices given as JSON numbers.
- Bookmakers must be on the allowlist.
- Team names must match exactly.
- Duplicate events and duplicate bookmakers are rejected.
- Props, extra totals markets and odd outcome names are rejected.
- Moneyline and spreads are ignored; only their names are kept.

**Provider timestamp checks:**
- The provider `last_update` must be present and carry an explicit timezone.
- It may be at most **60 s** later than our retrieval time.
- It may be at most **5 min** older than our retrieval time. The limit is set by
  `NBA_EDGE_ODDS_API_MAX_PROVIDER_AGE_MINUTES` or `--max-age-minutes`, and is recorded in the report.

**Eligibility:** a capture is eligible only with no file error, **no rejected item** and at least one accepted totals
market. The report also includes the per-event mapping, bookmaker identities, provider ages and quota information.
Its `report_digest` covers everything that decides eligibility, but not the validation time. Validating an
unchanged capture twice therefore gives the same digest.

## Timestamp meanings

| Name | Meaning |
|---|---|
| provider `last_update` (market level) | when **the provider** last saw the market — not the bookmaker's quote time |
| `retrieved_at_utc` (= snapshot `captured_at_utc`) | when **our process** received the response — never proof that a price changed then |
| prediction-time observation | E3/E4 rules (decision ≤ prediction time, closing ≤ 60 min before tipoff) — unchanged |

A stale market doesn't become valid just because it was retrieved recently.

## Quota and credits

**Estimate:** `markets × regions`, where an explicit bookmaker list counts as one region per started group of
10 bookmakers. The documented rule was read on 2026-11-16 and is not yet confirmed by a real response. Requests naming
both regions and bookmakers are refused.

**Budget:**
- `NBA_EDGE_ODDS_API_DAILY_CREDIT_CEILING` (default 20 per UTC day).
- `NBA_EDGE_ODDS_API_RESERVED_CREDITS` (default 50): this many provider credits must remain, judged from the last
  `x-requests-remaining` seen.

**Ledger:** `NBA_EDGE_ODDS_QUOTA_LEDGER` (default `<project>/data/odds_quota/the_odds_api_ledger.json`), kept
separate from the NBA database.
- **Append-only:** a `reserve` entry is written before a request and a `settle` entry after it. The header cost
  replaces the estimate if it was supplied.
- **Atomic and locked:** writes replace the file atomically, under an exclusive lock file.
- **Checksummed:** a corrupt or edited ledger blocks requests and is never reset automatically.
- **Durable:** usage survives restarts. An unsettled reservation keeps counting its estimate.

There is no top-up or payment mechanism.

## Import confirmation

`odds-api-import` refuses unless all of these hold:
1. An explicit `--confirm` equal to the first 12 hex characters of the raw sha256.
2. The capture passes the integrity checks.
3. The report:
   - is untampered (its digest matches);
   - comes from the current validator version (`e5b-1`);
   - matches this capture's capture_id, raw sha256 **and** metadata sha256;
   - is eligible (zero rejected items, at least one accepted market).

It then takes the pipeline lock, validates again (the result must be identical), and stores the capture through the
existing ingestion.

**Provenance:**
- Each snapshot payload has a `capture` block: capture_id, raw sha256, endpoint, retrieval time and HTTP status.
- `pipeline_runs`/`pipeline_operations` (operation `totals_odds_api_import`, source `odds_api_capture`) record the
  request, the retrieval time, the provider `last_update` range, the quota headers and the report digest.

**Idempotent:** a capture already imported is reported as `already_imported` and nothing is written.

**Failures:** they roll back the snapshot transaction, close the refresh-log row as failed, record the failed run
and release the lock.

## Secret handling

- Credential-like request parameters (`apiKey`, `token`, `secret`, `auth*`, …) are removed before archiving. Only
  their names are kept.
- `capture()` refuses them outright.
- Only the three quota headers are kept. `Authorization`, cookies and everything else are dropped.
- Secrets never appear in metadata, reports, logs or file names. Tests check this.

**E5c additions:**
- The transport (`nba_edge/markets/providers/odds_api_transport.py`) reads the key from `NBA_EDGE_ODDS_API_KEY`
  at call time.
  - It sends the key only in the documented `x-api-key` header, never in the URL.
  - Its `repr` shows only the variable name.
  - It refuses redirects, so the header can't be forwarded to another host.
- Network failures become a fixed category (`timeout`, `connection_error`, `tls_error`, …) and the original exception
  is discarded.
- `capture()` records only classified error codes. The quota ledger rejects any free-text error, storing it as
  `unclassified_error`.
- If the configured key appears in a response or in the metadata, nothing is written (fail closed).

## One genuine request (`odds-api-capture-once`, E5c)

```
python -m nba_edge.totals.cli odds-api-capture-once --bookmakers <1-10 allowlisted keys> --approve-one-request
       [--capture-dir DIR] [--ledger FILE] [--window-hours 36]
```

The command refuses before any network access unless all of these hold:
- `--approve-one-request` is given;
- the capture folder and ledger are set explicitly (options or `NBA_EDGE_ODDS_CAPTURE_DIR` /
  `NBA_EDGE_ODDS_QUOTA_LEDGER`); there is no default location;
- 1–10 distinct allowlisted bookmaker keys are given;
- the window is 1–72 h;
- `NBA_EDGE_ODDS_API_KEY` is set.

Then it makes one quota-guarded request with no retry. The request is always `markets=totals`, `oddsFormat=decimal`
and `dateFormat=iso`, with `commenceTimeFrom` = now and `commenceTimeTo` = now + window. Exit codes: 0 for HTTP 200,
4 for any other HTTP status (still archived), 3 for a refusal or failure.

## What E5b does not do

- No network requests (E5c added the guarded transport and command).
- No API key handling (E5c: environment variable only, used by the transport).
- No scheduled collection.
- No real odds imported and no live database writes.
- No predictions or comparisons.

## To review in E5c (first genuine response)

1. The real JSON shape of NBA full-game totals: the six `ASSUMPTIONS` in
   `nba_edge/markets/providers/the_odds_api.py` (Over/Under names, `point`, decimal prices, market `last_update`,
   team names including the Clippers, stable event ids).
2. The real quota headers and whether `x-requests-last` matches the estimate (1 credit for totals with ≤ 10
   bookmakers).
3. Whether in-play or already-started events appear. Any such event makes the capture ineligible, so a request may
   need `commenceTimeFrom` (not yet verified for this endpoint).
4. How old the provider `last_update` values typically are, compared with the 5-minute limit.
5. The bookmaker keys and titles returned, compared with the allowlist and identity regions.
