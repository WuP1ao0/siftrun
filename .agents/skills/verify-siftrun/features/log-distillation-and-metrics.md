# Log distillation and metrics

`log_and_metrics` returns bounded, distilled log views, full-text or substring search matches, cursor pages, extracted metrics, anomaly counts, compression stats, and raw artifact references for one experiment.

## Sub-features

- `log-summary` returns distilled traceback lines and latest metrics for fast failure triage.
- `log-search` finds matching log lines by `query` using SQLite FTS5 with a substring fallback. It accepts an optional `stream` filter.
- `log-tail` returns log chunk views in sequence order and pages forward using `cursor`.
- `log-metrics` returns latest metric points, optional `metric_names` filtering, special values, and anomaly flags.
- `log-cursor` returns `truncation_meta.next_cursor` when more items remain. The opaque format is `seq:<u64>` or `seq:<u64>:<chunk_id>`.
- `log-artifact` returns `data.artifact_ref` pointing to `.siftrun/artifacts/<exp_id>.raw.log`.
- `log-budget` keeps every response at or below 4096 bytes by trimming log lines and metrics and reporting `truncated: true`.

## How to get to it (user POV)

- Call the MCP tool `log_and_metrics` with `exp_id` and `mode`.
- Choose `mode: "summary"` first to see distilled tracebacks and latest metrics.
- Choose `mode: "search"` with `query` and optional `stream` to find a marker or error string.
- Choose `mode: "tail"` with optional `stream` and `cursor` to inspect log lines in order.
- Choose `mode: "metrics"` with optional `metric_names` to read metric points.

## Driving it with siftrun-mcp stdio

Preconditions:

- The server is running on workspace `$WS` with `--workspace "$WS"`.
- The MCP session has completed `initialize` and `notifications/initialized`.
- `EXP_ID` is the `data.exp_id` value from an `exp_submit` run that completed with the sample training output. Use the sample command from [exp-submit-and-bounded-wait.md](./exp-submit-and-bounded-wait.md) with `run_audit: false`.
- The run produced stdout with `loss=0.412`, `acc=89.5`, and `SMOKE_FTS_MARKER`.

- **Summary first.** Send this frame. The response has `data.mode: "summary"`, `data.exp_id`, `data.compression` with `raw_bytes`, `compacted_bytes`, `compression_ratio`, and `has_fatal_trace`, `data.log_lines` with compacted lines, `data.metrics` with the latest points, `data.anomalies_detected`, and `data.artifact_ref` equal to `.siftrun/artifacts/<exp_id>.raw.log`. `data.compression.raw_bytes` is greater than `data.compression.compacted_bytes` for ANSI progress noise.

```json
{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"log_and_metrics","arguments":{"exp_id":"$EXP_ID","mode":"summary","limit":20}}}
```

- **Metrics query.** Send this frame. The response has `data.mode: "metrics"`, `data.log_lines: []`, and `data.metrics` containing `loss` with `value_f64: 0.412` and `acc` with `value_f64: 89.5`. Each item has `name`, optional `step` and `epoch`, optional `unit`, and `is_anomaly`. `data.anomalies_detected` counts anomaly items in the returned page.

```json
{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"log_and_metrics","arguments":{"exp_id":"$EXP_ID","mode":"metrics","metric_names":["loss","acc"],"limit":20}}}
```

- **Full-text search.** Send this frame. `data.mode` is `"search"`, `data.log_lines` has at least one item whose `text` contains `SMOKE_FTS_MARKER`, and `data.metrics` is empty. With `stream: "stdout"`, returned lines have `stream: "stdout"`. If `truncation_meta.next_cursor` is present, resend the same frame with `"cursor"` set to that string to read the next page.

```json
{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"log_and_metrics","arguments":{"exp_id":"$EXP_ID","mode":"search","query":"SMOKE_FTS_MARKER","stream":"stdout","limit":10}}}
```

- **Tail with cursor.** Send this frame. `data.mode: "tail"` returns compacted log line views with `seq`, `stream`, and `text`. When `truncation_meta.next_cursor` exists, send another `tail` request with `cursor` set to that exact string and `limit: 20`. Repeat until `next_cursor` is absent. Do not construct cursor strings by hand.

```json
{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"log_and_metrics","arguments":{"exp_id":"$EXP_ID","mode":"tail","stream":"stdout","limit":20}}}
```

- **Fatal traceback summary.** Submit a command that writes a Python traceback to stderr and exits 1, then call `log_and_metrics` with `mode: "summary"` on the new `exp_id`. Confirm `data.compression.has_fatal_trace: true`, `data.log_lines` includes the distilled traceback lines, and the artifact file contains the raw stderr traceback.

- **Validation errors.** Send `mode: "search"` without `query` and expect `INVALID_INPUT`. Send `limit: 0` and expect `INVALID_INPUT`. Send `cursor: "bad"` and expect `INVALID_INPUT`. Send an unknown `exp_id` and expect `NOT_FOUND`.

- **Special metric values.** Submit a command that prints `step=1 loss=nan acc=inf` and extract metrics with `mode: "metrics"`. Expect `value_f64` absent, `special_value: "nan"` or `"pos_inf"`, and `is_anomaly: true` on those points.

- **Proof.** Save the four mode responses under `$EVIDENCE_DIR`. Confirm every `result.content[0].text` is at most 4096 bytes, stdout has zero stray bytes, and `.siftrun/state.sqlite3` has matching `log_chunks` and `metrics` rows. Open `.siftrun/artifacts/<exp_id>.raw.log` and confirm the original ANSI progress bytes and marker are present.

## Gotchas

- `mode` values are exact lowercase strings: `summary`, `metrics`, `search`, and `tail`. Other values fail tool argument validation.
- `summary` is a distilled view, not the full log. It returns selected traceback lines and latest metrics. Use `tail` or the raw artifact when you need every raw line.
- `search` requires a non-empty `query` after trimming. Whitespace-only queries return `INVALID_INPUT`.
- `limit` defaults to 20. Zero returns `INVALID_INPUT`. Values above 100 are clamped to 100 instead of rejected.
- `next_cursor` is opaque. Pass it back unchanged. Invalid cursor formats return `INVALID_INPUT` with a message that names the accepted `seq:<u64>` and `seq:<u64>:<chunk_id>` forms.
- The raw artifact defaults to `.siftrun/artifacts/<exp_id>.raw.log`. The server appends at most 64 MiB and then appends `[siftrun] raw artifact truncated at 67108864 bytes`. A run with no stdout or stderr may create no raw artifact file.
- Envelopes trim `log_lines` before `metrics`. When a page is trimmed, `truncated: true` and `truncation_meta.omitted_items` show how much was removed. Continue from `next_cursor` for search and tail modes.
- NaN and infinity metrics use `special_value` with an absent `value_f64` field. Assert the special value and `is_anomaly`, not a numeric value.
