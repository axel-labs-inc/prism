# Axel Prism Live Protocol v1

A local read-only telemetry tap for connecting any LLM inference engine to Axel Prism.

Serve only a sanitized, authorized run. Keep prompts, account IDs, unrelated sessions, and credentials out of telemetry frames. On shared machines or remote hosts, place Prism behind an authenticated same-origin proxy or explicit origin allowlist (the local mock server uses open CORS strictly on loopback `127.0.0.1`).

---

## Quick Test (Node 22+)

```sh
node server.mjs --mock --profile qwen4 --port 8000
# Open http://127.0.0.1:8000/?live=http://127.0.0.1:8000
```

Use `--profile nvme-3tier` for the 3-tier memory residency view, or `--poll-only` to test HTTP poll fallback. Inspect a raw delta frame directly:

```sh
curl -s 'http://127.0.0.1:8000/v1/prism/poll?since=0&events_since=0&compact=1'
```

See the executable schema validator in [protocol/validator.mjs](../protocol/validator.mjs), the Node simulator in [server.mjs](../server.mjs), the Python producer in [examples/python_producer.py](../examples/python_producer.py), and the OpenAI-compatible bridge in [examples/openai_proxy.mjs](../examples/openai_proxy.mjs).

---

## Wire Contract

### Endpoints

- `GET /v1/prism/stream?since=0&events_since=0&compact=1&states_hash=&boot_id=`
  - Responds with `Content-Type: text/event-stream`, UTF-8, unbuffered (`X-Accel-Buffering: no`).
  - Flushes a default SSE message (`data: <json>\n\n`) every `33–67 ms` while active, plus an empty-delta keepalive on idle so the client watchdog stays healthy.
  - Return `204` or close SSE to fall back cleanly to HTTP polling.
- `GET /v1/prism/poll?since=0&events_since=0&compact=1&states_hash=&boot_id=`
  - Responds with `Content-Type: application/json` containing a single delta object.
  - Clients poll one request at a time with bounded retry backoff.
- `/v1/atlas/stream` and `/v1/atlas/poll` are supported as backward-compatible aliases.

### Identity & Topology

Every delta carries fixed per-boot identity strings:

| Field | Description |
|---|---|
| `boot_id` | Unique identifier for this engine process / run. A restart produces a new `boot_id`, resetting client cursors cleanly. |
| `truth` | Exactly `"LIVE ENGINE"` (real inference telemetry) or `"SIMULATED LIVE"` (synthetic simulator). Never inferred from transport. |
| `mode` | `"qwen4"` selects the 3D Backbone view for Qwen4-35B-A3B (`40` layers, `8/256` experts); `"nvme-3tier"` selects the residency tier view; other custom strings select the topology-adaptive explorer. |
| `model`, `rev`, `hardware` | Non-empty display strings identifying the model, engine revision, and hardware. |
| `layers` | Ordered list of layer type labels (e.g. `["GDN", "GDN", "GDN", "QSA", ...]` or `["MoE", ...]`, `1–256` layers). |
| `experts` | Integer expert bank width (`1–65536`; use `1` for dense models). |
| `topK` | Integer routed experts per token (`1–min(64, experts)`). |

> Only `Qwen4-35B-A3B-FP8` (`40` layers `30 GDN / 10 QSA`, `256` experts, `topK = 8`) renders the Qwen4-specific 3D GDN/QSA plate geometry. Other topologies render the topology-adaptive tier/inspector view rather than fabricating Qwen4 geometry.

### Cursors & Delta Rows

- `route_seq` and `event_seq`: monotonically increasing integer cursors through the latest delivered row.
- `routes[]`: ordered token rows with `seq > since` and monotonic microsecond timestamps `tUs`.
- Each route row contains:
  - **Required:** `seq`, `tUs`, `token` (token position), and either `routes` (array of length `layers.length`, each either `null` or a list of `topK` unique expert IDs) **or** `packed` (standard padded Base64 of layer-major unsigned expert IDs — 1 byte/ID when `experts <= 256`, 2 bytes little-endian when `experts > 256`; omit `packed` when any layer is `null`).
  - **Optional:**
    - `weights`: per-layer normalized routing weights aligned with `routes` (`null` for missing layers).
    - `text`, `id`: decoded token text and vocabulary ID.
    - `spec`: `"accepted"`, `"target"`, or `"unknown"`.
    - `vector`: 64 finite signed floats sampling the residual activation.
    - `probs`: up to 5 ordered `{ "text": "...", "p": 0.42 }` pairs (`sum <= 1.0`).
    - `parents`, `nodeText`, `verdicts`: speculative decoding tree (up to 16 nodes; `parents[0] == -1`; `verdicts[0] == "root"`, others `"accepted" | "pruned" | "unknown"` with at most one accepted chain).
    - `slices`: optional per-layer micro-tensor samples keyed by zero-based layer index (`logits`, `sharedGate`, `channels` of 512 floats, GDN `surface` of `128×128` floats + `head`/`alpha`/`beta`, `mixer` of 16 floats, QSA `pages` of 512 intensities). Omit any unsampled tensor; the viewer renders unsampled cutaways explicitly as schematic.
    - `stats`: `{ tokS, acceptedLen, roundMs, draftKV, gpuHits, ramHits, promotions, swapBytes }` (all optional non-negative numbers).
    - `stateHash`: hex hash matching `states_hash` valid at that token.
- `events[]`: ordered `{ seq, tUs, message }` log entries (`seq > events_since`).
- `states_hash` and optional `states: { tiers: "..." }`: per-expert residency string of length `layers.length * experts` using `'G'` (GPU), `'R'` (Host RAM), `'N'` (NVMe), or `'?'` (unknown). Use `"0"` and omit `states` when residency is unavailable.

---

## Zero-Overhead Producer Seam

To keep detached inference at **0% overhead**:

```text
subscribe(session) -> lease + bounded ring buffer
on host completion (only while leased):
    enqueue immutable copy of committed token IDs + already-available routes
    if ring is full, drop oldest (leave sequence gaps)
telemetry publisher thread (20 Hz while leased):
    read completed copies, serialize delta per client cursor
    disconnect slow clients
on last subscriber disconnect / poll lease expiry:
    detach callback, stop publisher (zero work on decode hot path)
```

Never add device waits, synchronous D2H copies, CUDA Graph mutations, or JSON serialization onto the inference hot path.

---

## Recorded Trace Export (`tokens-v1`)

Clicking **Export trace** in Prism saves a validated JSON recording (`format: "tokens-v1"`, `truth: "RECORDED TRACE"`, `originTruth`, up to 2,048 retained steps, optional `cursor: { step, layer, expert }`). Drop any recorded trace JSON directly onto the Prism window or load it via **Load local trace JSON** to inspect and replay offline.
