# Axel Prism Telemetry Protocol (v1.1)

Prism connects to any local or remote inference server over a read-only, zero-dependency HTTP/SSE wire contract, or replays exported `tokens-v1` JSON recordings offline. Every v1.1 tensor field is strictly optional and backward-compatible with v1 producers.

## 1. Live Transport Endpoints

Expose two `GET` endpoints (CORS `Access-Control-Allow-Origin: *` for loopback dev; use an authenticated same-origin proxy or explicit allowlist on shared hosts):

- **`GET /v1/prism/stream`** (`text/event-stream`, UTF-8, `Cache-Control: no-cache, no-store, no-transform`, `X-Accel-Buffering: no`)
  - Emit default SSE frames (`data: <JSON delta>\n\n`) every `33–67 ms` (~15–30 Hz), or empty-array heartbeat deltas on idle.
  - Close or return `204` to trigger automatic HTTP poll fallback.
- **`GET /v1/prism/poll?since=0&events_since=0&compact=1&states_hash=&boot_id=`** (`application/json`)
  - Returns one JSON delta containing rows with `seq > since` and events with `seq > events_since`.
  - `/v1/atlas/stream` and `/v1/atlas/poll` remain legacy aliases (Prism tries `/v1/prism/*` first and falls back on `404`).

## 2. Delta Frame Schema

Validated strictly by [protocol/validator.mjs](../protocol/validator.mjs) (`validateDelta`):

```json
{
  "boot_id": "unique-session-uuid",
  "truth": "LIVE ENGINE",
  "mode": "qwen4",
  "model": "Qwen4-35B-A3B-FP8",
  "rev": "git-sha-or-version",
  "hardware": "1x RTX PRO 6000 Blackwell",
  "layers": ["GDN", "GDN", "GDN", "QSA"],
  "experts": 256,
  "topK": 8,
  "route_seq": 42,
  "event_seq": 4,
  "states_hash": "1a",
  "stats": {
    "tokS": 307.8,
    "acceptedLen": 3.4,
    "roundMs": 11.2,
    "draftKV": 0
  },
  "routes": [
    {
      "seq": 42,
      "tUs": 1824000,
      "token": 41,
      "text": " prism",
      "id": 24192,
      "spec": "accepted",
      "routes": [[12, 44, 89, 102, 114, 156, 201, 240]],
      "weights": [[0.24, 0.16, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07]],
      "vector": [0.12, -0.44],
      "probs": [{"text": " prism", "p": 0.74}, {"text": " wedge", "p": 0.12}],
      "stats": {"tokS": 307.8, "acceptedLen": 3.4, "roundMs": 11.2}
    }
  ],
  "events": [
    {"seq": 4, "tUs": 1824000, "message": "Verify · 3.40 AL · 11.2 ms"}
  ]
}
```

### Identity & Truth Rules
- `truth` must be exactly `"LIVE ENGINE"` or `"SIMULATED LIVE"`. Prism never infers provenance from transport.
- `layers` (`1–256` non-empty strings), `experts` (`1–65,536`), and `topK` (`1..min(64, experts)`) declare your model's true topology. Only `Qwen4-35B-A3B-FP8` renders the native 40-layer GDN/QSA 3D stack; all other topologies render cleanly in the topology-adaptive tier & routing inspector.
- `seq` values inside `routes[]` and `events[]` must be strictly increasing positive integers, with non-decreasing `tUs` (microseconds).
- Optional compact routing: instead of `routes[][]`, send `packed` (standard padded base64 of layer-major unsigned expert IDs — 1 byte/ID when `experts <= 256`, 2 bytes little-endian when `experts > 256`).

## 3. Compact `Q8Blob` Tensor Encoding (v1.1)

Any high-dimensional tensor field (`logits`, `channels[id]`, `surface`, `surface32`, `pages`, `inputVec`, `tiles[k].data`) accepts **either** a plain JSON `number[]` **or** a compact `Q8Blob` object:

```json
{ "q8": "<padded base64 of signed Int8 bytes>", "scale": 0.01523, "bias": 0 }
```

- `scale`: strictly positive finite number (`> 0`).
- `bias`: optional finite number (defaults to `0`).
- Reconstruction formula: read each byte `u` as signed int8 `b = u > 127 ? u - 256 : u`, then `v[i] = bias + b * scale`.
- Achieves 6×–46× smaller payloads than JSON float arrays with `< 0.4%` max full-scale quantization error and zero external JS decoders.

## 4. Deep Microscope Fields (v1.1, All Optional)

### Top-Level Recording Fields (`tokens-v1`)
- `promptTokens?: string[]` — decoded strings for prompt tokens `0 .. P-1` (up to `4096`), letting QSA attention arcs target exact prompt tokens as well as generated tokens (`pos >= P`).
- `spotlightSteps?: number[]` — 0-based indices into `steps[]` carrying full-resolution `128×128` surfaces, all top-k SwiGLU channels, and real weight tiles.

### Per-Step Fields (`steps[k]`)
- `probs?: Array<{ text: string, p: number }>` — up to 5 ordered next-token probabilities (`sum(p) <= 1.000001`).
- `logitLens?: Array<Array<{ text: string, p: number }> | null>` — length `layers.length`. Per-layer top-3 predicted next tokens obtained by applying final norm + LM head + softmax to post-layer residual `h_L`.
- `layerNorms?: number[]` — length `layers.length`. Residual stream L2 norm `||h_L||_2` after each layer.
- `parents`, `nodeText`, `verdicts` — speculative decoding tree (up to 16 nodes; `parents[0] === -1`; single accepted chain).

### Per-Layer `slices["0".."L-1"]` Fields
- `logits` (`experts` values, `number[] | Q8Blob`) — all pre-softmax router logits in expert-ID order.
- `sharedGate` (`[0, 1]`) — scalar shared-expert sigmoid gate.
- `channels` (`Record<string, number[] | Q8Blob>`, length `512`) — real signed SwiGLU products `SiLU(gate_proj(x)) * up_proj(x)` keyed by decimal expert ID or `"shared"`.
- `head` (`0..31`), `alpha` (`[0, 1]` decay gate), `beta` (`[0, 1]` write gate).
- `surface` (`128×128 = 16,384` values, `number[] | Q8Blob`) — full-resolution GDN recurrent state matrix for `head`.
- `surface32` (`32×32 = 1,024` values, `number[] | Q8Blob`) — exact 4×4 block-averaged real GDN recurrent state matrix (compact alternative to `surface`).
- `pages` (`512` non-negative values, `number[] | Q8Blob`) — QSA sparse attention group intensities.
- `attn` (`Array<{ pos: number, w: number }>`, up to `32` entries, `sum(w) <= 1.000001`) — head-averaged QSA attention weights back to earlier token positions `pos` in `[...promptTokens, ...generatedTokens]`.
- `inputVec` (`2,048` values, `number[] | Q8Blob`) — pre-MoE normalized hidden vector `x` entering the layer's router & experts.
- `tiles` (up to `16` tiles per layer, `rows * cols <= 4096`):
  ```json
  { "matrix": "gate", "expert": 161, "row0": 3, "col0": 1956, "rows": 32, "cols": 32, "data": { "q8": "...", "scale": 0.0012 } }
  ```
  - Supported matrices: `gate` `[512, 2048]`, `up` `[512, 2048]`, `down` `[2048, 512]` (each requires `expert` ID or `"shared"`), and `router` `[experts, 2048]` (omit `expert`).
  - When paired with `inputVec` (or `channels` for `down`), Prism computes and displays the live term-by-term multiplication `x[col] × W[row, col] = contribution`.
- `taps` — legacy sparse individual coordinate array `{matrix, expert?, row, col, value}` (still supported alongside `tiles`).

## 5. Producer Hot-Path Design (0% Detached Overhead)

Never block your inference/CUDA-graph hot path:
1. Keep the telemetry hook **completely detached** when zero subscribers hold a lease (`0.00%` decode overhead).
2. While leased, enqueue an owned copy of committed token IDs and already-available routes on the host completion callback.
3. Serialize JSON deltas on a separate 20 Hz publisher thread, dropping slow clients rather than backpressuring decode.
4. For deep microscope tensor captures (GDN states, QSA attention, FP8 tiles, logit lens), run an opt-in instrumented capture pass offline and export a validated `tokens-v1` JSON recording.
