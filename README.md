# Axel Prism

**Real-time 3D inference telemetry explorer for modern MoE & hybrid-attention LLMs.**

Inspect real token flow, per-layer routed experts (`top-k / N`), routing weights, residual activations, speculative decoding trees, and memory tiers in the browser — either live over SSE/HTTP from your own engine or offline from recorded `tokens-v1` JSON traces.

**Live demo (preloaded with real RTX PRO 6000 Blackwell recordings):** [axel-labs.com/prism](https://axel-labs.com/prism)

![Axel Prism 3D inference explorer running a real Qwen4-35B-A3B-FP8 GPU trace](docs/preview.jpg)

---

## 5-Second Quickstart

Zero build step, zero npm dependencies. Requires Node 22+ (or any static file server for offline replay):

```sh
git clone https://github.com/axel-labs-inc/prism.git
cd prism
node server.mjs
# Open http://127.0.0.1:8000
```

Want to see live SSE streaming immediately using the built-in simulator?

```sh
node server.mjs --mock
# Open http://127.0.0.1:8000/?live=http://127.0.0.1:8000
```

---

## Bundled Real GPU Traces

Prism ships with three real, privacy-audited recordings captured directly from Axel Labs' C++/CUDA `Qwen4-35B-A3B-FP8` engine on a single **RTX PRO 6000 Blackwell** (`0.00%` measured decode overhead when detached):

- **`traces/pelican.json`** — Solo Pelican SVG decode (`308 tok/s`, 595 steps, real 12-node speculative trees with `0 B` draft KV).
- **`traces/batch100.json`** — 100 concurrent streams (`6,465 tok/s` aggregate, `7,399 tok/s` peak round, 116 steps, all 40 layers of real top-8/256 routed experts & weights).
- **`traces/append511k.json`** — 510,899-token warm context append (`284 ms`, 71 steps, peaking `1,108 tok/s`).

Switch runs from the top-right source pill, scrub any token, click **Trace token** to follow a single token across all 40 layers, click any layer to expand **Layer X-Ray**, or hover active gates in the **256-expert Router** while playback keeps running.

---

## Plug In Your Own Inference Engine

Prism connects to any local or remote server implementing two tiny read-only endpoints:
- `GET /v1/prism/stream` (Server-Sent Events, ~20 Hz delta JSON)
- `GET /v1/prism/poll` (HTTP JSON fallback)

### Option 1: Drop-in Python Publisher (PyTorch / vLLM / SGLang / MLX)

Zero dependencies beyond the Python 3.10+ standard library. Try the runnable demo first:

```sh
python3 examples/python_producer.py --demo --port 8001
# In Prism: click the top-right source pill -> Connect -> http://127.0.0.1:8001
```

Or wire `PrismTap` directly into your own model's forward / commit hook:

```python
from examples.python_producer import PrismTap
import threading

tap = PrismTap(
    model="My-MoE-Model",
    layers=["MoE"] * 32,
    experts=128,
    top_k=8,
    hardware="1x RTX 4090",
)
threading.Thread(target=tap.serve_forever("127.0.0.1", 8001).serve_forever, daemon=True).start()

# Inside your host token-commit callback (skip all work when tap.active is False -> 0% detached overhead):
if tap.active:
    tap.push_token(
        token=step_idx,
        text=decoded_piece,
        token_id=vocab_id,
        routes=per_layer_topk_ids,        # list[list[int] | None], len == len(layers)
        weights=per_layer_topk_weights,   # optional normalized routing weights
        stats={"tokS": current_tok_s, "acceptedLen": 1.0, "roundMs": step_ms},
    )
```

### Option 2: Any OpenAI-Compatible Server (vLLM / SGLang / llama.cpp / Ollama / MLX)

Stream real token timing, throughput, and top-5 logprobs without modifying your engine:

```sh
node examples/openai_proxy.mjs --upstream http://127.0.0.1:11434 --model llama3 --port 8002
# 1) Send streaming /v1/chat/completions requests to http://127.0.0.1:8002
# 2) Connect Prism to http://127.0.0.1:8002
```

### Option 3: Export & Replay Recorded `tokens-v1` JSON

Emit a static JSON trace matching [protocol/validator.mjs](protocol/validator.mjs) and drag-and-drop it straight onto the Prism window. Full wire and schema details are in [docs/protocol.md](docs/protocol.md).

---

## Truth Boundary & Supported Architectures

Prism is strict about never fabricating telemetry:
- **`LIVE ENGINE` vs `SIMULATED LIVE` vs `RECORDED TRACE`:** Provenance is always shown explicitly in the telemetry badge and never inferred from transport.
- **Unsampled tensors stay clearly labeled:** If a producer emits top-k expert routes and weights without full 256-gate router logits or internal SwiGLU/GDN/QSA tensors, Prism plots the measured values and labels the unsampled cutaway structure explicitly as schematic.
- **Model geometry:** Full 3D 40-layer GDN/QSA Backbone + Layer X-Ray geometry renders natively for `Qwen4-35B-A3B` (`40` layers, `8/256` experts). Any other declared topology (`1–256` layers, `1–65,536` experts) automatically opens in the topology-adaptive tier, routing grid, and live token inspector without falsely substituting Qwen4 geometry. PRs adding native 3D plate layouts for DeepSeek-V4.1 (MLA + Engram), Mixtral, Llama, or Qwen3 are very welcome!

---

## Credits & Built By

- **Visual inspiration:** Huge credit to **[@SashaSawX](https://x.com/SashaSawX)** and [qwen-atlas](https://sashasaw.github.io/qwen-atlas/) for the original 3D neural visualization concept.
- **Live telemetry inspiration:** Inspired by [SmallTide](https://github.com/raspy135/SmallTide).
- **Built by [Axel Labs](https://axel-labs.com).** We build custom inference systems, personal intelligence models and [Axel](https://axelagent.io/?utm_source=github&utm_medium=referral&utm_campaign=prism-oss), a personal AGI built around one person's real life.
- **Follow updates:** [@axellabsinc](https://x.com/axellabsinc) · [@bobbitybobob](https://x.com/bobbitybobob)

## License

[MIT](LICENSE)
