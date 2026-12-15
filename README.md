# Axel Prism

**Real-time 3D inference microscope and telemetry explorer for modern MoE & hybrid-attention LLMs, with native 3D support for both Qwen4-35B-A3B and DeepSeek-V4.1-Flash-1214.**

Inspect real token flow, 128×128 Gated DeltaNet recurrent memory waves, 188.8 GiB Host-RAM Engram n-gram lookups, 4-stream Sinkhorn-20 Hyper-Connections, QSA and Sparse Indexer attention beams, all 256 or 384 pre-softmax router logits, signed SwiGLU neuron activations, real dequantized FP8 and MXFP4 weight tiles (`x × W`), 40-layer Logit Lens prediction evolution, side-by-side token route divergence, and expert biographies directly in the browser, live over SSE/HTTP or offline from recorded `tokens-v1` JSON traces.

**Live demo (preloaded with 100% real RTX PRO 6000 Blackwell GPU tensors):** [axel-labs.com/prism](https://axel-labs.com/prism) ([Qwen4](https://axel-labs.com/prism) · [DeepSeek-V4.1-Flash-1214](https://axel-labs.com/prism?model=deepseek))

![Axel Prism 3D inference microscope running a real Qwen4-35B-A3B-FP8 Blackwell trace](docs/preview.jpg)

![Axel Prism 3D inference microscope running a real DeepSeek-V4.1-Flash-1214 Blackwell trace](docs/preview-deepseek.jpg)

---

## 5-Second Quickstart

Zero dependencies. Requires Node 20+:

```sh
npx axel-prism --open
# Opens http://127.0.0.1:8000 (use --model deepseek to open directly to DeepSeek-V4.1-Flash-1214)
```

Want to stream live simulated SSE telemetry immediately?

```sh
npx axel-prism --mock --open
```

Prefer hacking on the source or running 100% offline with all five Blackwell traces already on disk?

```sh
git clone https://github.com/axel-labs-inc/prism.git
cd prism
node server.mjs
```

Or download the single-file zero-network HTML bundle directly from [GitHub Releases (`v1.2.0`)](https://github.com/axel-labs-inc/prism/releases/tag/v1.2.0).

---

## What You Can Explore

- **Full-Microscope Real Silicon View (Zero Worked Examples):** Click any layer to unfold **Layer X-Ray**, dive into the real **3D GDN recurrent state wave** (`128×128` / `32×32`) with real decay `α` and write `β` gates, open the **256-expert Router** to see all 256 pre-softmax logits and the exact `#8` vs `#9` cutoff margin, inspect **512 signed SwiGLU channels**, and drill straight into real **32×32 FP8 weight tiles** (`W_gate`, `W_up`, `W_down`, `W_router`) with live `input x[col] × W[row, col] = contribution` arithmetic.
- **Live QSA Attention Beams:** On every Sparse Attention layer (`L04, L08, ..., L40`), watch real attention beams arch directly across the token tape back to the exact prompt and earlier tokens the model attended to.
- **40-Layer Logit Lens (`L`):** Drag down the 40-layer spine or open the full Logit Lens strip to watch the model's top-3 predicted next tokens evolve and lock in layer by layer.
- **Side-by-Side Token Compare (`C`):** Compare any two tokens with a 40-layer **Twin-Stream Divergence Ribbon** (Token A in green, Token B in pink, shared experts in ivory, Jaccard overlap, and 1-click jump to sharpest divergence).
- **Expert Biography:** Click any expert to see every token across the run that routed through it, ranked by routing weight, plus its most frequent co-firing partners.
- **6-Stop Guided Tour (`G`):** Interactive walkthrough across the real GPU recording, exitable at any click.

---

## Bundled Real RTX PRO 6000 Blackwell Traces

Prism ships with five real, privacy-audited recordings captured on a single **NVIDIA RTX PRO 6000 Blackwell** (four Qwen4-35B-A3B-FP8 traces from Axel Labs' C++/CUDA engine, plus a launch-day forward-hook capture of the unmodified official DeepSeek-V4.1-Flash-1214 checkpoint):

- **`traces/microscope.json`** *(default Qwen4)*: **Full-Microscope v1.1 capture** (`44` prompt tokens → `48` generated tokens × all `40` layers, `0` worked examples): 48/48 bit-exact greedy tokens, `1,920/1,920` exact 256-expert router argmax, real `128×128` & `32×32` GDN recurrent states, real QSA attention weights, 40-layer Logit Lens, real SwiGLU channels, and `96` layer-step tile sets (`384` real `32×32` FP8 weight tiles, `0.134%` median dot-product error vs GPU).
- **`traces/deepseek_v41.json`** *(Model #2, `?model=deepseek`)*: **DeepSeek-V4.1-Flash-1214 v1.2 capture** (unmodified official checkpoint `1589ebaa`, `475.24 GiB` incl. `188.8 GiB` Host-RAM Engram tables, recorded with forward hooks on one 96 GiB RTX PRO 6000 Blackwell + 128 GiB RAM, separate from our Qwen4 C++ engine): 38/38 bit-exact greedy tokens, `1,520/1,520` exact 384-expert router argmax, `72` layer-step tile sets (`288` real MXFP4/router weight tiles, `0.147%` median SwiGLU error), `1,520` real 4×4 Sinkhorn-20 stream mixers, `76` real Host-RAM Engram lookup slices (`L02` & `L15`), and `304` real Sparse Indexer attention slices across 8 index layers.
- **`traces/batch100.json`**: 100 concurrent Qwen4 streams (`6,465 tok/s` aggregate, `7,399 tok/s` peak round, 116 steps, all 40 layers of real top-8/256 routed experts & weights).
- **`traces/pelican.json`**: Solo Qwen4 Pelican SVG decode (`308 tok/s`, 595 steps, real 12-node speculative trees with `0 B` draft KV).
- **`traces/append511k.json`**: Qwen4 510,899-token warm context append (`284 ms`, 71 steps, peaking `1,108 tok/s`).

---

## Modular Source & Hacking (`src/`)

Prism's entire viewer is organized into clean zero-dependency ES modules under [`src/`](src/) (`stages.js`, `scope.js`, `insight.js`, `tour.js`, `camera.js`, `input.js`, `playback.js`, `transport.js`, `values.js`, `schema.mjs`, `geometry.js`, `ui.html`, `base.css`, `study.css`, etc.):

```sh
# Rebuild index.html after editing any file in src/
node build.mjs

# Optional: build a single-file offline bundle with all traces embedded
node build.mjs --offline
```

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

Emit a static JSON trace (v1 or v1.1 with compact `Q8Blob` tensors) matching [protocol/validator.mjs](protocol/validator.mjs) and drag-and-drop it straight onto the Prism window. Full wire and tensor details are in [docs/protocol.md](docs/protocol.md).

---

## Truth Boundary & Supported Architectures

Prism never fabricates telemetry:
- **`LIVE ENGINE` vs `SIMULATED LIVE` vs `RECORDED TRACE`:** Provenance is always shown explicitly and never inferred from transport.
- **Real GPU tensors vs worked examples:** When a recording or engine supplies internal tensors (`surface`, `surface32`, `logits`, `channels`, `attn`, `logitLens`, `tiles`, `inputVec`), Prism displays the real measured values with a `REAL GPU` badge. When a routes-only trace omits internal tensors, Prism explicitly labels illustrative cutaways as `Worked example`.
- **Model geometry:** Native 3D Backbone, Layer X-Ray, and microscopes render for both **`Qwen4-35B-A3B`** (`40` layers, 30 GDN + 10 QSA, `8/256` FP8 experts) and **`DeepSeek-V4.1-Flash-1214`** (`40` layers, 4 KV-source buses, 8 Sparse Indexer layers, 2 Host-RAM Engram banks, 4-stream Sinkhorn-20 Hyper-Connections, `6/384` MXFP4 experts). Any other declared topology (`1–256` layers, `1–65,536` experts) opens cleanly in the topology-adaptive tier, routing grid, and live token inspector. PRs adding native 3D architectures for Mixtral, Llama, or Qwen3 are very welcome!

---

## Credits & Built By

- **Visual inspiration:** Huge credit to **[@SashaSawX](https://x.com/SashaSawX)** and [qwen-atlas](https://sashasaw.github.io/qwen-atlas/) for the original 3D neural visualization concept.
- **Live telemetry inspiration:** Inspired by [SmallTide](https://github.com/raspy135/SmallTide).
- **Built by [Axel Labs](https://axel-labs.com).** We build custom inference systems, personal intelligence models and [Axel](https://axelagent.io/?utm_source=github&utm_medium=referral&utm_campaign=prism-oss), a personal AGI built around one person's real life.
- **Follow updates:** [@axellabsinc](https://x.com/axellabsinc) · [@bobbitybobob](https://x.com/bobbitybobob)

## License

[MIT](LICENSE)
