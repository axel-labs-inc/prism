# Axel Prism

**Real-time 3D inference microscope and telemetry explorer for modern MoE & hybrid-attention LLMs, with native 3D support for both Qwen4-35B-A3B and DeepSeek-V4.1-Flash-1214.**

Inspect real token flow, 128×128 Gated DeltaNet recurrent memory waves, 188.8 GiB Host-RAM Engram n-gram lookups, 4-stream Sinkhorn-20 Hyper-Connections, QSA and Sparse Indexer attention beams, all 256 or 384 pre-softmax router logits, signed SwiGLU neuron activations, real dequantized FP8 and MXFP4 weight tiles (`x × W`), 40-layer Logit Lens prediction evolution, side-by-side token route divergence, and expert biographies directly in the browser, live over SSE/HTTP or offline from recorded `tokens-v1` JSON traces.

**Interactive demo with RTX PRO 6000 Blackwell recordings** [axel-labs.com/prism](https://axel-labs.com/prism) ([Qwen4](https://axel-labs.com/prism) · [DeepSeek-V4.1-Flash-1214](https://axel-labs.com/prism?model=deepseek) · [4 Streams](https://axel-labs.com/prism?trace=deepseek4))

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

Prefer hacking on the source or running 100% offline with all six Blackwell traces already on disk?

```sh
git clone https://github.com/axel-labs-inc/prism.git
cd prism
node server.mjs
```

Or download the single-file zero-network HTML bundle directly from [GitHub Releases (`v1.2.0`)](https://github.com/axel-labs-inc/prism/releases/tag/v1.2.0).

---

## Follow a token through the model

These examples open in the [hosted explorer](https://axel-labs.com/prism). To run the same version locally, use the source checkout above. The packaged releases keep their own versions.

Keep playing to watch a part change from token to token. Press Space to pause on a single step. In Backbone and Layer X-Ray, keep scrolling over a part at 10× to open it. On desktop, the panel button beside Cinema hides or restores the inspector.

1. **Find a step.** Press `/` and search by text, step (`#20`), vocabulary ID (`id:1829`) or expert at the selected layer (`E114`). Where input history is available, switch between **Wrote** and **Read** to see when a token was generated and when the model processed it as input. Enter opens the step. Shift+Enter compares it with the one you started from.
2. **[Match two routes at layer 18](https://axel-labs.com/prism?trace=pelican&step=81&layer=18&compare=80&match=1).** Follow a line between the two lists to see the same expert change rank and weight. Select it to see its history. Drag the layer spine to explore the other layers. The [DeepSeek example](https://axel-labs.com/prism?trace=deepseek&step=10&layer=15&compare=9&match=1) shows scaled routing weights as multipliers.
3. **[Open the recurrent state wave](https://axel-labs.com/prism?trace=microscope&step=20&layer=18&micro=state).** Each height represents the mean of a 4×4 block. On steps with a full 128×128 capture, click a point to see all 16 values. Open **[Across steps](https://axel-labs.com/prism?trace=microscope&step=20&layer=18&cell=64,64&history=1)** to compare the same coordinate over time. Gaps mean the recording has no sample there.
4. **[Track channel 133 of expert E161](https://axel-labs.com/prism?trace=microscope&step=20&layer=18&channel=133&history=1).** Select a measured step and reopen the channel. Prism follows the expert ID even if its routing slot changes.
5. **Follow Qwen layer 15.** Pick [stream 2](https://axel-labs.com/prism?trace=microscope&step=31&view=1&layer=15&part=Incoming%20stream%202) to see where the four streams meet. Select a [key head](https://axel-labs.com/prism?trace=microscope&step=41&view=1&layer=15&part=Key%20projection) to find the two memories it updates. Only the first value head has recorded gates in this capture. At the [residual merge](https://axel-labs.com/prism?trace=microscope&step=4&view=1&layer=15&part=Residual%20merge), follow a routed expert or the separate shared path into the update.
6. **[Follow a DeepSeek stream](https://axel-labs.com/prism?trace=deepseek&step=29&layer=10&hc=read1).** A read weight scales one of four post-attention vectors in the feed-forward input. Compare it with a [cross-stream contribution](https://axel-labs.com/prism?trace=deepseek&step=29&layer=10&hc=mix2,3) and the [write into stream 3](https://axel-labs.com/prism?trace=deepseek&step=29&layer=10&hc=write3) at the feed-forward sublayer. Across steps tracks that exact coefficient. The Guide walks through all three.
7. **[Compare Qwen4’s four streams](https://axel-labs.com/prism?trace=microscope&step=20&layer=18&view=1).** Select a stream at **Gated mean**. Qwen4 gates each channel separately, then averages the four contributions. Its gate values are unreported, so the diagram shows the architecture.

## More ways to explore

- **[Follow “due” into the model](https://axel-labs.com/prism?trace=microscope&step=15&lookup=token).** Step 15 reads “ due” (ID 4016) and writes “ to”. The table stays fixed as tokens change. Click the highlighted row to [inspect coordinate 1812](https://axel-labs.com/prism?trace=microscope&step=15&lookup=row&coord=1812). Pick another cell or use the arrow keys, then press Play to track the same coordinate. **Streams → Trace layers** follows this step through all 40 layers.
- **[Same token, different contexts](https://axel-labs.com/prism?trace=microscope&step=16&compare=22&lookup=compare&layer=18).** Steps 16 and 22 both read “ to”. Their starting vectors match exactly, yet they share just four of eight routed experts at layer 18. Drag across the chart to compare layers. Choose another token to change A while B stays pinned, or open **Routes** to inspect the experts.
- **[Inspect a DeepSeek embedding](https://axel-labs.com/prism?trace=deepseek&step=10&lookup=row&coord=5119).** The grid unfolds all 5,120 weights. The five single-GPU presets pair recorded steps with [BF16 rows from pinned checkpoints](docs/protocol.md#6-optional-embedding-rows). Custom traces can provide their own rows. Missing values stay unavailable.
- **[Explore GPU state reuse](https://axel-labs.com/prism?trace=pelican&reuse=state).** Switch between cold prefill, retained memory and warm append. M23 measured two different turns in a separate run. Clicking a layer in the diagram opens that layer in your selected trace.

- Press `G` for a guided tour or `C` to compare two steps across all layers.
- Open **Layer X-Ray** in the Qwen4 microscope recording to inspect the router cutoff, signed SwiGLU activations and attention to earlier tokens. At captured weight tiles, inspect an individual input × weight contribution. **Held step** identifies the source of both operands. Expert weights can only carry forward for that expert at that layer. **Inspect sample** takes you to that step.
- Compare [E106 at step 35](https://axel-labs.com/prism?trace=deepseek&step=35&layer=1&micro=expert&slot=3&tile=down) with [a recorded tile at step 31](https://axel-labs.com/prism?trace=deepseek&step=31&layer=1&micro=expert&tile=down). The first view shows how a channel connects to an output when the recording has no weights. The second shows measured values for a different expert. During playback the diagram keeps its coordinates. Open a named recorded tile to inspect its own step, then return to the diagram without moving the playhead. The URL parameter `slot` is the one-based position in the route for that step.
- At [Engram L15](https://axel-labs.com/prism?trace=deepseek&step=35&engram=15), short token sequences select rows in host memory. The [model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/model.py#L328-L365) adds a separately gated share of one value to each stream before attention. This trace reports a single gate number for the bank. The four paths show the architecture.
- Press `L` to see the top three predictions at each layer. Open an expert’s **Biography** to see which steps used it and which other experts fired alongside it.

---

## Bundled Real RTX PRO 6000 Blackwell Traces

Prism includes six recordings. Five use one NVIDIA RTX PRO 6000 Blackwell. A separate DeepSeek run uses four of those GPUs on one AWS g7e.24xlarge.

- **[`traces/deepseek_v41_c4_streams.json`](https://axel-labs.com/prism?trace=deepseek4)** replays 2,478 verification rounds grouped by 695 timestamps. Select a stream to inspect its output, accepted drafts, target token and rejected drafts. The run counted 8,192 output tokens in 9.03 seconds (906.9 tok/s). The replay covers the 8,132 tokens with individual round records. The stack illustrates the architecture. **Compare layers** switches to the separate single-GPU recording. **← 4 Streams** returns to the saved position and keeps your current playback state. Export saves the displayed recording.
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
