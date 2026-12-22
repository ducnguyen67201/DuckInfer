# ![DuckInfer](/docs/assets/duckinfer-banner.png)

<p align="center"><strong>LLM inference and serving in C++</strong></p>

<p align="center">
  <a href="/CMakeLists.txt"><img src="https://img.shields.io/badge/C%2B%2B-20-118979" alt="C++20"></a>
  <a href="https://github.com/ducnguyen67201/DuckInfer/actions/workflows/ci.yml"><img src="https://github.com/ducnguyen67201/DuckInfer/actions/workflows/ci.yml/badge.svg?event=pull_request" alt="CI status"></a>
  <img src="https://img.shields.io/badge/status-early%20development-b57614" alt="Status: early development">
</p>

<p align="center"><a href="/docs/architecture/README.md">System overview</a> · <a href="/CONTRIBUTING.md">Contributing</a></p>

## Description

DuckInfer is a C++ inference engine built to make pretrained language models easy to serve.

## Quick start

Build with CMake 3.20+, a C++20 compiler, Boost headers, cppzmq, libcurl 7.85+, libuv, and nlohmann/json. Install [Rust and Cargo](https://rustup.rs/) for the tokenizer build. CI uses Rust 1.95.

On macOS, use the libcurl from the Xcode SDK and install the other libraries with Homebrew. CMake downloads the pinned Apple `metal-cpp` headers on the first configure.

```sh
brew install boost cppzmq libuv nlohmann-json
```

On Ubuntu 24.04, install the development packages.

```sh
sudo apt-get install cppzmq-dev libboost-dev libcurl4-openssl-dev libuv1-dev nlohmann-json3-dev pkg-config
```

To accelerate FP32 CPU prefill and decode on Ubuntu, optionally install `libopenblas-dev` before configuring CMake.

For Windows dependencies and optional CUDA builds, see the [platform build instructions](/docs/build.md).

```sh
cmake -S . -B build
cmake --build build
```

Run `./build/duckinfer --help` to list commands and options. DuckInfer highlights headings, model IDs, status messages, and diagnostics on supported terminals. Piped and redirected output stays plain. Set `NO_COLOR` to a nonempty value to disable styling. JSON and decoded text are always emitted without added styling.

### Run the server

```sh
./build/duckinfer serve
```

The alias `./build/duckinfer --serve` works too. Without `--model`, both commands start the demo server. Wait for `Gateway ready`. In Postman, open a WebSocket connection to `ws://127.0.0.1:8080/generate` and send this JSON message. [Postman WebSocket guide](https://learning.postman.com/docs/use/send-requests/protocols/websocket/work-with-websocket-messages)

```json
{"type":"generate","request_id":"request-1","prompt":"Hello"}
```

The current build sends the fixed text `DuckInfer engine reply` in a `delta` message, followed by `finished`. Both carry `request-1`. Press Ctrl+C to stop DuckInfer.

Pass a model ID to load a native decoder for HTTP chat.

```sh
./build/duckinfer serve --model Qwen/Qwen2.5-0.5B-Instruct
```

DuckInfer reuses the checkpoint cache and loads the model in the engine before the gateway accepts requests. On macOS with default FP32 weights, startup also prepares the embedding tensor in Metal memory and prints `Metal tensor ready` with the engine PID.

For Qwen2, both `serve` and `generate-tokens` accept `--quantization <mode>`. The default is `fp32`. For example, `--quantization w8a8` stores INT8 weights and dynamically quantizes each projection input to INT8. All non-default modes require CPU and select it with `--device auto`. See [the 11 projection modes and measurements](/docs/weight-quantization.md).

With FP32, the default `--device auto` selects `cuda:0` when the build includes CUDA, an NVIDIA GPU is visible, and the Qwen2 or Llama checkpoint supports the CUDA decoder. Otherwise it selects CPU. Startup prints the resolved device. Set `--device cpu` or `--device cuda:0` to choose explicitly. Place `--model`, `--device`, and `--port` before or after `serve`. [CUDA compatibility and build instructions](/docs/build.md#build-with-cuda)

### Browser chat

With DuckInfer serving a chat model on port 8080, run the browser UI in a second terminal.

```sh
python3 ui/serve.py
```

Enter the same model ID or path passed to `--model` and send a message. Use **New chat** to start a separate conversation and the chat list to switch between conversations while replies stream. Each chat keeps its own transcript and draft until the page is closed or reloaded. [Open the local chat page](http://127.0.0.1:8081/)

**Stop reply** or **Esc** cancels the selected reply and keeps any text received. **Delete chat** removes the selected conversation and cancels its active reply. Other chats can keep streaming. [Try overlapping replies](/CONTRIBUTING.md#verify-overlapping-http-chat-streams) · [UI design system](/ui/DESIGN.md)

### HTTP chat completions

Use `POST /v1/chat/completions` for all HTTP generation requests. Set `model` to the exact ID or path passed to `serve --model`, including case. Each server hosts one chat model. A request cannot load or download another model.

Send `messages` with generation options at the top level. The task defaults to `chat`.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":8}'
```

An agent can send an explicit `task` and `input` to the same URL. This example asks the same question.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","task":"chat","input":{"text":"What is 2 + 2?"},"options":{"max_tokens":8}}'
```

With `input`, specify exactly one of `input.text` for a single user message or `input.messages` for chat history. Put `max_tokens`, [sampling fields](#token-sampling) and `stream_options` under `options`. Keep `stream` at the top level in both formats.

The gateway rejects mixed formats, unknown models and media tasks with HTTP 400. For a matching chat request, it checks tokenizer and engine availability before validating chat options. An unavailable service or full queue returns HTTP 503. Unsupported chat options such as `tools` return HTTP 400 when chat is available.

The gateway applies the model’s chat template, encodes the prompt, and sends token IDs to the engine. The response contains generated text in `choices[0].message.content`. Omit `stream` or set it to `false` for a single response. The optional `max_tokens` field defaults to 16 and accepts 1 through 128. [HTTP request flow](/docs/architecture/cpp-module-design.md#http-chat-generation)

Set `stream` to `true` to receive text as the engine generates it. The gateway sends OpenAI-style server-sent events on the HTTP connection. Use `curl -N` to print events as they arrive.

```sh
curl -N -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"What is 2 + 2?"}],"max_tokens":8,"stream":true}'
```

The `data:` events contain `chat.completion.chunk` JSON. Text arrives in `choices[0].delta.content`. A finish-reason chunk reports `stop` or `length`. A successful stream ends with `data: [DONE]`.

Successful nonstreaming replies include `usage.prompt_tokens`, `usage.completion_tokens`, and `usage.total_tokens`. Prompt counts include all tokens from the chat template, including any reused by the KV prefix cache. Completion counts include the terminal EOS token when the engine generates one. EOS remains hidden from the response text.

For streamed usage, set `"stream":true` and include `"stream_options":{"include_usage":true}` alongside `max_tokens`. Normal chunks carry `"usage":null`. After the finish reason, the server sends one chunk with the usage totals and `"choices":[]`, then `data: [DONE]`. If generation fails or the client disconnects before completion, the server omits the usage totals.

Each engine can run up to five concurrent HTTP chat generations. Additional requests wait for a slot, and each streaming client receives its own events in order. With the CPU backend, requests that are ready to decode can advance together in one model forward. [How decode batching works](/docs/architecture/cpp-module-design.md#cpu-decode-batching) · [Try two overlapping streams](/CONTRIBUTING.md#verify-overlapping-http-chat-streams)

CPU `serve` reads up to 128 uncached prompt tokens per turn so active chats can keep streaming. Set `DUCKINFER_PREFILL_CHUNK_TOKENS` at launch to change the limit or use `0` for full prefill. [How chunked prefill affects latency](/docs/architecture/cpp-module-design.md#chunked-prefill)

The startup `HTTP chat` line shows the gateway PID. The engine logs admission, completion, cancellation, and generation errors with the chat request ID. Concurrent requests carry distinct IDs under the same engine PID. With KV logging enabled, `-v` also logs the request IDs in each multi-request CPU decode batch.

```text
(Engine pid=456) INFO: Chat admitted request_id=chat-1
(Engine pid=456) INFO: Chat completed request_id=chat-1
```

Add `temperature`, `top_k`, `min_p`, `top_p`, `repetition_penalty`, or `seed` to the JSON request to configure [token sampling](#token-sampling).

#### KV prefix cache

Each `serve` engine can retain up to 64 MiB of full prompt pages inside its KV pool by default. Requests with matching prefixes read those same pages in RAM or on the selected GPU. Use `DUCKINFER_KV_PREFIX_CACHE_MIB` to set a nonnegative integer budget in MiB. Set it to `0` to disable cross-request reuse. [Cache design](/docs/architecture/cpp-module-design.md#kv-prefix-cache)

Each successful chat reports how much of its tokenized prompt came from the prefix cache. Reusing 16 of 17 tokens gives `hit_pct=94.1`. With reuse disabled, the log shows `hit_pct=n/a`.

#### Working KV cache

Qwen2 and Llama share complete 16-token prompt pages and keep writable pages private. The [engine](/docs/architecture/cpp-module-design.md#working-kv-admission) reserves capacity before prefill. Pages are allocated on demand and reused after completion or cancellation.

- **CPU** · `serve` and `generate-tokens` budget 80% of available RAM once after loading weights. Use `--memory-utilization 0.60` for 60% or `--cpu-kv-cache-mib 512` to cap working KV at 512 MiB. [How DuckInfer sets the page limit](/docs/architecture/cpp-module-design.md#cpu-memory-budget)
- **CUDA** · The GPU has a separate VRAM budget. The original paging path passed on a Tesla T4. The new block manager and page sharing still need NVIDIA verification. [CUDA settings and checks](/docs/build.md#verify-cuda-kv-paging)

#### Memory logs

On CPU, `serve` reports memory at startup, when it admits a chat, after processing its prompt and after releasing its pages on completion. During generation it reports changes in active page count at most once every two seconds across all chats.

Terminals show total **Engine RAM** in cyan, **Working KV** in green and **Prefix cache** in magenta. Each bar uses its own cache limit. Set `NO_COLOR=1` to turn off colors. Redirected logs use plain, single-line records.

`-L true` is the default. Use `-L false` to keep only the startup and lifecycle logs, or `-v` for exact byte counts, block counts and prefix hits and misses.

| Field | Meaning |
| --- | --- |
| `engine_rss` | Resident RAM of the engine process, excluding the gateway. Cache memory overlaps this figure. |
| `available` / `inference_budget` | RAM available after loading weights and the portion budgeted for further allocations. Both are startup estimates. |
| `working_kv` | Allocated page memory / pool limit. Returned pages stay allocated for reuse. |
| `working_in_use` / `pages` | Unique bytes and pages held by active chats. The bar shows the share of the working KV pool in use. A newly admitted chat has yet to take pages. |
| `reserved_pages` | Total page credits held for prompts and possible output, including pages already in use. |
| `prefix_kv` | Indexed bytes / retention cap, or `disabled`. The pool already includes these bytes. Active chats can use them too. |
| `prefix_idle` | Indexed pages currently held only by the cache, in bytes. The pool can reclaim them under pressure. |

### Inspect a checkpoint

```sh
./build/duckinfer inspect-checkpoint Qwen/Qwen2.5-0.5B-Instruct
```

The first run fetches the config and single SafeTensors weights file from Hugging Face. Download progress and the final cache path go to stderr. The inspection JSON goes to stdout. Later runs reuse the cached revision offline. You can also pass a local checkpoint directory. [Cache location and supported checkpoints](/docs/architecture/cpp-module-design.md#model-checkpoints)

#### Inspect MiniMax H3 metadata offline

```sh
./build/duckinfer inspect-checkpoint --metadata-only ./MiniMax-H3
```

Pass a local directory matching the [pinned root index](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/model_index.json). The [pipeline catalog](/model-catalog/pipeline_registry.cpp) expects `MiniMaxH3ModularPipeline` with `_blocks_class_name` set to `MiniMaxH3Blocks`. The inspector checks all nine component declarations and their local config identities, including both `transformer` and `transformer_ref`. The index and each component config must be regular JSON files no larger than 1 MiB each. Symlinks below the root, alternate variants and standalone FL2VA or Ref2VA layouts are unsupported.

The JSON report lists each library, class and relative config path. This mode skips Hub resolution and weight loading. It reports `weights_verified: false` and `inference_supported: false`. Production H3 generation is unavailable. The [native CPU test pipeline](/docs/architecture/minimax-h3.md#local-implementation) runs with miniature test weights. Qwen2 and Llama still use the [decoder registry](/model-catalog/model_registry.cpp).

To check the local text encoder shards, add the [weight index](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/text_encoder/model.safetensors.index.json) and its referenced files under `text_encoder/`, then run

```sh
./build/duckinfer inspect-checkpoint --component text_encoder ./MiniMax-H3
```

The [shard inspector](/docs/architecture/cpp-module-design.md#model-checkpoints) compares the index with every referenced SafeTensors header. It reports tensor and shard counts, byte totals and `payload_bytes_requested: 0`. For a standalone SafeTensors file it reports `headers_checked: true` and `index_checked: false`. It does not verify weight values or enable inference. Only `text_encoder` is supported.

To read one tensor, pass its exact name from the weight map.

```sh
./build/duckinfer inspect-checkpoint --component text_encoder \
  --tensor model.language_model.layers.12.self_attn.q_proj.weight \
  --max-tensor-mib 128 ./MiniMax-H3
```

The inspector checks the payload against the limit (default 128 MiB) before allocation. It reports the shard, byte range, shape, dtype and first, middle and last values. `peak_weight_bytes` covers the tensor payload. `live_weight_bytes` returns to zero when the inspector releases it. This limit is independent of serving memory settings.

### Generate tokens on CPU

```sh
./build/duckinfer generate-tokens --model Qwen/Qwen2.5-0.5B-Instruct 3 9707 --device cpu --temperature 0 --repetition-penalty 1
```

Pass a model ID or local checkpoint directory with `--model`, followed by the maximum number of new tokens and the prompt token IDs. `generate-tokens` uses the same automatic device selection as `serve` when you omit `--device`. The positional form `generate-tokens <model> <max-new-tokens> <token-id> ...` is also supported.

The example prints `{"token_ids":[271,40,1079]}` for the pinned Qwen2.5-0.5B-Instruct checkpoint. CPU generation was verified on Apple silicon for [Qwen2](/docs/architecture/model-architecture-support.md#qwen2-cpu-baseline) and [TinyLlama](/docs/architecture/model-architecture-support.md#tinyllama-cpu-verification).

### Token sampling

DuckInfer starts with greedy decoding, applies the checkpoint’s optional `generation_config.json` sampling settings, then applies the flags or HTTP fields you supply. Local checkpoints read the file beside `config.json`. Hugging Face checkpoints use the same pinned revision for the settings and weights. A missing preset leaves the engine defaults in place.

A positive `temperature` enables random sampling, and `temperature: 0` selects the highest-scoring token. An active filter without a temperature uses `1.0`. DuckInfer inherits a model’s temperature and filters when its preset sets `do_sample` to `true`, and applies the model’s repetition penalty in either mode.

| HTTP field | CLI option | Effect |
| --- | --- | --- |
| `temperature` | `--temperature` | Scale the scores before sampling. Higher values flatten the distribution. |
| `top_k` | `--top-k` | Keep at most this many highest-scoring tokens. Zero disables the filter. |
| `min_p` | `--min-p` | Keep tokens whose probability is at least this fraction of the leading token’s probability. Zero disables the filter. |
| `top_p` | `--top-p` | Keep the smallest high-probability set that reaches this cumulative probability. One disables the filter. |
| `repetition_penalty` | `--repetition-penalty` | Adjust the scores of tokens already present in the prompt or output. Values above one penalize repetition. One disables it. |
| `seed` | `--seed` | Repeat the random draw sequence for the same prompt and settings on the same build. |

The sampler applies repetition penalty before greedy selection or temperature, top-k, min-p, and top-p. Each request owns its token history and random state. Use `--temperature 0 --repetition-penalty 1` for the unpenalized greedy baseline. [Sampling design](/docs/architecture/cpp-module-design.md#token-selection)

```sh
./build/duckinfer generate-tokens --model Qwen/Qwen2.5-0.5B-Instruct 8 9707 --seed 42
```

### Inspect tokenization

For a local H3 pipeline, pass its root. The tokenizer reads the registered component and its special markers without opening weight files.

```sh
./build/duckinfer tokenize ./MiniMax-H3 "<d>0.5</d>雨<|cutoff|>"
```

For a standalone tokenizer, pass its directory or model ID.

```sh
./build/duckinfer tokenize Qwen/Qwen2.5-0.5B-Instruct "Hello world!"
```

The command prints token IDs and the decoded text as JSON. Pass a public Hugging Face model ID or a local directory containing `tokenizer.json`. A model ID downloads only `tokenizer.json` and reuses its cached revision offline on subsequent runs. The command handles raw text with the model's tokenizer rules. [Tokenizer and cache details](/docs/architecture/cpp-module-design.md#tokenizer)

Add `--decode` after the prompt to print the decoded text on its own.

```sh
./build/duckinfer tokenize Qwen/Qwen2.5-0.5B-Instruct "Hello world!" --decode
```

### Manage cached models

```sh
./build/duckinfer models list
./build/duckinfer models remove Qwen/Qwen2.5-0.5B-Instruct
```

The list works offline and shows each cached model's ID, cached revisions, and total file size. Larger units are shown alongside the exact byte count. Use the ID as shown in the list to remove all of that model's cached snapshots and revision metadata. Removal reports progress on stderr by counting cache entries such as files and directories. It preserves other cached models and manually managed checkpoint directories, and reports an error if the selected model is missing. Inspect the model by ID again to resolve and download a fresh copy.

Both commands use the same cache location as `inspect-checkpoint`. Set `DUCKINFER_CACHE_DIR` to use a specific cache directory.

## Documentation

- [System overview](/docs/architecture/README.md)
- [C++ module design](/docs/architecture/cpp-module-design.md)
- [Verify checkpoint loading](/CONTRIBUTING.md#verify-checkpoint-loading)
- [Contributing](/CONTRIBUTING.md)

## License

DuckInfer's original code and documentation are all rights reserved. See the [copyright notice](/LICENSE) and [third-party notices](/THIRD_PARTY_NOTICES).

## Acknowledgements

<!-- Credit third-party libraries and contributions here as the project grows. -->
