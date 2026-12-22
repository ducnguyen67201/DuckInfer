# DuckInfer C++ module design

[Back to the system overview](/docs/architecture/README.md#system-overview) · [Editable diagram source](/docs/architecture/cpp-module-design.json)

**Status** · Native CPU and CUDA inference for HTTP chat with JSON and SSE responses · Fixed replies on WebSocket `/generate`. `duckinfer serve` starts the engine in a separate process and opens the loopback gateway. [Run the server](/README.md#run-the-server) · [HTTP chat completions](/README.md#http-chat-completions)

![Proposed C++ class structure. Gateway handles the client side and uses a RequestStreamRouter to deliver replies. Engine coordinates inference using a Scheduler to choose work and a ModelRunner to execute it.](/docs/architecture/cpp-module-design.svg)

The arrows show the intended dependencies within each process. The [concurrent streams section](#concurrent-http-chat-streams) describes gateway routing, and the [CPU decode batching section](#cpu-decode-batching) describes current CPU scheduling.

## Gateway process

[`GatewayEndpoint`](/src/gateway/gateway_endpoint.hpp) accepts client connections for both WebSocket `/generate` and HTTP `POST /v1/chat/completions`. On `/generate`, the gateway validates each JSON request and registers it with [`RequestStreamRouter`](/src/gateway/request_stream_router.hpp) before submission. The router associates the engine request ID with its WebSocket connection and client request ID. It removes the mapping when the request completes or the socket closes.

[`EngineClient`](/src/gateway/engine_client.hpp) reuses a ZMQ DEALER socket on the engine worker thread. The gateway forwards `Delta` and `Finished` to the original WebSocket with the client request ID. WebSocket writes are queued in order per connection.

### HTTP chat generation

The [HTTP generation endpoint](/README.md#http-chat-completions) accepts chat history or an explicit task on the same URL. The [request parser](/src/gateway/generation_request.cpp) reads the body once into a [`GenerationRequest`](/src/gateway/generation_request.hpp) that owns the model ID, task, input, options and streaming flag. It moves top-level `messages` into `input.messages` and groups the remaining generation parameters under `options`. Mixed formats fail before tokenization.

**December 21, 2026 · [Model routing #112](https://github.com/ducnguyen67201/DuckInfer/issues/112).** The [model registry](/model-catalog/model_registry.cpp) declares which tasks each family can run. The default is an empty list. Qwen2 and Llama declare `chat`. The [gateway](/src/gateway/gateway.cpp) binds the configured model ID, task, handler and worker at startup. This keeps unsupported requests out of chat code and prevents a request from triggering a model download.

[`ModelRouter`](/src/gateway/model_router.cpp) looks up the exact `(model, task)` pair before tokenization. A messages request without a task defaults to `chat`. Startup rejects duplicate pairs. Unknown pairs return HTTP 400. A configured route with a missing tokenizer, stopped engine or full queue returns HTTP 503. The diagram below follows a successful chat request.

![The gateway tokenizes an HTTP chat request, sends prompt IDs to the engine over ZeroMQ, and returns decoded text as one JSON reply or as server-sent events.](/docs/architecture/http-chat-generation.svg)

[`ChatCompletionsHandler`](/src/gateway/chat_completions_handler.hpp) turns `input.text` into a user message, validates the history and options, renders the model’s `chat_template`, and encodes the prompt. The gateway assigns an internal request ID, such as `chat-1`, and submits it with the prompt token IDs and output token budget over loopback ZMQ. The worker posts events to the gateway I/O thread. The handler formats the JSON reply or SSE events for `GatewayEndpoint` to write to the client. The diagram’s source links point to the implementation before the handler files were renamed. [Editable request flow](/docs/architecture/http-chat-generation.json) · [HTTP entry point #34](https://github.com/ducnguyen67201/DuckInfer/issues/34)

For `stream: true`, the gateway detokenizes each update with the request’s decoder state, which buffers partial UTF-8 characters. It sends `text/event-stream` on the original HTTP connection. Each completion chunk uses the same public completion ID and creation time. [HTTP streaming issue #65](https://github.com/ducnguyen67201/DuckInfer/issues/65)

The gateway computes usage from the size of the encoded prompt and the generated token IDs in the final engine reply. JSON replies always include these totals on success. Streams send them when the client requests `stream_options.include_usage`. [Request options and usage fields](/README.md#http-chat-completions)

The [router tests](/tests/model_router_test.cpp) use two fake workers to check selection, replies and cancellation. Both request formats, JSON and SSE passed with the cached Qwen2.5-0.5B-Instruct checkpoint on macOS arm64 CPU. Linux, Windows and CUDA verification for routing is pending.

#### Media handlers

Only the [media job fixture](/docs/architecture/README.md#media-jobs) binds [`VideoHandler`](/src/gateway/video_handler.cpp) to the chat endpoint for job control and [MP4 downloads](/docs/architecture/README.md#video-downloads). [Image and audio handlers](/src/gateway/media_handlers.hpp) remain placeholders. Normal serving rejects all three media tasks. The [H3 integration test](/docs/architecture/minimax-h3.md#local-implementation) uses the same route with a native CPU worker and miniature weights.

#### Concurrent HTTP chat streams

![Approved issue #78 design. Two HTTP clients use one ZeroMQ connection for generation commands, cancellations, and replies. The original engine design rotated individual decode turns across active requests.](/docs/architecture/concurrent-http-chat-architecture.svg)

On December 7, 2026, Duc approved the two-stream design in the Codex discussion for [issue #78](https://github.com/ducnguyen67201/DuckInfer/issues/78). That approval covered two active generations, alternating individual decode turns, routing by the existing request ID, and request-scoped cancellation. Alternating turns lets the second stream produce output while the first is active and reuses the decoder’s single-request operations. [Rendered architecture](/docs/architecture/concurrent-http-chat-architecture.svg) · [Editable architecture](/docs/architecture/concurrent-http-chat-architecture.json)

The gateway allows up to five active HTTP chat generations per engine and queues up to 64 waiting requests. One worker-owned DEALER socket carries generation commands and replies for all active requests through the engine’s ROUTER socket. The worker checks each request’s token sequence and routes events by internal request ID. An SSE disconnect or an active generation timeout sends a cancellation command on that connection. The engine matches the cancellation using the ROUTER identity and request ID together. [Gateway worker](/src/gateway/engine_worker.cpp) · [Engine endpoint](/src/engine/engine.cpp)

The two-stream overlap and disconnect checks passed on macOS arm64 with the CPU backend and the pinned Qwen2.5-0.5B-Instruct checkpoint. Verification on CUDA, Linux, and Windows is pending. [Reproduce the checks](/CONTRIBUTING.md#verify-overlapping-http-chat-streams)

## Engine process

`Engine` owns the `EngineEndpoint`, which binds a ZMQ ROUTER socket. The ZMQ routing identity selects the destination connection. The request ID ties the reply to its request. At startup, `ModelRunner` gets its decoder from the device factory. By default the engine selects CUDA for a compatible Qwen2 or Llama checkpoint when CUDA is available, and the CPU decoder otherwise. [Decoder device selection](/docs/architecture/model-architecture-support.md#decoder-device-selection) · [`@/src/engine/engine.hpp`](/src/engine/engine.hpp) · [`@/src/engine/execution/model_runner.hpp`](/src/engine/execution/model_runner.hpp)

### CPU decode batching

Duc approved the original batching design in the Codex discussion on December 7, 2026, for [issue #9](https://github.com/ducnguyen67201/DuckInfer/issues/9). The approval covers one gateway and one engine process on the same machine, an engine-side scheduler, and a shared CPU model forward for ready decode requests. Prefill and decode run in separate turns. CUDA retains the round-robin single-request path. [Issue #82](https://github.com/ducnguyen67201/DuckInfer/issues/82) tracks routing and autoscaling across GPU replicas on Kubernetes.

The first two diagrams preserve the original #9 proposal. The class diagram shows [local step execution](#local-step-execution) for Phase 3 of [#95](https://github.com/ducnguyen67201/DuckInfer/issues/95). Its source references point to the [Phase 2 baseline](https://github.com/ducnguyen67201/DuckInfer/pull/101).

1. [Process boundaries](/docs/architecture/cpu-decode-batching-architecture.svg) shows the gateway, the single engine process, and request-local KV state. [Editable architecture source](/docs/architecture/cpu-decode-batching-architecture.json)
2. [One batch across the processes](/docs/architecture/cpu-decode-process-flow.svg) follows chats A and B from HTTP requests to a shared CPU forward and back to separate SSE streams. [Editable process flow source](/docs/architecture/cpu-decode-process-flow.json)
3. [Engine classes](/docs/architecture/cpu-decode-batching-class-diagram.svg) shows which classes select work, run the batch, and own each request's state. [Editable class diagram source](/docs/architecture/cpu-decode-batching-class-diagram.json)

**Phase 1 · December 14, 2026.** [`GenerationManager`](/src/engine/engine.cpp) keeps one record per admitted chat, matches cancellations by route and request ID, and publishes ordered events. [`Scheduler`](/src/engine/scheduling/scheduler.cpp) queues slot IDs and tracks [`RequestState`](/src/engine/scheduling/request_lifecycle.hpp) separately from turn order. [Scheduler tests](/tests/scheduler_test.cpp) replay both policies without a model or GPU.

The five slots start as `Unused`. A new chat enters `Waiting`. The queue head enters `Prefilling` once it reserves KV credits. After the first sample it enters `Running` if more output is needed, or `Finished` otherwise. The engine can reuse a `Finished`, `Cancelled` or `Failed` slot immediately.

`Scheduler::next()` returns a turn. The engine reads `turn.slot_ids()` to find the requests to run. On CPU, the scheduler alternates one [prompt chunk](#chunked-prefill) with all ready decode rows. Each decode row consumes its last sampled token. CUDA prefills the full uncached prompt and selects one chat per turn in rotation order. On either device, if the oldest prompt must wait for credits, running chats advance and that prompt keeps its place.

`ModelRunner` submits the rows to the shared Qwen2 and Llama CPU decoder. [FP32 projections](/docs/architecture/model-architecture-support.md#cpu-projections) use matrix-vector multiplication for one row and matrix multiplication for a batch when BLAS is available. [Qwen2 CPU projection modes](/docs/weight-quantization.md) select the weight, activation and accumulator types for each linear layer. The CPU converts one input row per token for mixed precision, shares it across output rows and returns FP32 results to the decoder. Within each layer, the CPU visits the rows in sequence for position encoding and attention. A can attend to 100 previous KV positions while B attends to three, and each row appends to its own working KV state. The forward returns a separate logits row for each sampler. If sampling fails for one row, that request ends and the other rows can continue. The CLI uses the same generation state to run one request to completion. [`@/src/engine/execution/model_runner.cpp`](/src/engine/execution/model_runner.cpp) · [`@/src/model/cpu/dense_decoder.cpp`](/src/model/cpu/dense_decoder.cpp) · [`@/src/model/cpu/cpu_ops.cpp`](/src/model/cpu/cpu_ops.cpp)

Local verification on macOS arm64 with Accelerate covered native CPU fixtures for both Qwen2 and Llama and real HTTP streams with Qwen2.5-0.5B-Instruct. The HTTP trace showed two request IDs in one forward. In the two-slot build, it showed B finishing, C entering, and A finishing in that order. CUDA, Linux, and Windows were outside this verification run. [Reproduce the CPU batching checks](/CONTRIBUTING.md#verify-cpu-decode-batching)

### Chunked prefill

**December 16, 2026 · CPU serving.** Duc approved the [#104 design](https://github.com/ducnguyen67201/DuckInfer/issues/104) in the Codex review. The diagram marks the changes from [#103](https://github.com/ducnguyen67201/DuckInfer/pull/103) in bold. The shared executor uses the decoder chosen at startup. This implementation enables chunking for Qwen2 and Llama on CPU. Standalone generation and CUDA still prefill the entire uncached suffix. Mixed prefill and decode batches, preemption and multiple partial prompts remain out of scope.

![ModelRunner shares a decoder and a KV pool. Each chat keeps its own Generation, sampler, cursor and decoder request with one KV lease. GenerationManager executes one turn and commits current results after checking for cancellation.](/docs/architecture/chunked-prefill-architecture.svg)

[Editable architecture source](/docs/architecture/chunked-prefill-architecture.json) · [System overview](/docs/architecture/README.md)

Full prefill can block a streaming chat A for the entire time it takes to process B’s prompt. The [scheduler](/src/engine/scheduling/scheduler.cpp) keeps one partially processed prompt at the queue head and gives A a decode turn between slices. If A finishes, the [engine](/src/engine/engine.cpp) still polls for cancellations between B’s slices. The limit bounds work in tokens. Elapsed time depends on hardware and context length.

For example, B has 49 prompt tokens, a 16-token prefix hit and a test limit of 16. [ModelRunner](/src/engine/execution/model_runner.cpp) reserves once for B’s entire prompt and output allowance, attaches the prefix once and retains the sampler. Each turn prepares only the KV range needed for its input.

| Turn | B’s input positions | Result after validation |
| --- | --- | --- |
| B prefill | 16–31 | `PrefillProgress` advances B to 32. |
| Decode | — | A generates another token. |
| B prefill | 32–47 | B advances to 48 without sampling or publishing pages. |
| Decode | — | A generates another token. |
| B final prefill | 48 | B advances to 49, publishes eligible full pages and records its first sample. |

[Scheduler tests](/tests/scheduler_test.cpp) cover ordering and blocked admission. [Engine tests](/tests/gateway_generation_ipc_test.cpp) check cancellation and ordered replies. [Decoder fixtures](/tests/native_cpu_decoder_test.cpp) compare greedy IDs and final logits with full prefill (absolute FP32 error below `1e-5`) and check seeded sampling, failure and page reuse.

On macOS arm64, local checks with Qwen2.5-0.5B-Instruct and TinyLlama-1.1B-Chat-v1.0 also matched all 66 greedy IDs across 11 prompt lengths per model. The maximum absolute FP32 logit difference was below `3.4e-5`. CUDA host and PTX compilation passed. NVIDIA runtime, Linux and Windows verification remain pending.

#### Choosing the CPU limit

CPU `serve` defaults to **128 uncached tokens per prefill turn**. It was the smallest tested cap that kept the 65-token prompt in one turn. Set `DUCKINFER_PREFILL_CHUNK_TOKENS` to a nonnegative integer at launch. Zero restores full prefill. Invalid values stop CPU startup. Smaller caps let active streams resume sooner but can delay the arriving prompt and reduce throughput.

On one Apple M4 Max, the 128-token cap reduced A’s worst visible gap in all ten long-prompt comparisons. The median fell 72%. B waited 63% longer for first text and combined output throughput fell 7.9%. When A generated 32 tokens instead of 22, the median gap fell from 4,360 to 1,183 ms. All sampled texts and usage counts matched across caps for each workload.

| Cap | Long A gap (ms) | Long B first text (ms) | Long output (tokens/s) | Long peak RSS (MiB) | Solo A total (ms) | Short A gap (ms) | Short B first text (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 4,261 | 4,439 | 2.90 | 2,479 | 5,252 | 251 | 396 |
| 64 | 772 | 9,909 | 2.48 | 2,274 | 5,243 | 385 | 872 |
| 128 | 1,186 | 7,249 | 2.67 | 2,304 | 5,269 | 253 | 393 |
| 256 | 1,918 | 5,887 | 2.76 | 2,389 | 5,279 | 251 | 389 |

Medians of ten trials per condition, rotating cap and workload order. A had a 52-token prompt. After its first visible text, B sent either 65 or 1,073 tokens and generated four. A’s gap is the maximum time between nonempty SSE text events per run. Output counts both streams through the last completion. The [benchmark](/scripts/benchmark-chunked-prefill.py) samples engine RSS every 100 ms, so brief peaks may be missed. Memory includes retained pages from earlier workloads in the same server.

Measured on macOS 15.7.7 arm64, Release with Accelerate, [0a83564](https://github.com/ducnguyen67201/DuckInfer/commit/0a8356498f4d8130be2865321bd86f38a6a9f631) plus the local #104 implementation before the startup log check. Some build and test work overlapped the run. Qwen2.5-0.5B-Instruct used BF16 weights with FP32 execution, greedy sampling, a 64 MiB working KV limit and prefix reuse disabled. Each cap started a fresh server per repeat with a six-token warmup. Set `QWEN_SNAPSHOT` to the local snapshot at revision `7ae557604adf67be50417f59c2c2f167def9a775`.

```sh
python3 -B scripts/benchmark-chunked-prefill.py ./build/duckinfer "$QWEN_SNAPSHOT" --output build/chunked-prefill.json
```

### Local step execution

**Phase 3 · Merged in [#103](https://github.com/ducnguyen67201/DuckInfer/pull/103).** [The engine loop](/src/engine/engine.cpp) uses one synchronous worker per replica. The [step types](/src/engine/execution/step.hpp) separate work selection from execution so a late result cannot write to a chat that inherited a slot.

1. **Prepare.** The scheduler identifies the turn by engine epoch and step number. Each `StepPlan` row carries a slot and request generation, operation, input tokens, starting position and newly bound block handles. The [local executor](/src/engine/execution/model_runner.cpp) prepares every row before launching a forward. A [KVAppend guard](/src/engine/kv_cache/kv_block_manager.hpp) limits writes to that range and rolls back tentative pages if preparation fails.
2. **Execute.** CPU can decode multiple rows together. CUDA runs one row and waits for its stream. Each request retains its decoder state and sampler. The plan borrows input and block handles for one call. Each `StepResult` row reports the computed input count and either prompt progress, a sampled token or a sampling error.
3. **Commit.** The [scheduler](/src/engine/scheduling/scheduler.cpp) accepts a matching result once. The loop reads one queued command before publication. If that command cancels a row, the engine drops its output and still publishes healthy peers in order. A new request in the same slot has a different generation. On the last prompt slice, `Generation::commit()` publishes complete prefix pages, frees prompt IDs and records the first sample. The next decode turn writes that sample’s KV.

[Scheduler tests](/tests/scheduler_test.cpp) cover stale completions. [Decoder tests](/tests/native_cpu_decoder_test.cpp) compare local steps with standalone generation. The standalone CLI keeps its direct path. CPU execution was tested on macOS arm64. [NVIDIA runtime checks](/docs/build.md#verify-cuda-kv-paging) remain pending. Distributed execution would need owned plan data and per-worker completion tracking.

### Working KV admission

**Phase 2 · Merged in [#101](https://github.com/ducnguyen67201/DuckInfer/pull/101).** Each engine’s [`ModelRunner`](/src/engine/execution/model_runner.cpp) owns one [`KVBlockManager`](/src/engine/kv_cache/kv_block_manager.hpp) for its model replica. It uses the [CPU startup limit](#cpu-memory-budget) or the [CUDA backend’s page limit](#cuda-working-kv-pages). Separate capacity checks could race with other requests. A single [reservation](/src/engine/kv_cache/kv_block_manager.cpp) now covers the prompt and maximum output.

| Outcome | What happens to the chat |
| --- | --- |
| `Ready` | The decoder takes its lease with any matching pages attached. New pages bind as the request writes KV. |
| `Wait` | The scheduler keeps the prompt queued without consuming credits. Running chats can advance. |
| `Reject` | The request exceeds the entire pool. HTTP chat returns 400. |

A 30-token prompt with a 10-token output allowance reserves three 16-token pages. Prefill uses two. Position 32 binds the third, and position 34 uses slot 2 in that page. Each handle contains an ID, a generation that changes on reuse, and a manager epoch. The CPU and CUDA stores resolve handles to local addresses.

If a new page allocation fails, the manager can retry once with an idle cached page. A failed reservation rolls back new bindings. Retirement, cancellation and errors release the lease once execution is safe. The [manager tests](/tests/kv_block_manager_test.cpp) exercise contention, rollback and reuse.

### KV prefix cache

**December 15, 2026 · Shared pages for [#88](https://github.com/ducnguyen67201/DuckInfer/issues/88).** Duc approved sharing complete prompt pages on CPU and CUDA in the Codex review. The earlier design copied each retained block into a snapshot and copied it back on a hit. Each engine now has one pool on its selected device. Its `KVBlockManager` owns the [exact prefix index](/src/engine/kv_cache/prefix_cache.hpp) and serializes page retention, attachment and eviction.

![Two requests in one engine share read-only page 7 and write to private pages 2 and 9. The manager recycles a page after the last reference is released.](/docs/architecture/shared-kv-pages-architecture.svg)

[Editable sharing diagram](/docs/architecture/shared-kv-pages-architecture.json) · [Cache settings and logs](/README.md#kv-prefix-cache) · [Prefix tests](/tests/prefix_cache_test.cpp)

1. **Attach.** After reserving the full request budget, [ModelRunner](/src/engine/execution/model_runner.cpp) attaches pages matching the parent prefix and all 16 token IDs. It leaves at least the last prompt token for logits. Both readers keep full admission credits even when they share physical pages.
2. **Publish.** After a successful prefill, the lease indexes complete pages and makes them read-only. Each request appends to its own tail. CUDA waits for its stream before publishing. A zero retention budget skips both lookup and publication.
3. **Retire.** Each reader releases its references when execution is safe. If the pool needs a page or the retention cap is full, the manager evicts the least recently used idle leaf. An active request or a retained child protects the page. Rebinding changes the page generation.

CPU fixtures passed on macOS arm64. CUDA host simulations passed. [NVIDIA runtime checks](/docs/build.md#verify-cuda-prefix-reuse) remain pending.

### CPU working KV pages

[`CpuPageStore`](/src/model/cpu/paged_kv_cache.hpp) holds FP32 keys and values for all decoder layers. The request reads its [working block table](#working-kv-admission) through the lease. Growing the table leaves earlier page IDs and payload addresses stable. The tiled attention kernel reads bounded spans directly from each page. [Paged KV issue #88](https://github.com/ducnguyen67201/DuckInfer/issues/88) · [CPU tiled attention](/docs/architecture/model-architecture-support.md#cpu-tiled-attention)

The [CPU decoder](/src/model/cpu/dense_decoder.cpp) rolls back all rows if a batch reservation fails. The store retains allocated memory for reuse.

The mixed-length allocator fixture counts KV payload bytes. Live bytes cover written token rows, leased bytes include spare rows in active pages, and allocated bytes include idle pages that can be reused. The synthetic FP32 fixture uses two layers, four floats per key or value row, and seven 1,024-byte pages. Run `ctest --test-dir build -R '^paged_kv_cache$' -V` after building. These results were checked on Apple M4 Max with macOS 15.7.7, at base `1642d8e` plus the paging change. [Allocator fixture](/tests/paged_kv_cache_test.cpp)

| Active request lengths in tokens | Live bytes | Leased bytes | Allocated bytes |
| --- | ---: | ---: | ---: |
| 3, 16, 17, 35 | 4,544 | 7,168 | 7,168 |
| 3, 17 after two requests retire | 1,280 | 3,072 | 7,168 |
| 3, 17, 49 after a new request reuses the pages | 4,416 | 7,168 | 7,168 |

The Qwen2 and Llama fixtures compare logits across page boundaries with a scalar FP64 reference. Standalone requests verify batched decode, reservation failure and retry, retirement and page reuse, and shared-page reads with divergent tails. The CPU HTTP fixture checks exact-prefix hits. An HTTP run with the pinned Qwen2.5-0.5B-Instruct checkpoint on macOS arm64 verified batched overlap and that the surviving stream matched standalone generation when the other stream was cancelled. [Native decoder fixture](/tests/native_cpu_decoder_test.cpp) · [Reproduce the HTTP check](/CONTRIBUTING.md#verify-cpu-decode-batching)

#### CPU memory budget

Duc approved the startup budget, launch options and request admission rules for Qwen2 and Llama in the December 14, 2026 Codex review of [#93](https://github.com/ducnguyen67201/DuckInfer/issues/93). The CPU implementation covers `serve` and `generate-tokens`, including automatic CPU selection. The [approved diagram](/docs/architecture/cpu-memory-budget-architecture.svg) and [editable source](/docs/architecture/cpu-memory-budget-architecture.json) reference the code at design time. The December 15 change replaces the separate prefix payload allowance with index metadata.

![CPU startup example. Of 10 GiB available after loading weights, 80% gives 8 GiB. After 2 GiB for buffers and prefix growth, 6 GiB fits 16,384 pages of 384 KiB each.](/docs/architecture/cpu-memory-budget-architecture.svg)

Sizing by context length alone can exceed available RAM. To avoid querying the OS during decoding, DuckInfer [measures available RAM](/src/model/cpu/available_memory.cpp) once after loading weights. The page limit stays fixed until restart. Later allocations can still fail under memory pressure.

| Platform | What constrains available RAM |
| --- | --- |
| Linux | `MemAvailable`, process limits and visible cgroup v1/v2 ancestors |
| macOS | Free pages plus estimated reclaimable file-backed pages, subject to the resident limit. Apple silicon shares memory with the GPU. |
| Windows | Available physical and virtual memory, commit limits and the current job’s limits |

The [planner](/src/model/cpu/memory_budget.cpp) takes 80% of the smallest available memory estimate. Override the fraction with `--memory-utilization` (0 < value ≤ 1, up to six decimal places). After allowing for runtime buffers and [prefix index](#kv-prefix-cache) metadata, the planner rounds down to whole pages. The model context across all [request slots](/src/protocol/messages.hpp) sets an upper bound. Use `--cpu-kv-cache-mib` (positive integer) to lower it further.

The [engine](/src/engine/engine.cpp) signals request events and releases each completed request’s pages before reporting memory. The [KV cache log](/src/cli/kv_cache_log.cpp) samples usage, limits decode updates to once every two seconds across chats and formats the [terminal display and redirected records](/README.md#memory-logs). The startup record reports `max_pages` and the limiting factor (`binding=memory`, `manual` or `context`). Incomplete readings require a manual cap. Known limits still apply. Startup fails if the budget cannot fit one page.

[Verification](/CONTRIBUTING.md#verify-the-cpu-memory-budget) covered macOS arm64 and simulated Linux limits. Native Linux and Windows checks remain pending.

### CUDA working KV pages

On December 12, 2026, Duc approved the private CUDA paging proposal in the Codex discussion for issue #88. The approved scope covers Qwen2 and Llama, a decoder-owned VRAM pool, request-local host and device block tables, stream-ordered reads and writes, and bounded admission. The diagram captures the design at approval and links to the contiguous implementation that informed it. [Paged KV issue #88](https://github.com/ducnguyen67201/DuckInfer/issues/88) · [Editable diagram source](/docs/architecture/cuda-paged-kv-architecture.json)

![Approved CUDA paging design. The engine checks page credits before prefill. A request maps logical pages to stable VRAM pages, uploads the corresponding device pointers, and uses the same stream to scatter new K/V rows, run attention, and copy logits back. Page retirement follows stream completion.](/docs/architecture/cuda-paged-kv-architecture.svg)

With [engine-owned admission](#working-kv-admission), `CudaPageStore` resolves each handle to a VRAM address. The request uploads these addresses to its device table. Pages span 16 tokens across all layers and live in slabs allocated on demand. In each layer, cuBLAS projects new K/V rows into scratch. CUDA applies RoPE at the original positions and scatters rows into their slots. The existing 16-key attention tile resolves one page base and clips reads to the causal limit. Appending pages keeps the addresses of earlier K/V stable and avoids copying the computed context during growth. [CUDA pool](/src/model/cuda/cuda_paged_kv_cache.cpp) · [CUDA kernels](/src/model/cuda/cuda_ops.cu)

One request stream orders the table upload, K/V writes, attention, and logits transfer. Completion, cancellation, and recoverable failure return capacity only after the relevant GPU work completes. If a stream cannot be drained, the store quarantines its device table and the manager stops admitting work or reusing those pages. On a hit the device table points directly to [shared prefix pages](#kv-prefix-cache). Only the suffix receives new writes. [Engine scheduling](/src/engine/engine.cpp) · [CUDA budget and verification](/docs/build.md#verify-cuda-kv-paging)

**Verification** · The earlier Qwen2 and Llama paging implementation passed on a Tesla T4. Phase 2 passed host compilation and simulated CUDA calls on macOS arm64. NVIDIA execution and numerical parity remain pending for this change. The engine interleaves CUDA requests one step at a time. Batched CUDA decode remains separate work. [Verification scope and commands](/docs/build.md#verify-cuda-kv-paging)

### Token selection

![DuckInfer applies checkpoint sampling defaults and request overrides to the engine defaults. ModelRunner passes the resolved settings and prompt to a request-local sampler, which selects IDs from decoder logits and tracks token history.](/docs/architecture/token-sampling.svg)

At model startup, `Checkpoint` reads supported sampling fields from the optional `generation_config.json` beside `config.json`. Hugging Face metadata comes from the same pinned revision as the weights. `ModelRunner` retains the model defaults after checkpoint release. At generation time it applies CLI or HTTP overrides field by field. The HTTP gateway forwards only the provided options over loopback ZMQ with the prompt IDs and token budget, including explicit values that disable inherited filters.

The runner creates one `TokenSampler` per request. The decoder produces logits. The sampler applies repetition penalty to distinct token IDs seen in the prompt and output, selects the next token, and tracks its own random state. [Editable sampling diagram](/docs/architecture/token-sampling.json) · [Sampling options](/README.md#token-sampling)

## Model checkpoints

The [native model architecture support spec](/docs/architecture/model-architecture-support.md) defines how the checkpoint loader hands off to execution and how to add a decoder family.

`Checkpoint` reads `model_type` from a local `config.json`. The model catalog lists supported types and their handlers in `MODEL_REGISTRY`. The registry is compiled into DuckInfer and rejects unsupported types before opening the weight file. [`@/model-catalog/model_registry.cpp`](/model-catalog/model_registry.cpp)

To support another model type, implement its `read_config` and `validate_weights` callbacks in a model-specific folder under `src/model/`. Add the handler source to the `duckinfer_checkpoint` target and register the callbacks under its `model_type` in `MODEL_REGISTRY`. The Qwen2 and Llama handlers validate their own config schemas and tensor bindings. [`@/CMakeLists.txt`](/CMakeLists.txt) · [`@/src/model/qwen2/qwen2_checkpoint.cpp`](/src/model/qwen2/qwen2_checkpoint.cpp) · [`@/src/model/llama/llama_checkpoint.cpp`](/src/model/llama/llama_checkpoint.cpp)

`Checkpoint` owns the host buffer for one `model.safetensors` file. Tensor views expose names, shapes, and bytes in their stored BF16, FP16, or FP32 type. [Checkpoint loading issue](https://github.com/ducnguyen67201/DuckInfer/issues/11)

[Local H3 inspection](/README.md#inspect-minimax-h3-metadata-offline) can instead build a component [tensor index](/src/model/tensor_index.hpp) from `model.safetensors.index.json` and the shard headers. Each entry records the shard name, dtype, shape, absolute file offset and byte length. The inspector checks membership, ranges and the declared total size when present. It requests only metadata from the files. The byte counters describe application reads of the index and shards, excluding pipeline configs and OS read-ahead.

The index and each shard header are limited to 4 MiB each and 16 MiB combined, including header lengths. The component accepts up to 1,024 regular, local shards and 65,536 tensor names. Use a stable snapshot during inspection. Shard filenames must be simple basenames in the component directory. The CLI rejects symlinks below the snapshot root.

The native weight reader accepts one index or one standalone file per component. The allowed stems are `model` and `diffusion_pytorch_model`, with suffix `.safetensors.index.json` or `.safetensors`. Ambiguous layouts fail before reading any payload. Only the registered text encoder is exposed by the inspector.

With `--tensor`, a [WeightStore](/src/model/weight_store.hpp) keeps only the selected shard open after checking all headers. It checks the file length, reserves the requested payload and reads its exact range in chunks of at most 1 MiB. Cancellation is checked between chunks. Closing the store leaves outstanding leases valid. Each move-only `WeightLease` owns the bytes behind a borrowed `TensorView`. The inspector copies samples before releasing the lease. Empty tensors have no samples. A failed read or cancellation releases the reservation on scope exit. The synchronous store counts live payload bytes separately from metadata, process memory and the serving KV budget.

`inspect-checkpoint` accepts an existing directory or a public Hugging Face `owner/model` ID. For a model ID, DuckInfer resolves `main` to a commit on the first run. It checks `config.json` before fetching weights from that same commit. The download is staged and validated before DuckInfer publishes the snapshot. Subsequent runs reuse the selected revision, even if `main` has moved. [Download and cache issue](https://github.com/ducnguyen67201/DuckInfer/issues/17)

The cache defaults to `~/Library/Caches/DuckInfer` on macOS, `$XDG_CACHE_HOME/duckinfer` or `~/.cache/duckinfer` on Linux, and `%LOCALAPPDATA%\DuckInfer\Cache` on Windows. To pass a missing relative local path in `owner/model` form, start it with `./`. [Manage cached models and override the cache location](/README.md#manage-cached-models)

The checkpoint and tokenizer loaders share the cache module for revision lookup and snapshot publication. The same module serves `models list` and `models remove`. [`@/src/model/checkpoint_cache.hpp`](/src/model/checkpoint_cache.hpp)

The model adapter passes the normalization kind and config epsilon to the CPU decoder. During construction, `build_norm()` selects the CPU kernel and prepares the scale and any bias from checkpoint tensors. The decoder calls the prepared operation wherever the architecture requires normalization. Qwen2 and Llama use RMSNorm at their attention and feed-forward inputs and before the output projection. The builder also supports LayerNorm for future model adapters. [`@/src/model/cpu/normalization.cpp`](/src/model/cpu/normalization.cpp)

The CPU and CUDA decoders for Qwen2 and Llama call `forward_dense_layer`. The family adapters handle config checks and weight bindings. Both adapters can supply the shared config and tensors to `CudaDenseDecoderModel`. Each decoder holds its prepared weights and supplies the operations for its device. Each request owns its KV state on that device. [Shared dense decoder layer design](/docs/architecture/model-architecture-support.md#shared-dense-decoder-layer)

Host loading was verified on macOS with Qwen2.5-0.5B-Instruct in BF16 and with FP16, FP32, and mixed-dtype fixtures. [Verify checkpoint loading](/CONTRIBUTING.md#verify-checkpoint-loading)

## Tokenizer

A local pipeline with `model_index.json` selects its tokenizer through the [pipeline registry](/model-catalog/pipeline_registry.cpp). [Tokenizer::from_pipeline](/src/tokenizer/tokenizer.cpp) checks the component and its configuration. The [Rust loader](/src/tokenizer/src/lib.rs) verifies existing token IDs and assigns missing markers in the configured order. H3 uses raw prompt text without a chat template.

`Tokenizer` loads a Hugging Face `tokenizer.json` into process memory through the Hugging Face Tokenizers Rust library. The C++ interface exposes raw-text `encode` and `decode`. The library applies the vocabulary, pre-tokenization rules, and decoder defined by the file. Tokenization uses the CPU. [`@/src/tokenizer/tokenizer.hpp`](/src/tokenizer/tokenizer.hpp) · [Issue #13](https://github.com/ducnguyen67201/DuckInfer/issues/13)

`tokenize` accepts a directory or a public Hugging Face model ID with a compatible `tokenizer.json`. A Hub tokenizer shares the same revision cache as its checkpoint. DuckInfer backfills missing files from that revision whether the tokenizer or weights were downloaded first. A cached tokenizer also works for model architectures outside the checkpoint registry. [Inspect tokenization](/README.md#inspect-tokenization)

## Tensor storage

`ExecutionBackend` prepares a `BackendTensor` from a checkpoint `TensorView`. The tensor carries its shape, dtype, and logical byte size. `MetalBackend` copies the host bytes into an owned shared Metal buffer on macOS. Readback uses a GPU copy into a second shared buffer and waits for completion before returning the tensor bytes. [`@/src/backend/execution_backend.hpp`](/src/backend/execution_backend.hpp) · [`@/src/backend/metal_backend.cpp`](/src/backend/metal_backend.cpp) · [Issue #12](https://github.com/ducnguyen67201/DuckInfer/issues/12)

`serve --model` resolves a local directory or Hugging Face model ID through the same checkpoint loader as `inspect-checkpoint`. The engine prepares the selected decoder, releases the host checkpoint, and signals readiness before the gateway starts. On macOS, it also holds the Metal embedding tensor until shutdown. [Run the server](/README.md#run-the-server) · [Decoder device selection](/docs/architecture/model-architecture-support.md#decoder-device-selection)

## Cross-platform local startup

The launcher starts the engine with a system-assigned loopback ZeroMQ port. The engine reports its address over a private startup pipe after device validation and model preparation. With `--model`, a second line carries a bounded, versioned [model identity](/src/server/served_model.hpp) with the public ID, validated family and resolved snapshot directory. The [launcher](/src/server/engine_process.cpp) checks that the ID matches the launch argument and reaps the child on shutdown.

The engine owns the decoder. The gateway loads the tokenizer and chat template once from the [same snapshot](/src/cli/checkpoint_source.cpp), even if another process changes the cached Hub revision during startup. A mismatched directory fails startup. If the supervisor observes the engine exit, the router marks new chat requests unavailable.

The default transport uses loopback TCP on macOS, Linux, and Windows. This avoids creating a temporary socket directory and lets the OS choose a free port. Direct filesystem-backed IPC remains available on ZeroMQ builds that support it. [Issue #4](https://github.com/ducnguyen67201/DuckInfer/issues/4) · [ZeroMQ local TCP addresses](https://libzmq.readthedocs.io/en/latest/zmq_tcp.html#assigning-a-local-address-to-a-socket)

### Internal IPC smoke check

On a host with ZeroMQ IPC support, start the engine from the repository root in one terminal.

```sh
./build/duckinfer engine ipc:///tmp/duckinfer-quickstart.sock
```

Wait for `Engine ready`, then send a request from a second terminal in the same directory.

```sh
./build/duckinfer gateway ipc:///tmp/duckinfer-quickstart.sock request-1 "Hello"
```

Check that the gateway prints this reply.

```text
request-1 DuckInfer engine reply
```

Press Ctrl+C in the engine terminal to stop it.

## Typed requests at process boundaries

The gateway and engine exchange version 1 JSON messages over local ZeroMQ. The engine uses the ZeroMQ routing identity to reply to the originating connection and echoes the `request_id` to identify the request. An `EngineRequestId` is 1–256 bytes. Each JSON payload is limited to 64 KiB. [`@/src/protocol/messages.hpp`](/src/protocol/messages.hpp) · [`@/src/protocol/messages.cpp`](/src/protocol/messages.cpp)

| Request | Reply |
| --- | --- |
| `Submit` carries a text prompt. | The placeholder path replies with `Delta` followed by `Finished`. |
| `Generate` carries a nonempty array of unsigned 32-bit prompt `token_ids`, a `max_new_tokens` budget from 1 to 128, optional `sampling` overrides, and an optional `stream` flag. | With `stream: true`, each non-EOS token produces a `GeneratedToken` with a one-based `seq` and a `token_id` before the terminal result. `Generated` contains the completed batch of new token IDs and `reached_eos`. `GenerationFailure` contains a diagnostic `message` and an `invalid_request` flag. True identifies invalid generation input. False covers an unavailable decoder or an engine failure. |
| `CancelGeneration` carries the request ID of an active HTTP generation. The gateway sends it when an active SSE client disconnects or a submitted generation times out. | One-way command. The engine releases the matching generation if it is still active. |
| The [video fixture](/docs/architecture/README.md#video-downloads) uses `SubmitVideo` with a prompt, then `GetVideoStatus` or `CancelVideo` with a job ID. | `VideoSnapshot` reports job state and progress. Each command can also receive a `MediaFailure`. |
| `AcquireVideoRead` carries a job ID. `ReleaseVideoRead` carries the lease ID for one download. | `VideoReadGrant` gives the gateway a lease ID, artifact ID and byte count. `VideoReadReleased` acknowledges release. File paths and MP4 bytes stay off the wire. |

Malformed wire payloads are logged and discarded during decoding. These examples show a streaming request, one token update, the two possible terminal replies, and a cancellation for another request.

```jsonl
{"version":1,"type":"generate","request_id":"req-42","token_ids":[14990],"max_new_tokens":1,"sampling":{"temperature":0},"stream":true}
{"version":1,"type":"generated_token","request_id":"req-42","seq":1,"token_id":3837}
{"version":1,"type":"generated","request_id":"req-42","token_ids":[3837],"reached_eos":false}
{"version":1,"type":"generation_failure","request_id":"req-42","invalid_request":false,"message":"The engine has no loaded model"}
{"version":1,"type":"cancel_generation","request_id":"req-43"}
```

HTTP `POST /v1/chat/completions` sends `Generate` through the gateway worker. A nonstreaming request returns a `chat.completion` JSON object with the complete text in `choices[0].message.content`. A streaming request returns `data:` events with `chat.completion.chunk` objects and text in `choices[0].delta.content`. Both paths report `finish_reason` as `stop` at EOS and `length` at the token limit. A successful stream ends with `data: [DONE]`. The gateway returns a JSON error if generation fails before the stream starts, or an SSE data frame with an `error` object if it fails after the headers. WebSocket `/generate` still uses `Submit` for fixed replies. [OpenAI Chat Completions streaming events](https://developers.openai.com/api/reference/resources/chat/subresources/completions/streaming-events/)

The WebSocket API uses `ClientRequestId` for the ID supplied by the client. Its planned cancellation path will validate that ID and use the connection’s `RequestStreamRouter` entry to find the associated `EngineRequestId`.
