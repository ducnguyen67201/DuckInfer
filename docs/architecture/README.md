# DuckInfer architecture

1. [System overview](#system-overview) follows a request through the serving system.
2. [C++ module design](/docs/architecture/cpp-module-design.md) follows [concurrent chats](/docs/architecture/cpp-module-design.md#concurrent-http-chat-streams) through [CPU decode batching](/docs/architecture/cpp-module-design.md#cpu-decode-batching) and [chunked prefill](/docs/architecture/cpp-module-design.md#chunked-prefill). See how requests [share full KV pages](/docs/architecture/cpp-module-design.md#kv-prefix-cache). For cache limits, see the [CPU memory budget](/docs/architecture/cpp-module-design.md#cpu-memory-budget) and [CUDA working KV pages](/docs/architecture/cpp-module-design.md#cuda-working-kv-pages).
3. [Model architecture support](/docs/architecture/model-architecture-support.md) specifies how a checkpoint becomes a native decoder. The [decoder execution diagram](/docs/architecture/model-architecture-support.md#decoder-execution) covers device selection, the shared layer, CPU and CUDA projections, and the shared CUDA constructor for compatible model families.
4. [Token selection](/docs/architecture/cpp-module-design.md#token-selection) shows the sampling configuration and request history.
5. [Media jobs](#media-jobs) follows the [video job state machine](#video-job-state-machine) through scheduling, pauses, cancellation and [video downloads](#video-downloads).
6. [MiniMax H3 text-to-video](/docs/architecture/minimax-h3.md) maps a prompt to the [approved C++ classes](/docs/architecture/minimax-h3-classes.svg) and defines the release checks. The [CPU test pipeline](/docs/architecture/minimax-h3.md#local-implementation) uses miniature weights. Serving a real H3 checkpoint remains planned.

## System overview

The [local engine loop](/docs/architecture/cpp-module-design.md#local-step-execution) prepares a step, runs it on CPU or CUDA and checks the result before publishing tokens. Diagram references point to the [merged KV manager](https://github.com/ducnguyen67201/DuckInfer/pull/101). The diagram also shows the proposed Phase 1 serving architecture for one Apple GPU, from a WebSocket client through the ZMQ process boundary to the scheduler and custom Metal backend. The C++20 stack for the server, runtime, and benchmark tools was approved in the project discussion on December 2, 2026. The [WebSocket gateway and local ZMQ connection](/docs/architecture/cpp-module-design.md#gateway-process) serve fixed replies. Native generation runs through the CLI and [HTTP chat](/docs/architecture/cpp-module-design.md#http-chat-generation). Model-generated WebSocket streams are planned. The [gateway and engine startup design](/docs/architecture/cpp-module-design.md#cross-platform-local-startup) targets macOS, Linux, and Windows.

![DuckInfer serving architecture. The client connects to a WebSocket gateway, which uses ZMQ to reach the engine. The local engine exchanges a StepPlan and StepResult with the worker using bounded KV pages. The separate planned path dispatches work to Metal. A separate benchmark runner can replay requests against DuckInfer and a reference server.](/docs/architecture/system-overview.svg)

**Zoom into either process** to see its proposed C++ classes. [Gateway process](/docs/architecture/cpp-module-design.md#gateway-process) · [Engine process](/docs/architecture/cpp-module-design.md#engine-process)

[Editable diagram source](/docs/architecture/system-overview.json)

vLLM V1 informed the frontend–engine split, the use of ZMQ between processes, and where scheduling and KV-cache management live. DuckInfer’s design uses a WebSocket `/generate` endpoint and a C++ model runner with custom Metal kernels. [vLLM V1 process architecture](https://docs.vllm.ai/en/stable/design/arch_overview/#v1-process-architecture)

## Media jobs

**Video runs only in a test fixture.** Normal `duckinfer serve` binds chat and rejects media before tokenization. Duc approved the [Phase 6A lifecycle](https://github.com/ducnguyen67201/DuckInfer/pull/115) and Phase 6B integration in the December 21, 2026 Codex reviews. The approved scope is one engine loop, a test video route and a simulated executor. Keeping both managers on one thread lets chat and video share a device safely without a second scheduler or HTTP polling.

### Engine and job ownership

```text
POST /v1/chat/completions -> ModelRouter
  |-- chat           -> ChatCompletionsHandler -> tokens
  +-- generate_video -> VideoHandler           -> command (test only)
                              |
                     EngineWorker (ZeroMQ)
                              |
                  EngineEndpoint::serve_socket
                     |                     |
              GenerationManager       MediaRuntime <---- worker wake
               |-- Scheduler               |
               +-- ModelRunner        MediaJobManager
                    |                   |-- JobStore (queue and records)
                    +-- KVBlockManager  |-- DeviceMemoryManager (leases)
                                        |-- VideoExecutor (one step)
                                        +-- ArtifactStore (staged output)
```

The [engine](/src/engine/engine.cpp) polls the gateway and a [local worker signal](/src/engine/media/media_runtime.cpp) until the next deadline. The worker queues a result before signalling. Only the engine changes job state. It applies observed cancellations before publishing results and checks each job, attempt and step key. When the loop exits it drains the worker before releasing the borrowed services.

[The HTTP fixture](/tests/media_runtime_test.cpp) binds `test-video` with task `generate_video`. Send `input` as `{"text":"Toronto sunset"}` to submit or `{"action":"status","job_id":"…"}` to read a snapshot. Use `cancel` in place of `status` to stop the job. The [gateway](/src/gateway/video_handler.cpp) returns 202 after admission and 200 for controls. Each command has a fresh ID. The job ID lasts across disconnects until expiry or engine restart. The worker never replays a lost submission.

[EngineWorker](/src/gateway/engine_worker.cpp) reserves separate capacity for submissions, controls, read grants and releases. Each category allows eight outstanding commands alongside five chat slots. Invalid input returns 400, unknown jobs 404, a full job store 429 and an unavailable route or saturated IPC queue 503. The fixture trusts one client. Public serving still needs owner checks, retry deduplication, a measured device budget and a real executor.

### Video downloads

Duc approved Phase 6C in the December 21, 2026 Codex review. The original single-client delivery test uses a prerecorded [test clip](/tests/fixtures/video.mp4) and keeps the server copy for **one hour from successful publication**. Downloading never resets the timer. The client chooses where to save its own copy.

```text
Worker stages MP4 -> Engine accepts current step -> Rename into session -> Succeeded
Client posts job ID -> Gateway requests a read grant -> Engine checks state and expiry
Client saves MP4    <- Gateway streams file from disk <- Grant with key and byte count
At one hour         -> Reject new reads -> Last reader closes -> Delete server file
```

After a successful status check, send the following body to the same `POST /v1/chat/completions` endpoint in the fixture.

```json
{"model":"test-video","task":"generate_video","input":{"action":"content","job_id":"<id from submit>"}}
```

HTTP 200 carries `video/mp4` with an exact `Content-Length`. Save to a temporary file until the byte count matches. Retry interrupted downloads with the same job ID. A job without a successful output returns 409, an unknown or expired ID returns 404 and a full reader pool returns 429. A file open failure returns 503. If a transfer fails after the headers, the gateway closes the connection.

- [FileArtifactStore](/src/engine/media/file_artifact_store.cpp) uses `<cache>/media/<session>/<artifact>/video.mp4` in a trusted local cache. The [cache root](/src/model/checkpoint_cache.cpp) defaults to `~/Library/Caches/DuckInfer` on macOS. The test injects its own temporary cache, even when run directly. Use a private cache directory on Windows because the session inherits its access permissions. Staged files, retained files and expired files with readers share a separate disk limit.
- [JobStore](/src/engine/media/job_store.cpp) allows four readers by default. Expiry hides the job immediately. A missing release expires two minutes after the grant. Orderly shutdown removes the session. Crash recovery is outside this phase.
- The [gateway video writer](/src/gateway/video_download.cpp) reads one 64 KiB chunk at a time on a file worker and waits for each socket write. Only read permissions and metadata cross ZeroMQ. Transfers have a 90-second deadline and each write has a 10-second timeout.

Verified locally on macOS arm64 with the CPU chat fixture. Linux CI runs the delivery test. Windows CI covers only the CPU decoder.

### Video job state machine

```text
Queued -- reserve memory, start step 1 --> Running -- publish --> Succeeded
   |                                        |   ^
   | cancel                           pause |   | resume
   v                                        v   |
Cancelled                                  Paused

Running or Paused -- cancel or timeout --> Cancelling
                                           |-- safe stop on cancel -> Cancelled
                                           `-- timeout or error ----> Failed
Queued, Running or Paused -- error --> Failed
```

[JobLifecycle](/src/engine/media/job_lifecycle.hpp) checks every transition. Cancellation discards late output. A stop has a five-second acknowledgement deadline by default. A missing acknowledgement quarantines outstanding leases. The manager fails waiting and future chats on that shared device. A separate chat device can continue.

### When chat interrupts video

With `IdleOnly`, chat waits for the current video step to finish. The video keeps its progress and releases its temporary workspace. The [manager test](/tests/media_job_manager_test.cpp) advances a manual clock by five seconds. The HTTP fixture uses 50 ms and five concurrent CPU streams. The simulated media budget excludes chat KV capacity.

```text
Time    Chat                       Video on the shared device
 |      Request arrives            Finish step 12
 |      Prefill and decode         Paused, keep resident state
 |      Last chat finishes         Wait for the quiet interval
 v      Still idle                 Reacquire scratch, resume at step 13
```
