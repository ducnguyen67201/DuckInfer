# DuckInfer architecture

1. [System overview](#system-overview) follows a request through the serving system.
2. [C++ module design](/docs/architecture/cpp-module-design.md) follows [concurrent chats](/docs/architecture/cpp-module-design.md#concurrent-http-chat-streams) through [CPU decode batching](/docs/architecture/cpp-module-design.md#cpu-decode-batching) and [chunked prefill](/docs/architecture/cpp-module-design.md#chunked-prefill). See how requests [share full KV pages](/docs/architecture/cpp-module-design.md#kv-prefix-cache). For cache limits, see the [CPU memory budget](/docs/architecture/cpp-module-design.md#cpu-memory-budget) and [CUDA working KV pages](/docs/architecture/cpp-module-design.md#cuda-working-kv-pages).
3. [Model architecture support](/docs/architecture/model-architecture-support.md) specifies how a checkpoint becomes a native decoder. The [decoder execution diagram](/docs/architecture/model-architecture-support.md#decoder-execution) covers device selection, the shared layer, CPU and CUDA projections, and the shared CUDA constructor for compatible model families.
4. [Token selection](/docs/architecture/cpp-module-design.md#token-selection) shows the sampling configuration and request history.
5. [Media jobs](#media-jobs) follows the [video job state machine](#video-job-state-machine) through scheduling, pauses and cancellation.

## System overview

The [local engine loop](/docs/architecture/cpp-module-design.md#local-step-execution) prepares a step, runs it on CPU or CUDA and checks the result before publishing tokens. Diagram references point to the [merged KV manager](https://github.com/ducnguyen67201/DuckInfer/pull/101). The diagram also shows the proposed Phase 1 serving architecture for one Apple GPU, from a WebSocket client through the ZMQ process boundary to the scheduler and custom Metal backend. The C++20 stack for the server, runtime, and benchmark tools was approved in the project discussion on December 2, 2026. The [WebSocket gateway and local ZMQ connection](/docs/architecture/cpp-module-design.md#gateway-process) serve fixed replies. Native generation runs through the CLI and [HTTP chat](/docs/architecture/cpp-module-design.md#http-chat-generation). Model-generated WebSocket streams are planned. The [gateway and engine startup design](/docs/architecture/cpp-module-design.md#cross-platform-local-startup) targets macOS, Linux, and Windows.

![DuckInfer serving architecture. The client connects to a WebSocket gateway, which uses ZMQ to reach the engine. The local engine exchanges a StepPlan and StepResult with the worker using bounded KV pages. The separate planned path dispatches work to Metal. A separate benchmark runner can replay requests against DuckInfer and a reference server.](/docs/architecture/system-overview.svg)

**Zoom into either process** to see its proposed C++ classes. [Gateway process](/docs/architecture/cpp-module-design.md#gateway-process) · [Engine process](/docs/architecture/cpp-module-design.md#engine-process)

[Editable diagram source](/docs/architecture/system-overview.json)

vLLM V1 informed the frontend–engine split, the use of ZMQ between processes, and where scheduling and KV-cache management live. DuckInfer’s design uses a WebSocket `/generate` endpoint and a C++ model runner with custom Metal kernels. [vLLM V1 process architecture](https://docs.vllm.ai/en/stable/design/arch_overview/#v1-process-architecture)

## Media jobs

**Phase 6A runs in tests only.** The [gateway](/docs/architecture/cpp-module-design.md#planned-media-handlers) still rejects media requests. Duc approved the engine roles, video job lifecycle and shared-device scheduling in the December 21, 2026 Codex review.

### Engine and job ownership

```text
Production chat
EngineEndpoint -> GenerationManager
                  |-- owns Scheduler
                  |-- borrows ModelRunner -> owns KVBlockManager
                  `-- creates LocalExecutor (StepPlan -> StepResult)

Phase 6A test loop
ChatDemand -> MediaJobManager
              |-- borrows JobStore (bounded queue)
              |-- borrows DeviceMemoryManager (memory leases)
              |-- borrows VideoExecutor (worker holds tensors)
              |-- borrows ArtifactStore (published output)
              `-- owns up to one ActiveVideo (resident lease)
                  `-- owns up to one InFlightStep (scratch lease)
```

The [test loop](/tests/media_job_manager_test.cpp) checks `Scheduler::empty()` and passes `Quiet` or `Pending` to [`MediaJobManager::advance()`](/src/engine/media/media_job_manager.cpp). A busy worker leaves the prompt first in line. The manager checks the job, attempt and step number before accepting a step result.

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

[JobLifecycle](/src/engine/media/job_lifecycle.hpp) checks every transition. Cancellation discards late output. If the worker cannot confirm a safe stop, the manager keeps the memory reserved and blocks device reuse.

### When chat interrupts video

With `IdleOnly`, chat waits for the current video step to finish. The video keeps its progress and releases its temporary workspace. The [test](/tests/media_job_manager_test.cpp) sets the quiet interval to five seconds.

```text
Time    Chat                       Video on the shared device
 |      Request arrives            Finish step 12
 |      Prefill and decode         Paused, keep resident state
 |      Last chat finishes         Wait for the quiet interval
 v      Still idle                 Reacquire scratch, resume at step 13
```
