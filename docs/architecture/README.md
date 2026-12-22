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

**Phase 6A · Local tests only.** [`MediaJobManager`](/src/engine/media/media_job_manager.cpp) runs one video job at a time with a bounded queue. The [tests](/tests/media_job_manager_test.cpp) use a manual clock, the chat scheduler and a fake video executor. The production [gateway](/docs/architecture/cpp-module-design.md#planned-media-handlers) still rejects media requests.

On December 21, 2026, Duc approved these three design views in the Codex review.

| Read in order | Behavior | Source |
| --- | --- | --- |
| [1. Engine ownership](/docs/architecture/media-jobs/engine-runtime-classes.svg) | The engine thread owns job state. A busy worker leaves the prompt first in line. | [JSON](/docs/architecture/media-jobs/engine-runtime-classes.json) |
| [2. Video job lifetime](/docs/architecture/media-jobs/video-job-classes.svg) | Cancellation discards late output. Memory stays reserved until the worker confirms a safe stop. | [JSON](/docs/architecture/media-jobs/video-job-classes.json) |
| [3. Chat interrupts video](/docs/architecture/media-jobs/chat-interrupts-video.svg) | On a shared device, step 12 finishes and releases its workspace. Video keeps its state and resumes at step 13 after chat goes quiet. | [JSON](/docs/architecture/media-jobs/chat-interrupts-video.json) |

### Video job state machine

Each admitted job stays in `Queued` until the manager reserves memory and the worker accepts the first step. [`JobLifecycle::can_transition`](/src/engine/media/job_lifecycle.hpp) defines the legal moves for one job. `Succeeded`, `Cancelled` and `Failed` are terminal.

```mermaid
stateDiagram-v2
    accTitle: Video job lifecycle
    accDescr: Jobs wait for a worker, can pause between steps and end in success, cancellation or failure.
    [*] --> Queued: Request admitted
    Queued --> Running: Worker accepts
    Queued --> Cancelled: Cancel before start
    Running --> Cancelling: Cancel or timeout
    Running --> Paused: Yield to chat or wait
    Paused --> Running: Resume
    Paused --> Cancelling: Cancel or timeout
    Cancelling --> Cancelled: Safe stop

    Running --> Succeeded: Output published
    Queued --> Failed: Timeout or start error
    Running --> Failed: Step or output error
    Paused --> Failed: Unsafe stop
    Cancelling --> Failed: Timeout or error
```

**Pause keeps progress.** With `IdleOnly`, a chat arriving during step 12 waits for that step to finish. The job releases temporary workspace and keeps its resident state. After the chat queue stays quiet for the configured interval, the worker can resume at step 13 once it has workspace again.

**Cancellation ends the job.** A queued job frees its place immediately. A running or paused job enters `Cancelling` and discards late output. If the worker cannot confirm a safe stop, the manager keeps the affected memory charged and blocks further work on that device.
