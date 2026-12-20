# DuckInfer architecture

1. [System overview](#system-overview) follows a request through the serving system.
2. [C++ module design](/docs/architecture/cpp-module-design.md) follows [concurrent chats](/docs/architecture/cpp-module-design.md#concurrent-http-chat-streams) through [CPU decode batching](/docs/architecture/cpp-module-design.md#cpu-decode-batching) and [chunked prefill](/docs/architecture/cpp-module-design.md#chunked-prefill). See how requests [share full KV pages](/docs/architecture/cpp-module-design.md#kv-prefix-cache). For cache limits, see the [CPU memory budget](/docs/architecture/cpp-module-design.md#cpu-memory-budget) and [CUDA working KV pages](/docs/architecture/cpp-module-design.md#cuda-working-kv-pages).
3. [Model architecture support](/docs/architecture/model-architecture-support.md) specifies how a checkpoint becomes a native decoder. The [decoder execution diagram](/docs/architecture/model-architecture-support.md#decoder-execution) covers device selection, the shared layer, CPU and CUDA projections, and the shared CUDA constructor for compatible model families.
4. [Model configuration and registries](/docs/architecture/cpp-module-design.md#model-configuration-and-registries) follows standalone tokenization from a local directory or Hub ID to token IDs. [Diagram](/docs/architecture/model-configuration-architecture.svg) · [Editable source](/docs/architecture/model-configuration-architecture.json)
5. [Token selection](/docs/architecture/cpp-module-design.md#token-selection) shows the sampling configuration and request history.

## System overview

The [local engine loop](/docs/architecture/cpp-module-design.md#local-step-execution) prepares a step, runs it on CPU or CUDA and checks the result before publishing tokens. Diagram references point to the [merged KV manager](https://github.com/ducnguyen67201/DuckInfer/pull/101). The diagram also shows the proposed Phase 1 serving architecture for one Apple GPU, from a WebSocket client through the ZMQ process boundary to the scheduler and custom Metal backend. The C++20 stack for the server, runtime, and benchmark tools was approved in the project discussion on December 2, 2026. The [WebSocket gateway and local ZMQ connection](/docs/architecture/cpp-module-design.md#gateway-process) serve fixed replies. Native generation runs through the CLI and [HTTP chat](/docs/architecture/cpp-module-design.md#http-chat-generation). Model-generated WebSocket streams are planned. The [gateway and engine startup design](/docs/architecture/cpp-module-design.md#cross-platform-local-startup) targets macOS, Linux, and Windows.

![DuckInfer serving architecture. The client connects to a WebSocket gateway, which uses ZMQ to reach the engine. The local engine exchanges a StepPlan and StepResult with the worker using bounded KV pages. The separate planned path dispatches work to Metal. A separate benchmark runner can replay requests against DuckInfer and a reference server.](/docs/architecture/system-overview.svg)

**Zoom into either process** to see its proposed C++ classes. [Gateway process](/docs/architecture/cpp-module-design.md#gateway-process) · [Engine process](/docs/architecture/cpp-module-design.md#engine-process)

[Editable diagram source](/docs/architecture/system-overview.json)

vLLM V1 informed the frontend–engine split, the use of ZMQ between processes, and where scheduling and KV-cache management live. DuckInfer’s design uses a WebSocket `/generate` endpoint and a C++ model runner with custom Metal kernels. [vLLM V1 process architecture](https://docs.vllm.ai/en/stable/design/arch_overview/#v1-process-architecture)
