# DuckInfer

DuckInfer is a from-scratch C++ inference engine for pretrained language models. This diagram shows the proposed Phase 1 serving architecture for one Apple GPU, from a WebSocket client through the ZMQ process boundary to the scheduler and custom Metal backend. The C++20 stack for the server, runtime, and benchmark tools was approved in the project discussion on December 2, 2026. Implementation is planned.

![DuckInfer Phase 1 architecture. The client connects to a WebSocket gateway, which uses ZMQ to reach the engine. The scheduler manages KV capacity and dispatches model steps to the Metal backend. A separate benchmark runner can replay requests against DuckInfer and a reference server.](docs/architecture/duckinfer-serving-architecture.svg)

[Editable diagram source](docs/architecture/duckinfer-serving-architecture.json)

vLLM V1 informed the frontend–engine split, the use of ZMQ between processes, and where scheduling and KV-cache management live. DuckInfer’s design uses a WebSocket `/generate` endpoint and a C++ model runner with custom Metal kernels. [vLLM V1 process architecture](https://docs.vllm.ai/en/stable/design/arch_overview/#v1-process-architecture)
