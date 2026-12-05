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

For Windows, see the [Windows build instructions](/docs/build.md).

```sh
cmake -S . -B build
cmake --build build
```

### Run the server

```sh
./build/duckinfer serve
```

Wait for `Gateway ready`. In Postman, open a WebSocket connection to `ws://127.0.0.1:8080/generate` and send this JSON message. [Postman WebSocket guide](https://learning.postman.com/docs/use/send-requests/protocols/websocket/work-with-websocket-messages)

```json
{"type":"generate","request_id":"request-1","prompt":"Hello"}
```

The current build sends the fixed text `DuckInfer engine reply` in a `delta` message, followed by `finished`. Both carry `request-1`. Press Ctrl+C to stop DuckInfer.

On macOS, pass a model ID to prepare its embedding weights in Metal memory when the engine starts.

```sh
./build/duckinfer --model Qwen/Qwen2.5-0.5B-Instruct serve --port 8081
```

DuckInfer reuses the checkpoint cache and downloads the checkpoint on a cache miss. The engine prepares the tensor before the gateway accepts connections on the selected port. DuckInfer prints `Metal tensor ready` and the engine PID. Use that PID to select the engine process in Instruments for memory profiling. Requests still return the fixed reply while model execution is in development.

Place `--model` and `--port` before or after `serve`, in either order. Run `./build/duckinfer --help` for option descriptions and the default port.

### HTTP chat completions

With `serve --model`, send the model name and text messages to `POST /v1/chat/completions`. DuckInfer applies the chat template and tokenizes the prompt, then returns `DuckInfer chat placeholder` in a single JSON response. The server logs the client address, request method and path, and response status.

### Inspect a checkpoint

```sh
./build/duckinfer inspect-checkpoint Qwen/Qwen2.5-0.5B-Instruct
```

The first run fetches the config and single SafeTensors weights file from Hugging Face. Download progress and the final cache path go to stderr. The inspection JSON goes to stdout. Later runs reuse the cached revision offline. You can also pass a local checkpoint directory. [Cache location and supported checkpoints](/docs/architecture/cpp-module-design.md#model-checkpoints)

### Generate tokens on CPU

Pass a checkpoint and a list of token IDs to the native generator.

```sh
./build/duckinfer generate-tokens --model Qwen/Qwen2.5-0.5B-Instruct 3 9707
```

The optional `--model` prefix also accepts a local checkpoint directory.

### Inspect tokenization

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
