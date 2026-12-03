# ![DuckInfer](docs/assets/duckinfer-banner.png)

<p align="center"><strong>LLM inference and serving in C++</strong></p>

<p align="center">
  <a href="CMakeLists.txt"><img src="https://img.shields.io/badge/C%2B%2B-20-118979" alt="C++20"></a>
  <a href="https://github.com/ducnguyen67201/DuckInfer/actions/workflows/ci.yml"><img src="https://github.com/ducnguyen67201/DuckInfer/actions/workflows/ci.yml/badge.svg?event=pull_request" alt="CI status"></a>
  <img src="https://img.shields.io/badge/status-early%20development-b57614" alt="Status: early development">
</p>

<p align="center"><a href="docs/architecture/README.md">System overview</a> · <a href="CONTRIBUTING.md">Contributing</a></p>

## Description

DuckInfer is a from-scratch engine for serving pretrained language models. The first target is a single Apple GPU with a custom Metal backend.

## Quick start

Build with CMake 3.20+ and a C++20 compiler. The starter executable prints `DuckInfer`.

```sh
cmake -S . -B build
cmake --build build
./build/duckinfer
```

## Documentation

### Tools

- Command-line interface (planned)
- Inference server and WebSocket API (planned)
- Benchmark runner (planned)

### Development

- [Build from source](#quick-start)
- [System overview](docs/architecture/README.md)
- [Contributing](CONTRIBUTING.md)

## License

DuckInfer's original code and documentation are all rights reserved. See the [copyright notice](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES).

## Acknowledgements

<!-- Credit third-party libraries and contributions here as the project grows. -->
