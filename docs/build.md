# Platform builds

## Build on Windows

Install MSVC and the Windows SDK through Visual Studio or the standalone Microsoft C++ Build Tools. Open an x64 Developer PowerShell with CMake and vcpkg available. Install [Rust and Cargo](https://rustup.rs/) with the MSVC toolchain for the same architecture as your C++ build. Set `VCPKG_ROOT` to your vcpkg checkout and run these commands from the DuckInfer repository root. [Microsoft's command-line build tools guide](https://learn.microsoft.com/en-us/cpp/build/building-on-the-command-line?view=msvc-170) · [Microsoft's vcpkg setup guide](https://learn.microsoft.com/en-us/vcpkg/get_started/get-started)

The Windows examples use the Visual Studio 2022 generator. For Visual Studio 2026 or its Build Tools, use `-G "Visual Studio 18 2026"` with CMake 4.2 or newer. [CMake generator documentation](https://cmake.org/cmake/help/v4.2/generator/Visual%20Studio%2018%202026.html)

```powershell
& "$env:VCPKG_ROOT/vcpkg.exe" install --triplet x64-windows boost-beast cppzmq curl libuv nlohmann-json
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows
cmake --build build --config Release
.\build\Release\duckinfer.exe serve
```

For faster CPU prefill, optionally install OpenBLAS with the same vcpkg triplet as the other dependencies, then rerun the CMake configure and build commands above.

```powershell
& "$env:VCPKG_ROOT/vcpkg.exe" install --triplet x64-windows openblas
```

The Windows CI job uses the Visual Studio 2026 toolchain on the `windows-2025` runner. It checks that CMake selected OpenBLAS and runs the native prefill and cached decode fixture. The Windows x64 projection passed a cross-build and link check. Full-checkpoint Windows verification is tracked in [#41](https://github.com/ducnguyen67201/DuckInfer/issues/41).

## Build with CUDA

Install the NVIDIA driver and CUDA Toolkit 12 or newer on a Linux or Windows machine with an NVIDIA GPU. Use a host compiler supported by the installed toolkit. Set `CMAKE_CUDA_ARCHITECTURES` to your GPU’s compute capability without the decimal. The commands below use `86` for an example Ampere GPU. [NVIDIA compute capabilities](https://developer.nvidia.com/cuda-gpus)

On Linux, install the C++ and Rust dependencies from the [quick start](/README.md#quick-start), then run:

```sh
cmake -S . -B build-cuda -DDUCKINFER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda
./build-cuda/duckinfer serve --model Qwen/Qwen2.5-0.5B-Instruct --device cuda:0
```

On Windows, install the dependencies above and use a Visual Studio developer PowerShell:

```powershell
cmake -S . -B build-cuda -G "Visual Studio 17 2022" -A x64 "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" -DVCPKG_TARGET_TRIPLET=x64-windows -DDUCKINFER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-cuda --config Release
.\build-cuda\Release\duckinfer.exe serve --model Qwen/Qwen2.5-0.5B-Instruct --device cuda:0
```

The shared CUDA decoder accepts compatible Qwen2 and Llama checkpoints with full attention, standard RoPE, default head width, and a SwiGLU MLP using SiLU. Each family adapter checks its own config and binds its tensors. The decoder stores weights, activations, and the request’s KV cache in FP32 on the GPU. Plan for roughly four bytes per parameter for device weights, plus KV cache and working memory.

For token-ID input, run generation directly:

```sh
./build-cuda/duckinfer generate-tokens --model Qwen/Qwen2.5-0.5B-Instruct 3 9707 --device cuda:0 --temperature 0 --repetition-penalty 1
```

The build option defaults to off. With CUDA enabled, `--device auto` selects the first visible NVIDIA device for a compatible checkpoint. Use `--device cuda:N` to select a particular visible device index or `--device cpu` to select the CPU decoder. The shared decoder compiled and linked on Ubuntu 24.04 ARM64 with CUDA 12.8. Generation parity on NVIDIA hardware and a native Windows CUDA build remain unverified. [CUDA implementation](/docs/architecture/model-architecture-support.md#cuda-prefill-and-decode)

### Verify CUDA prefix reuse

After building on Linux, run the local chat fixture with Python and a visible CUDA device. The fixture creates a small checkpoint locally and exercises JSON and SSE responses.

```sh
python3 tests/chat_cpu_roundtrip_test.py build-cuda/duckinfer build-cuda/duckinfer_native_cpu_decoder_test --prefix-cache-device cuda:0
```

The fixture sends two pairs of 17-token prompts. In each pair, the first request misses and the second reports `cached_prompt_tokens=16` and `hit_pct=94.1`. The fixture passed on CPU on macOS arm64. CUDA prefix reuse on an NVIDIA GPU still needs verification. [Cache settings and logs](/README.md#kv-prefix-cache)
