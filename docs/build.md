# Build DuckInfer on Windows

Use a Visual Studio developer PowerShell with MSVC, CMake, and vcpkg. Install [Rust and Cargo](https://rustup.rs/) with the MSVC toolchain for the same architecture as your C++ build. Set `VCPKG_ROOT` to your vcpkg checkout and run these commands from the DuckInfer repository root. [Microsoft's vcpkg setup guide](https://learn.microsoft.com/en-us/vcpkg/get_started/get-started)

```powershell
& "$env:VCPKG_ROOT/vcpkg.exe" install boost-beast cppzmq curl libuv nlohmann-json
cmake -S . -B build "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake"
cmake --build build --config Release
.\build\Release\duckinfer.exe serve
```

Use the URL printed by the gateway to try the [WebSocket quick start](/README.md#run-the-server). The Windows build and runtime still need verification.
