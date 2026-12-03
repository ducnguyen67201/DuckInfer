cmake_minimum_required(VERSION 3.20)
project(DuckInfer LANGUAGES CXX)

find_package(Boost 1.74 CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(cppzmq CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(libuv CONFIG QUIET)

if(TARGET libuv::uv)
    set(DUCKINFER_LIBUV_TARGET libuv::uv)
elseif(TARGET libuv::uv_a)
    set(DUCKINFER_LIBUV_TARGET libuv::uv_a)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(LIBUV REQUIRED IMPORTED_TARGET libuv)
    set(DUCKINFER_LIBUV_TARGET PkgConfig::LIBUV)
endif()

add_executable(duckinfer
    src/main.cpp
    src/cli/arguments.cpp
    src/cli/inspect_checkpoint.cpp
    src/gateway/gateway.cpp
    src/gateway/engine_client.cpp
    src/gateway/engine_worker.cpp
    src/gateway/request_stream_router.cpp
    src/gateway/websocket_endpoint.cpp
    src/server/engine_process.cpp
    src/engine/engine.cpp
    src/model/checkpoint.cpp
    src/model/model_registry.cpp
    src/model/qwen2/qwen2_checkpoint.cpp
    src/model/safetensors.cpp
    src/protocol/messages.cpp
    src/transport/ipc_address.cpp
)
target_include_directories(duckinfer PRIVATE src)
target_link_libraries(duckinfer PRIVATE
    Boost::headers
    Threads::Threads
    cppzmq
    nlohmann_json::nlohmann_json
    ${DUCKINFER_LIBUV_TARGET}
)
if(WIN32)
    target_link_libraries(duckinfer PRIVATE ws2_32 mswsock)
endif()
target_compile_features(duckinfer PRIVATE cxx_std_20)
set_target_properties(duckinfer PROPERTIES CXX_EXTENSIONS OFF)
