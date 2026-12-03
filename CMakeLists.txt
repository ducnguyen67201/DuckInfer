cmake_minimum_required(VERSION 3.20)
project(DuckInfer LANGUAGES CXX)

find_package(cppzmq CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

add_executable(duckinfer
    src/main.cpp
    src/cli/arguments.cpp
    src/gateway/gateway.cpp
    src/engine/engine.cpp
    src/protocol/messages.cpp
    src/transport/ipc_address.cpp
)
target_link_libraries(duckinfer PRIVATE cppzmq nlohmann_json::nlohmann_json)
target_compile_features(duckinfer PRIVATE cxx_std_20)
set_target_properties(duckinfer PROPERTIES CXX_EXTENSIONS OFF)
