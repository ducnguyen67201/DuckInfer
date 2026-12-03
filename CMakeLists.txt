cmake_minimum_required(VERSION 3.20)
project(DuckInfer LANGUAGES CXX)

add_executable(duckinfer
    src/main.cpp
    src/gateway/gateway.cpp
    src/engine/engine.cpp
)
target_compile_features(duckinfer PRIVATE cxx_std_20)
set_target_properties(duckinfer PROPERTIES CXX_EXTENSIONS OFF)
