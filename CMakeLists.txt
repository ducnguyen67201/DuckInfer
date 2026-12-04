cmake_minimum_required(VERSION 3.20)
project(DuckInfer LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Boost 1.74 CONFIG REQUIRED)
find_package(CURL 7.85 REQUIRED)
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

add_library(duckinfer_checkpoint STATIC
    model-catalog/model_registry.cpp
    src/model/checkpoint.cpp
    src/model/hugging_face_checkpoint.cpp
    src/model/qwen2/qwen2_checkpoint.cpp
    src/model/safetensors.cpp
)
target_include_directories(duckinfer_checkpoint PUBLIC src model-catalog)
target_link_libraries(duckinfer_checkpoint PUBLIC nlohmann_json::nlohmann_json)
target_compile_features(duckinfer_checkpoint PUBLIC cxx_std_20)

if(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    FetchContent_Declare(metal_cpp
        URL https://codeload.github.com/apple/metal-cpp/tar.gz/f567ed836e4cbb85788c42115a2682bbe68097ee
        URL_HASH SHA256=c3d867f795340934ce3d61b06f84bd019528102fb8ea45e0f193d6ae24912e62
    )
    FetchContent_MakeAvailable(metal_cpp)

    find_library(DUCKINFER_METAL_FRAMEWORK Metal REQUIRED)
    find_library(DUCKINFER_FOUNDATION_FRAMEWORK Foundation REQUIRED)
    add_library(duckinfer_metal STATIC src/backend/metal_backend.cpp)
    target_include_directories(duckinfer_metal PUBLIC src)
    target_include_directories(duckinfer_metal SYSTEM PRIVATE ${metal_cpp_SOURCE_DIR})
    target_link_libraries(duckinfer_metal PRIVATE ${DUCKINFER_METAL_FRAMEWORK} ${DUCKINFER_FOUNDATION_FRAMEWORK})
    target_compile_features(duckinfer_metal PUBLIC cxx_std_20)
endif()

add_library(duckinfer_https STATIC src/transport/https_download.cpp)
target_link_libraries(duckinfer_https PRIVATE CURL::libcurl)
target_compile_features(duckinfer_https PRIVATE cxx_std_20)

add_executable(duckinfer
    src/main.cpp
    src/cli/arguments.cpp
    src/cli/checkpoint_download_progress.cpp
    src/cli/checkpoint_source.cpp
    src/cli/inspect_checkpoint.cpp
    src/cli/models.cpp
    src/cli/progress_bar.cpp
    src/gateway/gateway.cpp
    src/gateway/engine_client.cpp
    src/gateway/engine_worker.cpp
    src/gateway/request_stream_router.cpp
    src/gateway/websocket_endpoint.cpp
    src/server/engine_process.cpp
    src/engine/engine.cpp
    src/engine/model_runner.cpp
    src/protocol/messages.cpp
    src/transport/ipc_address.cpp
)
target_link_libraries(duckinfer PRIVATE
    Boost::headers
    Threads::Threads
    cppzmq
    duckinfer_checkpoint
    duckinfer_https
    nlohmann_json::nlohmann_json
    ${DUCKINFER_LIBUV_TARGET}
)
if(TARGET duckinfer_metal)
    target_link_libraries(duckinfer PRIVATE duckinfer_metal)
    target_compile_definitions(duckinfer PRIVATE DUCKINFER_HAS_METAL)
endif()
if(WIN32)
    target_link_libraries(duckinfer PRIVATE ws2_32 mswsock)
endif()
target_compile_features(duckinfer PRIVATE cxx_std_20)

include(CTest)
if(BUILD_TESTING)
    add_executable(duckinfer_cli_arguments_test
        tests/cli_arguments_test.cpp
        src/cli/arguments.cpp
        src/protocol/messages.cpp
    )
    target_include_directories(duckinfer_cli_arguments_test PRIVATE src)
    target_link_libraries(duckinfer_cli_arguments_test PRIVATE nlohmann_json::nlohmann_json)
    target_compile_features(duckinfer_cli_arguments_test PRIVATE cxx_std_20)
    add_test(NAME cli_arguments COMMAND duckinfer_cli_arguments_test)
    set_tests_properties(cli_arguments PROPERTIES LABELS unit)

    add_executable(duckinfer_model_registry_test tests/model_registry_test.cpp)
    target_link_libraries(duckinfer_model_registry_test PRIVATE duckinfer_checkpoint)
    add_test(NAME model_registry COMMAND duckinfer_model_registry_test)
    set_tests_properties(model_registry PROPERTIES LABELS unit)

    add_executable(duckinfer_inspect_checkpoint_test
        tests/inspect_checkpoint_test.cpp
        src/cli/checkpoint_download_progress.cpp
        src/cli/checkpoint_source.cpp
        src/cli/inspect_checkpoint.cpp
        src/cli/progress_bar.cpp
    )
    target_link_libraries(duckinfer_inspect_checkpoint_test PRIVATE duckinfer_checkpoint duckinfer_https)
    add_test(NAME inspect_checkpoint COMMAND duckinfer_inspect_checkpoint_test)
    set_tests_properties(inspect_checkpoint PROPERTIES LABELS integration)

    add_executable(duckinfer_hugging_face_checkpoint_test tests/hugging_face_checkpoint_test.cpp)
    target_link_libraries(duckinfer_hugging_face_checkpoint_test PRIVATE duckinfer_checkpoint)
    add_test(NAME hugging_face_checkpoint COMMAND duckinfer_hugging_face_checkpoint_test)
    set_tests_properties(hugging_face_checkpoint PROPERTIES LABELS integration)

    add_test(NAME models_cli
        COMMAND ${CMAKE_COMMAND} "-DDUCKINFER=$<TARGET_FILE:duckinfer>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/models_cli_test.cmake"
    )
    set_tests_properties(models_cli PROPERTIES LABELS integration)
endif()
