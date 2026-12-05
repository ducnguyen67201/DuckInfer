cmake_minimum_required(VERSION 3.20)
project(DuckInfer LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Boost 1.74 CONFIG REQUIRED)
find_package(CURL 7.85 REQUIRED)
find_package(Threads REQUIRED)
find_package(cppzmq CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(libuv CONFIG QUIET)
find_program(DUCKINFER_CARGO cargo REQUIRED)

if(TARGET libuv::uv)
    set(DUCKINFER_LIBUV_TARGET libuv::uv)
elseif(TARGET libuv::uv_a)
    set(DUCKINFER_LIBUV_TARGET libuv::uv_a)
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(LIBUV REQUIRED IMPORTED_TARGET libuv)
    set(DUCKINFER_LIBUV_TARGET PkgConfig::LIBUV)
endif()

add_library(duckinfer_storage STATIC src/storage/filesystem.cpp)
target_include_directories(duckinfer_storage PUBLIC src)
target_compile_features(duckinfer_storage PUBLIC cxx_std_20)

add_library(duckinfer_checkpoint STATIC
    model-catalog/model_registry.cpp
    src/model/checkpoint.cpp
    src/model/checkpoint_cache.cpp
    src/model/hugging_face_checkpoint.cpp
    src/model/llama/llama_checkpoint.cpp
    src/model/qwen2/qwen2_checkpoint.cpp
    src/model/safetensors.cpp
)
target_include_directories(duckinfer_checkpoint PUBLIC src model-catalog)
target_link_libraries(duckinfer_checkpoint PUBLIC nlohmann_json::nlohmann_json PRIVATE duckinfer_storage)
target_compile_features(duckinfer_checkpoint PUBLIC cxx_std_20)

add_library(duckinfer_cpu_decoder STATIC
    src/model/cpu/cpu_ops.cpp
    src/model/cpu/dense_layer.cpp
    src/model/cpu/dense_decoder.cpp
    src/model/cpu/normalization.cpp
    src/model/llama/llama_model.cpp
    src/model/qwen2/qwen2_model.cpp
)
target_link_libraries(duckinfer_cpu_decoder PUBLIC duckinfer_checkpoint)

add_library(duckinfer_sampling STATIC
    src/sampling/sampling_json.cpp
    src/sampling/token_sampler.cpp
)
target_include_directories(duckinfer_sampling PUBLIC src)
target_link_libraries(duckinfer_sampling PRIVATE nlohmann_json::nlohmann_json)
target_compile_features(duckinfer_sampling PUBLIC cxx_std_20)
target_link_libraries(duckinfer_checkpoint PUBLIC duckinfer_sampling)

set(DUCKINFER_TOKENIZER_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizer")
set(DUCKINFER_TOKENIZER_BUILD "${CMAKE_CURRENT_BINARY_DIR}/tokenizer")
set(DUCKINFER_TOKENIZER_ARCHIVE
    "${DUCKINFER_TOKENIZER_BUILD}/release/${CMAKE_STATIC_LIBRARY_PREFIX}duckinfer_tokenizer${CMAKE_STATIC_LIBRARY_SUFFIX}"
)
set(DUCKINFER_TOKENIZER_ENV "CARGO_TARGET_DIR=${DUCKINFER_TOKENIZER_BUILD}")
if(APPLE)
    # Keep the bundled tokenizer C code compatible with the app's deployment target.
    set(DUCKINFER_TOKENIZER_MACOS_TARGET 11.0)
    if(CMAKE_OSX_DEPLOYMENT_TARGET)
        set(DUCKINFER_TOKENIZER_MACOS_TARGET "${CMAKE_OSX_DEPLOYMENT_TARGET}")
    endif()
    list(APPEND DUCKINFER_TOKENIZER_ENV "MACOSX_DEPLOYMENT_TARGET=${DUCKINFER_TOKENIZER_MACOS_TARGET}")
endif()
add_custom_command(
    OUTPUT "${DUCKINFER_TOKENIZER_ARCHIVE}"
    COMMAND ${CMAKE_COMMAND} -E env ${DUCKINFER_TOKENIZER_ENV}
        "${DUCKINFER_CARGO}" build --release --locked --manifest-path "${DUCKINFER_TOKENIZER_SOURCE}/Cargo.toml"
    COMMAND ${CMAKE_COMMAND} -E touch_nocreate "${DUCKINFER_TOKENIZER_ARCHIVE}"
    DEPENDS
        "${CMAKE_CURRENT_LIST_FILE}"
        "${DUCKINFER_TOKENIZER_SOURCE}/Cargo.toml"
        "${DUCKINFER_TOKENIZER_SOURCE}/Cargo.lock"
        "${DUCKINFER_TOKENIZER_SOURCE}/src/lib.rs"
    VERBATIM
)
add_custom_target(duckinfer_tokenizer_rust DEPENDS "${DUCKINFER_TOKENIZER_ARCHIVE}")

add_library(duckinfer_tokenizer STATIC src/tokenizer/tokenizer.cpp)
add_dependencies(duckinfer_tokenizer duckinfer_tokenizer_rust)
target_include_directories(duckinfer_tokenizer PUBLIC src)
target_compile_features(duckinfer_tokenizer PUBLIC cxx_std_20)
target_link_libraries(duckinfer_tokenizer PRIVATE duckinfer_storage "${DUCKINFER_TOKENIZER_ARCHIVE}" Threads::Threads ${CMAKE_DL_LIBS})
if(APPLE)
    target_link_libraries(duckinfer_tokenizer PRIVATE iconv)
elseif(MSVC)
    target_link_libraries(duckinfer_tokenizer PRIVATE advapi32 bcrypt dbghelp ntdll userenv ws2_32)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(duckinfer_tokenizer PRIVATE m rt util)
endif()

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
target_link_libraries(duckinfer_https PRIVATE CURL::libcurl duckinfer_storage)
target_compile_features(duckinfer_https PRIVATE cxx_std_20)

add_library(duckinfer_terminal_color STATIC src/terminal_color.cpp)
target_compile_features(duckinfer_terminal_color PRIVATE cxx_std_20)

add_executable(duckinfer
    src/main.cpp
    src/cli/arguments.cpp
    src/cli/checkpoint_download_progress.cpp
    src/cli/checkpoint_source.cpp
    src/cli/generate_tokens.cpp
    src/cli/inspect_checkpoint.cpp
    src/cli/models.cpp
    src/cli/progress_bar.cpp
    src/cli/tokenize.cpp
    src/gateway/gateway.cpp
    src/gateway/chat_completions.cpp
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
    duckinfer_https
    duckinfer_cpu_decoder
    duckinfer_terminal_color
    duckinfer_tokenizer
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

add_executable(duckinfer_bench
    src/benchmark/main.cpp
    src/benchmark/duckinfer_stream.cpp
    src/benchmark/vllm_stream.cpp
)
set_target_properties(duckinfer_bench PROPERTIES OUTPUT_NAME duckinfer-bench)
target_link_libraries(duckinfer_bench PRIVATE
    Boost::headers
    CURL::libcurl
    Threads::Threads
    duckinfer_storage
    nlohmann_json::nlohmann_json
)
if(WIN32)
    target_link_libraries(duckinfer_bench PRIVATE ws2_32 mswsock)
endif()
target_compile_features(duckinfer_bench PRIVATE cxx_std_20)

include(CTest)
if(BUILD_TESTING)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME generate_tokens_cli
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/generate_tokens_cli_test.py"
                "$<TARGET_FILE:duckinfer>" "$<TARGET_FILE:duckinfer_native_cpu_decoder_test>"
        )
        set_tests_properties(generate_tokens_cli PROPERTIES LABELS integration)
    endif()

    add_executable(duckinfer_cli_arguments_test
        tests/cli_arguments_test.cpp
        src/cli/arguments.cpp
        src/protocol/messages.cpp
    )
    target_include_directories(duckinfer_cli_arguments_test PRIVATE src)
    target_link_libraries(duckinfer_cli_arguments_test PRIVATE
        duckinfer_sampling duckinfer_terminal_color nlohmann_json::nlohmann_json)
    target_compile_features(duckinfer_cli_arguments_test PRIVATE cxx_std_20)
    add_test(NAME cli_arguments COMMAND duckinfer_cli_arguments_test)
    set_tests_properties(cli_arguments PROPERTIES LABELS unit)

    add_executable(duckinfer_token_sampler_test tests/token_sampler_test.cpp)
    target_link_libraries(duckinfer_token_sampler_test PRIVATE duckinfer_sampling)
    add_test(NAME token_sampler COMMAND duckinfer_token_sampler_test)
    set_tests_properties(token_sampler PROPERTIES LABELS unit)

    add_executable(duckinfer_model_registry_test tests/model_registry_test.cpp)
    target_link_libraries(duckinfer_model_registry_test PRIVATE duckinfer_checkpoint)
    add_test(NAME model_registry COMMAND duckinfer_model_registry_test)
    set_tests_properties(model_registry PROPERTIES LABELS unit)

    add_executable(duckinfer_native_cpu_decoder_test
        tests/native_cpu_decoder_test.cpp
        src/engine/model_runner.cpp
    )
    target_link_libraries(duckinfer_native_cpu_decoder_test PRIVATE duckinfer_cpu_decoder)
    add_test(NAME native_cpu_decoder COMMAND duckinfer_native_cpu_decoder_test)
    set_tests_properties(native_cpu_decoder PROPERTIES LABELS integration)

    add_executable(duckinfer_cpu_normalization_test tests/cpu_normalization_test.cpp)
    target_link_libraries(duckinfer_cpu_normalization_test PRIVATE duckinfer_cpu_decoder)
    add_test(NAME cpu_normalization COMMAND duckinfer_cpu_normalization_test)
    set_tests_properties(cpu_normalization PROPERTIES LABELS unit)

    add_executable(duckinfer_inspect_checkpoint_test
        tests/inspect_checkpoint_test.cpp
        src/cli/checkpoint_download_progress.cpp
        src/cli/checkpoint_source.cpp
        src/cli/inspect_checkpoint.cpp
        src/cli/progress_bar.cpp
    )
    target_link_libraries(duckinfer_inspect_checkpoint_test PRIVATE
        duckinfer_checkpoint duckinfer_https duckinfer_terminal_color)
    add_test(NAME inspect_checkpoint COMMAND duckinfer_inspect_checkpoint_test)
    set_tests_properties(inspect_checkpoint PROPERTIES LABELS integration)

    add_executable(duckinfer_hugging_face_checkpoint_test tests/hugging_face_checkpoint_test.cpp)
    target_link_libraries(duckinfer_hugging_face_checkpoint_test PRIVATE duckinfer_checkpoint)
    add_test(NAME hugging_face_checkpoint COMMAND duckinfer_hugging_face_checkpoint_test)
    set_tests_properties(hugging_face_checkpoint PROPERTIES LABELS integration)

    add_executable(duckinfer_tokenizer_test tests/tokenizer_test.cpp)
    target_link_libraries(duckinfer_tokenizer_test PRIVATE duckinfer_tokenizer nlohmann_json::nlohmann_json)
    add_test(NAME tokenizer COMMAND duckinfer_tokenizer_test)
    set_tests_properties(tokenizer PROPERTIES LABELS unit)

    add_executable(duckinfer_tokenizer_source_test tests/tokenizer_source_test.cpp)
    target_link_libraries(duckinfer_tokenizer_source_test PRIVATE duckinfer_checkpoint)
    add_test(NAME tokenizer_source COMMAND duckinfer_tokenizer_source_test)
    set_tests_properties(tokenizer_source PROPERTIES LABELS integration)

    add_executable(duckinfer_chat_completions_test
        tests/chat_completions_test.cpp
        src/gateway/chat_completions.cpp
        src/protocol/messages.cpp
    )
    target_link_libraries(duckinfer_chat_completions_test PRIVATE
        duckinfer_sampling
        duckinfer_tokenizer
        nlohmann_json::nlohmann_json
    )
    add_test(NAME chat_completions COMMAND duckinfer_chat_completions_test)
    set_tests_properties(chat_completions PROPERTIES LABELS integration)

    add_executable(duckinfer_gateway_generation_ipc_test
        tests/gateway_generation_ipc_test.cpp
        src/engine/engine.cpp
        src/engine/model_runner.cpp
        src/gateway/engine_client.cpp
        src/gateway/engine_worker.cpp
        src/protocol/messages.cpp
        src/server/engine_process.cpp
        src/transport/ipc_address.cpp
    )
    target_link_libraries(duckinfer_gateway_generation_ipc_test PRIVATE
        duckinfer_cpu_decoder
        duckinfer_terminal_color
        nlohmann_json::nlohmann_json
        Threads::Threads
        cppzmq
        ${DUCKINFER_LIBUV_TARGET}
    )
    if(WIN32)
        target_link_libraries(duckinfer_gateway_generation_ipc_test PRIVATE ws2_32 mswsock)
    endif()
    add_test(NAME gateway_generation_ipc
        COMMAND ${CMAKE_COMMAND}
            "-DFIXTURE_WRITER=$<TARGET_FILE:duckinfer_native_cpu_decoder_test>"
            "-DIPC_TEST=$<TARGET_FILE:duckinfer_gateway_generation_ipc_test>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_gateway_generation_ipc.cmake"
    )
    set_tests_properties(gateway_generation_ipc PROPERTIES LABELS integration TIMEOUT 35)

    if(UNIX)
        find_package(Python3 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME chat_cpu_roundtrip
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/chat_cpu_roundtrip_test.py"
                    "$<TARGET_FILE:duckinfer>" "$<TARGET_FILE:duckinfer_native_cpu_decoder_test>"
            )
            set_tests_properties(chat_cpu_roundtrip PROPERTIES LABELS integration TIMEOUT 40)
        endif()
    endif()

    if(UNIX)
        find_package(Python3 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME cli_usage
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_usage_test.py"
                    "$<TARGET_FILE:duckinfer>" "$<TARGET_FILE:duckinfer_native_cpu_decoder_test>"
            )
            set_tests_properties(cli_usage PROPERTIES LABELS integration TIMEOUT 30)

            add_test(NAME http_chat_generation
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/http_chat_generation_test.py"
                    "$<TARGET_FILE:duckinfer>" "$<TARGET_FILE:duckinfer_native_cpu_decoder_test>"
            )
            set_tests_properties(http_chat_generation PROPERTIES LABELS integration TIMEOUT 40)
        endif()
    endif()

    add_test(NAME models_cli
        COMMAND ${CMAKE_COMMAND} "-DDUCKINFER=$<TARGET_FILE:duckinfer>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/models_cli_test.cmake"
    )
    set_tests_properties(models_cli PROPERTIES LABELS integration)
endif()
