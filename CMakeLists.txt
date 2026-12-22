cmake_minimum_required(VERSION 3.20)
project(DuckInfer LANGUAGES CXX)

set(CMAKE_CXX_EXTENSIONS OFF)

option(DUCKINFER_ENABLE_CUDA "Build the native CUDA decoder" OFF)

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
    model-catalog/pipeline_registry.cpp
    src/model/checkpoint.cpp
    src/model/checkpoint_cache.cpp
    src/model/dense_decoder_config.cpp
    src/model/hugging_face_checkpoint.cpp
    src/model/llama/llama_checkpoint.cpp
    src/model/qwen2/qwen2_checkpoint.cpp
    src/model/safetensors.cpp
    src/model/tensor_index.cpp
    src/model/weight_store.cpp
)
target_include_directories(duckinfer_checkpoint PUBLIC src model-catalog)
target_link_libraries(duckinfer_checkpoint PUBLIC nlohmann_json::nlohmann_json PRIVATE duckinfer_storage)
target_compile_features(duckinfer_checkpoint PUBLIC cxx_std_20)

add_library(duckinfer_kv_blocks STATIC
    src/engine/kv_cache/kv_block_manager.cpp
    src/engine/kv_cache/prefix_cache.cpp
)
target_include_directories(duckinfer_kv_blocks PUBLIC src)
target_compile_features(duckinfer_kv_blocks PUBLIC cxx_std_20)
target_link_libraries(duckinfer_kv_blocks PRIVATE Threads::Threads)

add_library(duckinfer_media STATIC
    src/engine/media/device_memory_manager.cpp
    src/engine/media/file_artifact_store.cpp
    src/engine/media/job_store.cpp
    src/engine/media/media_job_manager.cpp
    src/engine/media/media_runtime.cpp
)
target_link_libraries(duckinfer_media PUBLIC duckinfer_storage cppzmq)

add_library(duckinfer_cpu_decoder STATIC
    src/model/cpu/available_memory.cpp
    src/model/cpu/cpu_ops.cpp
    src/model/cpu/weight_matrix.cpp
    src/model/cpu/mixed_projection.cpp
    src/model/cpu/projection_float.cpp
    src/model/cpu/packed_dot.cpp
    src/model/cpu/weight_quantization.cpp
    src/model/cpu/memory_budget.cpp
    src/model/cpu/dense_layer.cpp
    src/model/cpu/dense_decoder.cpp
    src/model/cpu/normalization.cpp
    src/model/cpu/paged_kv_cache.cpp
    src/model/llama/llama_model.cpp
    src/model/qwen2/qwen2_model.cpp
)
target_link_libraries(duckinfer_cpu_decoder PUBLIC duckinfer_checkpoint duckinfer_kv_blocks PRIVATE Threads::Threads)
if(WIN32)
    target_link_libraries(duckinfer_cpu_decoder PRIVATE psapi)
endif()

if(APPLE)
    find_library(DUCKINFER_ACCELERATE_FRAMEWORK Accelerate)
    if(DUCKINFER_ACCELERATE_FRAMEWORK)
        target_compile_definitions(duckinfer_cpu_decoder PRIVATE DUCKINFER_USE_ACCELERATE)
        target_link_libraries(duckinfer_cpu_decoder PRIVATE ${DUCKINFER_ACCELERATE_FRAMEWORK})
    endif()
elseif(WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_package(OpenBLAS CONFIG QUIET)
    if(TARGET OpenBLAS::OpenBLAS)
        set(DUCKINFER_OPENBLAS_LIBRARIES OpenBLAS::OpenBLAS)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND OpenBLAS_FOUND AND OpenBLAS_INCLUDE_DIRS AND OpenBLAS_LIBRARIES)
        # Some Linux packages export paths instead of an imported target.
        set(DUCKINFER_OPENBLAS_LIBRARIES ${OpenBLAS_LIBRARIES})
        target_include_directories(duckinfer_cpu_decoder SYSTEM PRIVATE ${OpenBLAS_INCLUDE_DIRS})
    endif()
    if(DUCKINFER_OPENBLAS_LIBRARIES)
        target_link_libraries(duckinfer_cpu_decoder PRIVATE ${DUCKINFER_OPENBLAS_LIBRARIES})
        target_compile_definitions(duckinfer_cpu_decoder PRIVATE DUCKINFER_USE_OPENBLAS)
    endif()
endif()

add_library(duckinfer_decoder_backends INTERFACE)
target_link_libraries(duckinfer_decoder_backends INTERFACE duckinfer_cpu_decoder)
if(DUCKINFER_ENABLE_CUDA)
    if(NOT (WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
        message(FATAL_ERROR "The CUDA decoder can only be built for Linux or Windows")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit 12.0 REQUIRED)
    add_library(duckinfer_cuda_decoder STATIC
        src/model/cuda/cuda_dense_decoder_model.cpp
        src/model/cuda/cuda_ops.cu
        src/model/cuda/cuda_paged_kv_cache.cpp
    )
    set_target_properties(duckinfer_cuda_decoder PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
    target_link_libraries(duckinfer_cuda_decoder PRIVATE
        duckinfer_cpu_decoder CUDA::cudart CUDA::cublas)
    target_link_libraries(duckinfer_decoder_backends INTERFACE duckinfer_cuda_decoder)
    target_compile_definitions(duckinfer_decoder_backends INTERFACE DUCKINFER_HAS_CUDA)
endif()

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
target_link_libraries(duckinfer_tokenizer PRIVATE duckinfer_checkpoint duckinfer_storage "${DUCKINFER_TOKENIZER_ARCHIVE}" Threads::Threads ${CMAKE_DL_LIBS})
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

add_library(duckinfer_gateway_ipc STATIC
    src/gateway/engine_client.cpp
    src/gateway/engine_worker.cpp
    src/protocol/messages.cpp
    src/transport/ipc_address.cpp
)
target_link_libraries(duckinfer_gateway_ipc PUBLIC
    duckinfer_sampling cppzmq Threads::Threads nlohmann_json::nlohmann_json)
if(WIN32)
    target_link_libraries(duckinfer_gateway_ipc PUBLIC ws2_32 mswsock)
endif()

add_executable(duckinfer
    src/main.cpp
    src/cli/arguments.cpp
    src/cli/checkpoint_download_progress.cpp
    src/cli/checkpoint_source.cpp
    src/cli/generate_tokens.cpp
    src/cli/inspect_checkpoint.cpp
    src/cli/kv_cache_log.cpp
    src/cli/models.cpp
    src/cli/progress_bar.cpp
    src/cli/tokenize.cpp
    src/gateway/gateway.cpp
    src/gateway/chat_completions_handler.cpp
    src/gateway/generation_request.cpp
    src/gateway/model_router.cpp
    src/gateway/request_stream_router.cpp
    src/gateway/gateway_endpoint.cpp
    src/gateway/video_download.cpp
    src/server/engine_process.cpp
    src/server/served_model.cpp
    src/engine/engine.cpp
    src/engine/execution/model_runner.cpp
    src/engine/scheduling/scheduler.cpp
    src/transport/http_message.cpp
)
target_link_libraries(duckinfer PRIVATE
    Boost::headers
    Threads::Threads
    duckinfer_gateway_ipc
    duckinfer_media
    duckinfer_https
    duckinfer_decoder_backends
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

    add_executable(duckinfer_weight_quantization_test tests/weight_quantization_test.cpp)
    target_link_libraries(duckinfer_weight_quantization_test PRIVATE duckinfer_cpu_decoder)
    add_test(NAME weight_quantization COMMAND duckinfer_weight_quantization_test)
    set_tests_properties(weight_quantization PROPERTIES LABELS unit)

    add_executable(duckinfer_native_cpu_decoder_test
        tests/native_cpu_decoder_test.cpp
        src/engine/execution/model_runner.cpp
    )
    target_link_libraries(duckinfer_native_cpu_decoder_test PRIVATE duckinfer_decoder_backends)
    add_executable(duckinfer_benchmark_weights EXCLUDE_FROM_ALL
        scripts/benchmark-weights.cpp
        src/engine/execution/model_runner.cpp
    )
    target_link_libraries(duckinfer_benchmark_weights PRIVATE duckinfer_decoder_backends)
    add_test(NAME native_cpu_decoder COMMAND duckinfer_native_cpu_decoder_test)
    set_tests_properties(native_cpu_decoder PROPERTIES LABELS integration)
    add_test(NAME decoder_construction COMMAND duckinfer_native_cpu_decoder_test --test-construction)
    set_tests_properties(decoder_construction PROPERTIES LABELS integration)

    if(DUCKINFER_ENABLE_CUDA)
        add_executable(duckinfer_cuda_paged_attention_test tests/cuda_paged_attention_test.cpp)
        target_include_directories(duckinfer_cuda_paged_attention_test PRIVATE src)
        target_compile_features(duckinfer_cuda_paged_attention_test PRIVATE cxx_std_20)
        target_link_libraries(duckinfer_cuda_paged_attention_test PRIVATE duckinfer_cuda_decoder CUDA::cudart)
        add_test(NAME cuda_paged_attention COMMAND duckinfer_cuda_paged_attention_test)
        set_tests_properties(cuda_paged_attention PROPERTIES LABELS "unit;cuda" SKIP_RETURN_CODE 77)
    endif()

    add_executable(duckinfer_kv_block_manager_test tests/kv_block_manager_test.cpp)
    target_link_libraries(duckinfer_kv_block_manager_test PRIVATE duckinfer_kv_blocks Threads::Threads)
    add_test(NAME kv_block_manager COMMAND duckinfer_kv_block_manager_test)
    set_tests_properties(kv_block_manager PROPERTIES LABELS unit)

    add_executable(duckinfer_prefix_cache_test tests/prefix_cache_test.cpp)
    target_link_libraries(duckinfer_prefix_cache_test PRIVATE duckinfer_kv_blocks)
    add_test(NAME prefix_cache COMMAND duckinfer_prefix_cache_test)
    set_tests_properties(prefix_cache PROPERTIES LABELS unit)

    foreach(test_name IN ITEMS available_memory cpu_memory_budget)
        add_executable(duckinfer_${test_name}_test tests/${test_name}_test.cpp)
        target_link_libraries(duckinfer_${test_name}_test PRIVATE duckinfer_cpu_decoder)
        add_test(NAME ${test_name} COMMAND duckinfer_${test_name}_test)
        set_tests_properties(${test_name} PROPERTIES LABELS unit)
    endforeach()

    add_executable(duckinfer_paged_kv_cache_test tests/paged_kv_cache_test.cpp)
    target_link_libraries(duckinfer_paged_kv_cache_test PRIVATE duckinfer_cpu_decoder)
    add_test(NAME paged_kv_cache COMMAND duckinfer_paged_kv_cache_test)
    set_tests_properties(paged_kv_cache PROPERTIES LABELS unit)

    add_executable(duckinfer_cpu_normalization_test tests/cpu_normalization_test.cpp)
    target_link_libraries(duckinfer_cpu_normalization_test PRIVATE duckinfer_cpu_decoder)
    add_test(NAME cpu_normalization COMMAND duckinfer_cpu_normalization_test)
    set_tests_properties(cpu_normalization PROPERTIES LABELS unit)

    # Keep the experimental H3 runner isolated from serving until real checkpoint validation.
    add_library(duckinfer_h3 STATIC
        src/engine/media/h3_attempt.cpp
        src/engine/media/h3_video_executor.cpp
        src/model/minimax_h3/decoders.cpp
        src/model/minimax_h3/diffusion.cpp
        src/model/minimax_h3/mp4_writer.cpp
        src/model/minimax_h3/pipeline.cpp
        src/model/minimax_h3/transformer.cpp
        src/model/qwen3_vl/text_encoder.cpp
    )
    target_link_libraries(duckinfer_h3 PUBLIC
        duckinfer_cpu_decoder duckinfer_media duckinfer_tokenizer
        PRIVATE ${DUCKINFER_LIBUV_TARGET} Threads::Threads)

    function(duckinfer_h3_test component label)
        add_executable(duckinfer_h3_${component}_test tests/h3_${component}_test.cpp)
        target_link_libraries(duckinfer_h3_${component}_test PRIVATE duckinfer_h3)
        add_test(NAME h3_${component} COMMAND duckinfer_h3_${component}_test)
        set_tests_properties(h3_${component} PROPERTIES LABELS "${label};h3" TIMEOUT 30)
    endfunction()
    duckinfer_h3_test(text_encoder unit)
    duckinfer_h3_test(diffusion unit)
    duckinfer_h3_test(transformer unit)
    duckinfer_h3_test(video_executor unit)

    duckinfer_h3_test(output integration)
    find_program(DUCKINFER_FFMPEG ffmpeg)
    find_program(DUCKINFER_FFPROBE ffprobe)
    if(DUCKINFER_FFMPEG AND DUCKINFER_FFPROBE)
        target_compile_definitions(duckinfer_h3 PRIVATE
            DUCKINFER_FFMPEG="${DUCKINFER_FFMPEG}"
            DUCKINFER_FFPROBE="${DUCKINFER_FFPROBE}")
        target_compile_definitions(duckinfer_h3_output_test PRIVATE DUCKINFER_TEST_H3_MP4)
        duckinfer_h3_test(pipeline integration)
    else()
        message(STATUS "Install ffmpeg and ffprobe for the H3 MP4 and download tests")
    endif()

    add_executable(duckinfer_weight_store_test tests/weight_store_test.cpp)
    target_link_libraries(duckinfer_weight_store_test PRIVATE duckinfer_checkpoint)
    add_test(NAME weight_store COMMAND duckinfer_weight_store_test)
    set_tests_properties(weight_store PROPERTIES LABELS unit)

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

    add_executable(duckinfer_model_router_test
        tests/model_router_test.cpp
        src/gateway/generation_request.cpp
        src/gateway/model_router.cpp
        src/transport/http_message.cpp
    )
    target_include_directories(duckinfer_model_router_test PRIVATE src)
    target_link_libraries(duckinfer_model_router_test PRIVATE nlohmann_json::nlohmann_json)
    target_compile_features(duckinfer_model_router_test PRIVATE cxx_std_20)
    add_test(NAME model_router COMMAND duckinfer_model_router_test)
    set_tests_properties(model_router PROPERTIES LABELS unit)

    add_executable(duckinfer_chat_completions_test
        tests/chat_completions_test.cpp
        src/gateway/chat_completions_handler.cpp
        src/gateway/generation_request.cpp
        src/gateway/model_router.cpp
        src/gateway/gateway_endpoint.cpp
        src/gateway/video_download.cpp
        src/protocol/messages.cpp
        src/transport/http_message.cpp
    )
    target_link_libraries(duckinfer_chat_completions_test PRIVATE
        Boost::headers
        Threads::Threads
        duckinfer_sampling
        duckinfer_terminal_color
        duckinfer_tokenizer
        nlohmann_json::nlohmann_json
    )
    if(WIN32)
        target_link_libraries(duckinfer_chat_completions_test PRIVATE ws2_32 mswsock)
    endif()
    add_test(NAME chat_completions COMMAND duckinfer_chat_completions_test)
    set_tests_properties(chat_completions PROPERTIES LABELS integration)

    add_executable(duckinfer_scheduler_test tests/scheduler_test.cpp src/engine/scheduling/scheduler.cpp)
    target_include_directories(duckinfer_scheduler_test PRIVATE src)
    target_compile_features(duckinfer_scheduler_test PRIVATE cxx_std_20)
    add_test(NAME scheduler COMMAND duckinfer_scheduler_test)
    set_tests_properties(scheduler PROPERTIES LABELS unit)

    set(DUCKINFER_VIDEO_FIXTURE "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/video.mp4")
    add_executable(duckinfer_file_artifact_store_test tests/file_artifact_store_test.cpp)
    target_link_libraries(duckinfer_file_artifact_store_test PRIVATE duckinfer_media)
    target_compile_definitions(duckinfer_file_artifact_store_test PRIVATE
        DUCKINFER_VIDEO_FIXTURE="${DUCKINFER_VIDEO_FIXTURE}")
    add_test(NAME file_artifact_store COMMAND duckinfer_file_artifact_store_test)
    set_tests_properties(file_artifact_store PROPERTIES LABELS unit)

    add_executable(duckinfer_media_job_manager_test tests/media_job_manager_test.cpp src/engine/scheduling/scheduler.cpp)
    target_link_libraries(duckinfer_media_job_manager_test PRIVATE duckinfer_media)
    add_test(NAME media_job_manager COMMAND duckinfer_media_job_manager_test)
    set_tests_properties(media_job_manager PROPERTIES LABELS unit)

    add_executable(duckinfer_media_protocol_test tests/media_protocol_test.cpp)
    target_link_libraries(duckinfer_media_protocol_test PRIVATE duckinfer_gateway_ipc)
    add_test(NAME media_protocol COMMAND duckinfer_media_protocol_test)
    set_tests_properties(media_protocol PROPERTIES LABELS integration TIMEOUT 15)

    # The test gateway is the only server that binds a video route.
    add_library(duckinfer_test_video_route STATIC
        src/gateway/video_handler.cpp
        src/gateway/video_download.cpp
        src/gateway/generation_request.cpp
        src/gateway/model_router.cpp
        src/transport/http_message.cpp
    )
    target_link_libraries(duckinfer_test_video_route PUBLIC Boost::headers duckinfer_gateway_ipc)
    add_executable(duckinfer_video_handler_test tests/video_handler_test.cpp)
    target_link_libraries(duckinfer_video_handler_test PRIVATE duckinfer_test_video_route)
    add_test(NAME video_handler COMMAND duckinfer_video_handler_test)
    set_tests_properties(video_handler PROPERTIES LABELS unit)

    add_library(duckinfer_test_engine STATIC
        src/cli/kv_cache_log.cpp
        src/cli/progress_bar.cpp
        src/engine/engine.cpp
        src/engine/execution/model_runner.cpp
        src/engine/scheduling/scheduler.cpp
        src/server/served_model.cpp
    )
    target_link_libraries(duckinfer_test_engine PUBLIC
        duckinfer_cpu_decoder
        duckinfer_gateway_ipc
        duckinfer_media
        duckinfer_terminal_color
        ${DUCKINFER_LIBUV_TARGET}
    )
    add_executable(duckinfer_gateway_generation_ipc_test
        tests/gateway_generation_ipc_test.cpp
        src/cli/arguments.cpp
        src/server/engine_process.cpp
    )
    target_link_libraries(duckinfer_gateway_generation_ipc_test PRIVATE duckinfer_test_engine)
    add_executable(duckinfer_media_runtime_test
        tests/media_runtime_test.cpp
        src/gateway/chat_completions_handler.cpp
        src/gateway/gateway_endpoint.cpp
    )
    target_compile_definitions(duckinfer_media_runtime_test PRIVATE
        DUCKINFER_VIDEO_FIXTURE="${DUCKINFER_VIDEO_FIXTURE}")
    target_link_libraries(duckinfer_media_runtime_test PRIVATE
        duckinfer_test_engine duckinfer_test_video_route duckinfer_tokenizer)
    if(TARGET duckinfer_h3_pipeline_test)
        target_compile_definitions(duckinfer_media_runtime_test PRIVATE DUCKINFER_TEST_H3_MP4)
        target_link_libraries(duckinfer_media_runtime_test PRIVATE duckinfer_h3)
    endif()
    foreach(test_name IN ITEMS gateway_generation_ipc media_runtime)
        add_test(NAME ${test_name}
            COMMAND ${CMAKE_COMMAND}
                "-DFIXTURE_WRITER=$<TARGET_FILE:duckinfer_native_cpu_decoder_test>"
                "-DIPC_TEST=$<TARGET_FILE:duckinfer_${test_name}_test>"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_gateway_generation_ipc.cmake"
        )
        set_tests_properties(${test_name} PROPERTIES LABELS integration TIMEOUT 35)
    endforeach()

    if(UNIX)
        find_package(Python3 QUIET COMPONENTS Interpreter)
        if(Python3_Interpreter_FOUND)
            add_test(NAME chat_cpu_roundtrip
                COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/chat_cpu_roundtrip_test.py"
                    "$<TARGET_FILE:duckinfer>" "$<TARGET_FILE:duckinfer_native_cpu_decoder_test>"
                    "$<TARGET_FILE:duckinfer_chat_completions_test>"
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
                    "$<TARGET_FILE:duckinfer_inspect_checkpoint_test>"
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
