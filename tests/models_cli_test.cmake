cmake_minimum_required(VERSION 3.20)

string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef suffix)
set(test_root "${CMAKE_CURRENT_BINARY_DIR}/models-cli-${suffix}")
if(EXISTS "${test_root}")
    message(FATAL_ERROR "Temporary test path already exists: ${test_root}")
endif()
file(MAKE_DIRECTORY "${test_root}")
set(cache "${test_root}/checkpoint cache")

function(fail diagnostic)
    file(REMOVE_RECURSE "${test_root}")
    message(FATAL_ERROR "${diagnostic}")
endfunction()

function(expect_command expected_exit expected_stdout expected_stderr)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "DUCKINFER_CACHE_DIR=${cache}"
            "https_proxy=http://127.0.0.1:1" "HTTPS_PROXY=http://127.0.0.1:1" "NO_PROXY=" "no_proxy="
            "${DUCKINFER}" ${ARGN}
        WORKING_DIRECTORY "${test_root}"
        RESULT_VARIABLE result
        OUTPUT_VARIABLE output
        ERROR_VARIABLE error
        ENCODING UTF-8
        TIMEOUT 20
    )
    if(expected_exit STREQUAL "0" AND ARGV4 STREQUAL "remove")
        # The start and completion lines are stable. Intermediate frames depend on elapsed time.
        string(REGEX REPLACE "Removing [^\n]+ [0-9]+% \\[[^\n]+\\] [0-9]+/[0-9]+ entries\n" "" error "${error}")
    endif()
    if(NOT result STREQUAL "${expected_exit}" OR
       NOT output STREQUAL "${expected_stdout}" OR NOT error STREQUAL "${expected_stderr}")
        fail("duckinfer ${ARGN} returned ${result} (expected ${expected_exit})\nstdout:\n${output}stderr:\n${error}")
    endif()
endfunction()

expect_command(0 "No cached models.\n" "" models list)
if(EXISTS "${cache}")
    fail("Listing created the cache")
endif()

set(model_id "example/Model-To-Remove")
set(model_dir "${cache}/models--example--Model-To-Remove")
set(current_revision "0123456789abcdef0123456789abcdef01234567")
set(older_revision "00112233445566778899aabbccddeeff00112233")
set(partial_revision "abcdef0123456789abcdef0123456789abcdef01")
set(current_snapshot "${model_dir}/snapshots/${current_revision}")
set(older_snapshot "${model_dir}/snapshots/${older_revision}")
file(WRITE "${model_dir}/main" "${current_revision}")
file(WRITE "${model_dir}/refs/extra" "metadata")
file(WRITE "${current_snapshot}/config.json" "{}")
string(REPEAT "x" 2048 weights)
file(WRITE "${current_snapshot}/model.safetensors" "${weights}")
file(WRITE "${older_snapshot}/config.json" "{}")
file(WRITE "${older_snapshot}/model.safetensors" "older")
file(WRITE "${model_dir}/snapshots/${partial_revision}/config.json" "{}")

set(other_model "${cache}/models--example--Keep")
set(other_snapshot "${other_model}/snapshots/${current_revision}")
file(WRITE "${other_model}/main" "${current_revision}")
file(WRITE "${other_snapshot}/config.json" "{}")
file(WRITE "${other_snapshot}/model.safetensors" "keep")

set(manual_model "${test_root}/example/Model-To-Remove")
file(WRITE "${manual_model}/config.json" "{}")
file(WRITE "${manual_model}/model.safetensors" "manual")
set(manual_in_cache "${cache}/models--example--Manual")
file(WRITE "${manual_in_cache}/config.json" "{}")
file(WRITE "${manual_in_cache}/model.safetensors" "manual")
set(linked_model "${cache}/models--example--Linked")
file(CREATE_LINK "${other_model}" "${linked_model}" SYMBOLIC RESULT model_link_result)
file(CREATE_LINK "${manual_model}" "${model_dir}/manual" SYMBOLIC RESULT manual_link_result)
if(NOT WIN32 AND (NOT model_link_result STREQUAL "0" OR NOT manual_link_result STREQUAL "0"))
    fail("Could not create symlink fixtures: ${model_link_result}, ${manual_link_result}")
endif()

set(other_entry "\n• example/Keep\n  Size       46 bytes\n  Revision   ${current_revision}\n")
set(selected_entry
    "\n• ${model_id}\n  Size       2.1 KiB (2107 bytes)\n  Revisions  ${older_revision}\n             ${current_revision}\n")
expect_command(0 "Cached models (2)\n${other_entry}${selected_entry}" "" models list)
expect_command(1 "" "Expected a Hugging Face model ID in owner/model form\n" models remove "example/../Keep")
expect_command(1 "" "No cached model found for example/model-to-remove.\n" models remove "example/model-to-remove")
expect_command(1 "" "No cached model found for example/Manual.\n" models remove "example/Manual")
if(model_link_result STREQUAL "0")
    expect_command(1 "" "No cached model found for example/Linked.\n" models remove "example/Linked")
    if(NOT IS_SYMLINK "${linked_model}")
        fail("Removing an unmanaged ID removed a symlink")
    endif()
endif()

set(removed_entries 13)
if(manual_link_result STREQUAL "0")
    math(EXPR removed_entries "${removed_entries} + 1")
endif()
set(removal_start "Removing ${model_id}...\n")
set(removal_complete "Removing ${model_id} 100% [================] ${removed_entries}/${removed_entries} entries (complete)\n")
expect_command(0 "Removed cached model ${model_id}.\n" "${removal_start}${removal_complete}" models remove "${model_id}")
file(GLOB removal_staging "${cache}/.remove-*")
if(EXISTS "${model_dir}" OR removal_staging)
    fail("Remove left the selected model directory or temporary removal files behind")
endif()
if(NOT EXISTS "${other_snapshot}/model.safetensors" OR
   NOT EXISTS "${manual_model}/model.safetensors" OR
   NOT EXISTS "${manual_in_cache}/model.safetensors")
    fail("Remove deleted a checkpoint outside the selected model directory")
endif()
expect_command(0 "Cached models (1)\n${other_entry}" "" models list)
expect_command(1 "" "No cached model found for ${model_id}.\n" models remove "${model_id}")

file(REMOVE_RECURSE "${test_root}")
