string(RANDOM LENGTH 12 ALPHABET "abcdefghijklmnopqrstuvwxyz0123456789" fixture_id)
set(fixture "${CMAKE_CURRENT_BINARY_DIR}/gateway-ipc-fixture-${fixture_id}")
file(MAKE_DIRECTORY "${fixture}")

execute_process(
    COMMAND "${FIXTURE_WRITER}" --write-chat-fixture "${fixture}"
    RESULT_VARIABLE fixture_status
    TIMEOUT 10
)
if(NOT fixture_status STREQUAL "0")
    file(REMOVE_RECURSE "${fixture}")
    message(FATAL_ERROR "Could not prepare the gateway IPC fixture: ${fixture_status}")
endif()

execute_process(
    COMMAND "${IPC_TEST}" "${fixture}"
    RESULT_VARIABLE ipc_status
    TIMEOUT 20
)
file(REMOVE_RECURSE "${fixture}")
if(NOT ipc_status STREQUAL "0")
    message(FATAL_ERROR "Gateway IPC test failed: ${ipc_status}")
endif()
