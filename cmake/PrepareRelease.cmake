# SPDX-License-Identifier: Apache-2.0

execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" "${REPO_ROOT}/scripts/root.py" --revision
    WORKING_DIRECTORY "${REPO_ROOT}"
    RESULT_VARIABLE _revision_result
    OUTPUT_QUIET
    ERROR_VARIABLE _revision_error
)
if(NOT _revision_result EQUAL 0)
    message(FATAL_ERROR "A valid Git revision is required to build a release: ${_revision_error}")
endif()

if(WIN32)
    set(_celune_launcher "${OUTPUT_DIR}/celune.exe")
    set(_celune_runtime "${OUTPUT_DIR}/celune-bin.exe")
else()
    set(_celune_launcher "${OUTPUT_DIR}/bin/celune")
    set(_celune_runtime "${OUTPUT_DIR}/bin/celune-bin")
endif()
execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" "${REPO_ROOT}/scripts/stop_build_processes.py"
        "${_celune_launcher}" "${_celune_runtime}"
    WORKING_DIRECTORY "${REPO_ROOT}"
    OUTPUT_QUIET
    ERROR_QUIET
)

file(MAKE_DIRECTORY "${OUTPUT_DIR}")
file(REMOVE "${OUTPUT_DIR}/bin/celune" "${OUTPUT_DIR}/celune.exe")
file(REMOVE_RECURSE
    "${ARCHIVE_PATH}"
    "${OUTPUT_DIR}/celune.AppImage"
    "${OUTPUT_DIR}/celune-update.json"
    "${OUTPUT_DIR}/celune-update.sig"
    "${OUTPUT_DIR}/association.reg"
    "${OUTPUT_DIR}/cevoice_association.reg"
    "${OUTPUT_DIR}/default_config.yaml"
    "${OUTPUT_DIR}/voices"
    "${OUTPUT_DIR}/resources"
    "${OUTPUT_DIR}/assets"
    "${OUTPUT_DIR}/vcruntime140.dll"
    "${OUTPUT_DIR}/celune-bin.cmd"
)

execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" "${REPO_ROOT}/scripts/root.py"
        --output "${OUTPUT_DIR}/.celune-root"
    WORKING_DIRECTORY "${REPO_ROOT}"
    RESULT_VARIABLE _root_result
    ERROR_VARIABLE _root_error
)
if(NOT _root_result EQUAL 0)
    message(FATAL_ERROR "Failed to generate release .celune-root: ${_root_error}")
endif()
