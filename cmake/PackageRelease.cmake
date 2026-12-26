# SPDX-License-Identifier: Apache-2.0

function(run_checked)
    execute_process(
        COMMAND ${ARGV}
        WORKING_DIRECTORY "${REPO_ROOT}"
        RESULT_VARIABLE _result
    )
    if(NOT _result EQUAL 0)
        string(JOIN " " _command ${ARGV})
        message(FATAL_ERROR "Release command failed (${_result}): ${_command}")
    endif()
endfunction()

file(REMOVE
    "${OUTPUT_DIR}/celune.portable"
)
file(REMOVE_RECURSE
    "${OUTPUT_DIR}/celune"
    "${OUTPUT_DIR}/voices"
    "${OUTPUT_DIR}/resources"
)
if(NOT EXISTS "${OUTPUT_DIR}/.celune-root")
    message(FATAL_ERROR "Release preparation did not generate .celune-root")
endif()
file(COPY "${REPO_ROOT}/celune" DESTINATION "${OUTPUT_DIR}"
    PATTERN "__pycache__" EXCLUDE
    PATTERN "*.pyc" EXCLUDE
)
file(COPY "${REPO_ROOT}/voices" DESTINATION "${OUTPUT_DIR}")
file(COPY "${REPO_ROOT}/resources/fonts" DESTINATION "${OUTPUT_DIR}/resources")
file(COPY_FILE "${REPO_ROOT}/resources/celune.ico" "${OUTPUT_DIR}/resources/celune.ico")
file(COPY_FILE "${REPO_ROOT}/default_config.yaml" "${OUTPUT_DIR}/default_config.yaml")
file(COPY_FILE "${REPO_ROOT}/configure.py" "${OUTPUT_DIR}/configure.py")
file(COPY_FILE "${REPO_ROOT}/main.py" "${OUTPUT_DIR}/main.py")
file(COPY_FILE "${REPO_ROOT}/pyproject.toml" "${OUTPUT_DIR}/pyproject.toml")
file(COPY_FILE "${REPO_ROOT}/uv.lock" "${OUTPUT_DIR}/uv.lock")
file(COPY_FILE "${REPO_ROOT}/README.md" "${OUTPUT_DIR}/README.md")

if(PLATFORM_WINDOWS)
    set(_executable "celune.exe")
    set(_root_public_key_relative "celune-release-root.pub")
else()
    set(_executable "bin/celune")
    set(_root_public_key_relative "bin/celune-release-root.pub")
endif()
if(REQUIRE_RELEASE_SIGNATURE OR RELEASE_SIGNING_KEY_FILE)
    file(COPY_FILE
        "${RELEASE_ROOT_PUBLIC_KEY_FILE}"
        "${OUTPUT_DIR}/${_root_public_key_relative}"
        ONLY_IF_DIFFERENT
    )
    run_checked("${CMAKE_COMMAND}" -E env "PYTHONPATH=${REPO_ROOT}"
        "${UV_EXECUTABLE}" run python "${REPO_ROOT}/scripts/append_release_keyring.py"
        "${OUTPUT_DIR}/${_executable}"
        --root-key "${RELEASE_ROOT_KEY_FILE}"
        --catalog "${RELEASE_KEY_CATALOG_FILE}"
        --root-public-key "${RELEASE_ROOT_PUBLIC_KEY_FILE}")
endif()

if(PLATFORM_WINDOWS)
    set(_executable "celune.exe")
    set(_runtime "celune-bin.exe")
    set(_artifact "Celune-win-x64")
    set(_version "${PROJECT_VERSION}")
    string(REGEX REPLACE "\\+.*$" "" _version "${_version}")
    set(_archive_files
        celune.exe
        celune-bin.exe
        vcruntime140.dll
        celune-update.json
        cevoice_association.reg
    )
    file(COPY_FILE "${REPO_ROOT}/resources/vcruntime140.dll" "${OUTPUT_DIR}/vcruntime140.dll" ONLY_IF_DIFFERENT)
    file(TO_NATIVE_PATH "${OUTPUT_DIR}/${_executable}" _association_launcher_path)
    string(REPLACE "\\" "\\\\" _association_launcher_path "${_association_launcher_path}")
    file(READ "${REPO_ROOT}/launcher/cevoice_association.reg" _association_reg)
    string(REPLACE
        "__CEVOICE_LAUNCHER_EXE__"
        "${_association_launcher_path}"
        _association_reg
        "${_association_reg}"
    )
    if(_association_reg MATCHES "__CEVOICE_LAUNCHER_EXE__")
        message(FATAL_ERROR "The CEVOICE association template was not fully generated")
    endif()
    file(WRITE "${OUTPUT_DIR}/cevoice_association.reg" "${_association_reg}")
else()
    set(_executable "bin/celune")
    set(_runtime "bin/celune-bin")
    set(_version "${PROJECT_VERSION}")
    string(TOLOWER "${PLATFORM_PROCESSOR}" _processor)
    if(_processor MATCHES "^(aarch64|arm64)$")
        set(_artifact_arch "aarch64")
    else()
        set(_artifact_arch "x86_64")
    endif()
    set(_artifact "Celune-linux-${_artifact_arch}")
    set(_archive_files bin/celune bin/celune-bin celune.AppImage celune-update.json)

    set(_appdir "${OUTPUT_DIR}/Celune.AppDir")
    file(REMOVE_RECURSE "${_appdir}")
    file(MAKE_DIRECTORY "${_appdir}")
    file(COPY_FILE "${REPO_ROOT}/Celune.AppDir/celune.desktop" "${_appdir}/celune.desktop")
    file(COPY_FILE "${REPO_ROOT}/Celune.AppDir/celune.png" "${_appdir}/celune.png")
    file(MAKE_DIRECTORY "${_appdir}/usr/bin")
    file(COPY_FILE "${OUTPUT_DIR}/${_executable}" "${_appdir}/usr/bin/celune")
    if(REQUIRE_RELEASE_SIGNATURE OR RELEASE_SIGNING_KEY_FILE)
        file(COPY_FILE
            "${OUTPUT_DIR}/${_root_public_key_relative}"
            "${_appdir}/usr/bin/celune-release-root.pub"
        )
    endif()
    file(COPY_FILE "${OUTPUT_DIR}/default_config.yaml" "${_appdir}/default_config.yaml")
    file(COPY_FILE "${OUTPUT_DIR}/.celune-root" "${_appdir}/.celune-root")
    file(COPY_FILE "${OUTPUT_DIR}/configure.py" "${_appdir}/configure.py")
    file(COPY_FILE "${OUTPUT_DIR}/main.py" "${_appdir}/main.py")
    file(COPY_FILE "${OUTPUT_DIR}/pyproject.toml" "${_appdir}/pyproject.toml")
    file(COPY_FILE "${OUTPUT_DIR}/uv.lock" "${_appdir}/uv.lock")
    file(COPY_FILE "${OUTPUT_DIR}/README.md" "${_appdir}/README.md")
    file(COPY "${OUTPUT_DIR}/celune" "${OUTPUT_DIR}/voices" "${OUTPUT_DIR}/resources" DESTINATION "${_appdir}")
    file(CHMOD "${_appdir}/usr/bin/celune" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    file(COPY_FILE "${OUTPUT_DIR}/${_runtime}" "${_appdir}/usr/bin/celune-bin")
    file(CHMOD "${_appdir}/usr/bin/celune-bin" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    file(COPY_FILE "${REPO_ROOT}/cmake/AppRun.in" "${_appdir}/AppRun")
    file(CHMOD "${_appdir}/AppRun" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E create_symlink celune.png "${_appdir}/.DirIcon")
    if(NOT DEFINED APPIMAGETOOL_EXECUTABLE OR NOT EXISTS "${APPIMAGETOOL_EXECUTABLE}")
        message(FATAL_ERROR "appimagetool is required to create the Linux AppImage")
    endif()
    set(_appimage_arch "${_artifact_arch}")
    if(DEFINED ENV{ARCH} AND NOT "$ENV{ARCH}" STREQUAL "")
        string(TOLOWER "$ENV{ARCH}" _appimage_arch)
        if(_appimage_arch STREQUAL "amd64")
            set(_appimage_arch "x86_64")
        elseif(_appimage_arch STREQUAL "arm64")
            set(_appimage_arch "aarch64")
        endif()
    endif()
    run_checked("${CMAKE_COMMAND}" -E env "ARCH=${_appimage_arch}" "${APPIMAGETOOL_EXECUTABLE}"
        "${_appdir}" "${OUTPUT_DIR}/celune.AppImage")
    file(REMOVE_RECURSE "${_appdir}")
endif()
if(REQUIRE_RELEASE_SIGNATURE OR RELEASE_SIGNING_KEY_FILE)
    list(APPEND _archive_files "${_root_public_key_relative}")
endif()

if(NOT EXISTS "${OUTPUT_DIR}/${_executable}" OR NOT EXISTS "${OUTPUT_DIR}/${_runtime}")
    message(FATAL_ERROR "The launcher and Nuitka runtime must exist before release packaging")
endif()
if(NOT EXISTS "${OUTPUT_DIR}/vcruntime140.dll" AND PLATFORM_WINDOWS)
    message(FATAL_ERROR "The Visual C++ runtime DLL is required for the Windows package")
endif()

execute_process(
    COMMAND "${PYTHON_EXECUTABLE}" "${REPO_ROOT}/scripts/root.py" --revision
    WORKING_DIRECTORY "${REPO_ROOT}"
    OUTPUT_VARIABLE _revision
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _revision_result
)
if(NOT _revision_result EQUAL 0 OR _revision STREQUAL "")
    message(FATAL_ERROR "Could not read the Git revision for release metadata")
endif()

if(WIN32)
    set(_path_separator ";")
else()
    set(_path_separator ":")
endif()
set(_python_path "${REPO_ROOT}")
if(DEFINED ENV{PYTHONPATH} AND NOT "$ENV{PYTHONPATH}" STREQUAL "")
    string(APPEND _python_path "${_path_separator}$ENV{PYTHONPATH}")
endif()
set(_python_env "PYTHONPATH=${_python_path}")

file(GLOB_RECURSE _runtime_sidecar_files
    RELATIVE "${OUTPUT_DIR}"
    "${OUTPUT_DIR}/celune/*"
    "${OUTPUT_DIR}/voices/*"
    "${OUTPUT_DIR}/resources/*"
)
set(_manifest_args
    run python "${REPO_ROOT}/scripts/write_update_manifest.py"
    --output-dir "${OUTPUT_DIR}"
    --version "${_version}"
    --revision "${_revision}"
    --artifact "${_artifact}"
    --file "${_executable}"
    --file "${_runtime}"
    --file "default_config.yaml"
    --file ".celune-root"
    --file "configure.py"
    --file "main.py"
    --file "pyproject.toml"
    --file "uv.lock"
    --file "README.md"
)
foreach(_sidecar_file IN LISTS _runtime_sidecar_files)
    list(APPEND _manifest_args --file "${_sidecar_file}")
endforeach()
if(PLATFORM_WINDOWS)
    list(APPEND _manifest_args --file vcruntime140.dll --file cevoice_association.reg)
else()
    list(APPEND _manifest_args --file celune.AppImage)
endif()
if(RELEASE_SIGNING_KEY_FILE)
    list(APPEND _manifest_args
        --signing-key "${RELEASE_SIGNING_KEY_FILE}"
        --key-catalog "${RELEASE_KEY_CATALOG_FILE}"
        --file "${_root_public_key_relative}"
    )
endif()
if(REQUIRE_RELEASE_SIGNATURE)
    list(APPEND _manifest_args --require-signature)
endif()
run_checked("${CMAKE_COMMAND}" -E env ${_python_env} "${UV_EXECUTABLE}" ${_manifest_args})

list(APPEND _archive_files
    default_config.yaml
    .celune-root
    configure.py
    main.py
    pyproject.toml
    uv.lock
    README.md
    celune
    voices
    resources
)
if(EXISTS "${OUTPUT_DIR}/celune-update.sig")
    list(APPEND _archive_files celune-update.sig)
endif()
file(REMOVE "${OUTPUT_DIR}/${ARCHIVE_NAME}")
execute_process(
    COMMAND "${CMAKE_COMMAND}" -E tar cf "${OUTPUT_DIR}/${ARCHIVE_NAME}" --format=zip ${_archive_files}
    WORKING_DIRECTORY "${OUTPUT_DIR}"
    RESULT_VARIABLE _archive_result
)
if(NOT _archive_result EQUAL 0)
    message(FATAL_ERROR "Could not create release archive ${ARCHIVE_NAME}")
endif()
file(REMOVE_RECURSE "${OUTPUT_DIR}/bin/nuitka_main.build")
