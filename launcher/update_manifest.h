/* SPDX-License-Identifier: Apache-2.0 */
#ifndef CELUNE_UPDATE_MANIFEST_H
#define CELUNE_UPDATE_MANIFEST_H

#include <stdio.h>

#ifdef _WIN32
#include <windows.h>
#define CELUNE_PATH_SEPARATOR '\\'
#else
#include <sys/stat.h>
#define CELUNE_PATH_SEPARATOR '/'
#endif

static int launcher_update_manifest_is_file(const char *path) {
#ifdef _WIN32
    DWORD attributes = GetFileAttributesA(path);
    return attributes != INVALID_FILE_ATTRIBUTES &&
        !(attributes & FILE_ATTRIBUTE_DIRECTORY);
#else
    struct stat details;
    return stat(path, &details) == 0 && S_ISREG(details.st_mode);
#endif
}

static int launcher_has_update_manifest(const char *repo_root) {
    if (repo_root == NULL || repo_root[0] == '\0') {
        return 0;
    }

    char manifest[2048];
    int written = snprintf(
        manifest,
        sizeof(manifest),
        "%s%ccelune-update.json",
        repo_root,
        CELUNE_PATH_SEPARATOR
    );
    if (written > 0 && (size_t)written < sizeof(manifest) &&
        launcher_update_manifest_is_file(manifest)) {
        return 1;
    }

    written = snprintf(
        manifest,
        sizeof(manifest),
        "%s%cbin%ccelune-update.json",
        repo_root,
        CELUNE_PATH_SEPARATOR,
        CELUNE_PATH_SEPARATOR
    );
    return written > 0 && (size_t)written < sizeof(manifest) &&
        launcher_update_manifest_is_file(manifest);
}

#endif
