/* SPDX-License-Identifier: Apache-2.0 */
#include "update_manifest.h"

#include <errno.h>
#include <stdio.h>

#ifdef _WIN32
#include <direct.h>
#define create_directory(path) _mkdir(path)
#define remove_directory(path) _rmdir(path)
#define TEST_PATH_SEPARATOR '\\'
#else
#include <sys/stat.h>
#include <unistd.h>
#define create_directory(path) mkdir(path, 0700)
#define remove_directory(path) rmdir(path)
#define TEST_PATH_SEPARATOR '/'
#endif

#define CHECK(condition) \
    do { \
        if (!(condition)) { \
            fprintf(stderr, "failed: %s\n", #condition); \
            cleanup_fixture(root, bin, root_manifest, bin_manifest); \
            return 1; \
        } \
    } while (0)

static int make_path(char *path, size_t size, const char *root, const char *name) {
    int written = snprintf(
        path,
        size,
        "%s%c%s",
        root,
        TEST_PATH_SEPARATOR,
        name
    );
    return written > 0 && (size_t)written < size;
}

static int write_file(const char *path) {
    FILE *file = fopen(path, "wb");
    if (file == NULL) {
        return 0;
    }

    int wrote_data = fputs("manifest test\n", file) >= 0;
    int closed = fclose(file) == 0;
    return wrote_data && closed;
}

static int ensure_directory(const char *path) {
    return create_directory(path) == 0 || errno == EEXIST;
}

static void cleanup_fixture(
    const char *root,
    const char *bin,
    const char *root_manifest,
    const char *bin_manifest
) {
    remove(root_manifest);
    remove(bin_manifest);
    remove_directory(bin);
    remove_directory(root);
}

int main(int argc, char **argv) {
    if (argc != 2 || argv[1] == NULL) {
        fprintf(stderr, "expected one test directory argument\n");
        return 1;
    }

    const char *root = argv[1];
    char bin[2048];
    char root_manifest[2048];
    char bin_manifest[2048];
    if (!make_path(bin, sizeof(bin), root, "bin") ||
        !make_path(root_manifest, sizeof(root_manifest), root, "celune-update.json") ||
        !make_path(bin_manifest, sizeof(bin_manifest), bin, "celune-update.json")) {
        fprintf(stderr, "test path is too long\n");
        return 1;
    }

    cleanup_fixture(root, bin, root_manifest, bin_manifest);
    CHECK(ensure_directory(root));
    CHECK(!launcher_has_update_manifest(root));
    CHECK(write_file(root_manifest));
    CHECK(launcher_has_update_manifest(root));
    CHECK(remove(root_manifest) == 0);
    CHECK(ensure_directory(bin));
    CHECK(write_file(bin_manifest));
    CHECK(launcher_has_update_manifest(root));
    CHECK(launcher_has_update_manifest(bin));
    cleanup_fixture(root, bin, root_manifest, bin_manifest);
    return 0;
}
