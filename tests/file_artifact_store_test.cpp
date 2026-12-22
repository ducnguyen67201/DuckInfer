#include "engine/media/file_artifact_store.hpp"

#include "storage/filesystem.hpp"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <system_error>

namespace {

namespace fs = std::filesystem;
using duckinfer::media::Bytes;
using duckinfer::media::FileArtifactStore;
using duckinfer::storage::StagingDirectory;

const fs::path clip{ DUCKINFER_VIDEO_FIXTURE };

void expect(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class Operation> void expect_failure(Operation operation) {
    try {
        operation();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("Invalid video operation was accepted");
}

void test_publication(const fs::path & cache, Bytes bytes) {
    FileArtifactStore store(cache, bytes, bytes);
    const auto        root = store.session_root();
    expect(root.parent_path() == fs::canonical(cache) / "media", "Wrong session location");
#ifndef _WIN32
    constexpr auto OTHER_USERS = fs::perms::group_all | fs::perms::others_all;
    expect((fs::status(root).permissions() & OTHER_USERS) == fs::perms::none, "Public session");
#endif
    auto       staged = store.stage(clip);
    const auto path   = staged->path();
    expect(store.charged_bytes() == bytes, "Staging skipped the disk reservation");
    const auto result = store.publish(*staged);
    expect(
        result.id.size() == 32 &&
            result.id.find_first_not_of("0123456789abcdef") == std::string::npos &&
            result.media_type == "video/mp4" && result.bytes == bytes,
        "Published metadata is incorrect"
    );
    const auto file = root / result.id / "video.mp4";
    expect(!fs::exists(path) && fs::file_size(file) == bytes, "Publication did not move the clip");
    {
        std::ifstream expected(clip, std::ios::binary);
        std::ifstream actual(file, std::ios::binary);
        using Read = std::istreambuf_iterator<char>;
        expect(
            expected && actual && std::equal(Read(expected), Read(), Read(actual), Read()),
            "Publication changed the clip bytes"
        );
    }
    expect_failure([&] {
        store.publish(*staged);
    });
    staged.reset();
    expect(store.charged_bytes() == bytes, "Publication lost or duplicated its reservation");
    store.discard("../" + result.id);
    expect(fs::exists(file), "An unknown ID discarded a video");
    store.discard(result.id);
    store.discard(result.id);
    expect(store.charged_bytes() == 0 && fs::is_empty(root), "Discard leaked a file or bytes");
}

void test_shared_budget(const fs::path & cache, Bytes bytes) {
    FileArtifactStore store(cache, bytes, bytes * 2);
    const auto        retained = store.stage(clip);
    const auto        result   = store.publish(*retained);
    {
        const auto late = store.stage(clip);
        expect(
            store.charged_bytes() == bytes * 2,
            "Pending and retained bytes must share a budget"
        );
        expect_failure([&] {
            (void) store.stage(clip);
        });
    }
    expect(store.charged_bytes() == bytes, "Late completion leaked disk capacity");
    store.discard(result.id);
}

void test_cleanup_retry(const fs::path & cache, Bytes bytes, bool publish) {
    FileArtifactStore store(cache, bytes, bytes * 2);
    const auto        active = store.stage(clip);
    auto              stale  = store.stage(clip);
    const auto        id     = publish ? store.publish(*stale).id : std::string{};
    const auto        path   = publish ? store.session_root() / id : stale->path();
#ifdef _WIN32
    std::ifstream reader(path / "video.mp4", std::ios::binary);
    expect(reader.is_open(), "Could not hold the video open");
#else
    fs::permissions(path, fs::perms::owner_read | fs::perms::owner_exec);
#endif
    if (publish) {
        store.discard(id);
    } else {
        stale.reset();
    }
#ifdef _WIN32
    reader.close();
#else
    // Privileged runners may have succeeded despite the read-only directory.
    if (fs::exists(path)) {
        fs::permissions(path, fs::perms::owner_all);
    }
#endif
    if (fs::exists(path)) {
        expect(store.charged_bytes() == bytes * 2, "Failed cleanup refunded live bytes");
    }
    const auto retry = store.stage(clip);
    expect(!fs::exists(path) || path == retry->path(), "Cleanup was not retried");
    expect(store.charged_bytes() == bytes * 2, "Retry miscounted disk reservations");
    expect(fs::exists(active->path() / "video.mp4"), "Retry deleted an active stage");
    expect(fs::exists(retry->path() / "video.mp4"), "Retry deleted the new stage");
}

void test_failed_stage(const fs::path & cache, Bytes bytes) {
    expect_failure([&] {
        FileArtifactStore invalid(cache, 0, bytes);
    });
    expect_failure([&] {
        FileArtifactStore invalid(cache, bytes, 0);
    });
    FileArtifactStore small(cache, bytes - 1, bytes);
    expect_failure([&] {
        (void) small.stage(clip);
    });

    FileArtifactStore store(cache, bytes, bytes);
    const auto        broken = cache / "broken.mp4";
    std::ofstream(broken, std::ios::binary).close();
    expect_failure([&] {
        (void) store.stage(broken);
    });
    std::ofstream(broken, std::ios::binary) << "video.mp4";
    expect_failure([&] {
        (void) store.stage(broken);
    });
    fs::copy_file(clip, broken, fs::copy_options::overwrite_existing);
    fs::resize_file(broken, bytes - 1);
    expect_failure([&] {
        (void) store.stage(broken);
    });
    expect(
        store.charged_bytes() == 0 && fs::is_empty(store.session_root()),
        "Failed staging left output or held the budget"
    );
}

void test_reject_changed_output(const fs::path & cache, Bytes bytes) {
    FileArtifactStore store(cache, bytes, bytes);
    FileArtifactStore other(cache, bytes, bytes);
    auto              staged = store.stage(clip);
    expect_failure([&] {
        other.publish(*staged);
    });
    const auto extra = staged->path() / "unexpected";
    std::ofstream(extra) << 'x';
    expect_failure([&] {
        store.publish(*staged);
    });
    fs::remove(extra);
    const auto file = staged->path() / "video.mp4";
    fs::resize_file(file, bytes - 1);
    expect_failure([&] {
        store.publish(*staged);
    });
    fs::remove(file);
    std::error_code error;
    fs::create_symlink(clip, file, error);
#ifndef _WIN32
    expect(!error, "Could not create symlink fixture");
#endif
    // Creating symbolic links can require additional privileges on Windows.
    if (!error) {
        expect_failure([&] {
            store.publish(*staged);
        });
        expect_failure([&] {
            (void) other.stage(file);
        });
        fs::remove(file);
        fs::create_directory_symlink(store.session_root(), other.session_root() / "media");
        expect_failure([&] {
            FileArtifactStore rejected(other.session_root(), bytes, bytes);
        });
        fs::remove(other.session_root() / "media");
    }
    staged.reset();
    expect(store.charged_bytes() == 0 && fs::is_empty(store.session_root()), "Rollback failed");
    expect(fs::file_size(clip) == bytes, "Rollback touched the source");
}

}  // namespace

int main() {
    try {
        const StagingDirectory cache(fs::temp_directory_path(), "duckinfer-media-");
        const auto             bytes = static_cast<Bytes>(fs::file_size(clip));
        expect(bytes > 64 * 1024, "Use a video larger than one IPC message");
        test_publication(cache.path(), bytes);
        test_shared_budget(cache.path(), bytes);
        test_cleanup_retry(cache.path(), bytes, false);
        test_cleanup_retry(cache.path(), bytes, true);
        test_failed_stage(cache.path(), bytes);
        test_reject_changed_output(cache.path(), bytes);
        expect(fs::is_empty(cache.path() / "media"), "Session cleanup left files behind");
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
