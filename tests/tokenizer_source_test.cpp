#include "checkpoint_fixture.hpp"
#include "model/checkpoint.hpp"
#include "model/checkpoint_cache.hpp"
#include "model/hugging_face_checkpoint.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using duckinfer::model::CheckpointDownload;
using duckinfer::model::list_cached_models;
using duckinfer::model::load_hugging_face_chat_tokenizer_snapshot;
using duckinfer::model::load_hugging_face_checkpoint;
using duckinfer::model::load_hugging_face_tokenizer;
using duckinfer::model::remove_cached_model;
using duckinfer::test::expect;
using duckinfer::test::Json;
using duckinfer::test::qwen2_config;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;
using duckinfer::test::write_qwen2_weights;

constexpr std::string_view REPO_ID  = "test-owner/tiny-qwen";
constexpr std::string_view REVISION = "0123456789abcdef0123456789abcdef01234567";
constexpr std::string_view REVISION_URL =
    "https://huggingface.co/api/models/test-owner/tiny-qwen/revision/main";
constexpr std::string_view TOKENIZER_URL =
    "https://huggingface.co/test-owner/tiny-qwen/resolve/0123456789abcdef0123456789abcdef01234567/"
    "tokenizer.json";
constexpr std::string_view TOKENIZER_CONFIG_URL =
    "https://huggingface.co/test-owner/tiny-qwen/resolve/0123456789abcdef0123456789abcdef01234567/"
    "tokenizer_config.json";
constexpr std::string_view CONFIG_URL =
    "https://huggingface.co/test-owner/tiny-qwen/resolve/0123456789abcdef0123456789abcdef01234567/"
    "config.json";
constexpr std::string_view WEIGHTS_URL =
    "https://huggingface.co/test-owner/tiny-qwen/resolve/0123456789abcdef0123456789abcdef01234567/"
    "model.safetensors";
constexpr std::string_view TOKENIZER_JSON = R"({"model":{"type":"BPE"}})";
constexpr std::string_view TOKENIZER_CONFIG_JSON =
    R"({"chat_template":"{{ messages[0].content }}"})";

fs::path snapshot_path(const fs::path & cache) {
    return cache / "models--test-owner--tiny-qwen" / "snapshots" / REVISION;
}

std::string read_file(const fs::path & path) {
    std::ifstream file(path, std::ios::binary);
    expect(file.is_open(), "Could not open the cached fixture file");
    return { std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>() };
}

CheckpointDownload fake_download(std::vector<std::string> & requests) {
    return
        [&requests](std::string_view url, const fs::path & destination, std::optional<std::uint64_t>) {
            requests.emplace_back(url);
            if (url == REVISION_URL) {
                Json revision;
                revision["sha"] = REVISION;
                write_file(destination, revision.dump());
            } else if (url == TOKENIZER_URL) {
                write_file(destination, TOKENIZER_JSON);
            } else if (url == TOKENIZER_CONFIG_URL) {
                write_file(destination, TOKENIZER_CONFIG_JSON);
            } else if (url == CONFIG_URL) {
                write_file(destination, qwen2_config().dump());
            } else if (url == WEIGHTS_URL) {
                write_qwen2_weights(destination);
            } else {
                throw std::runtime_error("Unexpected Hub request " + std::string(url));
            }
        };
}

void expect_requests(
    const std::vector<std::string> &        requests,
    std::initializer_list<std::string_view> expected
) {
    expect(std::ranges::equal(requests, expected), "Unexpected Hub download sequence");
}

void expect_load_failure(
    const fs::path &           cache,
    const CheckpointDownload & download,
    std::string_view           diagnostic
) {
    try {
        static_cast<void>(load_hugging_face_tokenizer(REPO_ID, cache, download));
    } catch (const std::exception & error) {
        expect(
            std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
            "Unexpected tokenizer diagnostic: " + std::string(error.what())
        );
        return;
    }
    throw std::runtime_error("Loading the tokenizer should have failed");
}

void test_cold_then_warm_tokenizer(const fs::path & cache) {
    std::vector<std::string> requests;
    const auto               download  = fake_download(requests);
    const auto               tokenizer = load_hugging_face_tokenizer(REPO_ID, cache, download);
    const auto               snapshot  = snapshot_path(cache);
    expect(
        tokenizer == snapshot / "tokenizer.json",
        "The tokenizer is outside the pinned snapshot"
    );
    expect(
        read_file(tokenizer) == TOKENIZER_JSON,
        "The downloaded tokenizer differs from the fixture"
    );
    expect(
        !fs::exists(snapshot / "config.json") && !fs::exists(snapshot / "model.safetensors"),
        "Loading the tokenizer downloaded the model"
    );
    expect_requests(requests, { REVISION_URL, TOKENIZER_URL });

    requests.clear();
    expect(
        load_hugging_face_tokenizer(REPO_ID, cache, download) == tokenizer,
        "The warm tokenizer path changed"
    );
    expect_requests(requests, {});

    const auto models = list_cached_models(cache);
    expect(
        models.size() == 1 && models.front().model_id == REPO_ID &&
            models.front().revisions.size() == 1 && models.front().revisions.front() == REVISION,
        "The tokenizer-only cache entry is missing from the model list"
    );
    expect(remove_cached_model(REPO_ID, cache), "Could not remove the tokenizer-only cache");
    expect(!fs::exists(tokenizer), "The tokenizer remains after removing the cached model");
}

void test_checkpoint_then_tokenizer(const fs::path & cache) {
    std::vector<std::string> requests;
    const auto               download   = fake_download(requests);
    const auto               checkpoint = load_hugging_face_checkpoint(REPO_ID, cache, download);
    const auto               weights    = checkpoint.snapshot_path / "model.safetensors";
    const auto               before     = read_file(weights);

    requests.clear();
    const auto tokenizer = load_hugging_face_tokenizer(REPO_ID, cache, download);
    expect_requests(requests, { TOKENIZER_URL });
    expect(
        tokenizer == checkpoint.snapshot_path / "tokenizer.json",
        "The tokenizer and model revisions differ"
    );
    expect(read_file(tokenizer) == TOKENIZER_JSON, "The cached tokenizer differs from the fixture");
    expect(read_file(weights) == before, "Loading the tokenizer changed the cached weights");
}

void test_tokenizer_then_checkpoint(const fs::path & cache) {
    std::vector<std::string> requests;
    const auto               download  = fake_download(requests);
    const auto               tokenizer = load_hugging_face_tokenizer(REPO_ID, cache, download);

    requests.clear();
    const auto checkpoint = load_hugging_face_checkpoint(REPO_ID, cache, download);
    expect_requests(requests, { CONFIG_URL, WEIGHTS_URL });
    expect(
        checkpoint.snapshot_path == tokenizer.parent_path(),
        "The model and tokenizer revisions differ"
    );
    expect(checkpoint.checkpoint->model_type() == "qwen2", "The cached model failed to load");
    expect(read_file(tokenizer) == TOKENIZER_JSON, "Loading the model changed the tokenizer");
}

void test_interrupted_tokenizer_download(const fs::path & cache) {
    std::vector<std::string> requests;
    const auto               download   = fake_download(requests);
    const auto               checkpoint = load_hugging_face_checkpoint(REPO_ID, cache, download);
    const auto               interrupted =
        [](std::string_view url, const fs::path & destination, std::optional<std::uint64_t>) {
            expect(
                url == TOKENIZER_URL,
                "The interrupted load requested a different tokenizer revision"
            );
            write_file(destination, R"({"model":)");
            throw std::runtime_error("Interrupted tokenizer download");
        };

    expect_load_failure(cache, interrupted, "Interrupted tokenizer download");
    expect(
        !fs::exists(checkpoint.snapshot_path / "tokenizer.json"),
        "A partial tokenizer file was published"
    );
    expect(
        fs::is_regular_file(checkpoint.snapshot_path / "model.safetensors"),
        "The cached model was removed"
    );

    requests.clear();
    const auto tokenizer = load_hugging_face_tokenizer(REPO_ID, cache, download);
    expect_requests(requests, { TOKENIZER_URL });
    expect(read_file(tokenizer) == TOKENIZER_JSON, "The retry reused a partial tokenizer");
}

void test_malformed_tokenizer_download(const fs::path & cache) {
    std::vector<std::string> requests;
    const auto               download  = fake_download(requests);
    const auto               malformed = [&download](
                               std::string_view             url,
                               const fs::path &             destination,
                               std::optional<std::uint64_t> max_bytes
                           ) {
        if (url == TOKENIZER_URL) {
            write_file(destination, R"({"error":"Tokenizer unavailable"})");
            return;
        }
        download(url, destination, max_bytes);
    };
    expect_load_failure(cache, malformed, "tokenizer.json");
    expect(!fs::exists(snapshot_path(cache)), "Malformed tokenizer JSON was published");
}

void test_cold_then_warm_chat_tokenizer_snapshot(const fs::path & cache) {
    std::vector<std::string> requests;
    const auto               download = fake_download(requests);
    const auto snapshot = load_hugging_face_chat_tokenizer_snapshot(REPO_ID, cache, download);
    expect_requests(requests, { REVISION_URL, TOKENIZER_URL, TOKENIZER_CONFIG_URL });
    expect(snapshot == snapshot_path(cache), "Chat assets are outside the pinned snapshot");
    expect(
        read_file(snapshot / "tokenizer.json") == TOKENIZER_JSON,
        "Chat tokenizer differs from the fixture"
    );
    expect(
        read_file(snapshot / "tokenizer_config.json") == TOKENIZER_CONFIG_JSON,
        "Chat tokenizer configuration differs from the fixture"
    );

    requests.clear();
    expect(
        load_hugging_face_chat_tokenizer_snapshot(REPO_ID, cache, download) == snapshot,
        "The warm chat tokenizer snapshot changed"
    );
    expect_requests(requests, {});
}

void test_pinned_chat_tokenizer(const fs::path & cache) {
    std::vector<std::string> requests;
    const auto               download   = fake_download(requests);
    const auto               checkpoint = load_hugging_face_checkpoint(REPO_ID, cache, download);
    const auto &             pinned     = checkpoint.snapshot_path;
    const auto model = duckinfer::model::checkpoint_cache::model_directory(cache, REPO_ID);

    // Another process changes main after the engine has loaded its weights.
    const std::string newer_revision(40, 'b');
    write_file(model / "main", newer_revision);
    requests.clear();
    const auto snapshot =
        load_hugging_face_chat_tokenizer_snapshot(REPO_ID, cache, download, pinned);
    expect_requests(requests, { TOKENIZER_URL, TOKENIZER_CONFIG_URL });
    expect(
        snapshot == pinned && read_file(model / "main") == newer_revision,
        "Loading pinned chat assets changed the active revision or the engine snapshot"
    );
    expect(
        read_file(pinned / "tokenizer.json") == TOKENIZER_JSON &&
            read_file(pinned / "tokenizer_config.json") == TOKENIZER_CONFIG_JSON,
        "Chat assets did not land in the loaded checkpoint revision"
    );

    requests.clear();
    const auto reject = [&](const fs::path & path) {
        try {
            static_cast<void>(
                load_hugging_face_chat_tokenizer_snapshot(REPO_ID, cache, download, path)
            );
        } catch (const std::invalid_argument &) {
            expect_requests(requests, {});
            return;
        }
        throw std::runtime_error("Accepted a mismatched chat snapshot");
    };
    const auto other = cache / "models--test-owner--other" / "snapshots" / REVISION;
    fs::create_directories(other);
    reject(other);
    const auto malformed = pinned.parent_path() / "not-a-revision";
    fs::create_directories(malformed);
    reject(malformed);
}

void test_chat_template_backfill(const fs::path & cache) {
    std::vector<std::string> requests;
    const auto               download  = fake_download(requests);
    const auto               tokenizer = load_hugging_face_tokenizer(REPO_ID, cache, download);
    const auto               snapshot  = tokenizer.parent_path();
    const auto               malformed =
        [](std::string_view url, const fs::path & destination, std::optional<std::uint64_t>) {
            expect(
                url == TOKENIZER_CONFIG_URL,
                "Chat configuration was requested from a different revision"
            );
            write_file(destination, R"({"chat_template":""})");
        };

    bool rejected = false;
    try {
        static_cast<void>(load_hugging_face_chat_tokenizer_snapshot(REPO_ID, cache, malformed));
    } catch (const std::runtime_error & error) {
        rejected =
            std::string_view(error.what()).find("nonempty chat_template") != std::string_view::npos;
    }
    expect(rejected, "An empty chat template was accepted");
    expect(
        !fs::exists(snapshot / "tokenizer_config.json"),
        "An invalid chat configuration was published"
    );

    requests.clear();
    expect(
        load_hugging_face_chat_tokenizer_snapshot(REPO_ID, cache, download) == snapshot,
        "Adding the chat template changed the pinned revision"
    );
    expect_requests(requests, { TOKENIZER_CONFIG_URL });
}

}  // namespace

int main() {
    try {
        const TemporaryDirectory directory;
        test_cold_then_warm_tokenizer(directory.path() / "cold");
        test_checkpoint_then_tokenizer(directory.path() / "legacy");
        test_tokenizer_then_checkpoint(directory.path() / "checkpoint");
        test_interrupted_tokenizer_download(directory.path() / "interrupted");
        test_malformed_tokenizer_download(directory.path() / "malformed");
        test_cold_then_warm_chat_tokenizer_snapshot(directory.path() / "cold-chat");
        test_pinned_chat_tokenizer(directory.path() / "pinned-chat");
        test_chat_template_backfill(directory.path() / "chat-backfill");
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
