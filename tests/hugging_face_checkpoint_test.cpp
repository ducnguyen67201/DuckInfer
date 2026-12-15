#include "model/hugging_face_checkpoint.hpp"

#include "checkpoint_fixture.hpp"
#include "model/checkpoint.hpp"
#include "model/checkpoint_cache.hpp"
#include "model/family_config.hpp"
#include "model/qwen2/qwen2_config.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;
using duckinfer::model::CheckpointConfigCheck;
using duckinfer::model::CheckpointDownload;
using duckinfer::model::CheckpointSnapshot;
using duckinfer::model::FamilyConfig;
using duckinfer::model::load_hugging_face_checkpoint;
using duckinfer::model::remove_cached_model;
using duckinfer::model::qwen2::Qwen2Config;
using duckinfer::test::expect;
using duckinfer::test::Json;
using duckinfer::test::qwen2_config;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;
using duckinfer::test::write_qwen2_weights;

constexpr std::string_view REPO_ID   = "test-owner/tiny-qwen";
constexpr std::string_view MODEL_KEY = "models--test-owner--tiny-qwen";
constexpr std::string_view REVISION  = "0123456789abcdef0123456789abcdef01234567";
constexpr std::string_view REVISION_URL =
    "https://huggingface.co/api/models/test-owner/tiny-qwen/revision/main";
constexpr std::string_view CONFIG_URL =
    "https://huggingface.co/test-owner/tiny-qwen/resolve/0123456789abcdef0123456789abcdef01234567/"
    "config.json";
constexpr std::string_view WEIGHTS_URL =
    "https://huggingface.co/test-owner/tiny-qwen/resolve/0123456789abcdef0123456789abcdef01234567/"
    "model.safetensors";

enum class Response : std::uint8_t {
    Checkpoint,
    UnsupportedModel,
    InterruptedWeights
};

class FakeHub {
  public:
    explicit FakeHub(Response response = Response::Checkpoint) : response_(response) {}

    const std::vector<std::string> & requests() const { return requests_; }

    CheckpointDownload download() {
        return
            [this](std::string_view url, const fs::path & destination, std::optional<std::uint64_t>) {
                requests_.emplace_back(url);
                if (url == REVISION_URL) {
                    Json revision;
                    revision["sha"] = REVISION;
                    write_file(destination, revision.dump());
                } else if (url == CONFIG_URL) {
                    auto config = qwen2_config();
                    if (response_ == Response::UnsupportedModel) {
                        config["model_type"] = "unknown";
                    }
                    write_file(destination, config.dump());
                } else if (url == WEIGHTS_URL) {
                    if (response_ == Response::InterruptedWeights) {
                        write_file(destination, "partial");
                        throw std::runtime_error("Interrupted fixture download");
                    }
                    write_qwen2_weights(destination);
                } else {
                    throw std::runtime_error("Unexpected Hub request " + std::string(url));
                }
            };
    }

  private:
    Response                 response_;
    std::vector<std::string> requests_;
};

void expect_requests(const FakeHub & hub, std::initializer_list<std::string_view> expected) {
    expect(std::ranges::equal(hub.requests(), expected), "Unexpected Hub download sequence");
}

void expect_checkpoint(const CheckpointSnapshot & snapshot) {
    const auto & checkpoint = snapshot.checkpoint;
    expect(
        checkpoint && checkpoint->model_type() == "qwen2" &&
            std::get<Qwen2Config>(checkpoint->family_config()).vocab_size == 3 &&
            checkpoint->tensors().size() == 14,
        "The cached checkpoint differs from the fixture"
    );
}

void expect_load_failure(
    const fs::path &              cache,
    FakeHub &                     hub,
    std::string_view              diagnostic,
    const CheckpointConfigCheck & check = {}
) {
    try {
        static_cast<void>(load_hugging_face_checkpoint(REPO_ID, cache, hub.download(), check));
    } catch (const std::exception & error) {
        expect(
            std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
            "Unexpected diagnostic: " + std::string(error.what())
        );
        return;
    }
    throw std::runtime_error("Checkpoint load succeeded unexpectedly");
}

void test_cold_then_warm_cache(const fs::path & cache) {
    FakeHub    hub;
    const auto cold = load_hugging_face_checkpoint(REPO_ID, cache, hub.download());
    expect_checkpoint(cold);
    expect_requests(hub, { REVISION_URL, CONFIG_URL, WEIGHTS_URL });

    const auto directory = cache / MODEL_KEY;
    const auto snapshot  = directory / "snapshots" / REVISION;
    expect(cold.snapshot_path == snapshot, "The cold load returned the wrong snapshot path");
    expect(
        fs::is_regular_file(snapshot / "config.json") &&
            fs::is_regular_file(snapshot / "model.safetensors"),
        "The checkpoint was not published under the resolved revision"
    );
    std::ifstream reference(directory / "main");
    std::string   revision;
    expect(
        std::getline(reference, revision) && revision == REVISION,
        "The cached main reference has the wrong revision"
    );

    FakeHub    offline;
    const auto warm = load_hugging_face_checkpoint(REPO_ID, cache, offline.download());
    expect_checkpoint(warm);
    expect(warm.snapshot_path == snapshot, "The warm load returned the wrong snapshot path");
    expect_requests(offline, {});
}

void test_sampling_preset_from_pinned_revision(const fs::path & cache) {
    FakeHub     hub;
    const auto  original          = load_hugging_face_checkpoint(REPO_ID, cache, hub.download());
    const auto  preset_path       = original.snapshot_path / "generation_config.json";
    std::size_t optional_requests = 0;
    const duckinfer::model::OptionalCheckpointDownload download_preset =
        [&](std::string_view url, const fs::path & destination, std::uint64_t) {
            ++optional_requests;
            const std::string expected =
                std::string(CONFIG_URL).substr(0, CONFIG_URL.rfind('/') + 1) +
                "generation_config.json";
            expect(
                url == expected,
                "Generation defaults must come from the already pinned revision"
            );
            write_file(
                destination,
                R"({"do_sample":true,"temperature":0.7,"top_k":20,"repetition_penalty":1.1})"
            );
            return duckinfer::model::OptionalDownloadStatus::Downloaded;
        };
    const auto with_preset =
        load_hugging_face_checkpoint(REPO_ID, cache, hub.download(), {}, download_preset);
    const auto & defaults = with_preset.checkpoint->generation_defaults();
    expect(
        defaults.temperature == 0.7 && defaults.top_k == 20 && defaults.repetition_penalty == 1.1,
        "Checkpoint sampling defaults differ from the pinned file"
    );
    expect(fs::is_regular_file(preset_path), "The optional preset was not cached");
    const auto warm =
        load_hugging_face_checkpoint(REPO_ID, cache, hub.download(), {}, download_preset);
    expect(
        warm.checkpoint->generation_defaults() == defaults && optional_requests == 1,
        "Warm generation should reuse a cached preset"
    );
}

void test_download_after_removal(const fs::path & cache) {
    FakeHub initial;
    expect_checkpoint(load_hugging_face_checkpoint(REPO_ID, cache, initial.download()));

    struct RemovalUpdate {
        std::size_t removed;
        std::size_t total;
    };

    std::vector<RemovalUpdate> progress;
    expect(
        remove_cached_model(
            REPO_ID,
            cache,
            [&progress](std::size_t removed, std::size_t total) {
                progress.push_back({ removed, total });
            }
        ),
        "Could not remove the downloaded checkpoint"
    );
    constexpr std::size_t ENTRY_COUNT = 6;
    expect(
        progress.size() == ENTRY_COUNT + 1,
        "Expected removal progress for each file and directory"
    );
    for (std::size_t removed = 0; removed < progress.size(); ++removed) {
        expect(
            progress[removed].removed == removed && progress[removed].total == ENTRY_COUNT,
            "Unexpected removal progress"
        );
    }
    expect(!fs::exists(cache / MODEL_KEY), "Removing the checkpoint left its cache entry behind");

    FakeHub    renewed;
    const auto checkpoint = load_hugging_face_checkpoint(REPO_ID, cache, renewed.download());
    expect_checkpoint(checkpoint);
    expect_requests(renewed, { REVISION_URL, CONFIG_URL, WEIGHTS_URL });
    expect(
        checkpoint.snapshot_path == cache / MODEL_KEY / "snapshots" / REVISION,
        "The renewed checkpoint is outside the expected cache entry"
    );
}

void test_unsupported_config(const fs::path & cache) {
    FakeHub hub(Response::UnsupportedModel);
    expect_load_failure(cache, hub, "Unsupported model_type 'unknown'");
    expect_requests(hub, { REVISION_URL, CONFIG_URL });
}

void test_backend_config_check_precedes_weights(const fs::path & cache) {
    constexpr std::string_view  DIAGNOSTIC = "Fixture backend does not support this context length";
    const CheckpointConfigCheck check      = [DIAGNOSTIC](const FamilyConfig & config) {
        if (std::get<Qwen2Config>(config).max_position_embeddings == 8) {
            throw std::runtime_error(std::string(DIAGNOSTIC));
        }
    };

    FakeHub cold;
    expect_load_failure(cache, cold, DIAGNOSTIC, check);
    expect_requests(cold, { REVISION_URL, CONFIG_URL });
    expect(!fs::exists(cache / MODEL_KEY / "main"), "Backend rejection published a new revision");

    FakeHub    initial;
    const auto snapshot = load_hugging_face_checkpoint(REPO_ID, cache, initial.download());
    expect_checkpoint(snapshot);
    write_file(snapshot.snapshot_path / "model.safetensors", "invalid SafeTensors data");

    FakeHub warm;
    expect_load_failure(cache, warm, DIAGNOSTIC, check);
    expect_requests(warm, {});
}

void test_interrupted_download(const fs::path & cache) {
    FakeHub hub(Response::InterruptedWeights);
    expect_load_failure(cache, hub, "Interrupted fixture download");
    expect_requests(hub, { REVISION_URL, CONFIG_URL, WEIGHTS_URL });
    const auto directory = cache / MODEL_KEY;
    expect(
        !fs::exists(directory / "main") && !fs::exists(directory / "snapshots" / REVISION),
        "Interrupted download published a partial checkpoint"
    );

    FakeHub retry;
    expect_checkpoint(load_hugging_face_checkpoint(REPO_ID, cache, retry.download()));
    expect_requests(retry, { REVISION_URL, CONFIG_URL, WEIGHTS_URL });
}

void test_first_published_revision_wins(const fs::path & cache) {
    constexpr std::string_view DELAYED_REVISION = "fedcba9876543210fedcba9876543210fedcba98";
    const auto delayed_url = "https://huggingface.co/" + std::string(REPO_ID) + "/resolve/" +
                             std::string(DELAYED_REVISION) + '/';
    FakeHub                  first_publisher;
    const CheckpointDownload delayed_download =
        [&](std::string_view url, const fs::path & destination, std::optional<std::uint64_t>) {
            if (url == REVISION_URL) {
                Json revision;
                revision["sha"] = DELAYED_REVISION;
                write_file(destination, revision.dump());
            } else if (url == delayed_url + "config.json") {
                auto config                       = qwen2_config();
                config["max_position_embeddings"] = 16;
                write_file(destination, config.dump());
            } else if (url == delayed_url + "model.safetensors") {
                // Complete the competing load before this download can publish.
                expect_checkpoint(
                    load_hugging_face_checkpoint(REPO_ID, cache, first_publisher.download())
                );
                write_qwen2_weights(destination);
            } else {
                throw std::runtime_error("Unexpected Hub request " + std::string(url));
            }
        };

    std::vector<std::size_t> checked_context_lengths;
    const auto               checkpoint = load_hugging_face_checkpoint(
        REPO_ID,
        cache,
        delayed_download,
        [&](const FamilyConfig & config) {
            checked_context_lengths.push_back(std::get<Qwen2Config>(config).max_position_embeddings
            );
        }
    );
    expect_checkpoint(checkpoint);
    expect(
        std::get<Qwen2Config>(checkpoint.checkpoint->family_config()).max_position_embeddings == 8,
        "The delayed load did not return the published checkpoint"
    );
    expect(
        checked_context_lengths == std::vector<std::size_t>{ 16, 8 },
        "The check did not run for both the staged and winning config"
    );
    expect_requests(first_publisher, { REVISION_URL, CONFIG_URL, WEIGHTS_URL });

    const auto directory = cache / MODEL_KEY;
    expect(
        checkpoint.snapshot_path == directory / "snapshots" / REVISION,
        "The delayed load returned the wrong snapshot path"
    );
    std::ifstream reference(directory / "main");
    std::string   revision;
    expect(
        std::getline(reference, revision) && revision == REVISION,
        "The delayed load replaced the cached revision"
    );
    expect(
        !fs::exists(directory / "snapshots" / DELAYED_REVISION),
        "The delayed revision was published"
    );
}

}  // namespace

int main() {
    try {
        const TemporaryDirectory directory;
        test_cold_then_warm_cache(directory.path() / "warm");
        test_sampling_preset_from_pinned_revision(directory.path() / "sampling-preset");
        test_download_after_removal(directory.path() / "removed");
        test_unsupported_config(directory.path() / "unsupported");
        test_backend_config_check_precedes_weights(directory.path() / "backend-check");
        test_interrupted_download(directory.path() / "interrupted");
        test_first_published_revision_wins(directory.path() / "race");
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
