#ifndef DUCKINFER_TEST_MEDIA_JOB_FAKES_HPP
#define DUCKINFER_TEST_MEDIA_JOB_FAKES_HPP

#include "engine/media/video_executor.hpp"
#include "storage/filesystem.hpp"

#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace duckinfer::media::test {

using duckinfer::storage::StagingDirectory;

// A step stays in flight until the test explicitly delivers a completion.
class TestExecutor final : public VideoExecutor {
  public:
    VideoCost estimate(const VideoRequest & /*request*/) const override { return cost; }

    bool try_submit(VideoStep step) override {
        if (fail_dispatch) {
            throw std::runtime_error("Dispatch failed");
        }
        if (busy) {
            refused = step.key;
            return false;
        }
        steps.push_back(std::move(step));
        return true;
    }

    std::optional<VideoResult> try_take() noexcept override {
        if (results.empty()) {
            return std::nullopt;
        }
        auto result = std::move(results.front());
        results.pop_front();
        return result;
    }

    void request_stop(const AttemptKey & attempt) noexcept override {
        if (!steps.empty() && attempt == current().attempt) {
            ++stops;
        }
    }

    bool drain() noexcept override {
        ++drains;
        results.clear();
        return safe;
    }

    const StepKey & current() const { return steps.back().key; }

    void progress() { results.push_back(StepCompletion{ current(), Progress{} }); }

    VideoCost               cost{ 7, 3 };
    bool                    busy          = false;
    bool                    fail_dispatch = false;
    bool                    safe          = true;
    int                     stops         = 0;
    int                     drains        = 0;
    std::optional<StepKey>  refused;
    std::vector<VideoStep>  steps;
    std::deque<VideoResult> results;
};

// Files contain a sentinel only. Use the real staging guard to verify cleanup after late results.
class TestFiles final : public ArtifactStore {
  public:
    StagedOutput stage() const {
        auto output = std::make_unique<StagingDirectory>(root.path(), "pending-");
        std::ofstream(output->path() / "marker") << 'x';
        return output;
    }

    Artifact publish(StagingDirectory & staged) override {
        if (fail_publish) {
            throw std::runtime_error("Publication failed");
        }
        const auto id = "output-" + std::to_string(++published);
        if (const auto error = staged.publish(root.path() / id)) {
            throw std::system_error(error);
        }
        return { id, "video/mp4", 1 };
    }

    void discard(const std::string & id) noexcept override {
        try {
            std::error_code error;
            if (std::filesystem::remove_all(root.path() / id, error) > 0 && !error) {
                ++discarded;
            }
        } catch (const std::exception &) {
            // The cleanup assertion checks that exactly one successful discard was recorded.
            discarded = -1;
        }
    }

    StagingDirectory root{ std::filesystem::temp_directory_path(), "duckinfer-media-" };
    int              published    = 0;
    int              discarded    = 0;
    bool             fail_publish = false;
};

}  // namespace duckinfer::media::test

#endif  // DUCKINFER_TEST_MEDIA_JOB_FAKES_HPP
