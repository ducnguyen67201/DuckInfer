#ifndef DUCKINFER_ENGINE_MEDIA_H3_VIDEO_EXECUTOR_HPP
#define DUCKINFER_ENGINE_MEDIA_H3_VIDEO_EXECUTOR_HPP

#include "engine/media/video_executor.hpp"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>

namespace duckinfer::media {

// One engine grants steps to one worker. Only the worker creates, calls and releases Advance.
class H3VideoExecutor final : public VideoExecutor {
  public:
    // Capture any needed prompt data by value. Each call advances one bounded unit of work.
    using Advance = std::function<std::optional<StagedOutput>(std::stop_token)>;
    using Start   = std::function<Advance(const VideoRequest &)>;

    H3VideoExecutor(VideoCost cost, Start start, std::function<void()> notify);
    ~H3VideoExecutor() override;
    H3VideoExecutor(const H3VideoExecutor &)             = delete;
    H3VideoExecutor & operator=(const H3VideoExecutor &) = delete;

    VideoCost estimate(const VideoRequest &) const override { return cost_; }

    bool                       try_submit(VideoStep step) override;
    std::optional<VideoResult> try_take() noexcept override;
    void                       request_stop(const AttemptKey & attempt) noexcept override;
    bool                       drain() noexcept override;

  private:
    struct Attempt {
        AttemptKey               key;
        std::stop_source         stop;
        // Only a completed progress step allows another grant.
        std::optional<StepIndex> resume_after;
        bool                     cancelling = false;
    };

    void           run();
    StepCompletion execute(VideoStep step, Advance & advance, std::stop_token stop) noexcept;

    VideoCost                  cost_;
    Start                      start_;
    std::function<void()>      notify_;
    std::mutex                 mutex_;
    std::condition_variable    ready_;
    std::optional<Attempt>     active_;
    std::optional<VideoStep>   pending_;
    std::optional<VideoResult> result_;
    std::uint64_t              last_attempt_ = 0;
    bool                       closed_       = false;
    std::thread                worker_;
};

}  // namespace duckinfer::media

#endif  // DUCKINFER_ENGINE_MEDIA_H3_VIDEO_EXECUTOR_HPP
