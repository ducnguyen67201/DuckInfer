#include "engine/media/media_runtime.hpp"

#include "checkpoint_fixture.hpp"
#include "cli/kv_cache_log.hpp"
#include "engine/engine.hpp"
#include "engine/execution/model_runner.hpp"
#include "engine/media/device_memory_manager.hpp"
#include "engine/media/job_lifecycle.hpp"
#include "engine/media/job_store.hpp"
#include "engine/media/media_job_manager.hpp"
#include "engine/media/video_executor.hpp"
#include "gateway/chat_completions_handler.hpp"
#include "gateway/engine_worker.hpp"
#include "gateway/gateway_endpoint.hpp"
#include "gateway/media_handlers.hpp"
#include "gateway/model_router.hpp"
#include "model/checkpoint.hpp"
#include "protocol/messages.hpp"
#include "sampling/sampling_config.hpp"
#include "storage/filesystem.hpp"
#include "transport/ipc_address.hpp"

#include <atomic>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/address_v4.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/asio/post.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <boost/beast/http/parser.hpp>
#include <boost/beast/http/read.hpp>
#include <boost/beast/http/string_body.hpp>
#include <boost/beast/http/write.hpp>
#include <boost/system/system_error.hpp>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
#include <zmq.hpp>

namespace {

using namespace std::chrono_literals;
using namespace duckinfer::media;
using duckinfer::ChatCompletionsHandler;
using duckinfer::EngineWorker;
using duckinfer::GatewayEndpoint;
using duckinfer::storage::StagingDirectory;
using duckinfer::test::expect;
using duckinfer::test::Json;
namespace protocol = duckinfer::protocol;
namespace net      = boost::asio;
namespace beast    = boost::beast;
namespace http     = beast::http;

constexpr auto TIMEOUT      = 4s;
constexpr auto QUIET_PERIOD = 50ms;

// Freeze logical time while the clients read their streams. Resuming the clock sends
// no notification. The engine must wake on its own quiet-period deadline.
class TestClock {
  public:
    TimePoint now() {
        const std::lock_guard lock(mutex_);
        return frozen_.value_or(std::chrono::steady_clock::now()) - offset_;
    }

    void freeze() {
        const std::lock_guard lock(mutex_);
        frozen_ = std::chrono::steady_clock::now();
    }

    TimePoint resume() {
        const std::lock_guard lock(mutex_);
        if (!frozen_) {
            throw std::logic_error("Cannot resume a running clock");
        }
        const auto start = *frozen_ - offset_;
        offset_ += std::chrono::steady_clock::now() - *frozen_;
        frozen_.reset();
        return start;
    }

  private:
    std::mutex               mutex_;
    std::optional<TimePoint> frozen_;
    Duration                 offset_{};
};

// The test thread plays the worker. Only the engine thread grants steps and consumes results.
class Worker final : public VideoExecutor {
  public:
    explicit Worker(TestClock & clock) : clock_(clock) {}

    VideoCost estimate(const VideoRequest &) const override { return { 7, 3 }; }

    bool try_submit(VideoStep step) override {
        const std::lock_guard lock(mutex_);
        steps_.emplace_back(std::move(step), clock_.now());
        changed_.notify_one();
        return true;
    }

    std::optional<VideoResult> try_take() noexcept override {
        const std::lock_guard lock(mutex_);
        auto                  result = std::exchange(result_, std::nullopt);
        if (result) {
            changed_.notify_one();
        }
        return result;
    }

    void request_stop(const AttemptKey &) noexcept override { ++stops; }

    bool drain() noexcept override {
        ++drains;
        return true;
    }

    VideoStep await_step(std::size_t ordinal, TimePoint earliest = TimePoint::min()) {
        std::unique_lock lock(mutex_);
        expect(
            changed_.wait_for(
                lock,
                TIMEOUT,
                [&] {
                    return steps_.size() >= ordinal;
                }
            ),
            "Video did not progress without an HTTP poll"
        );
        const auto & [step, time] = steps_.at(ordinal - 1);
        expect(
            steps_.size() == ordinal && time >= earliest,
            "Video dispatched twice or before the quiet interval ended"
        );
        return step;
    }

    void complete(MediaRuntime & runtime, StepCompletion step) {
        std::unique_lock lock(mutex_);
        result_.emplace(std::move(step));
        lock.unlock();
        runtime.notify();
        lock.lock();
        expect(
            changed_.wait_for(
                lock,
                TIMEOUT,
                [&] {
                    return !result_;
                }
            ),
            "Engine failed to collect the signalled worker result"
        );
    }

    // Checked only after the engine thread returns.
    int stops  = 0;
    int drains = 0;

  private:
    TestClock &                                  clock_;
    std::mutex                                   mutex_;
    std::condition_variable                      changed_;
    std::vector<std::pair<VideoStep, TimePoint>> steps_;
    std::optional<VideoResult>                   result_;
};

class Files final : public ArtifactStore {
  public:
    Artifact publish(StagingDirectory &) override {
        throw std::logic_error("Late video output reached publication");
    }

    void discard(const std::string &) noexcept override {}
};

// A separate connection for every operation. Keep chat requests open across other POSTs.
class Post {
  public:
    Post(std::uint16_t port, const Json & body) {
        stream_.connect(net::ip::tcp::endpoint(net::ip::address_v4::loopback(), port));
        http::request<http::string_body> request{ http::verb::post, "/v1/chat/completions", 11 };
        request.set(http::field::host, "127.0.0.1");
        request.set(http::field::content_type, "application/json");
        request.body() = body.dump();
        request.prepare_payload();
        http::write(stream_, request);
    }

    std::string read(unsigned int expected) {
        beast::flat_buffer                       buffer;
        http::response_parser<http::string_body> parser;
        boost::system::error_code                error;
        stream_.expires_after(TIMEOUT);
        http::async_read(stream_, buffer, parser, [&](auto code, std::size_t) {
            error = code;
        });
        io_.run();
        if (error) {
            throw boost::system::system_error(error);
        }
        expect(parser.is_done(), "Incomplete HTTP response");
        auto response = parser.release();
        expect(response.result_int() == expected, "Unexpected HTTP status for " + response.body());
        return std::move(response.body());
    }

  private:
    net::io_context   io_;
    beast::tcp_stream stream_{ io_ };
};

void check_stream(std::string_view body) {
    const auto next_choice = [&] {
        const auto end = body.find("\n\n");
        expect(end != std::string_view::npos && body.starts_with("data: "), "Invalid chat SSE");
        const auto event = Json::parse(body.substr(6, end - 6));
        body.remove_prefix(end + 2);
        return event.at("choices").at(0);
    };
    expect(next_choice().at("delta").at("role") == "assistant", "Missing assistant role");
    expect(next_choice().at("delta").at("content") == "Hello", "Missing first CPU token");
    expect(next_choice().at("delta").at("content") == " Hello", "Missing second CPU token");
    expect(
        next_choice().at("finish_reason") == "length" && body == "data: [DONE]\n\n",
        "Out-of-order or repeated chat final event"
    );
}

// The fixed reply shares the same DEALER pipe as all five generations. Once Finished
// arrives, the engine has processed their requests even though video still owns the device.
struct ChatBarrier {
    std::promise<void> admitted;
    std::atomic_bool   output_started = false;
};

duckinfer::ServedRoute chat_route(
    ChatCompletionsHandler & chat,
    EngineWorker &           worker,
    net::io_context &        io,
    ChatBarrier &            barrier
) {
    return chat.bind(
        "test-chat",
        {},
        [&, count = std::size_t{ 0 }](
            std::vector<std::uint32_t>              tokens,
            std::uint32_t                           budget,
            duckinfer::SamplingConfig               sampling,
            ChatCompletionsHandler::StreamCallbacks callbacks
        ) mutable {
            const auto id     = protocol::EngineRequestId("chat-" + std::to_string(++count));
            const bool queued = worker.enqueue_generation(
                { id, std::move(tokens), budget, sampling, true },
                [&, finish = std::move(callbacks.finish)](protocol::GenerationResult result) {
                    barrier.output_started = true;
                    net::post(io, [finish, result = std::move(result)] {
                        finish(result);
                    });
                },
                [&, token = std::move(callbacks.token)](std::uint32_t value) {
                    barrier.output_started = true;
                    net::post(io, [token, value] {
                        token(value);
                    });
                },
                std::move(callbacks.cancelled)
            );
            if (queued && count == protocol::MAX_ACTIVE_GENERATIONS) {
                return worker.enqueue_request({ protocol::EngineRequestId("barrier"), "ready" });
            }
            return queued;
        }
    );
}

JobId exercise_endpoint(
    std::uint16_t  port,
    TestClock &    clock,
    Worker &       worker,
    MediaRuntime & runtime,
    ChatBarrier &  barrier
) {
    const auto video = [port](Json input, unsigned int status) {
        const Json request{ { "model", "test-video" },
                            { "task", "generate_video" },
                            { "input", std::move(input) } };
        return Json::parse(Post(port, request).read(status));
    };
    const auto submit = video({ { "text", "Toronto sunset" } }, 202);
    const auto id     = submit.at("job_id").get<std::string>();
    expect(
        submit == Json{ { "job_id", id },
                        { "state", "queued" },
                        { "revision", 0 },
                        { "completed_steps", 0 } },
        "Admission leaked private fields or ran before 202"
    );

    auto step = worker.await_step(1);
    expect(
        step.start && step.start->prompt == "Toronto sunset" && step.key.attempt.job == id,
        "Closing the submission connection lost the job"
    );
    const auto attempt = step.key.attempt;
    for (std::size_t i = 2; i <= 12; ++i) {
        worker.complete(runtime, { step.key, Progress{} });
        step = worker.await_step(i);
        expect(
            !step.start && step.key == StepKey{ attempt, i },
            "Wrong video step or repeated prompt"
        );
    }

    clock.freeze();
    std::deque<Post> chats;
    const Json       body = Json::parse(R"({
        "model":"test-chat","messages":[{"role":"user","content":"Hello"}],
        "max_tokens":2,"temperature":0,"stream":true
    })");
    for (std::size_t i = 0; i < protocol::MAX_ACTIVE_GENERATIONS; ++i) {
        chats.emplace_back(port, body);
    }
    expect(
        barrier.admitted.get_future().wait_for(TIMEOUT) == std::future_status::ready,
        "Gateway could not dispatch all chats while step 12 was running"
    );
    const auto queued = video({ { "text", "Second job" } }, 202);
    video({ { "text", "Queue full" } }, 429);
    const Json cancel_queued{ { "action", "cancel" }, { "job_id", queued.at("job_id") } };
    const auto cancelled = video(cancel_queued, 200);
    expect(
        cancelled.at("state") == "cancelled" && video(cancel_queued, 200) == cancelled,
        "Queued cancellation was unavailable or changed twice"
    );
    expect(!barrier.output_started, "Chat ran before the video step drained");

    worker.complete(runtime, { step.key, Progress{} });
    for (auto & chat : chats) {
        check_stream(chat.read(200));
    }
    // No status requests or further notifications until step 13 starts.
    const auto resume_at = clock.resume() + QUIET_PERIOD;
    step                 = worker.await_step(13, resume_at);
    expect(
        !step.start && step.key == StepKey{ attempt, 13 },
        "Paused video did not resume in place"
    );
    const Json status{ { "action", "status" }, { "job_id", id } };
    const auto running = video(status, 200);
    expect(
        running.at("state") == "running" && running.at("completed_steps") == 12,
        "Status lost progress across a pause"
    );
    video({ { "action", "status" }, { "job_id", std::string(32, '0') } }, 404);
    video({ { "action", "status" }, { "job_id", id }, { "text", "mixed operation" } }, 400);

    const auto cancelling = video({ { "action", "cancel" }, { "job_id", id } }, 200);
    expect(cancelling.at("state") == "cancelling", "Cancel released the worker before it stopped");
    auto late = std::make_unique<StagingDirectory>(std::filesystem::temp_directory_path(), "late-");
    const auto path = late->path();
    worker.complete(runtime, { step.key, std::move(late) });
    expect(
        video(status, 200).at("state") == "cancelled" && !std::filesystem::exists(path),
        "A cancelled job published or kept its staged output"
    );

    const auto last   = video({ { "text", "Stop on shutdown" } }, 202);
    const auto active = worker.await_step(14);
    expect(
        active.key.step == 1 && active.key.attempt.job == last.at("job_id").get<JobId>(),
        "Expected a fresh job after releasing the cancelled job"
    );
    return active.key.attempt.job;
}

void test_runtime(const std::filesystem::path & checkpoint) {
    duckinfer::test::write_file(checkpoint / "tokenizer.json", R"({
        "pre_tokenizer":{"type":"WhitespaceSplit"},
        "model":{"type":"WordLevel","vocab":{"Hello":0,"Stop":1,"[UNK]":2},"unk_token":"[UNK]"}
    })");
    duckinfer::test::write_file(checkpoint / "tokenizer_config.json", R"({
        "chat_template":"{% for message in messages %}{{ message.content }} {% endfor %}"
    })");
    const duckinfer::ModelRunner runner{ duckinfer::model::Checkpoint(checkpoint) };
    zmq::context_t               context;
    zmq::socket_t                server(context, zmq::socket_type::router);
    server.set(zmq::sockopt::linger, 0);
    server.bind(std::string(duckinfer::transport::AUTOMATIC_ENGINE_BIND_ADDRESS));
    TestClock           clock;
    Worker              worker(clock);
    Files               files;
    DeviceMemoryManager memory(10);
    JobStore            jobs({ 1, 4, 60s, 30s });
    MediaJobManager     manager(jobs, files, memory, worker, VideoPolicy::IdleOnly, QUIET_PERIOD);
    MediaRuntime        runtime(context, manager, [&] {
        return clock.now();
    });

    net::io_context io;
    ChatBarrier     barrier;
    EngineWorker    client(
        server.get(zmq::sockopt::last_endpoint),
        [&](const protocol::Event & event) {
            if (std::holds_alternative<protocol::Finished>(event)) {
                barrier.admitted.set_value();
            }
        },
        [](const auto &, const auto &) {
        }
    );
    ChatCompletionsHandler       chat(checkpoint);
    const duckinfer::ModelRouter router({ chat_route(chat, client, io, barrier),
                                          duckinfer::VideoHandler::bind("test-video", client, io) }
    );
    GatewayEndpoint              gateway(
        io,
        0,
        [](auto, auto) {
        },
        [](auto) {
        },
        [&](std::string_view            body,
            GatewayEndpoint::HttpReply  reply,
            GatewayEndpoint::HttpStream stream) {
            router.reply(body, std::move(reply), std::move(stream));
        }
    );
    gateway.start();
    const auto        port   = gateway.port();
    auto              engine = std::async(std::launch::async, [&] {
        duckinfer::EngineEndpoint::serve_socket(
            server,
            "barrier",
            &runner,
            false,
            duckinfer::KVCacheLogging::Off,
            2,
            &runtime
        );
    });
    std::future<void> gateway_loop;
    JobId             last;
    try {
        gateway_loop = std::async(std::launch::async, [&] {
            io.run();
        });
        last         = exercise_endpoint(port, clock, worker, runtime, barrier);
    } catch (...) {
        io.stop();
        runtime.request_shutdown();
        throw;
    }
    io.stop();
    runtime.request_shutdown();
    gateway_loop.get();
    engine.get();
    expect(
        worker.drains == 1 && worker.stops == 2 && memory.charged_bytes() == 0 &&
            std::get<JobRecord>(manager.status(last, clock.now())).state == JobState::Cancelled,
        "Orderly shutdown did not drain the active job and release its leases"
    );
}

// Queue the chat first on one pipe. Its first turn must wait for the active video.
// A lost stop acknowledgement must then fail that chat and any later arrivals.
void test_lost_stop(const std::filesystem::path & checkpoint) {
    const duckinfer::ModelRunner runner{ duckinfer::model::Checkpoint(checkpoint) };
    zmq::context_t               context;
    zmq::socket_t                server(context, zmq::socket_type::router);
    zmq::socket_t                client(context, zmq::socket_type::dealer);
    server.bind("inproc://video-stop");
    client.connect("inproc://video-stop");
    client.set(zmq::sockopt::linger, 0);
    client.set(zmq::sockopt::rcvtimeo, 4000);

    TestClock           clock;
    Worker              worker(clock);
    Files               files;
    DeviceMemoryManager memory(10);
    JobStore            jobs({ 1, 4, 60s, 30s });
    MediaJobManager     manager(jobs, files, memory, worker, VideoPolicy::IdleOnly, 0s, 5s);
    std::atomic_bool    expired = false;
    const auto          now     = [&] {
        return TimePoint{} + (expired.load() ? 5s : 0s);
    };
    MediaRuntime runtime(context, manager, now);
    const auto   id = std::get<JobRecord>(manager.submit({ "Stopped worker" }, now())).id;
    expect(
        manager.advance(now(), ChatDemand::Quiet).chat_gate == ChatGate::Wait,
        "Video did not start"
    );

    const auto send = [&](const auto & command) {
        const auto payload = protocol::encode(command);
        expect(client.send(zmq::buffer(payload)).has_value(), "Could not enqueue test command");
    };
    const auto read = [&] {
        zmq::message_t reply;
        expect(client.recv(reply).has_value(), "Missing response after unsafe stop");
        return protocol::decode_reply(reply.to_string_view());
    };
    const protocol::EngineRequestId waiting("waiting"), later("later");
    send(protocol::Generate{ waiting, { 0 }, 1 });
    send(protocol::CancelVideo{ protocol::EngineRequestId("stop"), id });
    auto engine = std::async(std::launch::async, [&] {
        duckinfer::EngineEndpoint::serve_socket(
            server,
            "",
            &runner,
            false,
            duckinfer::KVCacheLogging::Off,
            0,
            &runtime
        );
    });
    try {
        expect(
            std::get<protocol::VideoSnapshot>(read()).state == "cancelling",
            "Premature chat or cancellation"
        );
        expired.store(true);
        runtime.notify();
        expect(
            std::get<protocol::GenerationFailure>(read()).request_id == waiting,
            "Pending chat never failed"
        );
        send(protocol::Generate{ later, { 0 }, 1 });
        expect(
            std::get<protocol::GenerationFailure>(read()).request_id == later,
            "Reused an unsafe device"
        );
        send(protocol::GetVideoStatus{ protocol::EngineRequestId("status"), id });
        const auto failed = std::get<protocol::VideoSnapshot>(read());
        expect(
            failed.state == "failed" && failed.error_code == "unsafe_drain",
            "Lost the failure reason"
        );
    } catch (...) {
        runtime.request_shutdown();
        throw;
    }
    runtime.request_shutdown();
    engine.get();
    expect(
        worker.drains == 1 && memory.quarantined_bytes() == 10,
        "Shutdown recycled unsafe leases"
    );
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        expect(argc == 2, "Expected a local chat checkpoint fixture");
        test_runtime(argv[1]);
        test_lost_stop(argv[1]);
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
