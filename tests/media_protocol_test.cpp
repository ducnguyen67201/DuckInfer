#include "gateway/engine_worker.hpp"
#include "protocol/messages.hpp"
#include "transport/ipc_address.hpp"

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <future>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <zmq.hpp>

namespace {

using namespace duckinfer::protocol;
using duckinfer::EngineWorker;
using namespace std::chrono_literals;

constexpr auto JOB = "00112233445566778899aabbccddeeff";

void expect(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void reject(const auto & action) {
    try {
        action();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Invalid media IPC message accepted");
}

void test_media_commands() {
    const EngineRequestId id("media-1");
    const auto            submit = decode_request(encode(SubmitVideo{ id, "Sunset" }));
    expect(std::get<SubmitVideo>(submit).prompt == "Sunset", "Prompt changed");
    const auto status = decode_request(encode(GetVideoStatus{ id, JOB }));
    expect(std::get<GetVideoStatus>(status).job_id == JOB, "Status lost its job ID");
    const auto cancel = decode_request(encode(CancelVideo{ id, JOB }));
    expect(std::get<CancelVideo>(cancel).job_id == JOB, "Cancel lost its job ID");

    expect(!valid_job_id("123") && !valid_job_id(std::string(32, 'A')), "Invalid job ID accepted");
    expect(
        !valid_video_prompt("") && !valid_video_prompt(" \t\n") &&
            !valid_video_prompt(std::string("abc\0", 4)),
        "Invalid prompt accepted"
    );
    reject([&] {
        encode(CancelVideo{ id, "../job" });
    });
    reject([&] {
        encode(SubmitVideo{ id, "\xff" });
    });
    reject([&] {
        encode(SubmitVideo{ id, std::string(MAX_MESSAGE_BYTES / 2, '"') });
    });
    auto command      = nlohmann::json::parse(encode(SubmitVideo{ id, "Sunset" }));
    command["job_id"] = JOB;
    reject([&] {
        decode_request(command.dump());
    });
    command.erase("job_id");
    command["prompt"] = "  ";
    reject([&] {
        decode_request(command.dump());
    });
    command["type"] = "cancel_video";
    reject([&] {
        decode_request(command.dump());
    });
}

void test_media_replies() {
    const EngineRequestId id("media-2");
    for (const auto code :
         { MediaError::Busy, MediaError::Invalid, MediaError::Missing, MediaError::Unavailable }) {
        const auto reply = std::get<MediaFailure>(decode_reply(encode(MediaFailure{ id, code })));
        expect(reply.request_id == id && reply.error == code, "Media error changed");
    }
    const auto payload  = encode(VideoSnapshot{ id, JOB, "failed", 14, 12, "timeout" });
    const auto snapshot = std::get<VideoSnapshot>(decode_reply(payload));
    expect(
        snapshot.request_id == id && snapshot.job_id == JOB && snapshot.state == "failed" &&
            snapshot.completed_steps == 12 && snapshot.revision == 14 &&
            snapshot.error_code == "timeout",
        "Job snapshot changed"
    );
    reject([&] {
        decode_event(payload);
    });
    reject([&] {
        decode_generation_update(payload);
    });
    auto fields          = nlohmann::json::parse(payload);
    fields["error_code"] = "/private/output";
    reject([&] {
        decode_reply(fields.dump());
    });
    fields.erase("error_code");
    reject([&] {
        decode_reply(fields.dump());
    });
    fields["state"] = "unknown";
    reject([&] {
        decode_reply(fields.dump());
    });
    fields["state"]    = "running";
    fields["revision"] = -1;
    reject([&] {
        decode_reply(fields.dump());
    });
}

// Hold replies on a real ROUTER socket. No sleep or client polling determines message ordering.
class LoopbackEngine {
  public:
    LoopbackEngine() {
        socket_.set(zmq::sockopt::linger, 0);
        socket_.set(zmq::sockopt::rcvtimeo, 4000);
        socket_.set(zmq::sockopt::sndtimeo, 4000);
        socket_.bind(std::string(duckinfer::transport::AUTOMATIC_ENGINE_BIND_ADDRESS));
    }

    std::string endpoint() const { return socket_.get(zmq::sockopt::last_endpoint); }

    void receive(const EngineRequestId & expected) {
        zmq::message_t route;
        zmq::message_t payload;
        expect(
            socket_.recv(route).has_value() && route.more() && socket_.recv(payload).has_value() &&
                !payload.more(),
            "Missing IPC command"
        );
        route_             = route.to_string();
        const auto request = decode_request(payload.to_string_view());
        expect(
            std::visit(
                [&](const auto & command) {
                    return command.request_id == expected;
                },
                request
            ),
            "Unexpected or replayed command"
        );
    }

    void reply(const auto & response) {
        const auto payload = encode(response);
        expect(
            socket_.send(zmq::buffer(route_), zmq::send_flags::sndmore).has_value() &&
                socket_.send(zmq::buffer(payload)).has_value(),
            "Could not send worker reply"
        );
    }

  private:
    zmq::context_t context_;
    zmq::socket_t  socket_{ context_, zmq::socket_type::router };
    std::string    route_;
};

std::future<MediaReply> enqueue(EngineWorker & worker, MediaCommand command) {
    const auto promise = std::make_shared<std::promise<MediaReply>>();
    auto       result  = promise->get_future();
    expect(
        worker.enqueue_media(
            std::move(command),
            [promise](MediaReply reply) {
                promise->set_value(std::move(reply));
            }
        ),
        "Media command rejected"
    );
    return result;
}

MediaReply await(std::future<MediaReply> & result) {
    expect(result.wait_for(5s) == std::future_status::ready, "No callback for media command");
    return result.get();
}

void test_reserved_control_capacity() {
    LoopbackEngine engine;
    EngineWorker   worker(
        engine.endpoint(),
        [](Event) {
        },
        [](EngineRequestId, std::string) {
        }
    );
    const auto ignore = [](MediaReply) {
    };
    for (int index = 0; index < 8; ++index) {
        const EngineRequestId id("video-" + std::to_string(index));
        expect(worker.enqueue_media(SubmitVideo{ id, "Sunset" }, ignore), "Video slot missing");
        engine.receive(id);
    }
    expect(
        !worker.enqueue_media(SubmitVideo{ EngineRequestId("overflow"), "Sunset" }, ignore),
        "Outstanding submissions exceeded the bound"
    );
    expect(
        !worker.enqueue_media(GetVideoStatus{ EngineRequestId("video-1"), JOB }, ignore),
        "Duplicate command ID accepted"
    );

    const EngineRequestId ws("websocket");
    expect(worker.enqueue_request({ ws, "Hello" }), "Media used the WebSocket slot");
    engine.receive(ws);
    const auto ignore_chat = [](GenerationResult) {
    };
    for (std::size_t index = 0; index < MAX_ACTIVE_GENERATIONS; ++index) {
        const EngineRequestId id("chat-" + std::to_string(index));
        expect(worker.enqueue_generation({ id, { 0 }, 1 }, ignore_chat), "Media used a chat slot");
        engine.receive(id);
    }
    for (int index = 0; index < 64; ++index) {
        const EngineRequestId id("waiting-" + std::to_string(index));
        expect(worker.enqueue_generation({ id, { 0 }, 1 }, ignore_chat), "Missing chat queue slot");
    }

    const EngineRequestId status("status");
    const EngineRequestId cancel("cancel");
    auto                  first  = enqueue(worker, GetVideoStatus{ status, JOB });
    auto                  second = enqueue(worker, CancelVideo{ cancel, JOB });
    engine.receive(status);
    engine.receive(cancel);
    for (int index = 2; index < 8; ++index) {
        const EngineRequestId id("control-" + std::to_string(index));
        expect(worker.enqueue_media(GetVideoStatus{ id, JOB }, ignore), "Control slot missing");
    }
    expect(
        !worker.enqueue_media(CancelVideo{ EngineRequestId("control-overflow"), JOB }, ignore),
        "Outstanding control commands exceeded the bound"
    );
    engine.reply(MediaFailure{ EngineRequestId("unknown"), MediaError::Missing });
    engine.reply(VideoSnapshot{ cancel, JOB, "cancelling", 14, 12, std::nullopt });
    engine.reply(MediaFailure{ cancel, MediaError::Missing });
    engine.reply(VideoSnapshot{ status, std::string(32, 'f'), "running", 8, 6, std::nullopt });
    expect(std::get<VideoSnapshot>(await(second)).request_id == cancel, "Cancel reply misrouted");
    expect(
        std::get<MediaFailure>(await(first)).error == MediaError::Unavailable,
        "Wrong job snapshot reached the caller"
    );
}

void test_lost_submission_reply() {
    LoopbackEngine engine;
    EngineWorker   worker(
        engine.endpoint(),
        [](Event) {
        },
        [](EngineRequestId, std::string) {
        }
    );
    auto invalid = enqueue(worker, SubmitVideo{ EngineRequestId("invalid"), " " });
    expect(
        std::get<MediaFailure>(await(invalid)).error == MediaError::Invalid,
        "Invalid video request crossed the socket"
    );
    const EngineRequestId lost("lost");
    auto                  first = enqueue(worker, SubmitVideo{ lost, "Sunset" });
    engine.receive(lost);
    expect(
        std::get<MediaFailure>(await(first)).error == MediaError::Unavailable,
        "Lost reply should time out"
    );
    engine.reply(VideoSnapshot{ lost, JOB, "queued", 0, 0, std::nullopt });

    // The next frame must be the fresh submission. Never retry or auto-cancel the timed out job.
    const EngineRequestId fresh("fresh");
    auto                  second = enqueue(worker, SubmitVideo{ fresh, "Dawn" });
    engine.receive(fresh);
    engine.reply(MediaFailure{ fresh, MediaError::Busy });
    expect(
        std::get<MediaFailure>(await(second)).error == MediaError::Busy,
        "Late reply matched a new ID"
    );
}

}  // namespace

int main() {
    try {
        test_media_commands();
        test_media_replies();
        test_reserved_control_capacity();
        test_lost_submission_reply();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
