#include "engine_worker.hpp"
#include "gateway_endpoint.hpp"
#include "generation_request.hpp"
#include "media_handlers.hpp"
#include "model/generation_task.hpp"
#include "model_router.hpp"
#include "protocol/messages.hpp"
#include "transport/http_message.hpp"

#include <atomic>
#include <boost/asio/io_context.hpp>
#include <boost/asio/post.hpp>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <string>
#include <utility>
#include <variant>

namespace duckinfer {
namespace {

protocol::EngineRequestId next_command_id() {
    // Route copies share a command ID space distinct from chat and WebSocket requests.
    static std::atomic<std::uint64_t> next{ 1 };
    return protocol::EngineRequestId{
        "media-" + std::to_string(next.fetch_add(1, std::memory_order_relaxed))
    };
}

std::optional<protocol::MediaCommand> video_command(const nlohmann::json & input) {
    const auto text = input.find("text");
    if (input.size() == 1 && text != input.end() && text->is_string()) {
        const auto & prompt = text->get_ref<const std::string &>();
        if (protocol::valid_video_prompt(prompt)) {
            return protocol::SubmitVideo{ next_command_id(), prompt };
        }
        return std::nullopt;
    }

    const auto action = input.find("action");
    const auto id     = input.find("job_id");
    if (input.size() != 2 || action == input.end() || id == input.end() || !id->is_string()) {
        return std::nullopt;
    }
    const auto & job_id = id->get_ref<const std::string &>();
    if (!protocol::valid_job_id(job_id)) {
        return std::nullopt;
    }
    if (*action == "status") {
        return protocol::GetVideoStatus{ next_command_id(), job_id };
    }
    if (*action == "content") {
        return protocol::AcquireVideoRead{ next_command_id(), job_id };
    }
    if (*action == "cancel") {
        return protocol::CancelVideo{ next_command_id(), job_id };
    }
    return std::nullopt;
}

HttpResponse video_error(protocol::MediaError error) {
    switch (error) {
        case protocol::MediaError::Invalid:
            return http_error_response(HttpStatus::BadRequest, "Invalid video request");
        case protocol::MediaError::Missing:
            return http_error_response(HttpStatus::NotFound, "Video job not found");
        case protocol::MediaError::NotReady:
            return http_error_response(HttpStatus::Conflict, "Video job has no completed output");
        case protocol::MediaError::Busy:
            return http_error_response(HttpStatus::TooManyRequests, "Video capacity is full");
        case protocol::MediaError::Unavailable:
            return http_error_response(
                HttpStatus::ServiceUnavailable,
                "The video service is unavailable"
            );
    }
    return http_error_response(HttpStatus::InternalServerError, "Unknown video error");
}

HttpResponse video_response(const protocol::MediaReply & reply, HttpStatus success) {
    if (const auto * failure = std::get_if<protocol::MediaFailure>(&reply)) {
        return video_error(failure->error);
    }
    if (!std::holds_alternative<protocol::VideoSnapshot>(reply)) {
        return video_error(protocol::MediaError::Unavailable);
    }
    const auto &   job = std::get<protocol::VideoSnapshot>(reply);
    nlohmann::json body{
        { "job_id", job.job_id },
        { "state", job.state },
        { "revision", job.revision },
        { "completed_steps", job.completed_steps },
    };
    if (job.error_code) {
        body["error_code"] = *job.error_code;
    }
    return { success, body.dump() };
}

}  // namespace

// Readers can outlive their HTTP sessions. Only a live route may send a release.
class VideoReadLease {
  public:
    VideoReadLease(std::weak_ptr<VideoHandler::Enqueue> channel, std::string id) :
        channel_(std::move(channel)),
        id_(std::move(id)) {}

    VideoReadLease(const VideoReadLease &)             = delete;
    VideoReadLease & operator=(const VideoReadLease &) = delete;

    ~VideoReadLease() {
        try {
            if (const auto send = channel_.lock()) {
                (*send)(
                    protocol::ReleaseVideoRead{ next_command_id(), std::move(id_) },
                    [](protocol::MediaReply) {
                    }
                );
            }
        } catch (const std::exception &) {
            // The engine also reclaims lost grants on a deadline.
        }
    }

  private:
    std::weak_ptr<VideoHandler::Enqueue> channel_;
    std::string                          id_;
};

namespace {

// Engine callbacks run on the worker. Only the gateway thread may touch the HTTP session.
VideoHandler::Deliver
on_gateway_thread(boost::asio::io_context & io, VideoHandler::Deliver deliver) {
    return [&io, deliver = std::move(deliver)](protocol::MediaReply reply) mutable {
        boost::asio::post(io, [deliver = std::move(deliver), reply = std::move(reply)]() mutable {
            deliver(std::move(reply));
        });
    };
}

void request_download(
    const std::shared_ptr<VideoHandler::Enqueue> & channel,
    boost::asio::io_context &                      io,
    const std::filesystem::path &                  root,
    protocol::AcquireVideoRead                     request,
    const GatewayEndpoint::HttpReply &             respond,
    GatewayEndpoint::HttpStream                    stream
) {
    if (root.empty() || !stream.download) {
        respond(video_error(protocol::MediaError::Unavailable));
        return;
    }
    // Start before IPC and allow time for the last write and release before grant expiry.
    const auto deadline = std::chrono::steady_clock::now() + protocol::VIDEO_READ_LIFETIME -
                          std::chrono::seconds{ 30 };
    if (stream.watch_disconnect) {
        stream.watch_disconnect({});
    }
    auto deliver = [weak = std::weak_ptr(channel),
                    root,
                    respond,
                    deadline,
                    stream = std::move(stream)](protocol::MediaReply reply) {
        auto * grant = std::get_if<protocol::VideoReadGrant>(&reply);
        if (grant == nullptr) {
            const auto * failure = std::get_if<protocol::MediaFailure>(&reply);
            respond(
                video_error(failure != nullptr ? failure->error : protocol::MediaError::Unavailable)
            );
            return;
        }
        auto lease = std::make_shared<VideoReadLease>(weak, std::move(grant->lease_id));
        if (stream.cancelled && stream.cancelled->load()) {
            return;
        }
        stream.download(
            { root, std::move(grant->artifact_id), grant->bytes, deadline, std::move(lease) }
        );
    };
    if (!(*channel)(std::move(request), on_gateway_thread(io, std::move(deliver)))) {
        respond(video_error(protocol::MediaError::Unavailable));
    }
}

}  // namespace

ServedRoute VideoHandler::bind(
    std::string               public_id,
    EngineWorker &            worker,
    boost::asio::io_context & io,
    std::filesystem::path     session_root
) {
    return bind(
        std::move(public_id),
        [&worker](protocol::MediaCommand command, Deliver deliver) {
            return worker.enqueue_media(std::move(command), std::move(deliver));
        },
        io,
        std::move(session_root)
    );
}

ServedRoute VideoHandler::bind(
    std::string               public_id,
    Enqueue                   enqueue,
    boost::asio::io_context & io,
    std::filesystem::path     session_root
) {
    ServedRoute route{ std::move(public_id), model::GenerationTask::GenerateVideo, {} };
    if (!enqueue) {
        return route;
    }
    route.dispatch = [channel = std::make_shared<Enqueue>(std::move(enqueue)),
                      root    = std::move(session_root),
                      &io](
                         const GenerationRequest &   request,
                         GatewayEndpoint::HttpReply  respond,
                         GatewayEndpoint::HttpStream stream
                     ) {
        if (request.stream || !request.options.empty()) {
            respond(http_error_response(
                HttpStatus::BadRequest,
                "Video jobs do not support streaming or options"
            ));
            return;
        }
        auto command = video_command(request.input);
        if (!command) {
            respond(http_error_response(
                HttpStatus::BadRequest,
                "Provide text or a status, cancel or content action with a job_id"
            ));
            return;
        }
        if (auto * read = std::get_if<protocol::AcquireVideoRead>(&*command)) {
            request_download(channel, io, root, std::move(*read), respond, std::move(stream));
            return;
        }
        const auto success = std::holds_alternative<protocol::SubmitVideo>(*command) ?
                                 HttpStatus::Accepted :
                                 HttpStatus::Ok;
        auto       deliver = [respond, success](protocol::MediaReply reply) {
            respond(video_response(reply, success));
        };
        if (!(*channel)(std::move(*command), on_gateway_thread(io, std::move(deliver)))) {
            respond(video_error(protocol::MediaError::Unavailable));
        }
    };
    return route;
}

}  // namespace duckinfer
