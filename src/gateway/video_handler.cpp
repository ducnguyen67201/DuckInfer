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
#include <cstdint>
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
        case protocol::MediaError::Busy:
            return http_error_response(HttpStatus::TooManyRequests, "The video job queue is full");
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

ServedRoute
VideoHandler::bind(std::string public_id, EngineWorker & worker, boost::asio::io_context & io) {
    return bind(
        std::move(public_id),
        [&worker](protocol::MediaCommand command, Deliver deliver) {
            return worker.enqueue_media(std::move(command), std::move(deliver));
        },
        io
    );
}

ServedRoute
VideoHandler::bind(std::string public_id, Enqueue enqueue, boost::asio::io_context & io) {
    ServedRoute route{ std::move(public_id), model::GenerationTask::GenerateVideo, {} };
    if (!enqueue) {
        return route;
    }
    route.dispatch =
        [enqueue = std::move(enqueue),
         &io](const GenerationRequest & request, GatewayEndpoint::HttpReply respond, const GatewayEndpoint::HttpStream &) {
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
                    "Provide text or a status or cancel action with a job_id"
                ));
                return;
            }
            const auto success = std::holds_alternative<protocol::SubmitVideo>(*command) ?
                                     HttpStatus::Accepted :
                                     HttpStatus::Ok;
            auto       deliver = [&io, respond, success](protocol::MediaReply reply) mutable {
                boost::asio::post(
                    io,
                    [respond = std::move(respond), reply = std::move(reply), success] {
                        respond(video_response(reply, success));
                    }
                );
            };
            if (!enqueue(std::move(*command), std::move(deliver))) {
                respond(video_error(protocol::MediaError::Unavailable));
            }
        };
    return route;
}

}  // namespace duckinfer
