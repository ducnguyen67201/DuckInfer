#include "checkpoint_fixture.hpp"
#include "gateway/media_handlers.hpp"
#include "gateway/model_router.hpp"
#include "protocol/messages.hpp"
#include "transport/http_message.hpp"

#include <boost/asio/io_context.hpp>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace {

using duckinfer::HttpResponse;
using duckinfer::HttpStatus;
using duckinfer::ModelRouter;
using duckinfer::VideoHandler;
using duckinfer::test::expect;
using duckinfer::test::Json;
namespace protocol = duckinfer::protocol;

constexpr auto JOB_ID = "00112233445566778899aabbccddeeff";

std::string request(Json input, bool stream = false, Json options = Json::object()) {
    return Json{
        { "model", "test-video" }, { "task", "generate_video" },      { "input", std::move(input) },
        { "stream", stream },      { "options", std::move(options) },
    }
        .dump();
}

void test_invalid_operations() {
    boost::asio::io_context        io;
    int                            commands = 0;
    const ModelRouter              router({ VideoHandler::bind(
        "test-video",
        [&](const protocol::MediaCommand &, const VideoHandler::Deliver &) {
            ++commands;
            return true;
        },
        io
    ) });
    const std::vector<std::string> invalid{
        request(Json::object()),
        request({ { "text", "" } }),
        request({ { "text", "   " } }),
        request({ { "text", std::string("A\0B", 3) } }),
        request({ { "text", std::string(protocol::MAX_MESSAGE_BYTES, 'x') } }),
        request({ { "text", 1 } }),
        request({ { "text", "Sunset" }, { "job_id", JOB_ID } }),
        request({ { "action", "status" }, { "job_id", JOB_ID }, { "text", "Sunset" } }),
        request({ { "action", "cancel" } }),
        request({ { "action", "status" }, { "job_id", 7 } }),
        request({ { "action", "status" }, { "job_id", "../invalid" } }),
        request({ { "action", "retry" }, { "job_id", JOB_ID } }),
        request({ { "text", "Sunset" } }, true),
        request({ { "text", "Sunset" } }, false, { { "max_tokens", 1 } }),
        R"({"model":"test-video","task":"generate_video","messages":[]})",
        R"({"model":"other","task":"generate_video","input":{"text":"Sunset"}})",
    };
    for (const auto & body : invalid) {
        int replies = 0;
        router.reply(body, [&](const HttpResponse & response) {
            ++replies;
            expect(response.status == HttpStatus::BadRequest, "Invalid operation must return 400");
        });
        expect(
            replies == 1 && commands == 0,
            "Invalid input reached the worker or produced extra replies"
        );
    }
}

void test_command_lifetime() {
    boost::asio::io_context             io;
    std::vector<protocol::MediaCommand> commands;
    std::vector<VideoHandler::Deliver>  pending;
    const ModelRouter                   router({ VideoHandler::bind(
        "test-video",
        [&](protocol::MediaCommand command, VideoHandler::Deliver deliver) {
            commands.push_back(std::move(command));
            pending.push_back(std::move(deliver));
            return true;
        },
        io
    ) });
    std::vector<HttpResponse>           responses;
    const auto                          respond = [&](HttpResponse reply) {
        responses.push_back(std::move(reply));
    };
    router.reply(request({ { "text", "Sunset" } }), respond);
    router.reply(request({ { "action", "cancel" }, { "job_id", JOB_ID } }), respond);
    router.reply(request({ { "action", "status" }, { "job_id", JOB_ID } }), respond);
    expect(pending.size() == 3 && responses.empty(), "Admission must wait for the engine");
    const auto & submit = std::get<protocol::SubmitVideo>(commands[0]);
    const auto & cancel = std::get<protocol::CancelVideo>(commands[1]);
    const auto & status = std::get<protocol::GetVideoStatus>(commands[2]);
    expect(
        submit.prompt == "Sunset" && status.job_id == JOB_ID && cancel.job_id == JOB_ID,
        "Commands lost their HTTP input"
    );
    expect(
        submit.request_id != status.request_id && status.request_id != cancel.request_id &&
            submit.request_id != cancel.request_id,
        "A video command ID was reused"
    );

    pending[0](protocol::VideoSnapshot{ submit.request_id, JOB_ID, "queued", 0, 0, std::nullopt });
    pending[1](
        protocol::VideoSnapshot{ cancel.request_id, JOB_ID, "cancelling", 4, 2, std::nullopt }
    );
    pending[2](protocol::VideoSnapshot{ status.request_id, JOB_ID, "failed", 5, 2, "unsafe_drain" }
    );
    expect(responses.empty(), "Worker callback bypassed the gateway I/O thread");
    io.run();
    expect(responses.size() == 3, "Expected exactly one HTTP response per command");
    const Json queued{ { "job_id", JOB_ID },
                       { "state", "queued" },
                       { "revision", 0 },
                       { "completed_steps", 0 } };
    expect(
        responses[0].status == HttpStatus::Accepted && Json::parse(responses[0].body) == queued,
        "Submission must return 202 with only public job fields"
    );
    expect(
        responses[1].status == HttpStatus::Ok &&
            Json::parse(responses[1].body).at("state") == "cancelling",
        "Cancellation reported a premature stop"
    );
    expect(
        responses[2].status == HttpStatus::Ok &&
            Json::parse(responses[2].body).at("error_code") == "unsafe_drain",
        "Lost the terminal failure code"
    );
}

void test_admission_errors() {
    using protocol::MediaError;
    boost::asio::io_context   io;
    std::optional<MediaError> error;
    const ModelRouter         router({ VideoHandler::bind(
        "test-video",
        [&](const protocol::MediaCommand & command, const VideoHandler::Deliver & deliver) {
            if (!error) {
                return false;
            }
            deliver(protocol::MediaFailure{ std::get<protocol::SubmitVideo>(command).request_id,
                                            *error });
            return true;
        },
        io
    ) });
    const auto                check = [&](std::optional<MediaError> failure, HttpStatus expected) {
        error       = failure;
        int replies = 0;
        router.reply(request({ { "text", "Secret" } }), [&](const HttpResponse & reply) {
            ++replies;
            expect(
                reply.status == expected && reply.body.find("Secret") == std::string::npos,
                "Video error returned the wrong status or echoed the prompt"
            );
        });
        io.run();
        io.restart();
        expect(replies == 1, "Expected a single error response");
    };
    check(MediaError::Invalid, HttpStatus::BadRequest);
    check(MediaError::Missing, HttpStatus::NotFound);
    check(MediaError::Busy, HttpStatus::TooManyRequests);
    check(MediaError::Unavailable, HttpStatus::ServiceUnavailable);
    check(std::nullopt, HttpStatus::ServiceUnavailable);

    const ModelRouter offline({ VideoHandler::bind("test-video", VideoHandler::Enqueue{}, io) });
    std::optional<HttpStatus> status;
    offline.reply(request({ { "text", "Sunset" } }), [&](const HttpResponse & response) {
        status = response.status;
    });
    expect(
        status == HttpStatus::ServiceUnavailable,
        "Unavailable binding accepted a video command"
    );
}

}  // namespace

int main() {
    try {
        test_invalid_operations();
        test_command_lifetime();
        test_admission_errors();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
