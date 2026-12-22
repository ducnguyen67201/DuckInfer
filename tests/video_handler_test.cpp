#include "checkpoint_fixture.hpp"
#include "gateway/gateway_endpoint.hpp"
#include "gateway/media_handlers.hpp"
#include "gateway/model_router.hpp"
#include "gateway/video_download.hpp"
#include "protocol/messages.hpp"
#include "transport/http_message.hpp"

#include <atomic>
#include <boost/asio/io_context.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace {

using duckinfer::GatewayEndpoint;
using duckinfer::HttpResponse;
using duckinfer::HttpStatus;
using duckinfer::ModelRouter;
using duckinfer::VideoFileReader;
using duckinfer::VideoHandler;
using duckinfer::test::expect;
using duckinfer::test::Json;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;
namespace fs       = std::filesystem;
namespace protocol = duckinfer::protocol;

constexpr auto JOB_ID      = "00112233445566778899aabbccddeeff";
constexpr auto ARTIFACT_ID = "112233445566778899aabbccddeeff00";
constexpr auto LEASE_ID    = "2233445566778899aabbccddeeff0011";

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
        request({ { "action", "content" } }),
        request({ { "action", "content" }, { "job_id", "../invalid" } }),
        request({ { "action", "content" }, { "job_id", JOB_ID }, { "path", "video.mp4" } }),
        request({ { "action", "content" }, { "job_id", JOB_ID } }, true),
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

void test_content_errors() {
    boost::asio::io_context  io;
    const TemporaryDirectory root;
    int                      commands = 0;
    const auto               enqueue  = [&](const protocol::MediaCommand & command,
                             const VideoHandler::Deliver &  deliver) {
        ++commands;
        const auto & read = std::get<protocol::AcquireVideoRead>(command);
        deliver(protocol::MediaFailure{ read.request_id, protocol::MediaError::NotReady });
        return true;
    };
    const auto check = [&](const fs::path & directory, HttpStatus expected) {
        const ModelRouter router({ VideoHandler::bind("test-video", enqueue, io, directory) });
        GatewayEndpoint::HttpStream stream;
        stream.download = [](auto) {
            expect(false, "Started a download without a grant");
        };
        std::optional<HttpStatus> status;
        router.reply(
            request({ { "action", "content" }, { "job_id", JOB_ID } }),
            [&](const HttpResponse & response) {
                status = response.status;
            },
            std::move(stream)
        );
        io.run();
        io.restart();
        expect(status == expected, "Wrong HTTP status for unavailable content");
    };
    check({}, HttpStatus::ServiceUnavailable);
    expect(commands == 0, "Missing session root still requested a read grant");
    check(root.path(), HttpStatus::Conflict);
    expect(commands == 1, "An unfinished job must be checked by the engine");
}

void check_reader_guards(const GatewayEndpoint::VideoDownload & grant) {
    const auto rejected = [](GatewayEndpoint::VideoDownload invalid) {
        VideoFileReader reader(std::move(invalid));
        expect(!reader.read_chunk() && reader.chunk().empty(), "Read unapproved video bytes");
    };
    auto invalid = grant;
    invalid.bytes++;
    rejected(invalid);
    invalid          = grant;
    invalid.deadline = std::chrono::steady_clock::now();
    rejected(invalid);
    invalid = grant;
    invalid.lease.reset();
    rejected(invalid);
    invalid             = grant;
    // Without the fixed-width ID check this still resolves to a valid, readable file.
    invalid.artifact_id = std::string("./") + ARTIFACT_ID;
    rejected(invalid);

    const auto original = grant.session_root / ARTIFACT_ID;
    const auto alias    = grant.session_root / JOB_ID;
    invalid.artifact_id = JOB_ID;
    fs::create_directory(alias);
    fs::create_hard_link(original / "video.mp4", alias / "video.mp4");
    rejected(invalid);
    fs::remove(alias / "video.mp4");
    fs::remove(alias);

    std::error_code error;
    fs::create_directory_symlink(original, alias, error);
#ifdef _WIN32
    // Windows CI can lack privileges for symbolic links.
    if (error) {
        std::cerr << "Skipping symlink checks: " << error.message() << '\n';
        return;
    }
#endif
    expect(!error, "Could not create directory symlink");
    rejected(invalid);
    fs::remove(alias);
    fs::create_directory(alias);
    fs::create_symlink(original / "video.mp4", alias / "video.mp4");
    rejected(invalid);
}

VideoHandler::Enqueue grant_reads(std::uint64_t bytes, std::vector<std::string> & releases) {
    return [bytes, &releases](
               const protocol::MediaCommand & command,
               const VideoHandler::Deliver &  deliver
           ) {
        if (const auto * release = std::get_if<protocol::ReleaseVideoRead>(&command)) {
            releases.push_back(release->lease_id);
            return true;
        }
        const auto & read = std::get<protocol::AcquireVideoRead>(command);
        expect(read.job_id == JOB_ID, "Content requested the wrong job");
        deliver(protocol::VideoReadGrant{ read.request_id, JOB_ID, LEASE_ID, ARTIFACT_ID, bytes });
        return true;
    };
}

void check_video_chunks(
    VideoFileReader &   reader,
    const std::string & first,
    const std::string & tail
) {
    expect(
        reader.read_chunk() && reader.chunk() == first && !reader.finished(),
        "Wrong first video chunk"
    );
    expect(reader.read_chunk() && reader.chunk() == tail && reader.finished(), "Wrong video tail");
    expect(!reader.read_chunk() && reader.chunk().empty(), "Read past the content length");
}

void test_video_download() {
    boost::asio::io_context  io;
    const TemporaryDirectory root;
    const std::string        first(64 * 1024, '\0');
    const std::string        tail("tail");
    const auto               directory = root.path() / ARTIFACT_ID;
    fs::create_directory(directory);
    write_file(directory / "video.mp4", first + tail);
    std::vector<std::string> releases;
    const auto               enqueue = grant_reads(first.size() + tail.size(), releases);
    const ModelRouter        router({ VideoHandler::bind("test-video", enqueue, io, root.path()) });
    std::optional<GatewayEndpoint::VideoDownload> download;
    GatewayEndpoint::HttpStream                   stream;
    stream.cancelled = std::make_shared<std::atomic_bool>(false);
    stream.download  = [&](auto grant) {
        download.emplace(std::move(grant));
    };
    const auto body    = request({ { "action", "content" }, { "job_id", JOB_ID } });
    const auto no_json = [](const HttpResponse &) {
        expect(false, "Sent a JSON response with the file");
    };
    router.reply(body, no_json, stream);
    expect(!download, "Grant bypassed the I/O thread");
    io.run();
    expect(
        download && download->session_root == root.path() && download->artifact_id == ARTIFACT_ID,
        "Grant lost the private file location"
    );
    check_reader_guards(download.value());
    {
        VideoFileReader reader(download.value());
        download.reset();
        check_video_chunks(reader, first, tail);
        expect(releases.empty(), "Released a grant before closing its reader");
    }
    expect(
        releases == std::vector<std::string>{ LEASE_ID },
        "The last reader did not release exactly once"
    );

    io.restart();
    router.reply(body, no_json, stream);
    stream.cancelled->store(true);
    io.run();
    expect(
        !download && releases.size() == 2 && releases.back() == LEASE_ID,
        "A disconnected client leaked its late read grant"
    );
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
        test_content_errors();
        test_video_download();
        test_command_lifetime();
        test_admission_errors();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
