#include "gateway/model_router.hpp"

#include "checkpoint_fixture.hpp"
#include "gateway/gateway_endpoint.hpp"
#include "gateway/generation_request.hpp"
#include "model/generation_task.hpp"
#include "transport/http_message.hpp"

#include <atomic>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

using duckinfer::GatewayEndpoint;
using duckinfer::HttpResponse;
using duckinfer::HttpStatus;
using duckinfer::ModelRouter;
using duckinfer::ServedRoute;
using duckinfer::model::GenerationTask;
using duckinfer::test::expect;

struct Target {
    int                               calls = 0;
    std::string                       task;
    GatewayEndpoint::HttpReply        finish;
    std::shared_ptr<std::atomic_bool> cancelled;

    ServedRoute::Dispatch bind() {
        return [this](
                   duckinfer::GenerationRequest request,
                   GatewayEndpoint::HttpReply   reply,
                   GatewayEndpoint::HttpStream  stream
               ) {
            ++calls;
            task      = std::move(request.task);
            finish    = std::move(reply);
            cancelled = std::move(stream.cancelled);
        };
    }
};

void test_selected_target() {
    Target            first;
    Target            second;
    // The extra task is a test binding only. No media handler is registered by serve.
    const ModelRouter router({
        { "a", GenerationTask::Chat, first.bind() },
        { "b", GenerationTask::Chat, second.bind() },
        { "a", GenerationTask::GenerateImage, second.bind() },
    });

    std::string reply_a;
    std::string reply_b;
    const auto  cancel_a = std::make_shared<std::atomic_bool>(false);
    const auto  cancel_b = std::make_shared<std::atomic_bool>(false);
    router.reply(
        R"({"model":"a","messages":[],"stream":true})",
        [&](HttpResponse reply) {
            reply_a = std::move(reply.body);
        },
        { .cancelled = cancel_a }
    );
    router.reply(
        R"({"model":"b","task":"chat","input":{},"stream":true})",
        [&](HttpResponse reply) {
            reply_b = std::move(reply.body);
        },
        { .cancelled = cancel_b }
    );
    expect(first.calls == 1 && second.calls == 1, "A request reached the wrong worker");
    cancel_a->store(true);
    expect(
        first.cancelled == cancel_a && second.cancelled == cancel_b && first.cancelled->load() &&
            !second.cancelled->load(),
        "Cancellation crossed worker bindings"
    );
    second.finish({ HttpStatus::Ok, "from b" });
    expect(reply_a.empty() && reply_b == "from b", "Reply went to the wrong caller");

    router.reply(R"({"model":"a","task":"generate_image","input":{}})", [&](HttpResponse reply) {
        reply_a = std::move(reply.body);
    });
    expect(
        first.calls == 1 && second.calls == 2 && second.task == "generate_image",
        "The task did not participate in route selection"
    );
    second.finish({ HttpStatus::Ok, "image" });
    expect(reply_a == "image" && reply_b == "from b", "Wrong response for second task");
}

void test_route_errors() {
    Target            active;
    bool              running = true;
    const ModelRouter router({
        {
            "qwen",
            GenerationTask::Chat,
            active.bind(),
            [&running] {
                return running;
            },
        },
        { "offline", GenerationTask::Chat, {} },
    });
    const auto        check = [&](std::string_view body, HttpStatus expected) {
        int replies = 0;
        router.reply(body, [&](const HttpResponse & reply) {
            ++replies;
            expect(reply.status == expected, "Unexpected route failure status");
        });
        expect(replies == 1 && active.calls == 0, "Rejected request reached a handler");
    };
    check(R"({"model":"qwen","task":"generate_video","input":{}})", HttpStatus::BadRequest);
    check(
        R"({"model":"MiniMaxAI/MiniMax-H3","task":"generate_video","input":{}})",
        HttpStatus::BadRequest
    );
    check(R"({"model":"qwen","task":"CHAT","input":{}})", HttpStatus::BadRequest);
    check(R"({"model":"qwen","messages":[],"input":{}})", HttpStatus::BadRequest);
    check(R"({"model":"offline","task":"chat","input":{}})", HttpStatus::ServiceUnavailable);
    check(R"({"model":"offline","task":"generate_audio","input":{}})", HttpStatus::BadRequest);

    running = false;
    check(R"({"model":"qwen","task":"chat","input":{}})", HttpStatus::ServiceUnavailable);
    check(R"({"model":"qwen","task":"generate_audio","input":{}})", HttpStatus::BadRequest);
}

void test_duplicate_binding() {
    Target active;
    try {
        const ModelRouter duplicate({
            { "qwen", GenerationTask::Chat, {} },
            { "qwen", GenerationTask::Chat, active.bind() },
        });
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Duplicate route replaced an unavailable binding");
}

}  // namespace

int main() {
    try {
        test_selected_target();
        test_route_errors();
        test_duplicate_binding();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
