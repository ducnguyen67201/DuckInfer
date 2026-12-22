#include "checkpoint_fixture.hpp"
#include "cli/arguments.hpp"
#include "cli/kv_cache_log.hpp"
#include "engine/engine.hpp"
#include "engine/execution/model_runner.hpp"
#include "gateway/engine_client.hpp"
#include "gateway/engine_worker.hpp"
#include "model/checkpoint.hpp"
#include "model/device.hpp"
#include "protocol/messages.hpp"
#include "server/engine_process.hpp"
#include "server/served_model.hpp"

#include <zmq.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <future>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
#include <zmq.hpp>

namespace {

using duckinfer::EngineClient;
using duckinfer::EngineProcess;
using duckinfer::EngineWorker;
using duckinfer::test::expect;
namespace protocol = duckinfer::protocol;

constexpr std::chrono::seconds TIMEOUT{ 5 };

protocol::GenerationResult await_result(EngineWorker & worker, protocol::Generate request) {
    const auto result = std::make_shared<std::promise<protocol::GenerationResult>>();
    auto       future = result->get_future();
    expect(
        worker.enqueue_generation(
            std::move(request),
            [result](protocol::GenerationResult response) {
                result->set_value(std::move(response));
            }
        ),
        "Gateway worker rejected the generation request"
    );
    expect(
        future.wait_for(TIMEOUT) == std::future_status::ready,
        "Gateway worker did not return a generation result"
    );
    return future.get();
}

void test_streaming_results(EngineClient & client) {
    std::vector<std::uint32_t> tokens;
    const auto                 on_token = [&tokens](std::uint32_t token) {
        tokens.push_back(token);
    };

    const protocol::EngineRequestId length_id("stream-length");
    const auto                      length = client.generate(
        protocol::Generate{ length_id, { 0 }, 2, {}, true },
        TIMEOUT,
        nullptr,
        on_token
    );
    const auto * generated = std::get_if<protocol::Generated>(&length);
    expect(
        tokens == std::vector<std::uint32_t>{ 0, 0 },
        "Expected two token callbacks before the length result"
    );
    expect(
        generated != nullptr && generated->request_id == length_id &&
            generated->token_ids == tokens && !generated->reached_eos,
        "Expected a matching terminal result for the streamed tokens"
    );

    tokens.clear();
    const protocol::EngineRequestId eos_id("stream-eos");
    const auto                      stop =
        client
            .generate(protocol::Generate{ eos_id, { 1 }, 2, {}, true }, TIMEOUT, nullptr, on_token);
    generated = std::get_if<protocol::Generated>(&stop);
    expect(
        tokens.empty() && generated != nullptr && generated->request_id == eos_id &&
            generated->token_ids == std::vector<std::uint32_t>{ 1 } && generated->reached_eos,
        "Expected EOS only in the terminal result"
    );

    const protocol::EngineRequestId invalid_id("stream-invalid-token");
    const auto                      invalid = client.generate(
        protocol::Generate{ invalid_id, { 99 }, 2, {}, true },
        TIMEOUT,
        nullptr,
        on_token
    );
    const auto * failure = std::get_if<protocol::GenerationFailure>(&invalid);
    expect(
        tokens.empty() && failure != nullptr && failure->request_id == invalid_id &&
            failure->invalid_request,
        "Expected a typed stream failure for an out-of-vocabulary prompt"
    );
}

void test_interleaved_prefill(const std::filesystem::path & checkpoint) {
    const duckinfer::ModelRunner runner{ duckinfer::model::Checkpoint(checkpoint) };
    zmq::context_t               context;
    zmq::socket_t                server(context, zmq::socket_type::router);
    zmq::socket_t                client(context, zmq::socket_type::dealer);
    server.set(zmq::sockopt::linger, 0);
    client.set(zmq::sockopt::linger, 0);
    server.bind("inproc://cancel-prefill");
    client.connect("inproc://cancel-prefill");
    client.set(
        zmq::sockopt::rcvtimeo,
        static_cast<int>(std::chrono::milliseconds(TIMEOUT).count())
    );

    // Queue one command per engine turn on one pipe, without timing a race against inference.
    const auto queue = [&](const auto & command) {
        const auto payload = protocol::encode(command);
        expect(
            client.send(zmq::buffer(payload), zmq::send_flags::dontwait).has_value(),
            "Could not queue the IPC test command"
        );
    };
    const protocol::EngineRequestId short_chat("cancel-before-first-token");
    const protocol::EngineRequestId long_chat("cancel-mid-prefill");
    const protocol::EngineRequestId a("stream-a");
    const protocol::EngineRequestId b("stream-b");
    queue(protocol::Generate{ short_chat, { 0 }, 2, {}, true });
    queue(protocol::CancelGeneration{ short_chat });
    queue(protocol::Generate{ long_chat, { 0, 0, 0, 0, 0 }, 1, {}, true });
    queue(protocol::Generate{ a, { 0 }, 5, {}, true });
    // A is waiting while the second two-token slice runs. Cancel before committing it.
    queue(protocol::CancelGeneration{ long_chat });
    queue(protocol::Generate{ b, { 0, 0, 0, 0, 0 }, 1, {}, true });
    const auto events = static_cast<unsigned>(server.get(zmq::sockopt::events));
    expect((events & ZMQ_POLLIN) != 0, "No queued IPC commands");

    // A1, A2, B[0,2), A3, B[2,4), A4, B[4,5) samples B1, then A5.
    const std::vector<std::string> expected{
        protocol::encode(protocol::GeneratedToken{ a, 1, 0 }),
        protocol::encode(protocol::GeneratedToken{ a, 2, 0 }),
        protocol::encode(protocol::GeneratedToken{ a, 3, 0 }),
        protocol::encode(protocol::GeneratedToken{ a, 4, 0 }),
        protocol::encode(protocol::GeneratedToken{ b, 1, 0 }),
        protocol::encode(protocol::Generated{ b, { 0 }, false }),
        protocol::encode(protocol::GeneratedToken{ a, 5, 0 }),
        protocol::encode(protocol::Generated{ a, { 0, 0, 0, 0, 0 }, false }),
    };
    std::vector<zmq::message_t> messages(expected.size());
    auto                        engine = std::async(std::launch::async, [&] {
        try {
            duckinfer::EngineEndpoint::serve_socket(
                server,
                "",
                &runner,
                false,
                duckinfer::KVCacheLogging::Off,
                2
            );
        } catch (const zmq::error_t & error) {
            if (error.num() != ETERM) {
                throw;
            }
        }
    });
    // The nonthrowing receive lets us stop and join the engine even on timeout.
    for (auto & message : messages) {
        if (zmq_msg_recv(message.handle(), client.handle(), 0) < 0) {
            break;
        }
    }
    context.shutdown();
    engine.get();
    for (std::size_t i = 0; i < messages.size(); ++i) {
        expect(
            messages[i].to_string_view() == expected[i],
            "Wrong reply order after chunk or cancellation"
        );
    }
    expect(runner.kv_usage().credited_pages == 0, "Cancelled prefill leaked credits");
}

void test_stream_cancellation(EngineWorker & worker) {
    struct ObservedStream {
        std::vector<std::uint32_t> tokens;
        bool                       completed = false;
    };

    const auto observed  = std::make_shared<ObservedStream>();
    const auto cancelled = std::make_shared<std::atomic_bool>(false);
    expect(
        worker.enqueue_generation(
            protocol::Generate{ protocol::EngineRequestId("cancel-stream"), { 0 }, 2, {}, true },
            [observed](const protocol::GenerationResult &) {
                observed->completed = true;
            },
            [observed, cancelled](std::uint32_t token) {
                observed->tokens.push_back(token);
                cancelled->store(true);
            },
            cancelled
        ),
        "Gateway worker rejected the streaming request"
    );

    // The worker processes both requests on the same thread. The next result synchronizes the callback observations.
    const protocol::EngineRequestId recovery_id("after-cancel");
    const auto   recovered = await_result(worker, protocol::Generate{ recovery_id, { 0 }, 1 });
    const auto * generated = std::get_if<protocol::Generated>(&recovered);
    expect(
        observed->tokens == std::vector<std::uint32_t>{ 0 } && !observed->completed,
        "A cancelled stream delivered more updates"
    );
    expect(
        generated != nullptr && generated->request_id == recovery_id &&
            generated->token_ids == std::vector<std::uint32_t>{ 0 } && !generated->reached_eos,
        "A generation after cancelling the stream did not complete"
    );
}

void test_cancelled_streams_free_queue_capacity(EngineWorker & worker) {
    // Destroying the promise also releases the blocked worker if an assertion fails.
    std::promise<void> release;
    const auto         resume        = release.get_future().share();
    const auto         entered       = std::make_shared<std::promise<void>>();
    const auto         ready         = entered->get_future();
    const auto         ignore_result = [](const protocol::GenerationResult &) {
    };
    const auto ignore_token = [](std::uint32_t) {
    };
    expect(
        worker.enqueue_generation(
            protocol::Generate{ protocol::EngineRequestId("block-worker"), { 0 }, 1, {}, true },
            ignore_result,
            [entered, resume](std::uint32_t) {
                entered->set_value();
                resume.wait();
            }
        ),
        "Gateway worker rejected the blocking stream"
    );
    expect(
        ready.wait_for(TIMEOUT) == std::future_status::ready,
        "Worker did not start the blocking stream"
    );

    const auto               cancelled      = std::make_shared<std::atomic_bool>(false);
    constexpr std::size_t    QUEUE_CAPACITY = 64;
    const protocol::Generate queued{ protocol::EngineRequestId("queued-stream"),
                                     { 0 },
                                     1,
                                     {},
                                     true };
    for (std::size_t index = 0; index < QUEUE_CAPACITY; ++index) {
        expect(
            worker.enqueue_generation(queued, ignore_result, ignore_token, cancelled),
            "Gateway worker rejected a stream before reaching capacity"
        );
    }
    cancelled->store(true);

    const auto result = std::make_shared<std::promise<protocol::GenerationResult>>();
    auto       future = result->get_future();
    const protocol::EngineRequestId live_id("live-after-queued-cancellations");
    expect(
        worker.enqueue_generation(
            protocol::Generate{ live_id, { 0 }, 1 },
            [result](protocol::GenerationResult response) {
                result->set_value(std::move(response));
            }
        ),
        "Cancelled streams prevented a live request from entering the queue"
    );
    release.set_value();
    expect(
        future.wait_for(TIMEOUT) == std::future_status::ready,
        "Live request did not run after queued cancellations"
    );
    const auto   reply     = future.get();
    const auto * generated = std::get_if<protocol::Generated>(&reply);
    expect(
        generated != nullptr && generated->request_id == live_id &&
            generated->token_ids == std::vector<std::uint32_t>{ 0 },
        "Live request returned the wrong reply after queued cancellations"
    );
}

void test_startup_record(const std::filesystem::path & fixture) {
    const duckinfer::ServedModel identity{
        "test/model",
        "qwen2",
        std::filesystem::canonical(fixture),
    };
    const auto reject = [](std::string_view record) {
        try {
            static_cast<void>(duckinfer::ServedModel::decode(record, "test/model"));
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("Invalid startup identity was accepted");
    };

    auto metadata       = duckinfer::test::Json::parse(identity.encode());
    metadata["version"] = 2;
    reject(metadata.dump());
    metadata["version"] = 1;
    metadata["model"]   = "another/model";
    reject(metadata.dump());
    metadata["model"]    = identity.public_id;
    metadata["snapshot"] = "../other";
    reject(metadata.dump());
    reject(std::string(duckinfer::ServedModel::MAX_RECORD_BYTES + 1, 'x'));
    reject("{");
}

void test_gateway_results(std::string checkpoint_source) {
    const EngineProcess engine(checkpoint_source);
    const auto &        identity = engine.served_model();
    expect(
        engine.running() && identity && identity->public_id == checkpoint_source &&
            identity->family == "qwen2" &&
            identity->snapshot == std::filesystem::canonical(checkpoint_source),
        "The engine did not identify the loaded model and snapshot"
    );
    EngineClient direct(engine.endpoint());
    EngineWorker worker(
        engine.endpoint(),
        [](const protocol::Event &) {
        },
        [](const protocol::EngineRequestId &, const std::string &) {
        }
    );

    const auto result = std::make_shared<std::promise<protocol::MediaReply>>();
    auto       media  = result->get_future();
    expect(
        worker.enqueue_media(
            protocol::SubmitVideo{ protocol::EngineRequestId("no-video"), "Test" },
            [result](protocol::MediaReply reply) {
                result->set_value(std::move(reply));
            }
        ),
        "Could not submit the IPC command"
    );
    expect(
        media.wait_for(TIMEOUT) == std::future_status::ready &&
            std::get<protocol::MediaFailure>(media.get()).error ==
                protocol::MediaError::Unavailable,
        "Chat-only engine accepted a video job or dropped the unsupported command"
    );

    const protocol::EngineRequestId length_id("prefill-and-decode");
    const auto   length    = await_result(worker, protocol::Generate{ length_id, { 0 }, 2 });
    const auto * generated = std::get_if<protocol::Generated>(&length);
    expect(
        generated != nullptr && generated->request_id == length_id &&
            generated->token_ids == std::vector<std::uint32_t>{ 0, 0 } && !generated->reached_eos,
        "Typed IPC did not return the generated tokens and length finish"
    );

    const protocol::EngineRequestId eos_id("eos");
    const auto stop = await_result(worker, protocol::Generate{ eos_id, { 1 }, 2 });
    generated       = std::get_if<protocol::Generated>(&stop);
    expect(
        generated != nullptr && generated->request_id == eos_id &&
            generated->token_ids == std::vector<std::uint32_t>{ 1 } && generated->reached_eos,
        "Typed IPC did not preserve EOS and the request ID"
    );

    const protocol::EngineRequestId invalid_id("invalid-token");
    const auto   invalid        = await_result(worker, protocol::Generate{ invalid_id, { 99 }, 2 });
    const auto * invalid_result = std::get_if<protocol::GenerationFailure>(&invalid);
    expect(
        invalid_result != nullptr && invalid_result->request_id == invalid_id &&
            invalid_result->invalid_request,
        "An out-of-vocabulary prompt did not return a typed invalid-request result"
    );

    const auto recovered = await_result(worker, protocol::Generate{ length_id, { 0 }, 1 });
    generated            = std::get_if<protocol::Generated>(&recovered);
    expect(
        generated != nullptr && generated->token_ids == std::vector<std::uint32_t>{ 0 },
        "A generation after a rejected request did not complete"
    );

    test_streaming_results(direct);
    test_stream_cancellation(worker);
    test_cancelled_streams_free_queue_capacity(worker);

    const protocol::Submit submit{ protocol::EngineRequestId("legacy-submit"),
                                   "Legacy gateway prompt" };
    expect(
        direct.submit(submit, TIMEOUT) == "DuckInfer engine reply",
        "Legacy Submit behavior changed"
    );
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const std::span args(argv, static_cast<std::size_t>(argc));
        if (args.size() > 2 && std::string_view(args[1]) == "engine") {
            const auto options = duckinfer::cli::parse_engine_arguments(args.subspan(2));
            if (!options || !options->model || options->endpoint) {
                throw std::invalid_argument("Expected a supervised engine with a model");
            }
            expect(
                options->device.kind == duckinfer::model::DeviceKind::Cpu,
                "Expected the CPU engine device"
            );
            auto runner = [&] {
                const duckinfer::model::Checkpoint checkpoint{ std::filesystem::path(*options->model
                                                               ),
                                                               duckinfer::require_cpu_support };
                return duckinfer::Engine::LoadedModel{
                    duckinfer::ModelRunner(checkpoint, options->device),
                    {
                        *options->model,
                        std::string(checkpoint.model_type()),
                        std::filesystem::canonical(*options->model),
                    },
                };
            }();
            duckinfer::Engine::run_supervised(
                std::move(runner),
                duckinfer::KVCacheLogging::Off,
                options->memory
            );
            return EXIT_SUCCESS;
        }
        if (args.size() != 2) {
            throw std::invalid_argument("Expected a local checkpoint fixture");
        }
        duckinfer::EngineProcess::initialize(argc, argv);
        test_startup_record(args[1]);
        test_interleaved_prefill(args[1]);
        test_gateway_results(args[1]);
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
