#include "checkpoint_fixture.hpp"
#include "engine/engine.hpp"
#include "engine/model_runner.hpp"
#include "gateway/engine_client.hpp"
#include "gateway/engine_worker.hpp"
#include "model/checkpoint.hpp"
#include "protocol/messages.hpp"
#include "server/engine_process.hpp"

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
    expect(worker.enqueue_generation(std::move(request),
                                     [result](protocol::GenerationResult response) {
                                         result->set_value(std::move(response));
                                     }),
           "Gateway worker rejected the generation request");
    expect(future.wait_for(TIMEOUT) == std::future_status::ready, "Gateway worker did not return a generation result");
    return future.get();
}

void test_gateway_results(std::string checkpoint_source) {
    const EngineProcess engine(std::move(checkpoint_source));
    EngineClient        direct(engine.endpoint());
    EngineWorker        worker(
        engine.endpoint(),
        [](const protocol::Event &) {
        },
        [](const protocol::EngineRequestId &, const std::string &) {
        });

    const protocol::EngineRequestId length_id("prefill-and-decode");
    const auto                      length    = await_result(worker, protocol::Generate{ length_id, { 0 }, 2 });
    const auto *                    generated = std::get_if<protocol::Generated>(&length);
    expect(generated != nullptr && generated->request_id == length_id &&
               generated->token_ids == std::vector<std::uint32_t>{ 0, 0 } && !generated->reached_eos,
           "Typed IPC did not return the generated tokens and length finish");

    const protocol::EngineRequestId eos_id("eos");
    const auto                      stop = await_result(worker, protocol::Generate{ eos_id, { 1 }, 2 });
    generated                            = std::get_if<protocol::Generated>(&stop);
    expect(generated != nullptr && generated->request_id == eos_id &&
               generated->token_ids == std::vector<std::uint32_t>{ 1 } && generated->reached_eos,
           "Typed IPC did not preserve EOS and the request ID");

    const protocol::EngineRequestId invalid_id("invalid-token");
    const auto                      invalid        = await_result(worker, protocol::Generate{ invalid_id, { 99 }, 2 });
    const auto *                    invalid_result = std::get_if<protocol::GenerationFailure>(&invalid);
    expect(invalid_result != nullptr && invalid_result->request_id == invalid_id && invalid_result->invalid_request,
           "An out-of-vocabulary prompt did not return a typed invalid-request result");

    const auto recovered = await_result(worker, protocol::Generate{ length_id, { 0 }, 1 });
    generated            = std::get_if<protocol::Generated>(&recovered);
    expect(generated != nullptr && generated->token_ids == std::vector<std::uint32_t>{ 0 },
           "A generation after a rejected request did not complete");

    const protocol::Submit submit{ protocol::EngineRequestId("legacy-submit"), "Legacy gateway prompt" };
    expect(direct.submit(submit, TIMEOUT) == "DuckInfer engine reply", "Legacy Submit behavior changed");
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const std::span args(argv, static_cast<std::size_t>(argc));
        if (args.size() == 5 && std::string_view(args[1]) == "engine" && std::string_view(args[2]) == "--automatic" &&
            std::string_view(args[3]) == "--model") {
            const duckinfer::model::Checkpoint checkpoint{ std::filesystem::path(args[4]),
                                                           duckinfer::require_cpu_support };
            duckinfer::Engine::run_supervised(duckinfer::ModelRunner(checkpoint));
            return EXIT_SUCCESS;
        }
        if (args.size() != 2) {
            throw std::invalid_argument("Expected a local checkpoint fixture");
        }
        duckinfer::EngineProcess::initialize(argc, argv);
        test_gateway_results(args[1]);
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
