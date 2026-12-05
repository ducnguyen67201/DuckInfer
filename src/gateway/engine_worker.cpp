#include "engine_worker.hpp"

#include "../protocol/messages.hpp"
#include "engine_client.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace duckinfer {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t MAX_QUEUED_REQUESTS = 64;
constexpr auto        REQUEST_TIMEOUT     = std::chrono::seconds{ 2 };
constexpr auto        GENERATION_TIMEOUT  = std::chrono::seconds{ 120 };

bool is_cancelled(const std::shared_ptr<const std::atomic_bool> & cancelled) {
    return cancelled && cancelled->load();
}

protocol::GenerationResult generate_result(EngineClient &                     client,
                                           const protocol::Generate &         request,
                                           std::chrono::milliseconds          remaining,
                                           const std::atomic_bool &           stopping,
                                           const EngineWorker::TokenHandler & on_token,
                                           const std::atomic_bool *           cancelled) {
    try {
        if (remaining.count() <= 0) {
            throw std::runtime_error("Timed out waiting for the engine");
        }
        return client.generate(request, remaining, &stopping, on_token, cancelled);
    } catch (const std::exception & error) {
        return protocol::GenerationFailure{ request.request_id, false, error.what() };
    }
}

}  // namespace

EngineWorker::EngineWorker(std::string endpoint, EventHandler on_event, ErrorHandler on_error) :
    on_event_(std::move(on_event)),
    on_error_(std::move(on_error)),
    thread_([this, endpoint = std::move(endpoint)]() mutable {
        process_requests(std::move(endpoint));
    }) {}

EngineWorker::~EngineWorker() {
    {
        const std::lock_guard lock(mutex_);
        stopping_.store(true);
    }
    request_available_.notify_one();
    thread_.join();
}

bool EngineWorker::enqueue_request(protocol::Submit request) {
    return enqueue(PendingRequest{ std::move(request), Clock::now() + REQUEST_TIMEOUT });
}

bool EngineWorker::enqueue_generation(protocol::Generate                      request,
                                      GenerationHandler                       deliver,
                                      TokenHandler                            on_token,
                                      std::shared_ptr<const std::atomic_bool> cancelled) {
    return enqueue(PendingRequest{
        PendingGeneration{ std::move(request), std::move(deliver), std::move(on_token), std::move(cancelled) },
        Clock::now() + GENERATION_TIMEOUT,
    });
}

bool EngineWorker::enqueue(PendingRequest request) {
    const std::lock_guard lock(mutex_);
    std::erase_if(requests_, [](const PendingRequest & pending) {
        const auto * generation = std::get_if<PendingGeneration>(&pending.request);
        return generation != nullptr && is_cancelled(generation->cancelled);
    });
    if (stopping_.load() || requests_.size() >= MAX_QUEUED_REQUESTS) {
        return false;
    }

    requests_.push_back(std::move(request));
    request_available_.notify_one();
    return true;
}

void EngineWorker::discard(std::span<const protocol::EngineRequestId> request_ids) {
    const std::lock_guard lock(mutex_);
    std::erase_if(requests_, [&](const PendingRequest & pending) {
        const auto * request = std::get_if<protocol::Submit>(&pending.request);
        return request != nullptr && std::ranges::find(request_ids, request->request_id) != request_ids.end();
    });
}

// Waiting releases the queue lock so the gateway can enqueue work.
// Shutdown wakes the worker and returns an empty result to end the loop.
std::optional<EngineWorker::PendingRequest> EngineWorker::wait_for_next_request() {
    std::unique_lock lock(mutex_);
    request_available_.wait(lock, [this] {
        return stopping_.load() || !requests_.empty();
    });
    if (stopping_.load()) {
        return std::nullopt;
    }

    auto request = std::move(requests_.front());
    requests_.pop_front();
    return request;
}

void EngineWorker::process_requests(std::string endpoint) {
    EngineClient client(std::move(endpoint));
    while (auto pending = wait_for_next_request()) {
        const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(pending->deadline - Clock::now());
        if (const auto * generation = std::get_if<PendingGeneration>(&pending->request)) {
            if (is_cancelled(generation->cancelled)) {
                continue;
            }
            auto result = generate_result(client, generation->request, remaining, stopping_, generation->on_token,
                                          generation->cancelled.get());
            if (!stopping_.load() && !is_cancelled(generation->cancelled)) {
                generation->deliver(std::move(result));
            }
            continue;
        }

        auto & request = std::get<protocol::Submit>(pending->request);
        try {
            if (remaining.count() <= 0) {
                throw std::runtime_error("Timed out waiting for the engine");
            }
            client.stream(request, remaining, on_event_);
        } catch (const std::exception & error) {
            on_error_(std::move(request.request_id), error.what());
        }
    }
}

}  // namespace duckinfer
