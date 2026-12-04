#include "engine_worker.hpp"

#include "../protocol/messages.hpp"
#include "engine_client.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace duckinfer {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t MAX_QUEUED_REQUESTS = 64;
constexpr auto        REQUEST_TIMEOUT     = std::chrono::seconds{ 2 };

}  // namespace

EngineWorker::EngineWorker(std::string endpoint, EventHandler on_event, ErrorHandler on_error) :
    on_event_(std::move(on_event)),
    on_error_(std::move(on_error)),
    thread_([this, endpoint = std::move(endpoint)]() mutable { process_requests(std::move(endpoint)); }) {}

EngineWorker::~EngineWorker() {
    {
        const std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    request_available_.notify_one();
    thread_.join();
}

bool EngineWorker::enqueue_request(protocol::Submit request) {
    const std::lock_guard lock(mutex_);
    if (requests_.size() >= MAX_QUEUED_REQUESTS) {
        return false;
    }

    requests_.push_back(PendingRequest{ std::move(request), Clock::now() + REQUEST_TIMEOUT });
    request_available_.notify_one();
    return true;
}

void EngineWorker::discard(std::span<const protocol::EngineRequestId> request_ids) {
    const std::lock_guard lock(mutex_);
    std::erase_if(requests_, [&](const PendingRequest & pending) {
        return std::ranges::find(request_ids, pending.request.request_id) != request_ids.end();
    });
}

// Waiting releases the queue lock so the gateway can enqueue work.
// Shutdown wakes the worker and returns an empty result to end the loop.
std::optional<EngineWorker::PendingRequest> EngineWorker::wait_for_next_request() {
    std::unique_lock lock(mutex_);
    request_available_.wait(lock, [this] { return stopping_ || !requests_.empty(); });
    if (stopping_) {
        return std::nullopt;
    }

    auto request = std::move(requests_.front());
    requests_.pop_front();
    return request;
}

void EngineWorker::process_requests(std::string endpoint) {
    EngineClient client(std::move(endpoint));
    while (auto pending = wait_for_next_request()) {
        try {
            const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(pending->deadline - Clock::now());
            if (remaining.count() <= 0) {
                throw std::runtime_error("Timed out waiting for the engine");
            }
            client.stream(pending->request, remaining, on_event_);
        } catch (const std::exception & error) {
            on_error_(std::move(pending->request.request_id), error.what());
        }
    }
}

}  // namespace duckinfer
