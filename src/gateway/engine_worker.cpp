#include "engine_worker.hpp"

#include "../protocol/messages.hpp"
#include "engine_client.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#include <zmq.hpp>

namespace duckinfer {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t MAX_QUEUED_REQUESTS   = 64;
constexpr std::size_t MEDIA_SLOTS_PER_QUEUE = 8;
constexpr auto        REQUEST_TIMEOUT       = std::chrono::seconds{ 2 };
constexpr auto        GENERATION_TIMEOUT    = std::chrono::seconds{ 120 };
constexpr auto        REPLY_POLL_INTERVAL   = std::chrono::milliseconds{ 5 };
constexpr auto        TIMEOUT_ERROR         = "Timed out waiting for the engine";

}  // namespace

struct EngineWorker::InFlightRequest {
    PendingRequest             pending;
    std::string                unsent_payload;
    std::uint64_t              last_submit_sequence = 0;
    std::vector<std::uint32_t> streamed_tokens;
};

const protocol::EngineRequestId & EngineWorker::PendingMedia::id() const {
    return protocol::media_command_id(command);
}

bool EngineWorker::PendingMedia::matches(const protocol::VideoSnapshot & snapshot) const {
    if (const auto * status = std::get_if<protocol::GetVideoStatus>(&command)) {
        return status->job_id == snapshot.job_id;
    }
    if (const auto * cancel = std::get_if<protocol::CancelVideo>(&command)) {
        return cancel->job_id == snapshot.job_id;
    }
    return std::holds_alternative<protocol::SubmitVideo>(command) && snapshot.state == "queued" &&
           snapshot.revision == 0 && snapshot.completed_steps == 0;
}

// A matching command ID alone does not authorize a read of another job's output.
protocol::MediaReply EngineWorker::PendingMedia::checked_reply(protocol::Reply && reply) const {
    if (auto * failure = std::get_if<protocol::MediaFailure>(&reply)) {
        return std::move(*failure);
    }
    if (auto * snapshot = std::get_if<protocol::VideoSnapshot>(&reply);
        snapshot != nullptr && matches(*snapshot)) {
        return std::move(*snapshot);
    }
    if (const auto * acquire = std::get_if<protocol::AcquireVideoRead>(&command)) {
        auto * grant = std::get_if<protocol::VideoReadGrant>(&reply);
        if (grant != nullptr && grant->job_id == acquire->job_id) {
            return std::move(*grant);
        }
    }
    if (const auto * release = std::get_if<protocol::ReleaseVideoRead>(&command)) {
        auto * released = std::get_if<protocol::VideoReadReleased>(&reply);
        if (released != nullptr && released->lease_id == release->lease_id) {
            return std::move(*released);
        }
    }
    return protocol::MediaFailure{ id(), protocol::MediaError::Unavailable };
}

const protocol::EngineRequestId & EngineWorker::PendingRequest::id() const {
    if (const auto * generation = std::get_if<PendingGeneration>(&request)) {
        return generation->request.request_id;
    }
    if (const auto * media = std::get_if<PendingMedia>(&request)) {
        return media->id();
    }
    return std::get<protocol::Submit>(request).request_id;
}

bool EngineWorker::PendingRequest::is_generation() const {
    return std::holds_alternative<PendingGeneration>(request);
}

bool EngineWorker::PendingRequest::is_media() const {
    return std::holds_alternative<PendingMedia>(request);
}

bool EngineWorker::PendingRequest::cancelled() const {
    const auto * generation = std::get_if<PendingGeneration>(&request);
    return generation != nullptr && generation->cancelled && generation->cancelled->load();
}

std::string EngineWorker::PendingRequest::encode() const {
    if (const auto * media = std::get_if<PendingMedia>(&request)) {
        return protocol::encode(media->command);
    }
    if (const auto * generation = std::get_if<PendingGeneration>(&request)) {
        if (generation->request.stream && !generation->on_token) {
            throw std::invalid_argument("Streaming IPC requests require a token handler");
        }
        return protocol::encode(generation->request);
    }
    return protocol::encode(std::get<protocol::Submit>(request));
}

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

bool EngineWorker::enqueue_generation(
    protocol::Generate                      request,
    GenerationHandler                       deliver,
    TokenHandler                            on_token,
    std::shared_ptr<const std::atomic_bool> cancelled
) {
    return enqueue(PendingRequest{
        PendingGeneration{ std::move(request),
                           std::move(deliver),
                           std::move(on_token),
                           std::move(cancelled) },
        Clock::now() + GENERATION_TIMEOUT,
    });
}

EngineWorker::MediaSlots & EngineWorker::media_slots(const protocol::MediaCommand & command) {
    if (std::holds_alternative<protocol::SubmitVideo>(command)) {
        return video_submissions_;
    }
    if (std::holds_alternative<protocol::AcquireVideoRead>(command)) {
        return video_acquires_;
    }
    if (std::holds_alternative<protocol::ReleaseVideoRead>(command)) {
        return video_releases_;
    }
    return video_controls_;
}

bool EngineWorker::enqueue_media(protocol::MediaCommand command, MediaHandler deliver) {
    PendingMedia          media{ std::move(command), std::move(deliver) };
    const std::lock_guard lock(mutex_);
    auto &                ids = media_slots(media.command);
    if (stopping_.load() || !media.deliver || ids.size() >= MEDIA_SLOTS_PER_QUEUE) {
        return false;
    }
    for (const auto * slots :
         { &video_submissions_, &video_controls_, &video_acquires_, &video_releases_ }) {
        if (std::ranges::find(*slots, media.id()) != slots->end()) {
            return false;
        }
    }
    ids.push_back(media.id());
    try {
        requests_.push_back(PendingRequest{ std::move(media), Clock::now() + REQUEST_TIMEOUT });
    } catch (...) {
        ids.pop_back();
        throw;
    }
    request_available_.notify_one();
    return true;
}

bool EngineWorker::enqueue(PendingRequest request) {
    const std::lock_guard lock(mutex_);
    std::erase_if(requests_, [](const PendingRequest & pending) {
        return pending.cancelled();
    });
    const auto queued = std::ranges::count_if(requests_, [](const auto & pending) {
        return !pending.is_media();
    });
    if (stopping_.load() || std::cmp_greater_equal(queued, MAX_QUEUED_REQUESTS)) {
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
        return request != nullptr &&
               std::ranges::find(request_ids, request->request_id) != request_ids.end();
    });
}

bool EngineWorker::wait_for_work() {
    std::unique_lock lock(mutex_);
    request_available_.wait(lock, [this] {
        return stopping_.load() || !requests_.empty();
    });
    return !stopping_.load();
}

std::optional<EngineWorker::PendingRequest>
EngineWorker::take_next_request(bool generation_available, bool submit_available) {
    const std::lock_guard lock(mutex_);
    const auto            now = Clock::now();
    // Media commands have their own capacity even when all chat and WebSocket slots are busy.
    const auto next = std::ranges::find_if(requests_, [&](const PendingRequest & pending) {
        return pending.is_media() ||
               (pending.is_generation() ? generation_available : submit_available) ||
               pending.cancelled() || now >= pending.deadline;
    });
    if (stopping_.load() || next == requests_.end()) {
        return std::nullopt;
    }
    auto pending = std::move(*next);
    requests_.erase(next);
    return pending;
}

void EngineWorker::prepare_requests(std::vector<InFlightRequest> & active, bool admit_generations) {
    auto generation_count =
        static_cast<std::size_t>(std::ranges::count_if(active, [](const auto & entry) {
            return entry.pending.is_generation();
        }));
    bool submit_available = std::ranges::none_of(active, [](const auto & entry) {
        return std::holds_alternative<protocol::Submit>(entry.pending.request);
    });
    while (auto pending = take_next_request(
               admit_generations && generation_count < protocol::MAX_ACTIVE_GENERATIONS,
               submit_available
           )) {
        if (pending->cancelled()) {
            continue;
        }
        if (Clock::now() >= pending->deadline) {
            fail_request(*pending, TIMEOUT_ERROR);
            continue;
        }
        if (std::ranges::any_of(active, [&](const auto & entry) {
                return entry.pending.id() == pending->id();
            })) {
            fail_request(*pending, "IPC request ID is already active", true);
            continue;
        }

        try {
            auto payload = pending->encode();
            if (payload.size() > protocol::MAX_MESSAGE_BYTES) {
                throw std::invalid_argument("IPC request exceeds the message size limit");
            }

            if (pending->is_generation()) {
                ++generation_count;
            } else if (!pending->is_media()) {
                submit_available = false;
            }
            active.push_back({ std::move(*pending), std::move(payload), 0, {} });
        } catch (const std::invalid_argument & error) {
            fail_request(*pending, error.what(), true);
        }
    }
}

void EngineWorker::retire_requests(
    std::vector<InFlightRequest> &          active,
    std::deque<protocol::EngineRequestId> & cancels
) {
    const auto now = Clock::now();
    for (auto entry = active.begin(); entry != active.end();) {
        if (!entry->pending.cancelled() && now < entry->pending.deadline) {
            ++entry;
            continue;
        }
        if (entry->pending.is_generation() && entry->unsent_payload.empty()) {
            cancels.push_back(entry->pending.id());
        }
        auto pending = std::move(entry->pending);
        entry        = active.erase(entry);
        fail_request(pending, TIMEOUT_ERROR);
    }
}

void EngineWorker::deliver_reply(
    std::vector<InFlightRequest> &          active,
    std::deque<protocol::EngineRequestId> & cancels,
    protocol::Reply                         reply
) {
    const auto & reply_id = std::visit(
        [](const auto & event) -> const protocol::EngineRequestId & {
            return event.request_id;
        },
        reply
    );
    const auto entry = std::ranges::find_if(active, [&](const auto & request) {
        return request.pending.id() == reply_id && request.unsent_payload.empty();
    });
    if (entry == active.end() || entry->pending.cancelled() ||
        Clock::now() >= entry->pending.deadline) {
        return;
    }

    if (auto * media = std::get_if<PendingMedia>(&entry->pending.request)) {
        auto pending = std::move(*media);
        active.erase(entry);
        finish_media(pending, pending.checked_reply(std::move(reply)));
        return;
    }

    try {
        if (const auto * generation = std::get_if<PendingGeneration>(&entry->pending.request)) {
            if (const auto * token = std::get_if<protocol::GeneratedToken>(&reply)) {
                engine_reply::accept_generated_token(
                    generation->request,
                    *token,
                    entry->streamed_tokens
                );
                generation->on_token(token->token_id);
                return;
            }
            if (const auto * generated = std::get_if<protocol::Generated>(&reply)) {
                engine_reply::check_generated(
                    generation->request,
                    *generated,
                    entry->streamed_tokens
                );
            } else if (!std::holds_alternative<protocol::GenerationFailure>(reply)) {
                throw std::runtime_error("Unexpected IPC reply for a generation request");
            }
        } else {
            if (auto * delta = std::get_if<protocol::Delta>(&reply)) {
                engine_reply::accept_delta(*delta, entry->last_submit_sequence);
                on_event_(std::move(*delta));
                return;
            }
            if (const auto * finished = std::get_if<protocol::Finished>(&reply)) {
                engine_reply::check_finished(*finished, entry->last_submit_sequence);
            } else {
                throw std::runtime_error("Unexpected IPC reply for a Submit request");
            }
        }
    } catch (const std::exception & error) {
        if (entry->pending.is_generation()) {
            cancels.push_back(entry->pending.id());
        }
        auto pending = std::move(entry->pending);
        active.erase(entry);
        fail_request(pending, error.what());
        return;
    }

    auto pending = std::move(entry->pending);
    active.erase(entry);
    if (const auto * generation = std::get_if<PendingGeneration>(&pending.request)) {
        if (!stopping_.load() && !pending.cancelled()) {
            if (auto * generated = std::get_if<protocol::Generated>(&reply)) {
                generation->deliver(std::move(*generated));
            } else {
                generation->deliver(std::get<protocol::GenerationFailure>(std::move(reply)));
            }
        }
    } else if (!stopping_.load()) {
        on_event_(std::get<protocol::Finished>(std::move(reply)));
    }
}

void EngineWorker::finish_media(PendingMedia & pending, protocol::MediaReply reply) {
    {
        const std::lock_guard lock(mutex_);
        std::erase(media_slots(pending.command), pending.id());
    }
    if (!stopping_.load()) {
        pending.deliver(std::move(reply));
    }
}

void EngineWorker::fail_request(PendingRequest & pending, std::string error, bool invalid_request) {
    if (stopping_.load() || pending.cancelled()) {
        return;
    }
    if (const auto * generation = std::get_if<PendingGeneration>(&pending.request)) {
        generation->deliver(protocol::GenerationFailure{ generation->request.request_id,
                                                         invalid_request,
                                                         std::move(error) });
    } else if (auto * media = std::get_if<PendingMedia>(&pending.request)) {
        const auto code =
            invalid_request ? protocol::MediaError::Invalid : protocol::MediaError::Unavailable;
        finish_media(*media, protocol::MediaFailure{ pending.id(), code });
    } else {
        on_error_(pending.id(), std::move(error));
    }
}

void EngineWorker::exchange_replies(
    EngineClient &                          client,
    std::vector<InFlightRequest> &          active,
    std::deque<protocol::EngineRequestId> & cancels
) {
    for (auto & entry : active) {
        if (!entry.unsent_payload.empty() && client.try_send(entry.unsent_payload)) {
            entry.unsent_payload.clear();
        }
    }

    if (active.empty() && cancels.empty()) {
        return;
    }
    std::optional<protocol::Reply> reply;
    try {
        reply = client.receive(REPLY_POLL_INTERVAL);
    } catch (const std::invalid_argument & error) {
        std::fprintf(stderr, "WARNING: Invalid engine reply: %s\n", error.what());
    }
    if (reply && !stopping_.load()) {
        deliver_reply(active, cancels, std::move(*reply));
    }
}

void EngineWorker::process_requests(std::string endpoint) {
    EngineClient                 client(std::move(endpoint));
    std::vector<InFlightRequest> active;
    // One WebSocket submission and each of the four independent media queues.
    active.reserve(protocol::MAX_ACTIVE_GENERATIONS + 1 + 4 * MEDIA_SLOTS_PER_QUEUE);
    std::deque<protocol::EngineRequestId> cancels;

    const auto send_cancels = [&] {
        while (!cancels.empty() &&
               client.try_send(protocol::encode(protocol::CancelGeneration{ cancels.front() }))) {
            cancels.pop_front();
        }
    };

    while (!stopping_.load()) {
        if (active.empty() && cancels.empty() && !wait_for_work()) {
            break;
        }
        try {
            retire_requests(active, cancels);
            send_cancels();
            // A cancellation must be queued on the same socket before reusing its engine slot.
            prepare_requests(active, cancels.empty());
            exchange_replies(client, active, cancels);
        } catch (const zmq::error_t & error) {
            if (error.num() == EINTR) {
                continue;
            }
            client.reset();
            cancels.clear();
            for (auto & entry : active) {
                fail_request(entry.pending, error.what());
            }
            active.clear();
        }
    }

    for (const auto & entry : active) {
        if (entry.pending.is_generation() && entry.unsent_payload.empty()) {
            cancels.push_back(entry.pending.id());
        }
    }
    try {
        send_cancels();
    } catch (const zmq::error_t & error) {
        std::fprintf(
            stderr,
            "WARNING: Could not cancel engine requests during shutdown: %s\n",
            error.what()
        );
    }
}

}  // namespace duckinfer
