#ifndef DUCKINFER_GATEWAY_MEDIA_HANDLERS_HPP
#define DUCKINFER_GATEWAY_MEDIA_HANDLERS_HPP

#include "generation_request.hpp"
#include "model_router.hpp"
#include "protocol/messages.hpp"
#include "transport/http_message.hpp"

#include <filesystem>
#include <functional>
#include <string>

namespace duckinfer {

class EngineWorker;

// One command gets one reply on the gateway I/O thread. Jobs survive HTTP disconnects.
// Only a server with a video executor may bind this route. The worker and I/O context
// must outlive callbacks. Only the launcher supplies the shared session root.
// An empty root keeps the other operations available without file delivery.
class VideoHandler {
  public:
    using Deliver = std::function<void(protocol::MediaReply)>;
    using Enqueue = std::function<bool(protocol::MediaCommand, Deliver)>;

    static ServedRoute bind(
        std::string               public_id,
        EngineWorker &            worker,
        boost::asio::io_context & io,
        std::filesystem::path     session_root = {}
    );
    static ServedRoute bind(
        std::string               public_id,
        Enqueue                   enqueue,
        boost::asio::io_context & io,
        std::filesystem::path     session_root = {}
    );
};

// Keep the image and audio placeholders out of served routes until their pipelines can accept jobs.
class ImageHandler {
  public:
    [[nodiscard]] static HttpResponse reply([[maybe_unused]] const GenerationRequest & request) {
        // TODO: Validate image options and submit the prompt to an image pipeline.
        return http_error_response(HttpStatus::BadRequest, "Unsupported task 'generate_image'");
    }
};

class AudioHandler {
  public:
    [[nodiscard]] static HttpResponse reply([[maybe_unused]] const GenerationRequest & request) {
        // TODO: Validate audio options and submit a standalone audio job.
        return http_error_response(HttpStatus::BadRequest, "Unsupported task 'generate_audio'");
    }
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_MEDIA_HANDLERS_HPP
