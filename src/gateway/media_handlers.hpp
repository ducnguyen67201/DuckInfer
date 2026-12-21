#ifndef DUCKINFER_GATEWAY_MEDIA_HANDLERS_HPP
#define DUCKINFER_GATEWAY_MEDIA_HANDLERS_HPP

#include "generation_request.hpp"
#include "transport/http_message.hpp"

namespace duckinfer {

// Keep these placeholders out of the served routes until their pipelines can accept jobs.
// Even a streaming request gets one error response without starting any engine work.
class ImageHandler {
  public:
    [[nodiscard]] static HttpResponse reply([[maybe_unused]] const GenerationRequest & request) {
        // TODO: Validate image options and submit the prompt to an image pipeline.
        return http_error_response(HttpStatus::BadRequest, "Unsupported task 'generate_image'");
    }
};

class VideoHandler {
  public:
    [[nodiscard]] static HttpResponse reply([[maybe_unused]] const GenerationRequest & request) {
        // TODO: Submit one video job that keeps frames and any audio in sync.
        return http_error_response(HttpStatus::BadRequest, "Unsupported task 'generate_video'");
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
