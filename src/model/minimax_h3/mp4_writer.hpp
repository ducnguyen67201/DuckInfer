#ifndef DUCKINFER_MODEL_MINIMAX_H3_MP4_WRITER_HPP
#define DUCKINFER_MODEL_MINIMAX_H3_MP4_WRITER_HPP

#include "model/minimax_h3/decoders.hpp"
#include "storage/filesystem.hpp"

#include <filesystem>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

namespace duckinfer::model::h3 {

// Accept one complete pair of tracks. The caller owns the new private file after finish().
class Mp4Writer {
  public:
    explicit Mp4Writer(const std::filesystem::path & output);
    void write(const VideoFrames & frames, const AudioSamples & samples);
    void finish(std::stop_token stop = {});

  private:
    std::filesystem::path                      output_;
    std::unique_ptr<storage::StagingDirectory> scratch_;
    std::string                                dimensions_;
};

namespace detail {
// Shared by the writer and the offline round-trip test. No shell or command string.
enum class MediaTool {
    FFmpeg,
    FFprobe
};
void run_media_tool(MediaTool tool, std::vector<std::string> arguments, std::stop_token stop = {});
}  // namespace detail

}  // namespace duckinfer::model::h3

#endif
