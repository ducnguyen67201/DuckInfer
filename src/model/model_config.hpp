#ifndef DUCKINFER_MODEL_MODEL_CONFIG_HPP
#define DUCKINFER_MODEL_MODEL_CONFIG_HPP

#include "pipeline_registry.hpp"

#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace duckinfer::model {

// Only the settings needed to tokenize. All data survives the local metadata reader.
struct ModelConfig {
    std::filesystem::path    tokenizer_file;
    TextProfile              text_profile = PLAIN_TEXT;
    std::vector<std::string> additional_special_tokens;

    // Check the pipeline folder and vocabulary immediately before the loader opens the file.
    std::filesystem::path checked_pipeline_vocabulary() const;
};

// A local pipeline declaration borrows its trusted spec for the duration of inspection.
// Each operation validates only the components it consumes.
class PipelineMetadata {
  public:
    explicit PipelineMetadata(
        const std::filesystem::path & root,
        PipelineRegistry              registry = pipeline_registry()
    );

    const PipelineSpec & spec() const { return spec_; }

    nlohmann::json read_component(const PipelineComponent & component) const;
    void           reject_unknown_components() const;

  private:
    std::filesystem::path root_;
    nlohmann::json        index_;
    const PipelineSpec &  spec_;
};

// Only a missing index permits the ordinary tokenizer.json path.
ModelConfig local_tokenization_config(
    const std::filesystem::path & root,
    PipelineRegistry              registry = pipeline_registry()
);

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_MODEL_CONFIG_HPP
