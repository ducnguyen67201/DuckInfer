#ifndef DUCKINFER_CLI_INSPECT_CHECKPOINT_HPP
#define DUCKINFER_CLI_INSPECT_CHECKPOINT_HPP

#include <filesystem>
#include <iosfwd>

namespace duckinfer::cli {

// Inspect a local pipeline without resolving a Hub ID or opening weights.
void inspect_pipeline_metadata(const std::filesystem::path & source, std::ostream & out);

// Write the model configuration and tensor metadata as JSON for checkpoint inspection.
void inspect_checkpoint(const std::filesystem::path & source, std::ostream & out);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_INSPECT_CHECKPOINT_HPP
