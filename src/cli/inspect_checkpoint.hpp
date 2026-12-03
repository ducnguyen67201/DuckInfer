#ifndef DUCKINFER_CLI_INSPECT_CHECKPOINT_HPP
#define DUCKINFER_CLI_INSPECT_CHECKPOINT_HPP

#include <filesystem>
#include <iosfwd>

namespace duckinfer::cli {

void inspect_checkpoint(const std::filesystem::path & directory, std::ostream & out);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_INSPECT_CHECKPOINT_HPP
