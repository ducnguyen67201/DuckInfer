#ifndef DUCKINFER_CLI_GENERATE_TOKENS_HPP
#define DUCKINFER_CLI_GENERATE_TOKENS_HPP

#include <iosfwd>
#include <span>

namespace duckinfer::cli {

// Run a standalone prompt supplied as token IDs and write the generated IDs as JSON.
// Return false when the invocation needs a usage diagnostic.
bool generate_tokens(std::span<const char * const> arguments, std::ostream & out);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_GENERATE_TOKENS_HPP
