#ifndef DUCKINFER_CLI_GENERATE_TOKENS_HPP
#define DUCKINFER_CLI_GENERATE_TOKENS_HPP

#include <iosfwd>
#include <span>

namespace duckinfer::cli {

void generate_tokens(std::span<const char * const> arguments, std::ostream & out);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_GENERATE_TOKENS_HPP
