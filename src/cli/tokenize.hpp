#ifndef DUCKINFER_CLI_TOKENIZE_HPP
#define DUCKINFER_CLI_TOKENIZE_HPP

#include <iosfwd>

namespace duckinfer::cli {

struct TokenizeArguments;

// Encode the supplied text, then write its decoded form alone or alongside the IDs as JSON.
void tokenize_text(const TokenizeArguments & arguments, std::ostream & out);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_TOKENIZE_HPP
