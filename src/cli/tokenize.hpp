#ifndef DUCKINFER_CLI_TOKENIZE_HPP
#define DUCKINFER_CLI_TOKENIZE_HPP

#include <iosfwd>

namespace duckinfer::cli {

struct TokenizeArguments;

void tokenize_text(const TokenizeArguments & arguments, std::ostream & out);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_TOKENIZE_HPP
