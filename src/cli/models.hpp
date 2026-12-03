#ifndef DUCKINFER_CLI_MODELS_HPP
#define DUCKINFER_CLI_MODELS_HPP

#include <iosfwd>
#include <span>

namespace duckinfer::cli {

bool manage_models(std::span<const char * const> arguments, std::ostream & out);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_MODELS_HPP
