#ifndef DUCKINFER_CLI_MODELS_HPP
#define DUCKINFER_CLI_MODELS_HPP

#include "../terminal_color.hpp"

#include <iosfwd>
#include <span>

namespace duckinfer::cli {

// List cached models or remove a model by ID. Return false for an unrecognized invocation.
bool manage_models(
    std::span<const char * const>   arguments,
    std::ostream &                  out,
    const terminal_color::Palette & palette
);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_MODELS_HPP
