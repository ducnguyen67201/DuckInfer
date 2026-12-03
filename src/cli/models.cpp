#include "models.hpp"

#include "format_bytes.hpp"
#include "model/hugging_face_checkpoint.hpp"

#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace duckinfer::cli {
namespace {

void print_cached_models(std::ostream & out) {
    const auto models = model::list_cached_models(model::default_checkpoint_cache());
    if (models.empty()) {
        out << "No cached models.\n";
        return;
    }

    constexpr std::string_view BULLET = "\xE2\x80\xA2";
    out << "Cached models (" << models.size() << ")\n";
    for (const auto & entry : models) {
        out << '\n' << BULLET << ' ' << entry.model_id << "\n  Size       ";
        if (entry.size_bytes < BYTES_PER_KIB) {
            out << entry.size_bytes << " bytes\n";
        } else {
            out << format_bytes(static_cast<double>(entry.size_bytes)) << " (" << entry.size_bytes << " bytes)\n";
        }

        std::string_view label = entry.revisions.size() == 1 ? "  Revision   " : "  Revisions  ";
        for (const auto & revision : entry.revisions) {
            out << label << revision << '\n';
            label = "             ";
        }
    }
}

void remove_model(std::string_view model_id, std::ostream & out) {
    if (!model::remove_cached_model(model_id, model::default_checkpoint_cache())) {
        throw std::runtime_error("No cached model found for " + std::string(model_id) + '.');
    }
    out << "Removed cached model " << model_id << ".\n";
}

}  // namespace

bool manage_models(std::span<const char * const> arguments, std::ostream & out) {
    if (arguments.size() == 1 && std::string_view{ arguments[0] } == "list") {
        print_cached_models(out);
        return true;
    }
    if (arguments.size() == 2 && std::string_view{ arguments[0] } == "remove") {
        remove_model(arguments[1], out);
        return true;
    }
    return false;
}

}  // namespace duckinfer::cli
