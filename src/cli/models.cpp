#include "models.hpp"

#include "format_bytes.hpp"
#include "model/hugging_face_checkpoint.hpp"
#include "progress_bar.hpp"

#include <cstddef>
#include <optional>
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

ProgressUpdate describe_removal(std::size_t removed, std::size_t total) {
    return {
        .detail   = std::to_string(removed) + '/' + std::to_string(total) + " entries",
        .fraction = static_cast<double>(removed) / static_cast<double>(total),
    };
}

void remove_model(std::string_view model_id, std::ostream & out) {
    std::optional<ProgressBar> bar;
    std::size_t                entry_count = 0;
    const auto                 on_progress = [&](std::size_t removed, std::size_t total) {
        if (!bar) {
            bar.emplace("Removing " + std::string(model_id), "...");
            entry_count = total;
        }
        if (removed < total && bar->update_due()) {
            bar->update(describe_removal(removed, total));
        }
    };
    if (!model::remove_cached_model(model_id, model::default_checkpoint_cache(), on_progress)) {
        throw std::runtime_error("No cached model found for " + std::string(model_id) + '.');
    }
    if (bar) {
        bar->finish(describe_removal(entry_count, entry_count));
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
