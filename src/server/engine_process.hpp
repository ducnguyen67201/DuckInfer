#ifndef DUCKINFER_SERVER_ENGINE_PROCESS_HPP
#define DUCKINFER_SERVER_ENGINE_PROCESS_HPP

#include "model/cpu/memory_options.hpp"
#include "model/device.hpp"
#include "model/weight_format.hpp"
#include "served_model.hpp"

#include <memory>
#include <optional>
#include <string>

namespace duckinfer {

// Starts the engine as a child process and waits for its loopback address.
// Destruction stops the child and joins the thread that monitors it.
class EngineProcess {
  public:
    // Pass the original program arguments to libuv before launching a child.
    static void initialize(int argc, char ** argv);

    explicit EngineProcess(
        const std::optional<std::string> & model_source = std::nullopt,
        model::DeviceSpec                  device       = {},
        bool                               log_kv_cache = false,
        bool                               verbose      = false,
        model::cpu::MemoryOptions          memory       = {},
        model::WeightFormat                format       = model::WeightFormat::Fp32
    );
    ~EngineProcess();

    // Copy the address if it must outlive this EngineProcess.
    const std::string &                endpoint() const;
    const std::optional<ServedModel> & served_model() const;
    // False once the supervisor has observed the child exit.
    bool                               running() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_SERVER_ENGINE_PROCESS_HPP
