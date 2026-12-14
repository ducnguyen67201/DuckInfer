#ifndef DUCKINFER_SERVER_ENGINE_PROCESS_HPP
#define DUCKINFER_SERVER_ENGINE_PROCESS_HPP

#include "model/cpu/memory_options.hpp"
#include "model/device.hpp"

#include <memory>
#include <optional>
#include <string>

namespace duckinfer {

class EngineProcess {
  public:
    static void initialize(int argc, char ** argv);

    explicit EngineProcess(const std::optional<std::string> & model_source = std::nullopt,
                           model::DeviceSpec                  device       = {},
                           bool                               log_kv_cache = false,
                           bool                               verbose      = false,
                           model::cpu::MemoryOptions          memory       = {});
    ~EngineProcess();

    const std::string & endpoint() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_SERVER_ENGINE_PROCESS_HPP
