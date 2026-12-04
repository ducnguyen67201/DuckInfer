#ifndef DUCKINFER_SERVER_ENGINE_PROCESS_HPP
#define DUCKINFER_SERVER_ENGINE_PROCESS_HPP

#include <memory>
#include <optional>
#include <string>

namespace duckinfer {

class EngineProcess {
  public:
    static void initialize(int argc, char ** argv);

    explicit EngineProcess(const std::optional<std::string> & model = std::nullopt);
    ~EngineProcess();

    const std::string & endpoint() const;

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_SERVER_ENGINE_PROCESS_HPP
