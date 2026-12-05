#ifndef DUCKINFER_ENGINE_ENGINE_HPP
#define DUCKINFER_ENGINE_ENGINE_HPP

#include "model_runner.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <zmq.hpp>

namespace duckinfer {

class Scheduler {};

class EngineEndpoint {
  public:
    EngineEndpoint();
    explicit EngineEndpoint(const std::string & endpoint);

    std::string bound_address() const;

    void serve(std::string_view response_text, const ModelRunner * model_runner, bool print_submit = false);

  private:
    void bind(std::string_view endpoint);

    zmq::context_t context_;
    zmq::socket_t  socket_{ context_, zmq::socket_type::router };
};

class Engine {
  public:
    explicit Engine(const std::string & endpoint);

    void        run(bool print_submit = false);
    static void run_supervised(std::optional<ModelRunner> model_runner = std::nullopt);

  private:
    explicit Engine(std::optional<ModelRunner> model_runner);

    EngineEndpoint             engine_endpoint_;
    Scheduler                  scheduler_;
    std::optional<ModelRunner> model_runner_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_ENGINE_HPP
