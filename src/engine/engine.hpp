#ifndef DUCKINFER_ENGINE_ENGINE_HPP
#define DUCKINFER_ENGINE_ENGINE_HPP

namespace duckinfer {

class Scheduler {};

class ModelRunner {};

class Engine {
  private:
    Scheduler   scheduler_;
    ModelRunner model_runner_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_ENGINE_HPP
