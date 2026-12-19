#include "engine/model_runner.hpp"
#include "model/checkpoint.hpp"

#include <chrono>
#include <iostream>
#include <memory>
#include <string_view>
#include <vector>

int main(int argc, char ** argv) {
    using namespace duckinfer;
    using Clock = std::chrono::steady_clock;
    using Ms    = std::chrono::duration<double, std::milli>;
    if (argc != 3) {
        return 2;
    }
    for (auto format :
         { model::WeightFormat::Fp32, model::WeightFormat::Int8, model::WeightFormat::Int4 }) {
        if (model::weight_format_name(format) != argv[2]) {
            continue;
        }
        auto        checkpoint = std::make_unique<model::Checkpoint>(argv[1]);
        ModelRunner runner(*checkpoint, { .kind = model::DeviceKind::Cpu }, format);
        checkpoint.reset();
        const std::vector<std::vector<std::uint32_t>> prompts = {
            { 9707, 11 },
            { 785, 6722 },
            { 16, 10, 16, 28 },
            { 151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198 }
        };
        const SamplingConfig greedy{ .temperature = 0 };
        runner.generate(prompts.front(), 3, greedy);
        for (const auto & prompt : prompts) {
            auto                       begin   = Clock::now();
            auto                       request = runner.start_generation(prompt, 5, greedy);
            auto                       step    = request.advance();
            auto                       first   = Clock::now();
            std::vector<std::uint32_t> tokens{ step.token_id };
            while (!step.finished) {
                step = request.advance();
                tokens.push_back(step.token_id);
            }
            auto end = Clock::now();
            std::cout << argv[2] << " " << Ms(first - begin).count() << " "
                      << Ms(end - first).count();
            for (auto token : tokens) {
                std::cout << " " << token;
            }
            std::cout << std::endl;
        }
        return 0;
    }
    return 2;
}
