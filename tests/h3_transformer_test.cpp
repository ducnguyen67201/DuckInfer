#include "checkpoint_fixture.hpp"
#include "h3/transformer_fixture.hpp"
#include "model/minimax_h3/transformer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>

namespace {

using namespace duckinfer::model::h3;
using duckinfer::test::expect;
using duckinfer::test::TemporaryDirectory;

constexpr std::size_t WEIGHT_LIMIT = 3072;
constexpr Times       TIMES{ 0.125F, 0.75F };

Rows input(std::size_t width, std::size_t seed) {
    Rows result{ 2, width, {} };
    for (std::size_t i = 0; i < 2 * width; ++i) {
        const int value = static_cast<int>((i * 7 + seed) % 37) - 18;
        result.values.push_back(static_cast<float>(value) / 16);
    }
    return result;
}

struct Inputs {
    PromptFeatures text = input(8, 3);
    Latents        latents{ input(96, 23), input(32, 11) };
    Layout         layout{ { 1, 1, 2, 2, 0, 0 },
                           { { 0, 0, 0 },
                             { 1, 0, 0 },
                             { 2, 0, -1.25 },
                             { 2, 0, 1.375 },
                             { 2.5, 0.75, 1 },
                             { 4.75, -0.25, 2 } } };
    Times          times = TIMES;

    AVPrediction predict(H3Transformer & model, std::stop_token stop = {}) const {
        return model.predict(text, latents, layout, times, stop);
    }
};

// Frozen FP64 scalar reference for Diffusers 64e6f041, transformer_minimax_h3.py.
// Independent per-head attention used the complete exp(Q K^T / 4) matrix and explicit
// text/video/audio parameter slices [48:96], [0:48], [96:144] at their respective times.
// Both stacks include the text refiner, output RMSNorm, time modulation and both heads.
constexpr std::array<float, 192> VIDEO_ONE = {
    -0.246955400F, -0.349718714F, -0.865601373F, 0.153098866F,  0.120984124F,  0.060929636F,
    0.600874981F,  -0.692069321F, 0.363103575F,  0.432460209F,  -0.139249912F, -0.382703145F,
    0.410046008F,  -0.025183332F, 0.036590584F,  0.390152562F,  0.236195857F,  0.227447866F,
    -0.062533949F, 0.480878187F,  -0.082808396F, -0.523691880F, 0.341644247F,  0.501317535F,
    -0.471186157F, -0.641987221F, -0.287312947F, 0.666103060F,  -0.604023665F, 0.345518808F,
    0.510523168F,  -0.109962284F, -0.378326684F, 0.157765646F,  -0.349962880F, 0.003959630F,
    -0.426935538F, -0.239669443F, -0.045729137F, 0.710081426F,  0.273385677F,  -0.628406112F,
    -0.454775767F, 0.314650992F,  -0.554053430F, 0.273646862F,  -0.061743993F, -0.648300643F,
    -0.512937049F, 0.242471343F,  0.133897259F,  -0.046044771F, 0.016098256F,  -0.144854812F,
    0.035995988F,  -0.011286397F, -0.171066938F, -0.005252393F, 0.343243620F,  0.020570924F,
    0.551043355F,  0.296716641F,  -0.402451971F, -0.142714882F, 0.084065218F,  0.229685026F,
    -0.004114307F, 0.265619665F,  -0.321554153F, -1.028143141F, 0.370325189F,  -0.627700925F,
    0.438303764F,  -0.099035508F, -0.162778233F, -0.480942146F, 0.106748988F,  -0.633647005F,
    0.110087380F,  -0.047081270F, -0.076602211F, -0.138279040F, -0.037152356F, -0.313362698F,
    -0.874741747F, 0.189069676F,  -0.089405079F, 0.366437533F,  -0.458207752F, 0.861096099F,
    0.711541770F,  0.451117152F,  -0.499920303F, 0.420551265F,  -0.036415766F, -0.243768153F,
    -0.391028896F, -0.415417519F, -0.393866845F, 0.489268119F,  0.013501307F,  -0.624096912F,
    0.483750207F,  -0.602332000F, -0.056126962F, 0.762436821F,  -0.899622065F, -0.812062401F,
    1.127350429F,  -0.261507048F, -0.672539440F, 0.463636359F,  0.323951378F,  0.151297648F,
    -0.574651569F, 0.247916214F,  -0.173895882F, -0.546483514F, 0.516115893F,  0.390824964F,
    -0.656391335F, -1.108545727F, 0.245710574F,  0.473894675F,  -0.281939736F, 1.403582031F,
    1.143762534F,  0.148591979F,  -0.172671164F, -0.474068867F, -0.345606109F, -0.123579206F,
    0.563033237F,  -0.217805084F, -0.257872856F, 0.474835833F,  0.341998724F,  -0.435704734F,
    0.493604021F,  -0.444576578F, -0.485297562F, 0.409710763F,  -0.400762184F, -0.028092298F,
    -0.455773345F, 0.153666726F,  0.480137961F,  0.164033099F,  -0.585923658F, -0.857146495F,
    -0.771266027F, 0.922946020F,  -0.165083331F, 0.298499913F,  -0.286016769F, -0.510881485F,
    0.461215843F,  -0.176149415F, -0.644381389F, 0.572657225F,  0.680171364F,  0.521577158F,
    -0.114069631F, 0.074903719F,  -0.086933466F, -0.875791679F, 0.208735462F,  -0.289392437F,
    0.385552281F,  -0.277846669F, -0.794183382F, -0.515669284F, 0.386060360F,  -0.392784295F,
    -0.539044846F, -0.019058859F, 0.167298532F,  0.175774128F,  -0.263137286F, -0.038591346F,
    -0.831031140F, -0.094836661F, -0.372966149F, -0.269180786F, -0.173426401F, 1.015288318F,
    -0.095778857F, 0.731080598F,  -0.090138140F, 0.306259933F,  -0.220976521F, -0.280826929F,
};

constexpr std::array<float, 64> AUDIO_ONE = {
    -0.018388133F, 0.987491824F,  0.023753368F,  0.466497894F,  -0.779029558F, -0.353782517F,
    -0.520460268F, 0.483699866F,  0.286537950F,  1.116305982F,  -0.214585626F, 0.443324720F,
    0.523981319F,  -0.160969700F, 0.042368970F,  -0.723770227F, -0.015293815F, -0.133612447F,
    -0.538756777F, 0.266747110F,  0.722323718F,  -0.713400536F, -0.065895675F, 0.780688788F,
    -0.212085645F, 0.035569166F,  -0.365341032F, -0.519113803F, 0.542396323F,  -0.279580242F,
    -0.393481259F, -0.003755086F, 0.300883791F,  0.957890230F,  0.091762772F,  -0.506624509F,
    -0.907519238F, 0.007598513F,  -0.694986000F, 0.211547689F,  0.279660570F,  1.013778444F,
    0.008599513F,  0.718935615F,  -0.042182270F, -0.213828199F, -0.508204117F, -0.107792157F,
    -0.611182882F, 0.029989160F,  -0.022418565F, 0.554520299F,  0.155401101F,  -0.186052093F,
    0.680024242F,  0.524765793F,  -0.174594380F, 0.027670813F,  -0.378345743F, -0.616545334F,
    0.471680634F,  -0.724985531F, -0.658117602F, -0.523186287F,
};

constexpr std::array<float, 192> VIDEO_TWO = {
    -0.251482288F, -0.349962465F, -0.869677941F, 0.158893190F,  0.119657469F,  0.066425069F,
    0.600615864F,  -0.685668747F, 0.365449874F,  0.444746506F,  -0.130425779F, -0.383954538F,
    0.406379840F,  -0.032176779F, 0.024724156F,  0.384059205F,  0.243523511F,  0.212832491F,
    -0.064065470F, 0.495330948F,  -0.093609386F, -0.513898496F, 0.333749693F,  0.501494395F,
    -0.478281487F, -0.636480451F, -0.289686460F, 0.673016589F,  -0.614349598F, 0.360827611F,
    0.514566060F,  -0.116015481F, -0.383588048F, 0.151545772F,  -0.341753633F, -0.006258447F,
    -0.424608455F, -0.240458825F, -0.055228733F, 0.710361948F,  0.263518245F,  -0.638292196F,
    -0.458242407F, 0.305338645F,  -0.541876960F, 0.268027327F,  -0.072255987F, -0.645493277F,
    -0.503968355F, 0.244029858F,  0.122874961F,  -0.052191085F, 0.015406097F,  -0.158343084F,
    0.030300241F,  -0.007792439F, -0.170822579F, -0.010094816F, 0.337045490F,  0.029558657F,
    0.561195193F,  0.287652070F,  -0.408812729F, -0.140879513F, 0.092330709F,  0.217860101F,
    -0.005624093F, 0.264489658F,  -0.316659567F, -1.018266249F, 0.388707765F,  -0.621163771F,
    0.437371247F,  -0.098817708F, -0.163147310F, -0.469014193F, 0.106712325F,  -0.634864773F,
    0.100534316F,  -0.053263597F, -0.087786046F, -0.138006234F, -0.041448501F, -0.320849476F,
    -0.888813017F, 0.188502621F,  -0.087851242F, 0.362464385F,  -0.461193159F, 0.873706327F,
    0.713535919F,  0.445495399F,  -0.496447271F, 0.427690869F,  -0.038344814F, -0.245246508F,
    -0.391068325F, -0.420258375F, -0.393423982F, 0.488196168F,  0.011106414F,  -0.621564603F,
    0.482749273F,  -0.594492529F, -0.052237024F, 0.768159237F,  -0.896369894F, -0.811887125F,
    1.129576296F,  -0.265466808F, -0.677004196F, 0.457727694F,  0.336199135F,  0.134545305F,
    -0.577099254F, 0.256381156F,  -0.179882596F, -0.538508058F, 0.506399011F,  0.387560197F,
    -0.656893779F, -1.111482564F, 0.245848525F,  0.474176456F,  -0.285163350F, 1.416816131F,
    1.141740185F,  0.154868748F,  -0.172765966F, -0.480658099F, -0.333926835F, -0.129698614F,
    0.568169223F,  -0.214861973F, -0.254563499F, 0.469098565F,  0.330774830F,  -0.438685820F,
    0.498313044F,  -0.456775013F, -0.476311235F, 0.411644712F,  -0.409006654F, -0.016995725F,
    -0.444064164F, 0.153563122F,  0.472447198F,  0.167951480F,  -0.586402583F, -0.870813175F,
    -0.774531754F, 0.922188025F,  -0.168981135F, 0.295492136F,  -0.290081047F, -0.504935035F,
    0.455052593F,  -0.185141200F, -0.648202474F, 0.573341922F,  0.676286762F,  0.513695014F,
    -0.116251900F, 0.075453204F,  -0.086471777F, -0.868819446F, 0.215416489F,  -0.280318043F,
    0.384346815F,  -0.282614417F, -0.804400054F, -0.516537069F, 0.377936239F,  -0.390432987F,
    -0.533765471F, -0.022614252F, 0.159939319F,  0.179869546F,  -0.258629617F, -0.039611010F,
    -0.839377339F, -0.093015259F, -0.365678124F, -0.266271537F, -0.170582917F, 1.017315187F,
    -0.103142483F, 0.727798416F,  -0.077848818F, 0.305198647F,  -0.224089923F, -0.279729862F,
};

constexpr std::array<float, 64> AUDIO_TWO = {
    -0.024233191F, 0.989926139F,  0.023547127F,  0.470002254F,  -0.791948660F, -0.355639228F,
    -0.521198302F, 0.460687032F,  0.309206415F,  1.129902749F,  -0.185053214F, 0.458894912F,
    0.520121867F,  -0.160550706F, 0.017043763F,  -0.722327874F, -0.020756325F, -0.135310732F,
    -0.513520285F, 0.282083307F,  0.714826716F,  -0.712667486F, -0.059746072F, 0.793976398F,
    -0.208704275F, 0.050394982F,  -0.381715607F, -0.531133243F, 0.522555355F,  -0.308695244F,
    -0.380352869F, -0.037183358F, 0.271646405F,  0.948976747F,  0.104700042F,  -0.488349114F,
    -0.905074435F, -0.015228828F, -0.694294482F, 0.211862939F,  0.288542057F,  1.039724864F,
    0.019106581F,  0.722092507F,  -0.027859582F, -0.224555174F, -0.515697350F, -0.145181673F,
    -0.606045228F, 0.043429421F,  -0.025117874F, 0.559334859F,  0.182826336F,  -0.200035285F,
    0.675539997F,  0.550970775F,  -0.181705729F, 0.035009205F,  -0.414269376F, -0.614004328F,
    0.459911939F,  -0.743849018F, -0.642424676F, -0.532051357F,
};

void compare(const Rows & actual, std::span<const float> expected, std::string_view stage) {
    expect(
        actual.count == 2 && actual.width == expected.size() / 2 &&
            actual.values.size() == expected.size(),
        std::string(stage) + " shape mismatch"
    );
    float       maximum = 0;
    std::size_t first   = expected.size();
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto error = std::isfinite(actual.values[i]) ?
                               std::abs(expected[i] - actual.values[i]) :
                               std::numeric_limits<float>::infinity();
        maximum          = std::max(maximum, error);
        if (error > 1e-5F + 1e-5F * std::abs(expected[i]) && first == expected.size()) {
            first = i;
        }
    }
    if (first != expected.size()) {
        throw std::runtime_error(
            std::string(stage) + " first mismatch at " + std::to_string(first) +
            ", max absolute error " + std::to_string(maximum)
        );
    }
}

template <typename Error, typename Operation>
void expect_failure(Operation operation, std::string_view reason) {
    try {
        operation();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error(std::string(reason));
}

void test_one_block() {
    const TemporaryDirectory dir;
    h3_fixture::write_transformer_stack(dir.path(), 1);
    H3Transformer model(dir.path(), WEIGHT_LIMIT);
    const auto    prediction = Inputs{}.predict(model);
    compare(prediction.video, VIDEO_ONE, "one block video");
    compare(prediction.audio, AUDIO_ONE, "one block audio");
}

void test_stack(H3Transformer & model) {
    Inputs     inputs;
    const auto original   = inputs.latents;
    const auto prediction = inputs.predict(model);
    compare(prediction.video, VIDEO_TWO, "two blocks video");
    compare(prediction.audio, AUDIO_TWO, "two blocks audio");
    expect(
        inputs.latents.video.values == original.video.values &&
            inputs.latents.audio.values == original.audio.values,
        "Prediction changed a latent array"
    );

    inputs.text.values[0] += 1.0F;
    const auto changed = inputs.predict(model);
    expect(
        prediction.video.values != changed.video.values &&
            prediction.audio.values != changed.audio.values,
        "Both heads must attend to the prompt"
    );
    inputs.times     = { 0, 0 };
    const auto first = inputs.predict(model);
    expect(
        first.video.values != changed.video.values && first.audio.values != changed.audio.values,
        "Equal schedule times did not condition both heads"
    );
}

void test_rejections(H3Transformer & model) {
    std::stop_source source;
    source.request_stop();
    expect_failure<std::runtime_error>(
        [&] {
            Inputs{}.predict(model, source.get_token());
        },
        "Ignored cancellation"
    );
    const auto invalid = [&](auto change, std::string_view reason) {
        Inputs inputs;
        change(inputs);
        expect_failure<std::invalid_argument>(
            [&] {
                inputs.predict(model);
            },
            reason
        );
    };
    invalid(
        [](Inputs & x) {
            x.text.values.pop_back();
        },
        "Truncated text accepted"
    );
    invalid(
        [](Inputs & x) {
            x.latents.video.width = 24;
        },
        "Unpatched video accepted"
    );
    invalid(
        [](Inputs & x) {
            x.latents.audio.count = std::numeric_limits<std::size_t>::max();
        },
        "Overflowing audio dimensions accepted"
    );
    invalid(
        [](Inputs & x) {
            x.layout.tags[2] = 0;
        },
        "Mislabeled audio accepted"
    );
    invalid(
        [](Inputs & x) {
            x.layout.positions.pop_back();
        },
        "Short positions accepted"
    );
    invalid(
        [](Inputs & x) {
            x.layout.positions[1][2] = std::numeric_limits<double>::infinity();
        },
        "Infinite position accepted"
    );
    invalid(
        [](Inputs & x) {
            x.times.video = -1;
        },
        "Negative time accepted"
    );
    invalid(
        [](Inputs & x) {
            x.times.audio = std::numeric_limits<float>::quiet_NaN();
        },
        "NaN time accepted"
    );

    Inputs bad;
    bad.latents.audio.values[0] = std::numeric_limits<float>::infinity();
    expect_failure<std::runtime_error>(
        [&] {
            bad.predict(model);
        },
        "Infinite input accepted"
    );
}

void test_checkpoint_errors(const std::filesystem::path & dir) {
    expect_failure<std::runtime_error>(
        [&] {
            H3Transformer limited(dir, WEIGHT_LIMIT - 1);
            Inputs{}.predict(limited);
        },
        "Exceeded weight limit"
    );

    duckinfer::test::write_file(dir / "config.json", std::string(1024 * 1024 + 1, ' '));
    expect_failure<std::invalid_argument>(
        [&] {
            H3Transformer model(dir, WEIGHT_LIMIT);
        },
        "Oversized config accepted"
    );
    auto config       = h3_fixture::transformer_config(2);
    config["ffn_dim"] = 12;
    duckinfer::test::write_file(dir / "config.json", config.dump());
    expect_failure<std::runtime_error>(
        [&] {
            H3Transformer model(dir, WEIGHT_LIMIT);
            Inputs{}.predict(model);
        },
        "Misshaped SwiGLU weights accepted"
    );

    config["rope_freq_dim"] = 3;
    duckinfer::test::write_file(dir / "config.json", config.dump());
    expect_failure<std::invalid_argument>(
        [&] {
            H3Transformer model(dir, WEIGHT_LIMIT);
        },
        "Rotary width exceeded head width"
    );
}

void test_nonfinite_prediction() {
    const TemporaryDirectory dir;
    h3_fixture::write_transformer(dir.path());
    // The last tensor in the fixture is the FP32 audio output bias.
    std::fstream file(
        dir.path() / "diffusion_pytorch_model.safetensors",
        std::ios::binary | std::ios::in | std::ios::out
    );
    file.seekp(-4, std::ios::end);
    file.write("\x00\x00\xc0\x7f", 4);
    file.close();
    expect(static_cast<bool>(file), "Could not inject NaN into audio prediction head");
    H3Transformer model(dir.path(), WEIGHT_LIMIT);
    expect_failure<std::runtime_error>(
        [&] {
            Inputs{}.predict(model);
        },
        "Returned a pair with a nonfinite audio prediction"
    );
}

}  // namespace

int main() {
    try {
        test_one_block();
        test_nonfinite_prediction();
        const TemporaryDirectory dir;
        h3_fixture::write_transformer(dir.path());
        {
            H3Transformer model(dir.path(), WEIGHT_LIMIT);
            test_rejections(model);
            test_stack(model);
        }
        test_checkpoint_errors(dir.path());
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
