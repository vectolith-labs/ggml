/* examples/train_mlp.cpp - train a 2-layer MLP with the blud.cpp tensor library.
 *
 * Classifies 2-D points drawn from four Gaussian blobs. Forward propagation,
 * backpropagation, and SGD are expressed using the library's C++ tensor API.
 */
#include "blud.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <functional>
#include <numeric>
#include <ranges>
#include <vector>

namespace {

constexpr std::int64_t sample_count = 512;
constexpr std::int64_t class_count = 4;
constexpr std::int64_t hidden_size = 32;
constexpr std::int64_t feature_count = 2;
constexpr int training_steps = 2000;
constexpr float learning_rate = 0.35f;

blud::Tensor column_sum(const blud::Tensor& matrix) {
    const auto rows = static_cast<std::size_t>(matrix.shape()[0]);
    const auto columns = static_cast<std::size_t>(matrix.shape()[1]);
    blud::Tensor result({static_cast<std::int64_t>(columns)});
    for (std::size_t column = 0; column < columns; ++column) {
        for (std::size_t row = 0; row < rows; ++row) {
            result[column] += matrix[row * columns + column];
        }
    }
    return result;
}

float accuracy(const blud::Tensor& logits, const std::vector<std::int32_t>& labels) {
    const auto predictions = blud::argmax_rows(logits);
    const auto correct = std::inner_product(
        predictions.begin(), predictions.end(), labels.begin(), std::size_t{0},
        std::plus<>{}, [](std::size_t prediction, std::int32_t label) {
            return prediction == static_cast<std::size_t>(label) ? std::size_t{1} : std::size_t{0};
        });
    return static_cast<float>(correct) / static_cast<float>(labels.size());
}

} // namespace

int main() {
    std::cout << "blud.cpp tensor library " << blud::version() << " - MLP example\n";

    std::uint64_t seed = 42;
    blud::Tensor input({sample_count, feature_count});
    std::vector<std::int32_t> labels(static_cast<std::size_t>(sample_count));
    constexpr std::array<float, class_count> center_x{2.0f, -2.0f, 2.0f, -2.0f};
    constexpr std::array<float, class_count> center_y{2.0f, 2.0f, -2.0f, -2.0f};
    const auto noise = blud::randn({sample_count, feature_count}, 0.55f, seed);
    for (std::size_t row = 0; row < labels.size(); ++row) {
        const auto label = row % static_cast<std::size_t>(class_count);
        input[row * 2] = center_x[label] + noise[row * 2];
        input[row * 2 + 1] = center_y[label] + noise[row * 2 + 1];
        labels[row] = static_cast<std::int32_t>(label);
    }

    auto weights1 = blud::randn(
        {feature_count, hidden_size}, std::sqrt(1.0f / feature_count), seed);
    auto weights2 = blud::randn(
        {hidden_size, class_count}, std::sqrt(1.0f / hidden_size), seed);
    blud::Tensor bias1({hidden_size});
    blud::Tensor bias2({class_count});

    float first_loss = 0.0f;
    float loss = 0.0f;
    blud::Tensor logits({sample_count, class_count});
    for (int step = 0; step < training_steps; ++step) {
        const auto hidden_pre_activation = blud::add_bias(blud::matmul(input, weights1), bias1);
        const auto hidden = blud::relu(hidden_pre_activation);
        logits = blud::add_bias(blud::matmul(hidden, weights2), bias2);
        const auto loss_and_gradient = blud::cross_entropy(logits, labels);
        loss = loss_and_gradient.loss;
        if (step == 0) {
            first_loss = loss;
        }

        const auto gradient_weights2 = blud::matmul(hidden, loss_and_gradient.gradient, true);
        const auto gradient_bias2 = column_sum(loss_and_gradient.gradient);
        const auto gradient_hidden =
            blud::matmul(loss_and_gradient.gradient, weights2, false, true);

        blud::Tensor gradient_hidden_pre_activation(hidden_pre_activation.shape());
        for (std::size_t index = 0; index < gradient_hidden_pre_activation.size(); ++index) {
            gradient_hidden_pre_activation[index] =
                hidden_pre_activation[index] > 0.0f ? gradient_hidden[index] : 0.0f;
        }
        const auto gradient_weights1 =
            blud::matmul(input, gradient_hidden_pre_activation, true);
        const auto gradient_bias1 = column_sum(gradient_hidden_pre_activation);

        blud::sgd_step(weights1, gradient_weights1, learning_rate);
        blud::sgd_step(weights2, gradient_weights2, learning_rate);
        blud::sgd_step(bias1, gradient_bias1, learning_rate);
        blud::sgd_step(bias2, gradient_bias2, learning_rate);

        if (step % 200 == 0 || step == training_steps - 1) {
            std::cout << "step " << std::setw(4) << step << "  loss "
                      << std::fixed << std::setprecision(6) << loss
                      << "  acc " << std::setprecision(3) << accuracy(logits, labels) << '\n';
        }
    }

    std::cout << "\nfirst loss " << std::fixed << std::setprecision(6) << first_loss
              << " -> final loss " << loss << '\n';
    std::cout << "final accuracy " << std::setprecision(3) << accuracy(logits, labels) << '\n';

    blud::Tensor probes({4, feature_count});
    constexpr std::array<float, 8> points{
        2.1f, 1.9f, -1.8f, 2.2f, 1.9f, -2.1f, -2.2f, -1.7f};
    std::ranges::copy(points, probes.values().begin());
    const auto probe_hidden =
        blud::relu(blud::add_bias(blud::matmul(probes, weights1), bias1));
    const auto probe_logits = blud::add_bias(blud::matmul(probe_hidden, weights2), bias2);
    const auto predictions = blud::argmax_rows(probe_logits);
    std::cout << "probes:\n";
    for (std::size_t row = 0; row < predictions.size(); ++row) {
        std::cout << "  (" << points[row * 2] << ", " << points[row * 2 + 1]
                  << ") -> class " << predictions[row] << '\n';
    }

    const auto checkpoint = std::filesystem::temp_directory_path() / "ts_mlp_w1.bin";
    blud::save(checkpoint, weights1);
    const auto restored = blud::load(checkpoint);
    std::filesystem::remove(checkpoint);
    std::cout << "\ncheckpoint round-trip: "
              << (restored.values().size() == weights1.values().size() ? "ok" : "failed")
              << '\n';
    return loss < 0.15f ? 0 : 2;
}
