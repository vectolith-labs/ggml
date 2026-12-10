/* tests/test_blud.cpp - unit tests for the blud.cpp tensor library. */
#include "blud.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const char* message) {
    ++checks;
    if (!condition) {
        ++failures;
        std::cerr << "  FAIL: " << message << '\n';
    }
}

void check_near(double actual, double expected, double tolerance, const char* message) {
    check(std::abs(actual - expected) <= tolerance, message);
    if (std::abs(actual - expected) > tolerance) {
        std::cerr << "    got " << actual << ", wanted " << expected << '\n';
    }
}

void test_creation_and_views() {
    blud::Tensor tensor({2, 3});
    check(tensor.rank() == 2, "tensor rank");
    check(tensor.size() == 6, "tensor element count");
    check(std::ranges::all_of(tensor.values(), [](float value) { return value == 0.0f; }),
          "tensor defaults to zeros");

    bool rejected_shape = false;
    try {
        blud::Tensor invalid({2, -3});
    } catch (const std::invalid_argument&) {
        rejected_shape = true;
    }
    check(rejected_shape, "rejects non-positive dimensions");

    auto flattened = tensor.reshape({6});
    flattened[0] = 4.0f;
    check(tensor[0] == 4.0f, "reshape shares storage");
    auto independent = tensor;
    independent[0] = 9.0f;
    check(tensor[0] == 4.0f, "tensor copy owns independent storage");
    auto explicit_copy = blud::copy(tensor);
    explicit_copy[0] = 12.0f;
    check(tensor[0] == 4.0f, "copy function owns independent storage");
    const std::array<float, 3> sequence{0.0f, 1.0f, 2.0f};
    check(std::ranges::equal(blud::arange(3).values(), sequence), "arange values");

    std::ostringstream printed;
    printed << tensor;
    check(printed.str().starts_with("tensor: shape (2, 3)"), "stream tensor formatting");
    bool rejected_reshape = false;
    try {
        (void)tensor.reshape({5});
    } catch (const std::invalid_argument&) {
        rejected_reshape = true;
    }
    check(rejected_reshape, "reshape rejects element count changes");
}

void test_elementwise() {
    const blud::Tensor a({2, 2}, 2.0f);
    const blud::Tensor b({2, 2}, 3.0f);
    check_near(blud::add(a, b)[0], 5.0, 1e-6, "addition");
    check_near(blud::subtract(b, a)[3], 1.0, 1e-6, "subtraction");
    check_near(blud::multiply(a, b)[1], 6.0, 1e-6, "multiplication");
    check_near(blud::scale(a, 0.5f)[2], 1.0, 1e-6, "scale");
    check_near(blud::add_scalar(a, 1.0f)[0], 3.0, 1e-6, "scalar addition");
    check_near(blud::add_bias(a, blud::Tensor({2}, 1.0f))[2], 3.0, 1e-6, "bias broadcast");
    check_near((a + b)[0], 5.0, 1e-6, "addition operator");
    check_near((b - a)[0], 1.0, 1e-6, "subtraction operator");
    check_near((a * b)[0], 6.0, 1e-6, "elementwise multiplication operator");
    check_near((2.0f * a)[0], 4.0, 1e-6, "scalar multiplication operator");

    bool rejected_shape = false;
    try {
        (void)blud::add(a, blud::Tensor({1, 4}));
    } catch (const std::invalid_argument&) {
        rejected_shape = true;
    }
    check(rejected_shape, "rejects shape mismatch");
}

void test_activations() {
    blud::Tensor input({5});
    const std::array<float, 5> values{-2.0f, -0.5f, 0.0f, 0.5f, 2.0f};
    std::ranges::copy(values, input.values().begin());
    check_near(blud::relu(input)[0], 0.0, 1e-6, "relu negative");
    check_near(blud::relu(input)[4], 2.0, 1e-6, "relu positive");
    check_near(blud::sigmoid(input)[2], 0.5, 1e-6, "sigmoid zero");
    check_near(blud::tanh(input)[2], 0.0, 1e-6, "tanh zero");
    check_near(blud::gelu(input)[3],
               0.25 * (1.0 + std::tanh(0.7978845608 * (0.5 + 0.044715 * 0.125))),
               1e-5, "gelu value");
}

void test_matmul() {
    blud::Tensor a({2, 3});
    blud::Tensor b({3, 2});
    const std::array<float, 6> a_values{1, 2, 3, 4, 5, 6};
    const std::array<float, 6> b_values{7, 8, 9, 10, 11, 12};
    std::ranges::copy(a_values, a.values().begin());
    std::ranges::copy(b_values, b.values().begin());

    const auto product = blud::matmul(a, b);
    check_near(product[0], 58.0, 1e-5, "matmul 00");
    check_near(product[1], 64.0, 1e-5, "matmul 01");
    check_near(product[2], 139.0, 1e-5, "matmul 10");
    check_near(product[3], 154.0, 1e-5, "matmul 11");
    check(blud::matmul(a, a, true).shape() == blud::Shape{3, 3}, "transposed matmul");
    check(blud::matmul(b, b, false, true).shape() == blud::Shape{3, 3},
          "right operand transpose");
    check(blud::matmul(a, b, true, true).shape() == blud::Shape{3, 3},
          "both operand transposes");
    check(a.transpose2d().shape() == blud::Shape{3, 2}, "transpose shape");
}

void test_reductions_and_loss() {
    blud::Tensor logits({2, 3});
    const std::array<float, 6> values{1, 2, 3, 0, 0, 0};
    std::ranges::copy(values, logits.values().begin());
    const auto probabilities = blud::softmax_rows(logits);
    check_near(blud::sum(probabilities.reshape({1, 6})), 2.0, 1e-6, "softmax rows sum to one");
    check_near(probabilities[5], 1.0 / 3.0, 1e-6, "uniform softmax row");

    const std::array<std::int32_t, 2> labels{2, 0};
    const auto result = blud::cross_entropy(logits, labels);
    const double expected =
        (std::log(std::exp(1.0) + std::exp(2.0) + std::exp(3.0)) - 3.0 + std::log(3.0)) / 2.0;
    check_near(result.loss, expected, 1e-5, "cross entropy value");
    check_near(result.gradient[0] + result.gradient[1] + result.gradient[2],
               0.0, 1e-6, "gradient row sums to zero");
    check(result.gradient[3] < 0.0f && result.gradient[0] > 0.0f,
          "gradient signs for true and false classes");
    const auto [maximum, index] = blud::max(logits);
    check(maximum == 3.0f && index == 2, "maximum value and index");
    check(blud::argmax_rows(logits) == std::vector<std::size_t>{2, 0}, "row argmax");

    bool rejected_label = false;
    try {
        const std::array<std::int32_t, 2> invalid_labels{3, 0};
        (void)blud::cross_entropy(logits, invalid_labels);
    } catch (const std::out_of_range&) {
        rejected_label = true;
    }
    check(rejected_label, "cross entropy rejects invalid class labels");
}

void test_normalization_and_embedding() {
    blud::Tensor input({1, 4});
    const std::array<float, 4> values{1, 2, 3, 4};
    std::ranges::copy(values, input.values().begin());
    const auto normalized = blud::layernorm(input, 1e-5f);
    check_near(normalized[0], -1.3416, 1e-3, "layernorm");
    check_near(blud::mean(normalized), 0.0, 1e-5, "layernorm mean");
    const auto rms = blud::rmsnorm(input, 1e-5f);
    check_near(rms[3], 4.0 / std::sqrt(7.5), 1e-4, "rmsnorm");

    blud::Tensor table({5, 3});
    std::iota(table.values().begin(), table.values().end(), 0.0f);
    const std::array<std::int32_t, 2> ids{1, 4};
    const auto selected = blud::embedding(table, ids);
    check(selected.shape() == blud::Shape{2, 3}, "embedding shape");
    check(selected[0] == 3.0f && selected[3] == 12.0f, "embedding rows");
    bool rejected_id = false;
    try {
        const std::array<std::int32_t, 1> invalid_ids{5};
        (void)blud::embedding(table, invalid_ids);
    } catch (const std::out_of_range&) {
        rejected_id = true;
    }
    check(rejected_id, "embedding rejects invalid indices");
}

void test_persistence() {
    std::uint64_t seed = 42;
    const auto original = blud::randn({5, 3}, 1.0f, seed);
    const auto path = std::filesystem::temp_directory_path() / "blud_test_tensor.bin";
    blud::save(path, original);
    const auto loaded = blud::load(path);
    check(loaded.shape() == original.shape(), "round-trip shape");
    check(std::ranges::equal(loaded.values(), original.values()), "round-trip values");
    std::filesystem::remove(path);

    bool missing_file_rejected = false;
    try {
        (void)blud::load(path);
    } catch (const std::runtime_error&) {
        missing_file_rejected = true;
    }
    check(missing_file_rejected, "missing file throws");
}

void test_gradient_and_sgd() {
    std::uint64_t seed = 12345;
    const auto input = blud::randn({4, 3}, 1.0f, seed);
    auto weights = blud::randn({3, 2}, 1.0f, seed);
    const std::array<std::int32_t, 4> labels{0, 1, 0, 1};
    const auto logits = blud::matmul(input, weights);
    const auto loss = blud::cross_entropy(logits, labels);
    const auto analytic = blud::matmul(input, loss.gradient, true);

    constexpr float epsilon = 1e-3f;
    bool gradients_match = true;
    for (std::size_t index = 0; index < weights.size(); ++index) {
        const float original = weights[index];
        weights[index] = original + epsilon;
        const float plus = blud::cross_entropy(blud::matmul(input, weights), labels).loss;
        weights[index] = original - epsilon;
        const float minus = blud::cross_entropy(blud::matmul(input, weights), labels).loss;
        weights[index] = original;
        const float numeric = (plus - minus) / (2.0f * epsilon);
        gradients_match &= std::abs(numeric - analytic[index]) <= 2e-2f;
    }
    check(gradients_match, "analytic gradient matches finite differences");

    const float before = loss.loss;
    blud::sgd_step(weights, analytic, 0.5f);
    const float after = blud::cross_entropy(blud::matmul(input, weights), labels).loss;
    check(after < before, "SGD lowers loss");
}

} // namespace

int main() {
    std::cout << "blud.cpp " << blud::version() << " - running tests\n";
    test_creation_and_views();
    test_elementwise();
    test_activations();
    test_matmul();
    test_reductions_and_loss();
    test_normalization_and_embedding();
    test_persistence();
    test_gradient_and_sgd();
    std::cout << checks << " checks, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}
