/* tensor.cpp - implementation of the ts tensor library.
 * Copyright (c) 2026 Ganiyu (vectolith-labs). MIT licensed. */
#include "tensor.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>

namespace ts {
namespace {

constexpr std::string_view version_string = "0.2.0";
constexpr std::array<char, 4> file_magic{'T', 'S', '0', '1'};
constexpr std::size_t maximum_rank = 4;

std::size_t element_count(const Shape& shape) {
    if (shape.empty() || shape.size() > maximum_rank) {
        throw std::invalid_argument("tensor rank must be between 1 and 4");
    }

    std::size_t count = 1;
    for (const auto dimension : shape) {
        if (dimension <= 0 ||
            static_cast<std::uint64_t>(dimension) >
                std::numeric_limits<std::size_t>::max() / count) {
            throw std::invalid_argument("tensor dimensions must be positive and fit in memory");
        }
        count *= static_cast<std::size_t>(dimension);
    }
    return count;
}

void require_same_shape(const Tensor& a, const Tensor& b) {
    if (!a.same_shape(b)) {
        throw std::invalid_argument("tensor shapes must match");
    }
}

void require_matrix(const Tensor& tensor) {
    if (tensor.rank() != 2) {
        throw std::invalid_argument("operation requires a 2-D tensor");
    }
}

Tensor normalize(const Tensor& input, bool center, float epsilon,
                 const Tensor* weight, const Tensor* bias) {
    require_matrix(input);
    const auto rows = static_cast<std::size_t>(input.shape()[0]);
    const auto columns = static_cast<std::size_t>(input.shape()[1]);
    if (weight && weight->size() != columns) {
        throw std::invalid_argument("normalisation weight must match the feature dimension");
    }
    if (bias && bias->size() != columns) {
        throw std::invalid_argument("normalisation bias must match the feature dimension");
    }
    if (epsilon < 0.0f) {
        throw std::invalid_argument("epsilon must be non-negative");
    }

    Tensor output(input.shape());
    const auto source = input.values();
    auto destination = output.values();
    const auto weights = weight ? weight->values() : std::span<const float>{};
    const auto biases = bias ? bias->values() : std::span<const float>{};

    for (std::size_t row_index = 0; row_index < rows; ++row_index) {
        const auto offset = row_index * columns;
        double average = 0.0;
        if (center) {
            for (std::size_t column = 0; column < columns; ++column) {
                average += source[offset + column];
            }
            average /= static_cast<double>(columns);
        }

        double squared_sum = 0.0;
        for (std::size_t column = 0; column < columns; ++column) {
            const double value = static_cast<double>(source[offset + column]) - average;
            squared_sum += value * value;
        }
        const double variance = squared_sum / static_cast<double>(columns);
        const float inverse_scale = static_cast<float>(1.0 / std::sqrt(variance + epsilon));

        for (std::size_t column = 0; column < columns; ++column) {
            float value = static_cast<float>(
                (static_cast<double>(source[offset + column]) - average) * inverse_scale);
            if (!weights.empty()) {
                value *= weights[column];
            }
            if (!biases.empty()) {
                value += biases[column];
            }
            destination[offset + column] = value;
        }
    }
    return output;
}

template <typename Operation>
Tensor elementwise(const Tensor& input, Operation operation) {
    Tensor output(input.shape());
    const auto source = input.values();
    auto destination = output.values();
    std::transform(source.begin(), source.end(), destination.begin(), operation);
    return output;
}

} // namespace

Tensor::Tensor(Shape shape, float value)
    : shape_(std::move(shape)),
      storage_(std::make_shared<std::vector<float>>(element_count(shape_), value)) {}

Tensor::Tensor(const Tensor& other)
    : shape_(other.shape_),
      storage_(std::make_shared<std::vector<float>>(*other.storage_)) {}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        Shape new_shape = other.shape_;
        auto new_storage = std::make_shared<std::vector<float>>(*other.storage_);
        shape_.swap(new_shape);
        storage_.swap(new_storage);
    }
    return *this;
}

Tensor::Tensor(Shape shape, std::shared_ptr<std::vector<float>> storage)
    : shape_(std::move(shape)), storage_(std::move(storage)) {
    if (element_count(shape_) != storage_->size()) {
        throw std::invalid_argument("reshaped tensor must preserve its element count");
    }
}

bool Tensor::same_shape(const Tensor& other) const noexcept {
    return shape_ == other.shape_;
}

void Tensor::fill(float value) noexcept {
    std::fill(storage_->begin(), storage_->end(), value);
}

Tensor Tensor::reshape(Shape shape) const {
    return Tensor(std::move(shape), storage_);
}

Tensor Tensor::transpose2d() const {
    require_matrix(*this);
    const auto rows = static_cast<std::size_t>(shape_[0]);
    const auto columns = static_cast<std::size_t>(shape_[1]);
    Tensor output({shape_[1], shape_[0]});
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            output[column * rows + row] = (*this)[row * columns + column];
        }
    }
    return output;
}

Tensor zeros(Shape shape) {
    return Tensor(std::move(shape));
}

Tensor filled(Shape shape, float value) {
    return Tensor(std::move(shape), value);
}

Tensor randn(Shape shape, float standard_deviation, std::uint64_t& seed) {
    if (standard_deviation < 0.0f) {
        throw std::invalid_argument("standard deviation must be non-negative");
    }
    Tensor output(std::move(shape));
    std::mt19937_64 generator(seed);
    std::normal_distribution<float> distribution(0.0f, standard_deviation);
    for (auto& value : output.values()) {
        value = distribution(generator);
    }
    seed = generator();
    return output;
}

Tensor arange(std::int64_t count) {
    Tensor output({count});
    for (std::size_t index = 0; index < output.size(); ++index) {
        output[index] = static_cast<float>(index);
    }
    return output;
}

Tensor copy(const Tensor& tensor) {
    Tensor output(tensor.shape());
    std::ranges::copy(tensor.values(), output.values().begin());
    return output;
}

std::ostream& operator<<(std::ostream& stream, const Tensor& tensor) {
    stream << "tensor: shape (";
    for (std::size_t dimension = 0; dimension < tensor.rank(); ++dimension) {
        if (dimension != 0) {
            stream << ", ";
        }
        stream << tensor.shape()[dimension];
    }
    stream << ")\n";
    if (tensor.rank() == 1) {
        stream << '[';
        for (std::size_t index = 0; index < tensor.size(); ++index) {
            stream << (index == 0 ? "" : ", ") << std::fixed << std::setprecision(4)
                   << tensor[index];
        }
        stream << "]\n";
    } else if (tensor.rank() == 2) {
        const auto columns = static_cast<std::size_t>(tensor.shape()[1]);
        for (std::size_t row = 0; row < static_cast<std::size_t>(tensor.shape()[0]); ++row) {
            stream << "  [";
            for (std::size_t column = 0; column < columns; ++column) {
                if (column != 0) {
                    stream << ", ";
                }
                stream << std::setw(8) << std::fixed << std::setprecision(4)
                       << tensor[row * columns + column];
            }
            stream << "]\n";
        }
    } else {
        stream << "  (" << tensor.size() << " values) first: ";
        const auto preview_size = std::min<std::size_t>(tensor.size(), 8);
        for (std::size_t index = 0; index < preview_size; ++index) {
            stream << (index == 0 ? "" : ", ") << std::fixed << std::setprecision(4)
                   << tensor[index];
        }
        stream << '\n';
    }
    return stream;
}

Tensor add(const Tensor& a, const Tensor& b) {
    require_same_shape(a, b);
    Tensor output(a.shape());
    for (std::size_t index = 0; index < a.size(); ++index) {
        output[index] = a[index] + b[index];
    }
    return output;
}

Tensor subtract(const Tensor& a, const Tensor& b) {
    require_same_shape(a, b);
    Tensor output(a.shape());
    for (std::size_t index = 0; index < a.size(); ++index) {
        output[index] = a[index] - b[index];
    }
    return output;
}

Tensor multiply(const Tensor& a, const Tensor& b) {
    require_same_shape(a, b);
    Tensor output(a.shape());
    for (std::size_t index = 0; index < a.size(); ++index) {
        output[index] = a[index] * b[index];
    }
    return output;
}

Tensor operator+(const Tensor& a, const Tensor& b) {
    return add(a, b);
}

Tensor operator-(const Tensor& a, const Tensor& b) {
    return subtract(a, b);
}

Tensor operator*(const Tensor& a, const Tensor& b) {
    return multiply(a, b);
}

Tensor operator*(const Tensor& input, float value) {
    return scale(input, value);
}

Tensor operator*(float value, const Tensor& input) {
    return input * value;
}

Tensor add_scalar(const Tensor& input, float value) {
    return elementwise(input, [value](float item) { return item + value; });
}

Tensor scale(const Tensor& input, float value) {
    return elementwise(input, [value](float item) { return item * value; });
}

Tensor add_bias(const Tensor& input, const Tensor& bias) {
    const auto columns = static_cast<std::size_t>(input.shape().back());
    if (bias.size() != columns) {
        throw std::invalid_argument("bias must match the last tensor dimension");
    }

    Tensor output(input.shape());
    const auto source = input.values();
    auto destination = output.values();
    const auto bias_values = bias.values();
    for (std::size_t index = 0; index < input.size(); ++index) {
        destination[index] = source[index] + bias_values[index % columns];
    }
    return output;
}

Tensor relu(const Tensor& input) {
    return elementwise(input, [](float value) { return std::max(value, 0.0f); });
}

Tensor gelu(const Tensor& input) {
    constexpr float coefficient = 0.7978845608028654f;
    return elementwise(input, [](float value) {
        return 0.5f * value *
               (1.0f + std::tanh(coefficient *
                                 (value + 0.044715f * value * value * value)));
    });
}

Tensor sigmoid(const Tensor& input) {
    return elementwise(input, [](float value) {
        return 1.0f / (1.0f + std::exp(-value));
    });
}

Tensor tanh(const Tensor& input) {
    return elementwise(input, [](float value) { return std::tanh(value); });
}

Tensor matmul(const Tensor& a, const Tensor& b, bool transpose_a, bool transpose_b) {
    require_matrix(a);
    require_matrix(b);
    const auto a_rows = static_cast<std::size_t>(transpose_a ? a.shape()[1] : a.shape()[0]);
    const auto a_columns = static_cast<std::size_t>(transpose_a ? a.shape()[0] : a.shape()[1]);
    const auto b_rows = static_cast<std::size_t>(transpose_b ? b.shape()[1] : b.shape()[0]);
    const auto b_columns = static_cast<std::size_t>(transpose_b ? b.shape()[0] : b.shape()[1]);
    if (a_columns != b_rows) {
        throw std::invalid_argument("matrix multiplication inner dimensions must match");
    }

    Tensor output({static_cast<std::int64_t>(a_rows), static_cast<std::int64_t>(b_columns)});
    for (std::size_t row = 0; row < a_rows; ++row) {
        for (std::size_t column = 0; column < b_columns; ++column) {
            float accumulator = 0.0f;
            for (std::size_t inner = 0; inner < a_columns; ++inner) {
                const auto a_index = transpose_a
                    ? inner * static_cast<std::size_t>(a.shape()[1]) + row
                    : row * static_cast<std::size_t>(a.shape()[1]) + inner;
                const auto b_index = transpose_b
                    ? column * static_cast<std::size_t>(b.shape()[1]) + inner
                    : inner * static_cast<std::size_t>(b.shape()[1]) + column;
                accumulator += a[a_index] * b[b_index];
            }
            output[row * b_columns + column] = accumulator;
        }
    }
    return output;
}

float sum(const Tensor& tensor) {
    return std::accumulate(tensor.values().begin(), tensor.values().end(), 0.0);
}

float mean(const Tensor& tensor) {
    return sum(tensor) / static_cast<float>(tensor.size());
}

std::pair<float, std::size_t> max(const Tensor& tensor) {
    const auto values = tensor.values();
    const auto maximum = std::max_element(values.begin(), values.end());
    return {*maximum, static_cast<std::size_t>(maximum - values.begin())};
}

Tensor softmax_rows(const Tensor& input) {
    require_matrix(input);
    const auto columns = static_cast<std::size_t>(input.shape()[1]);
    const auto rows = static_cast<std::size_t>(input.shape()[0]);
    Tensor output(input.shape());
    for (std::size_t row = 0; row < rows; ++row) {
        const auto offset = row * columns;
        const auto max_value = *std::max_element(
            input.values().begin() + static_cast<std::ptrdiff_t>(offset),
            input.values().begin() + static_cast<std::ptrdiff_t>(offset + columns));
        double denominator = 0.0;
        for (std::size_t column = 0; column < columns; ++column) {
            output[offset + column] = std::exp(input[offset + column] - max_value);
            denominator += output[offset + column];
        }
        for (std::size_t column = 0; column < columns; ++column) {
            output[offset + column] =
                static_cast<float>(output[offset + column] / denominator);
        }
    }
    return output;
}

Tensor rmsnorm(const Tensor& input, float epsilon, const Tensor* weight) {
    return normalize(input, false, epsilon, weight, nullptr);
}

Tensor layernorm(const Tensor& input, float epsilon, const Tensor* weight, const Tensor* bias) {
    return normalize(input, true, epsilon, weight, bias);
}

Tensor embedding(const Tensor& table, std::span<const std::int32_t> ids) {
    require_matrix(table);
    const auto columns = table.shape()[1];
    Tensor output({static_cast<std::int64_t>(ids.size()), columns});
    for (std::size_t row = 0; row < ids.size(); ++row) {
        const auto id = ids[row];
        if (id < 0 || id >= table.shape()[0]) {
            throw std::out_of_range("embedding index is outside the table");
        }
        const auto source = static_cast<std::size_t>(id * columns);
        const auto destination = row * static_cast<std::size_t>(columns);
        std::ranges::copy(table.values().subspan(source, static_cast<std::size_t>(columns)),
                          output.values().begin() + static_cast<std::ptrdiff_t>(destination));
    }
    return output;
}

std::vector<std::size_t> argmax_rows(const Tensor& input) {
    require_matrix(input);
    const auto rows = static_cast<std::size_t>(input.shape()[0]);
    const auto columns = static_cast<std::size_t>(input.shape()[1]);
    std::vector<std::size_t> indices(rows);
    for (std::size_t row = 0; row < rows; ++row) {
        const auto offset = row * columns;
        const auto begin = input.values().begin() + static_cast<std::ptrdiff_t>(offset);
        indices[row] = static_cast<std::size_t>(
            std::max_element(begin, begin + static_cast<std::ptrdiff_t>(columns)) - begin);
    }
    return indices;
}

CrossEntropyResult cross_entropy(const Tensor& logits, std::span<const std::int32_t> labels) {
    require_matrix(logits);
    const auto rows = static_cast<std::size_t>(logits.shape()[0]);
    const auto columns = static_cast<std::size_t>(logits.shape()[1]);
    if (labels.size() != rows) {
        throw std::invalid_argument("label count must match the number of logits rows");
    }

    Tensor probabilities = softmax_rows(logits);
    Tensor gradient(logits.shape());
    double total_loss = 0.0;
    for (std::size_t row = 0; row < rows; ++row) {
        const auto label = labels[row];
        if (label < 0 || static_cast<std::size_t>(label) >= columns) {
            throw std::out_of_range("class label is outside the logits dimension");
        }
        const auto offset = row * columns;
        const auto target = static_cast<std::size_t>(label);
        total_loss -= std::log(std::max(
            static_cast<double>(probabilities[offset + target]), 1e-12));
        for (std::size_t column = 0; column < columns; ++column) {
            gradient[offset + column] =
                (probabilities[offset + column] - (column == target ? 1.0f : 0.0f)) /
                static_cast<float>(rows);
        }
    }
    return {static_cast<float>(total_loss / static_cast<double>(rows)), std::move(gradient)};
}

void sgd_step(Tensor& parameter, const Tensor& gradient, float learning_rate) {
    require_same_shape(parameter, gradient);
    for (std::size_t index = 0; index < parameter.size(); ++index) {
        parameter[index] -= learning_rate * gradient[index];
    }
}

void save(const std::filesystem::path& path, const Tensor& tensor) {
    std::ofstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not open tensor file for writing: " + path.string());
    }

    const auto rank = static_cast<std::int32_t>(tensor.rank());
    const auto count = static_cast<std::int64_t>(tensor.size());
    std::array<std::int64_t, maximum_rank> dimensions{};
    std::ranges::copy(tensor.shape(), dimensions.begin());
    file.write(file_magic.data(), static_cast<std::streamsize>(file_magic.size()));
    file.write(reinterpret_cast<const char*>(&rank), sizeof(rank));
    file.write(reinterpret_cast<const char*>(&count), sizeof(count));
    file.write(reinterpret_cast<const char*>(dimensions.data()), sizeof(dimensions));
    file.write(reinterpret_cast<const char*>(tensor.values().data()),
               static_cast<std::streamsize>(tensor.values().size_bytes()));
    if (!file) {
        throw std::runtime_error("failed while writing tensor file: " + path.string());
    }
}

Tensor load(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("could not open tensor file for reading: " + path.string());
    }

    std::array<char, file_magic.size()> magic{};
    std::int32_t rank = 0;
    std::int64_t count = 0;
    std::array<std::int64_t, maximum_rank> dimensions{};
    file.read(magic.data(), static_cast<std::streamsize>(magic.size()));
    file.read(reinterpret_cast<char*>(&rank), sizeof(rank));
    file.read(reinterpret_cast<char*>(&count), sizeof(count));
    file.read(reinterpret_cast<char*>(dimensions.data()), sizeof(dimensions));
    if (!file || magic != file_magic || rank < 1 ||
        rank > static_cast<std::int32_t>(maximum_rank)) {
        throw std::runtime_error("invalid tensor file header: " + path.string());
    }

    Shape shape(dimensions.begin(), dimensions.begin() + rank);
    Tensor tensor(std::move(shape));
    if (tensor.size() != static_cast<std::size_t>(count)) {
        throw std::runtime_error("tensor file size does not match its shape: " + path.string());
    }
    file.read(reinterpret_cast<char*>(tensor.values().data()),
              static_cast<std::streamsize>(tensor.values().size_bytes()));
    if (!file) {
        throw std::runtime_error("truncated tensor file: " + path.string());
    }
    return tensor;
}

std::string_view version() noexcept {
    return version_string;
}

} // namespace ts
