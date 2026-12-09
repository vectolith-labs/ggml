/* tensor.hpp - a small, self-contained tensor library for machine learning.
 *
 * Copyright (c) 2026 Ganiyu (vectolith-labs). MIT licensed.
 *
 * C++20, row-major, float32 only. No third-party dependencies.
 */
#ifndef TS_TENSOR_HPP
#define TS_TENSOR_HPP

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace ts {

using Shape = std::vector<std::int64_t>;

class Tensor {
public:
    explicit Tensor(Shape shape, float value = 0.0f);
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&&) noexcept = default;
    Tensor& operator=(Tensor&&) noexcept = default;

    [[nodiscard]] const Shape& shape() const noexcept { return shape_; }
    [[nodiscard]] std::size_t rank() const noexcept { return shape_.size(); }
    [[nodiscard]] std::size_t size() const noexcept { return storage_->size(); }
    [[nodiscard]] bool same_shape(const Tensor& other) const noexcept;

    [[nodiscard]] std::span<float> values() noexcept { return *storage_; }
    [[nodiscard]] std::span<const float> values() const noexcept { return *storage_; }
    [[nodiscard]] float& operator[](std::size_t index) { return storage_->at(index); }
    [[nodiscard]] const float& operator[](std::size_t index) const { return storage_->at(index); }

    void fill(float value) noexcept;
    [[nodiscard]] Tensor reshape(Shape shape) const;
    [[nodiscard]] Tensor transpose2d() const;

private:
    Tensor(Shape shape, std::shared_ptr<std::vector<float>> storage);

    Shape shape_;
    std::shared_ptr<std::vector<float>> storage_;
};

[[nodiscard]] Tensor zeros(Shape shape);
[[nodiscard]] Tensor filled(Shape shape, float value);
[[nodiscard]] Tensor randn(Shape shape, float standard_deviation, std::uint64_t& seed);
[[nodiscard]] Tensor arange(std::int64_t count);
[[nodiscard]] Tensor copy(const Tensor& tensor);
std::ostream& operator<<(std::ostream& stream, const Tensor& tensor);

[[nodiscard]] Tensor add(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor subtract(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor multiply(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor operator+(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor operator-(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor operator*(const Tensor& a, const Tensor& b);
[[nodiscard]] Tensor operator*(const Tensor& input, float value);
[[nodiscard]] Tensor operator*(float value, const Tensor& input);
[[nodiscard]] Tensor add_scalar(const Tensor& input, float value);
[[nodiscard]] Tensor scale(const Tensor& input, float value);
[[nodiscard]] Tensor add_bias(const Tensor& input, const Tensor& bias);

[[nodiscard]] Tensor relu(const Tensor& input);
[[nodiscard]] Tensor gelu(const Tensor& input);
[[nodiscard]] Tensor sigmoid(const Tensor& input);
[[nodiscard]] Tensor tanh(const Tensor& input);

[[nodiscard]] Tensor matmul(const Tensor& a, const Tensor& b,
                            bool transpose_a = false, bool transpose_b = false);

[[nodiscard]] float sum(const Tensor& tensor);
[[nodiscard]] float mean(const Tensor& tensor);
[[nodiscard]] std::pair<float, std::size_t> max(const Tensor& tensor);
[[nodiscard]] Tensor softmax_rows(const Tensor& input);
[[nodiscard]] Tensor rmsnorm(const Tensor& input, float epsilon,
                             const Tensor* weight = nullptr);
[[nodiscard]] Tensor layernorm(const Tensor& input, float epsilon,
                               const Tensor* weight = nullptr, const Tensor* bias = nullptr);
[[nodiscard]] Tensor embedding(const Tensor& table, std::span<const std::int32_t> ids);
[[nodiscard]] std::vector<std::size_t> argmax_rows(const Tensor& input);

struct CrossEntropyResult {
    float loss;
    Tensor gradient;
};

[[nodiscard]] CrossEntropyResult cross_entropy(
    const Tensor& logits, std::span<const std::int32_t> labels);
void sgd_step(Tensor& parameter, const Tensor& gradient, float learning_rate);

void save(const std::filesystem::path& path, const Tensor& tensor);
[[nodiscard]] Tensor load(const std::filesystem::path& path);
[[nodiscard]] std::string_view version() noexcept;

} // namespace ts

#endif
