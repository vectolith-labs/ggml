# blud.cpp

A small, self-contained C++20 tensor library for machine learning. Tensors own
their storage with RAII, expose typed spans for contiguous data, and throw
standard exceptions when shapes or arguments are invalid. Copying a `Tensor`
copies its values; `reshape` explicitly creates a shared-storage view.

The project has no third-party dependencies. Data is row-major and float32.

## Features

- Tensor creation, copying, random normal initialization, and shared reshape
- Elementwise arithmetic with named functions and operators, bias broadcasting,
  and ReLU/GELU/sigmoid/tanh
- Two-dimensional matrix multiplication with optional transposed operands
- Sum, mean, max, row-wise softmax, and row-wise argmax
- RMS and layer normalization, embeddings, and mean softmax cross entropy with
  gradients
- In-place SGD updates and binary save/load

The public API is in namespace `blud`. `Tensor` manages its data automatically;
shapes have one to four positive dimensions. Invalid shapes or mismatched
operands throw `std::invalid_argument`; invalid labels and embedding indices
throw `std::out_of_range`; file errors throw `std::runtime_error`. Contiguous
data is accessible as `std::span`, and tensors can be written to standard
output with `operator<<`.

## Build

```sh
make            # library, tests, and example
make test       # unit tests
make train      # MLP training example
```

Requires a C++20 compiler. With CMake:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

## Example

`examples/train_mlp.cpp` trains a 2-layer MLP (2 → 32 → 4) on four Gaussian
blobs. It uses value-returning tensor operations, RAII-managed storage, standard
containers for labels, and exception-based error reporting.

Basic use:

```cpp
#include "blud.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>

int main() {
    std::uint64_t seed = 42;
    auto input = blud::randn({2, 3}, 0.1f, seed);
    auto weights = blud::randn({3, 2}, 0.1f, seed);
    auto logits = blud::matmul(input, weights);
    auto probabilities = blud::softmax_rows(logits);

    const std::array<std::int32_t, 2> labels{0, 1};
    auto [loss, gradient] = blud::cross_entropy(logits, labels);
    blud::sgd_step(weights, blud::matmul(input, gradient, true), 0.1f);

    blud::save(std::filesystem::path{"weights.bin"}, weights);
    auto restored_weights = blud::load(std::filesystem::path{"weights.bin"});
    std::cout << "loss: " << loss << '\n' << probabilities << restored_weights;
}
```

Arithmetic is available through named functions (`blud::add`, `blud::scale`) or
operators (`a + b`, `a * b`, `a * scalar`). Mutable contiguous elements are
available through `tensor.values()` or checked indexing with `tensor[index]`.

## Testing

`tests/test_blud.cpp` exercises shape validation and shared views, math
operations, activations, transposed matrix multiplication, reductions,
normalization, embeddings, persistence, gradients, and SGD.

```sh
make test
c++ -std=c++20 -g -O1 -fsanitize=address,undefined -Iinclude \
  tests/test_blud.cpp src/blud.cpp -o /tmp/test_blud && /tmp/test_blud
```

## Licence

MIT. See LICENSE.
