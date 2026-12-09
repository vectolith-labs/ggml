# tensor

A small, self-contained C++20 tensor library for machine learning. Tensors own
their storage with RAII, expose typed spans for contiguous data, and throw
standard exceptions when shapes or arguments are invalid. Reshapes share
storage safely through shared ownership.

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

The public API is in namespace `ts`. `Tensor` manages its data automatically;
invalid shapes, mismatched operands, and invalid indices report standard C++
exceptions. Contiguous data is accessible as `std::span`, and tensors can be
written to standard output with `operator<<`.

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

## Testing

`tests/test_tensor.cpp` exercises shape validation and shared views, math
operations, activations, transposed matrix multiplication, reductions,
normalization, embeddings, persistence, gradients, and SGD.

```sh
make test
c++ -std=c++20 -g -O1 -fsanitize=address,undefined -Iinclude \
  tests/test_tensor.cpp src/tensor.cpp -o /tmp/test_tensor && /tmp/test_tensor
```

## Licence

MIT. See LICENSE.
