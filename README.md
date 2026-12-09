# tensor (ts)

A small tensor library for machine learning, written from scratch in C++20.

No third-party code, no borrowed source, no vendored headers — every line in
`include/tensor.hpp`, `src/tensor.cpp`, `tests/` and `examples/` was written for
this repository. C++20, row-major, float32, zero dependencies beyond the
standard library and libm.

## What it does

Tensors
- creation: `ts_new`, `ts_zeros`, `ts_filled`, `ts_rand_normal`, `ts_arange`, `ts_copy`
- shape: `ts_reshape` (shares storage), `ts_transpose2d`, `ts_numel`, `ts_same_shape`
- elementwise: `ts_add`, `ts_sub`, `ts_mul`, `ts_add_scalar`, `ts_scale`, `ts_add_bias`
- activations: `ts_relu`, `ts_gelu`, `ts_sigmoid`, `ts_tanh_`

Math
- `ts_mm(a, b, ta, tb, out)` — matrix multiply with optional transposition of
  either operand, so `Xᵀ·dL` and `dL·Wᵀ` need no materialised copies
- reductions: `ts_sum`, `ts_mean`, `ts_max`, `ts_argmax_rows`
- training primitives: `ts_softmax_rows`, `ts_cross_entropy` (mean softmax CE,
  also writes dLogits), `ts_sgd_step`
- normalisation: `ts_rmsnorm`, `ts_layernorm`
- `ts_embedding` for token lookup tables

I/O
- `ts_save` / `ts_load` — binary tensor files with a magic header and shape

## Build

```sh
make            # library, tests, example
make test       # unit tests (76 checks)
make train      # MLP training example
```

Requires only a C++20 compiler and libm. With CMake instead:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build
```

## Example

`examples/train_mlp.cpp` trains a 2-layer MLP (2 → 32 → 4) on four gaussian
blobs, writing the forward pass, the backward pass and the SGD update by hand on
top of the primitives:

```
step    0  loss 2.482607  acc 0.000
step  200  loss 0.002125  acc 1.000
step 1999  loss 0.000281  acc 1.000

first loss 2.482607 -> final loss 0.000281
final accuracy 1.000
probes:
  (2.1, 1.9) -> class 0
  (-1.8, 2.2) -> class 1
  (1.9, -2.1) -> class 2
  (-2.2, -1.7) -> class 3
```

## Testing

`tests/test_tensor.cpp` covers creation and validation, elementwise ops, every
activation, matmul in all four transposition combinations, softmax/CE numerics
against a hand-computed value, layer and RMS normalisation, embeddings,
save/load round-trips, reshape aliasing, plus a finite-difference gradient check
of dW through softmax cross entropy and a check that SGD lowers the loss.

The suite runs clean under `-fsanitize=address,undefined`.

```sh
make test
c++ -std=c++20 -g -O1 -fsanitize=address,undefined -Iinclude tests/test_tensor.cpp src/tensor.cpp -lm -o t && ./t
```

## Status

Version 0.1.0. Deliberately small: CPU, float32, 2-D matmul, no autograd engine
(back-propagation is written per model in the example). Planned next: higher-rank
reductions, blocked/generic matmul kernels, fused attention, and an optional
autograd tape.

## Licence

MIT. See LICENSE.

Copyright (c) 2026 Ganiyu.
