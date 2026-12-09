/* tensor.hpp - a small, self-contained tensor library for machine learning.
 *
 * Copyright (c) 2026 Ganiyu (vectolith-labs). MIT licensed.
 *
 * C++20, row-major, float32 only. No dependencies beyond the standard library.
 * Everything here is written from scratch for this repo.
 */
#ifndef TS_TENSOR_HPP
#define TS_TENSOR_HPP

#include <cstddef>
#include <cstdint>

namespace ts {

#define TS_MAX_DIMS 4

struct tensor {
    int ndim;
    int64_t shape[TS_MAX_DIMS];
    int64_t size;
    float *data;
    int owns;
};

/* creation */
tensor *ts_new(int ndim, const int64_t *shape);
tensor *ts_zeros(int ndim, const int64_t *shape);
tensor *ts_filled(int ndim, const int64_t *shape, float v);
tensor *ts_rand_normal(int ndim, const int64_t *shape, float std, uint64_t *state);
tensor *ts_arange(int64_t n);
tensor *ts_copy(const tensor *t);
void ts_free(tensor *t);

/* shape helpers */
int64_t ts_numel(const tensor *t);
int ts_same_shape(const tensor *a, const tensor *b);
tensor *ts_reshape(const tensor *t, int ndim, const int64_t *shape);
tensor *ts_transpose2d(const tensor *t);
void ts_print(const tensor *t, const char *label);

/* elementwise */
int ts_fill(tensor *t, float v);
int ts_add(const tensor *a, const tensor *b, tensor *out);
int ts_sub(const tensor *a, const tensor *b, tensor *out);
int ts_mul(const tensor *a, const tensor *b, tensor *out);
int ts_add_scalar(const tensor *a, float s, tensor *out);
int ts_scale(const tensor *a, float s, tensor *out);
int ts_add_bias(const tensor *a, const tensor *bias, tensor *out);

int ts_relu(const tensor *a, tensor *out);
int ts_gelu(const tensor *a, tensor *out);
int ts_sigmoid(const tensor *a, tensor *out);
int ts_tanh_(const tensor *a, tensor *out);

/* linear algebra */
int ts_mm(const tensor *a, const tensor *b, int ta, int tb, tensor *out);

/* reductions and normalisation */
float ts_sum(const tensor *t);
float ts_mean(const tensor *t);
int ts_max(const tensor *t, float *out_val, int64_t *out_idx);
int ts_softmax_rows(const tensor *x, tensor *out);
int ts_rmsnorm(const tensor *x, const tensor *w, float eps, tensor *out);
int ts_layernorm(const tensor *x, const tensor *w, const tensor *b, float eps, tensor *out);
int ts_embedding(const tensor *table, const int32_t *ids, int64_t n_ids, tensor *out);
int ts_argmax_rows(const tensor *x, int64_t *out);
float ts_cross_entropy(const tensor *logits, const int32_t *labels, tensor *dlogits);
int ts_sgd_step(tensor *p, const tensor *g, float lr);

/* persistence */
int ts_save(const char *path, const tensor *t);
tensor *ts_load(const char *path);

const char *ts_version();

} // namespace ts

#endif /* TS_TENSOR_HPP */
