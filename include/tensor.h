/* tensor.h - a small, self-contained tensor library for machine learning.
 *
 * Copyright (c) 2026 Ganiyu (vectolith-labs). MIT licensed.
 *
 * Plain C11, row-major, float32 only. No dependencies beyond libc and libm.
 * Everything here is written from scratch for this repo.
 */
#ifndef TS_TENSOR_H
#define TS_TENSOR_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TS_MAX_DIMS 4

typedef struct ts_tensor {
    int      ndim;
    int64_t  shape[TS_MAX_DIMS];
    int64_t  size;   /* total number of elements */
    float   *data;   /* row-major, contiguous */
    int      owns;   /* 1 when ts_free should release data */
} ts_tensor;

/* ---------------- creation ---------------- */
ts_tensor *ts_new(int ndim, const int64_t *shape);
ts_tensor *ts_zeros(int ndim, const int64_t *shape);
ts_tensor *ts_filled(int ndim, const int64_t *shape, float v);
ts_tensor *ts_rand_normal(int ndim, const int64_t *shape, float std, uint64_t *state);
ts_tensor *ts_arange(int64_t n);
ts_tensor *ts_copy(const ts_tensor *t);
void       ts_free(ts_tensor *t);

/* ---------------- shape helpers ---------------- */
int64_t    ts_numel(const ts_tensor *t);
int        ts_same_shape(const ts_tensor *a, const ts_tensor *b);
ts_tensor *ts_reshape(const ts_tensor *t, int ndim, const int64_t *shape);
ts_tensor *ts_transpose2d(const ts_tensor *t);
void       ts_print(const ts_tensor *t, const char *label);

/* ---------------- elementwise ---------------- */
int  ts_fill(ts_tensor *t, float v);
int  ts_add(const ts_tensor *a, const ts_tensor *b, ts_tensor *out);
int  ts_sub(const ts_tensor *a, const ts_tensor *b, ts_tensor *out);
int  ts_mul(const ts_tensor *a, const ts_tensor *b, ts_tensor *out);
int  ts_add_scalar(const ts_tensor *a, float s, ts_tensor *out);
int  ts_scale(const ts_tensor *a, float s, ts_tensor *out);
int  ts_add_bias(const ts_tensor *a, const ts_tensor *bias, ts_tensor *out);

/* activations (in place allowed: out may alias a) */
int  ts_relu(const ts_tensor *a, ts_tensor *out);
int  ts_gelu(const ts_tensor *a, ts_tensor *out);
int  ts_sigmoid(const ts_tensor *a, ts_tensor *out);
int  ts_tanh_(const ts_tensor *a, ts_tensor *out);

/* ---------------- linear algebra ---------------- */
/* Computes op(a) @ op(b) where ta/tb select transposition. 2-D only. */
int  ts_mm(const ts_tensor *a, const ts_tensor *b, int ta, int tb, ts_tensor *out);

/* ---------------- reductions / normalisation ---------------- */
float ts_sum(const ts_tensor *t);
float ts_mean(const ts_tensor *t);
int   ts_max(const ts_tensor *t, float *out_val, int64_t *out_idx);
int   ts_softmax_rows(const ts_tensor *x, ts_tensor *out);
int   ts_rmsnorm(const ts_tensor *x, const ts_tensor *w, float eps, ts_tensor *out);
int   ts_layernorm(const ts_tensor *x, const ts_tensor *w, const ts_tensor *b, float eps, ts_tensor *out);
int   ts_embedding(const ts_tensor *table, const int32_t *ids, int64_t n_ids, ts_tensor *out);
int   ts_argmax_rows(const ts_tensor *x, int64_t *out);

/* mean softmax cross entropy over rows; writes dLogits when non-NULL */
float ts_cross_entropy(const ts_tensor *logits, const int32_t *labels, ts_tensor *dlogits);

/* in-place SGD update: p -= lr * g */
int  ts_sgd_step(ts_tensor *p, const ts_tensor *g, float lr);

/* ---------------- persistence ---------------- */
int  ts_save(const char *path, const ts_tensor *t);
ts_tensor *ts_load(const char *path);

const char *ts_version(void);

#ifdef __cplusplus
}
#endif
#endif /* TS_TENSOR_H */
