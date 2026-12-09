/* tensor.c - implementation of the ts_* tensor library.
 * Copyright (c) 2026 Ganiyu (vectolith-labs). MIT licensed. */
#include "tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TS_VERSION_STR "0.1.0"

const char *ts_version(void) { return TS_VERSION_STR; }

/* ---------------- internals ---------------- */

static int64_t ts_numel_of(int ndim, const int64_t *shape) {
    if (ndim < 1 || ndim > TS_MAX_DIMS) return -1;
    int64_t n = 1;
    for (int i = 0; i < ndim; i++) {
        if (shape[i] <= 0) return -1;
        n *= shape[i];
    }
    return n;
}

static void ts_shape_copy(ts_tensor *t, int ndim, const int64_t *shape) {
    t->ndim = ndim;
    for (int i = 0; i < TS_MAX_DIMS; i++) t->shape[i] = 0;
    for (int i = 0; i < ndim; i++) t->shape[i] = shape[i];
}

static uint64_t ts_splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* ---------------- creation ---------------- */

ts_tensor *ts_new(int ndim, const int64_t *shape) {
    int64_t n = ts_numel_of(ndim, shape);
    if (n <= 0) return NULL;
    ts_tensor *t = (ts_tensor *)calloc(1, sizeof(ts_tensor));
    if (!t) return NULL;
    t->data = (float *)calloc((size_t)n, sizeof(float));
    if (!t->data) { free(t); return NULL; }
    ts_shape_copy(t, ndim, shape);
    t->size = n;
    t->owns = 1;
    return t;
}

ts_tensor *ts_zeros(int ndim, const int64_t *shape) { return ts_new(ndim, shape); }

ts_tensor *ts_filled(int ndim, const int64_t *shape, float v) {
    ts_tensor *t = ts_new(ndim, shape);
    if (!t) return NULL;
    ts_fill(t, v);
    return t;
}

ts_tensor *ts_rand_normal(int ndim, const int64_t *shape, float std, uint64_t *state) {
    ts_tensor *t = ts_new(ndim, shape);
    if (!t) return NULL;
    uint64_t s = state ? *state : 0x243F6A8885A308D3ULL;
    if (s == 0) s = 0x243F6A8885A308D3ULL;
    for (int64_t i = 0; i < t->size; i++) {
        /* Box-Muller from two uniforms in (0,1] */
        uint64_t r1 = ts_splitmix64(&s);
        uint64_t r2 = ts_splitmix64(&s);
        double u1 = ((double)(r1 >> 11) + 1.0) / 9007199254740994.0;
        double u2 = ((double)(r2 >> 11) + 1.0) / 9007199254740994.0;
        double z = sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
        t->data[i] = (float)(z * (double)std);
    }
    if (state) *state = s;
    return t;
}

ts_tensor *ts_arange(int64_t n) {
    int64_t shape[1] = { n };
    ts_tensor *t = ts_new(1, shape);
    if (!t) return NULL;
    for (int64_t i = 0; i < n; i++) t->data[i] = (float)i;
    return t;
}

ts_tensor *ts_copy(const ts_tensor *t) {
    if (!t) return NULL;
    ts_tensor *o = ts_new(t->ndim, t->shape);
    if (!o) return NULL;
    memcpy(o->data, t->data, (size_t)t->size * sizeof(float));
    return o;
}

void ts_free(ts_tensor *t) {
    if (!t) return;
    if (t->owns && t->data) free(t->data);
    free(t);
}

/* ---------------- shape helpers ---------------- */

int64_t ts_numel(const ts_tensor *t) { return t ? t->size : 0; }

int ts_same_shape(const ts_tensor *a, const ts_tensor *b) {
    if (!a || !b || a->ndim != b->ndim) return 0;
    for (int i = 0; i < a->ndim; i++) if (a->shape[i] != b->shape[i]) return 0;
    return 1;
}

ts_tensor *ts_reshape(const ts_tensor *t, int ndim, const int64_t *shape) {
    if (!t) return NULL;
    int64_t n = ts_numel_of(ndim, shape);
    if (n != t->size) return NULL;
    ts_tensor *o = (ts_tensor *)calloc(1, sizeof(ts_tensor));
    if (!o) return NULL;
    ts_shape_copy(o, ndim, shape);
    o->size = n;
    o->data = t->data;
    o->owns = 0;
    return o;
}

ts_tensor *ts_transpose2d(const ts_tensor *t) {
    if (!t || t->ndim != 2) return NULL;
    int64_t shape[2] = { t->shape[1], t->shape[0] };
    ts_tensor *o = ts_new(2, shape);
    if (!o) return NULL;
    for (int64_t i = 0; i < t->shape[0]; i++)
        for (int64_t j = 0; j < t->shape[1]; j++)
            o->data[j * shape[1] + i] = t->data[i * t->shape[1] + j];
    return o;
}

void ts_print(const ts_tensor *t, const char *label) {
    if (!t) { printf("%s: (null)\n", label ? label : "tensor"); return; }
    printf("%s: shape (", label ? label : "tensor");
    for (int i = 0; i < t->ndim; i++) printf("%lld%s", (long long)t->shape[i], i + 1 < t->ndim ? ", " : "");
    printf(")\n");
    if (t->ndim == 1) {
        printf("[");
        for (int64_t i = 0; i < t->size; i++) printf("%s%.4f", i ? ", " : "", t->data[i]);
        printf("]\n");
    } else if (t->ndim == 2) {
        for (int64_t i = 0; i < t->shape[0]; i++) {
            printf("  [");
            for (int64_t j = 0; j < t->shape[1]; j++)
                printf("%s%8.4f", j ? ", " : "", t->data[i * t->shape[1] + j]);
            printf("]\n");
        }
    } else {
        printf("  (%lld values) first: ", (long long)t->size);
        for (int64_t i = 0; i < t->size && i < 8; i++) printf("%s%.4f", i ? ", " : "", t->data[i]);
        printf("\n");
    }
}

/* ---------------- elementwise ---------------- */

int ts_fill(ts_tensor *t, float v) {
    if (!t) return -1;
    for (int64_t i = 0; i < t->size; i++) t->data[i] = v;
    return 0;
}

static int ts_binary(const ts_tensor *a, const ts_tensor *b, ts_tensor *out, int op) {
    if (!a || !b || !out) return -1;
    if (!ts_same_shape(a, b) || !ts_same_shape(a, out)) return -1;
    for (int64_t i = 0; i < a->size; i++) {
        switch (op) {
            case 0: out->data[i] = a->data[i] + b->data[i]; break;
            case 1: out->data[i] = a->data[i] - b->data[i]; break;
            default: out->data[i] = a->data[i] * b->data[i]; break;
        }
    }
    return 0;
}

int ts_add(const ts_tensor *a, const ts_tensor *b, ts_tensor *out) { return ts_binary(a, b, out, 0); }
int ts_sub(const ts_tensor *a, const ts_tensor *b, ts_tensor *out) { return ts_binary(a, b, out, 1); }
int ts_mul(const ts_tensor *a, const ts_tensor *b, ts_tensor *out) { return ts_binary(a, b, out, 2); }

int ts_add_scalar(const ts_tensor *a, float s, ts_tensor *out) {
    if (!a || !out || !ts_same_shape(a, out)) return -1;
    for (int64_t i = 0; i < a->size; i++) out->data[i] = a->data[i] + s;
    return 0;
}

int ts_scale(const ts_tensor *a, float s, ts_tensor *out) {
    if (!a || !out || !ts_same_shape(a, out)) return -1;
    for (int64_t i = 0; i < a->size; i++) out->data[i] = a->data[i] * s;
    return 0;
}

/* bias has shape (last dim), broadcast over leading dims */
int ts_add_bias(const ts_tensor *a, const ts_tensor *bias, ts_tensor *out) {
    if (!a || !bias || !out || !ts_same_shape(a, out)) return -1;
    int64_t cols = a->shape[a->ndim - 1];
    if (bias->size != cols) return -1;
    int64_t rows = a->size / cols;
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++)
            out->data[r * cols + c] = a->data[r * cols + c] + bias->data[c];
    return 0;
}

int ts_relu(const ts_tensor *a, ts_tensor *out) {
    if (!a || !out || !ts_same_shape(a, out)) return -1;
    for (int64_t i = 0; i < a->size; i++) out->data[i] = a->data[i] > 0.0f ? a->data[i] : 0.0f;
    return 0;
}

int ts_gelu(const ts_tensor *a, ts_tensor *out) {
    if (!a || !out || !ts_same_shape(a, out)) return -1;
    const float k = 0.7978845608028654f; /* sqrt(2/pi) */
    for (int64_t i = 0; i < a->size; i++) {
        float x = a->data[i];
        out->data[i] = 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
    }
    return 0;
}

int ts_sigmoid(const ts_tensor *a, ts_tensor *out) {
    if (!a || !out || !ts_same_shape(a, out)) return -1;
    for (int64_t i = 0; i < a->size; i++) out->data[i] = 1.0f / (1.0f + expf(-a->data[i]));
    return 0;
}

int ts_tanh_(const ts_tensor *a, ts_tensor *out) {
    if (!a || !out || !ts_same_shape(a, out)) return -1;
    for (int64_t i = 0; i < a->size; i++) out->data[i] = tanhf(a->data[i]);
    return 0;
}

/* ---------------- linear algebra ---------------- */

static int ts_mm_ref(const float *A, int64_t ar, int64_t ac, const float *B, int64_t br, int64_t bc, float *C) {
    /* C[i,j] = sum_k A[i,k] * B[k,j] with A (ar x ac) and B (br x bc) */
    if (ac != br) return -1;
    for (int64_t i = 0; i < ar; i++) {
        for (int64_t j = 0; j < bc; j++) {
            float acc = 0.0f;
            for (int64_t k = 0; k < ac; k++) acc += A[i * ac + k] * B[k * bc + j];
            C[i * bc + j] = acc;
        }
    }
    return 0;
}

int ts_mm(const ts_tensor *a, const ts_tensor *b, int ta, int tb, ts_tensor *out) {
    if (!a || !b || !out || a->ndim != 2 || b->ndim != 2 || out->ndim != 2) return -1;
    int64_t ar = ta ? a->shape[1] : a->shape[0];
    int64_t ac = ta ? a->shape[0] : a->shape[1];
    int64_t br = tb ? b->shape[1] : b->shape[0];
    int64_t bc = tb ? b->shape[0] : b->shape[1];
    if (ac != br) return -1;
    if (out->shape[0] != ar || out->shape[1] != bc) return -1;

    /* element strides: row stride / column stride in the stored layout */
    const int64_t a_ri = ta ? 1 : a->shape[1];      /* d(op(A))/di */
    const int64_t a_rk = ta ? a->shape[1] : 1;      /* d(op(A))/dk */
    const int64_t b_rk = tb ? 1 : b->shape[1];      /* d(op(B))/dk */
    const int64_t b_cj = tb ? b->shape[1] : 1;      /* d(op(B))/dj */

    for (int64_t i = 0; i < ar; i++) {
        for (int64_t j = 0; j < bc; j++) {
            float acc = 0.0f;
            const float *ap = a->data + i * a_ri;
            const float *bp = b->data + j * b_cj;
            for (int64_t k = 0; k < ac; k++)
                acc += ap[k * a_rk] * bp[k * b_rk];
            out->data[i * bc + j] = acc;
        }
    }
    (void)ts_mm_ref;
    return 0;
}

/* ---------------- reductions ---------------- */

float ts_sum(const ts_tensor *t) {
    if (!t) return 0.0f;
    double s = 0.0;
    for (int64_t i = 0; i < t->size; i++) s += (double)t->data[i];
    return (float)s;
}

float ts_mean(const ts_tensor *t) {
    if (!t || t->size == 0) return 0.0f;
    return ts_sum(t) / (float)t->size;
}

int ts_max(const ts_tensor *t, float *out_val, int64_t *out_idx) {
    if (!t || t->size == 0) return -1;
    float m = t->data[0];
    int64_t mi = 0;
    for (int64_t i = 1; i < t->size; i++)
        if (t->data[i] > m) { m = t->data[i]; mi = i; }
    if (out_val) *out_val = m;
    if (out_idx) *out_idx = mi;
    return 0;
}

int ts_softmax_rows(const ts_tensor *x, ts_tensor *out) {
    if (!x || !out || x->ndim != 2 || !ts_same_shape(x, out)) return -1;
    int64_t n = x->shape[0], c = x->shape[1];
    for (int64_t r = 0; r < n; r++) {
        const float *row = x->data + r * c;
        float *orow = out->data + r * c;
        float m = row[0];
        for (int64_t j = 1; j < c; j++) if (row[j] > m) m = row[j];
        double sum = 0.0;
        for (int64_t j = 0; j < c; j++) { orow[j] = expf(row[j] - m); sum += (double)orow[j]; }
        for (int64_t j = 0; j < c; j++) orow[j] = (float)((double)orow[j] / sum);
    }
    return 0;
}

static void ts_normalise(const float *x, int64_t n, int64_t d, float eps, float *out, int use_mean, int use_bias
                        , const float *w, const float *b) {
    for (int64_t r = 0; r < n; r++) {
        const float *row = x + r * d;
        double mean = 0.0, sq = 0.0;
        if (use_mean) { for (int64_t j = 0; j < d; j++) mean += row[j]; mean /= (double)d; }
        for (int64_t j = 0; j < d; j++) { double v = row[j] - mean; sq += v * v; }
        double var = sq / (double)d;
        float inv = (float)(1.0 / sqrt(var + (double)eps));
        for (int64_t j = 0; j < d; j++) {
            float v = (float)(((double)row[j] - mean) * inv);
            if (w) v *= w[j];
            if (use_bias && b) v += b[j];
            out[r * d + j] = v;
        }
    }
}

int ts_rmsnorm(const ts_tensor *x, const ts_tensor *w, float eps, ts_tensor *out) {
    if (!x || !out || x->ndim != 2 || !ts_same_shape(x, out)) return -1;
    int64_t d = x->shape[1];
    if (w && w->size != d) return -1;
    ts_normalise(x->data, x->shape[0], d, eps, out->data, 0, 0, w ? w->data : NULL, NULL);
    return 0;
}

int ts_layernorm(const ts_tensor *x, const ts_tensor *w, const ts_tensor *b, float eps, ts_tensor *out) {
    if (!x || !out || x->ndim != 2 || !ts_same_shape(x, out)) return -1;
    int64_t d = x->shape[1];
    if (w && w->size != d) return -1;
    if (b && b->size != d) return -1;
    ts_normalise(x->data, x->shape[0], d, eps, out->data, 1, b ? 1 : 0,
                 w ? w->data : NULL, b ? b->data : NULL);
    return 0;
}

int ts_embedding(const ts_tensor *table, const int32_t *ids, int64_t n_ids, ts_tensor *out) {
    if (!table || !ids || !out || table->ndim != 2) return -1;
    int64_t rows = table->shape[0], d = table->shape[1];
    if (out->ndim != 2 || out->shape[0] != n_ids || out->shape[1] != d) return -1;
    for (int64_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || (int64_t)id >= rows) return -1;
        memcpy(out->data + i * d, table->data + (int64_t)id * d, (size_t)d * sizeof(float));
    }
    return 0;
}

int ts_argmax_rows(const ts_tensor *x, int64_t *out) {
    if (!x || !out || x->ndim != 2) return -1;
    int64_t n = x->shape[0], c = x->shape[1];
    for (int64_t r = 0; r < n; r++) {
        int64_t best = 0;
        float bv = x->data[r * c];
        for (int64_t j = 1; j < c; j++)
            if (x->data[r * c + j] > bv) { bv = x->data[r * c + j]; best = j; }
        out[r] = best;
    }
    return 0;
}

float ts_cross_entropy(const ts_tensor *logits, const int32_t *labels, ts_tensor *dlogits) {
    if (!logits || !labels || logits->ndim != 2) return -1.0f;
    int64_t n = logits->shape[0], c = logits->shape[1];
    double total = 0.0;
    ts_tensor *probs = ts_new(2, logits->shape);
    if (!probs) return -1.0f;
    ts_softmax_rows(logits, probs);
    for (int64_t r = 0; r < n; r++) {
        int32_t y = labels[r];
        if (y < 0 || (int64_t)y >= c) { ts_free(probs); return -1.0f; }
        float p = probs->data[r * c + y];
        if (p < 1e-12f) p = 1e-12f;
        total += -log((double)p);
    }
    if (dlogits) {
        for (int64_t r = 0; r < n; r++)
            for (int64_t j = 0; j < c; j++) {
                float p = probs->data[r * c + j];
                float oh = (j == labels[r]) ? 1.0f : 0.0f;
                dlogits->data[r * c + j] = (p - oh) / (float)n;
            }
    }
    ts_free(probs);
    return (float)(total / (double)n);
}

int ts_sgd_step(ts_tensor *p, const ts_tensor *g, float lr) {
    if (!p || !g || !ts_same_shape(p, g)) return -1;
    for (int64_t i = 0; i < p->size; i++) p->data[i] -= lr * g->data[i];
    return 0;
}

/* ---------------- persistence ---------------- */

static const char TS_MAGIC[4] = { 'T', 'S', '0', '1' };

int ts_save(const char *path, const ts_tensor *t) {
    if (!path || !t) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int32_t ndim = t->ndim;
    int64_t size = t->size;
    int64_t shape[TS_MAX_DIMS] = { 0, 0, 0, 0 };
    for (int i = 0; i < t->ndim; i++) shape[i] = t->shape[i];
    int ok = fwrite(TS_MAGIC, 1, 4, f) == 4
          && fwrite(&ndim, sizeof(ndim), 1, f) == 1
          && fwrite(&size, sizeof(size), 1, f) == 1
          && fwrite(shape, sizeof(int64_t), TS_MAX_DIMS, f) == TS_MAX_DIMS
          && fwrite(t->data, sizeof(float), (size_t)t->size, f) == (size_t)t->size;
    fclose(f);
    return ok ? 0 : -1;
}

ts_tensor *ts_load(const char *path) {
    if (!path) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[4];
    int32_t ndim = 0;
    int64_t size = 0;
    int64_t shape[TS_MAX_DIMS] = { 0, 0, 0, 0 };
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, TS_MAGIC, 4) != 0
        || fread(&ndim, sizeof(ndim), 1, f) != 1
        || fread(&size, sizeof(size), 1, f) != 1
        || fread(shape, sizeof(int64_t), TS_MAX_DIMS, f) != TS_MAX_DIMS) {
        fclose(f);
        return NULL;
    }
    ts_tensor *t = ts_new(ndim, shape);
    if (!t || t->size != size) { ts_free(t); fclose(f); return NULL; }
    size_t got = fread(t->data, sizeof(float), (size_t)t->size, f);
    fclose(f);
    if (got != (size_t)t->size) { ts_free(t); return NULL; }
    return t;
}
