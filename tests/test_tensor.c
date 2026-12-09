/* tests/test_tensor.c - unit tests for the ts_* tensor library. */
#include "tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { g_fail++; printf("  FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    g_checks++; \
    double _a = (a), _b = (b); \
    if (fabs(_a - _b) > (tol)) { g_fail++; printf("  FAIL: %s got %.6f want %.6f (%s:%d)\n", msg, _a, _b, __FILE__, __LINE__); } \
} while (0)

static void test_creation(void) {
    int64_t shape[2] = { 2, 3 };
    ts_tensor *t = ts_new(2, shape);
    CHECK(t != NULL, "ts_new returns a tensor");
    CHECK(t->ndim == 2, "ndim is 2");
    CHECK(t->size == 6, "size is 6");
    CHECK(ts_numel(t) == 6, "ts_numel is 6");
    for (int i = 0; i < 6; i++) CHECK(t->data[i] == 0.0f, "zeros initialise to 0");
    ts_free(t);

    ts_tensor *bad = ts_new(0, shape);
    CHECK(bad == NULL, "rejects ndim 0");
    int64_t neg[2] = { 2, -3 };
    bad = ts_new(2, neg);
    CHECK(bad == NULL, "rejects negative dims");
}

static void test_elementwise(void) {
    int64_t s[2] = { 2, 2 };
    ts_tensor *a = ts_filled(2, s, 2.0f);
    ts_tensor *b = ts_filled(2, s, 3.0f);
    ts_tensor *o = ts_zeros(2, s);
    CHECK(ts_add(a, b, o) == 0, "add ok");
    CHECK_NEAR(o->data[0], 5.0f, 1e-6, "2 + 3 = 5");
    CHECK(ts_sub(b, a, o) == 0, "sub ok");
    CHECK_NEAR(o->data[3], 1.0f, 1e-6, "3 - 2 = 1");
    CHECK(ts_mul(a, b, o) == 0, "mul ok");
    CHECK_NEAR(o->data[1], 6.0f, 1e-6, "2 * 3 = 6");
    CHECK(ts_scale(a, 0.5f, o) == 0, "scale ok");
    CHECK_NEAR(o->data[2], 1.0f, 1e-6, "2 * 0.5 = 1");

    int64_t s3[2] = { 1, 4 };
    ts_tensor *mismatch = ts_zeros(2, s3);
    CHECK(ts_add(a, mismatch, o) != 0, "shape mismatch rejected");
    ts_free(mismatch);

    int64_t sb[1] = { 2 };
    ts_tensor *bias = ts_filled(1, sb, 1.0f);
    CHECK(ts_add_bias(a, bias, o) == 0, "add_bias ok");
    CHECK_NEAR(o->data[2], 3.0f, 1e-6, "row 1 col 0 = 2 + 1");

    ts_free(a); ts_free(b); ts_free(o); ts_free(bias);
}

static void test_activations(void) {
    int64_t s[2] = { 1, 5 };
    ts_tensor *x = ts_new(2, s);
    float vals[5] = { -2.0f, -0.5f, 0.0f, 0.5f, 2.0f };
    for (int i = 0; i < 5; i++) x->data[i] = vals[i];
    ts_tensor *o = ts_zeros(2, s);

    CHECK(ts_relu(x, o) == 0, "relu ok");
    CHECK_NEAR(o->data[0], 0.0f, 1e-6, "relu(-2) = 0");
    CHECK_NEAR(o->data[4], 2.0f, 1e-6, "relu(2) = 2");

    CHECK(ts_sigmoid(x, o) == 0, "sigmoid ok");
    CHECK_NEAR(o->data[2], 0.5f, 1e-6, "sigmoid(0) = 0.5");

    CHECK(ts_tanh_(x, o) == 0, "tanh ok");
    CHECK_NEAR(o->data[2], 0.0f, 1e-6, "tanh(0) = 0");

    CHECK(ts_gelu(x, o) == 0, "gelu ok");
    CHECK_NEAR(o->data[3], 0.5f * 0.5f * (1.0 + tanh(0.7978845608 * (0.5 + 0.044715 * 0.125))), 1e-5, "gelu(0.5)");
    ts_free(x); ts_free(o);
}

static void test_mm(void) {
    int64_t sa[2] = { 2, 3 }, sb[2] = { 3, 2 }, so[2] = { 2, 2 };
    ts_tensor *a = ts_new(2, sa);
    ts_tensor *b = ts_new(2, sb);
    float av[6] = { 1, 2, 3, 4, 5, 6 };
    float bv[6] = { 7, 8, 9, 10, 11, 12 };
    for (int i = 0; i < 6; i++) { a->data[i] = av[i]; b->data[i] = bv[i]; }
    ts_tensor *o = ts_zeros(2, so);
    CHECK(ts_mm(a, b, 0, 0, o) == 0, "mm ok");
    CHECK_NEAR(o->data[0], 58.0f, 1e-5, "c00");
    CHECK_NEAR(o->data[1], 64.0f, 1e-5, "c01");
    CHECK_NEAR(o->data[2], 139.0f, 1e-5, "c10");
    CHECK_NEAR(o->data[3], 154.0f, 1e-5, "c11");

    /* transposed operands must agree with explicit copies */
    ts_tensor *at = ts_transpose2d(a);
    CHECK(at->shape[0] == 3 && at->shape[1] == 2, "transpose shape");
    int64_t st[2] = { 3, 2 };
    ts_tensor *o2 = ts_zeros(2, st);
    CHECK(ts_mm(a, b, 1, 0, o2) != 0, "mm rejects bad out shape");
    ts_free(o2);

    int64_t so3[2] = { 3, 3 };
    ts_tensor *o3 = ts_zeros(2, so3);
    CHECK(ts_mm(at, a, 0, 0, o3) == 0, "at @ a ok");
    /* at is 3x2, a is 2x3 -> 3x3 */
    CHECK_NEAR(o3->data[0], 17.0f, 1e-5, "gram 00");
    CHECK_NEAR(o3->data[4], 29.0f, 1e-5, "gram 11");

    CHECK(ts_mm(a, a, 0, 0, o3) != 0, "mm rejects inner dim mismatch");

    ts_free(a); ts_free(b); ts_free(o); ts_free(at); ts_free(o3);
}

static void test_softmax_and_ce(void) {
    int64_t s[2] = { 2, 3 };
    ts_tensor *logits = ts_new(2, s);
    float v[6] = { 1.0f, 2.0f, 3.0f, 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < 6; i++) logits->data[i] = v[i];
    ts_tensor *p = ts_zeros(2, s);
    CHECK(ts_softmax_rows(logits, p) == 0, "softmax ok");
    double r0 = p->data[0] + p->data[1] + p->data[2];
    double r1 = p->data[3] + p->data[4] + p->data[5];
    CHECK_NEAR(r0, 1.0, 1e-6, "row 0 sums to 1");
    CHECK_NEAR(r1, 1.0, 1e-6, "row 1 sums to 1");
    CHECK_NEAR(p->data[5], 1.0 / 3.0, 1e-6, "uniform row");

    int32_t labels[2] = { 2, 0 };
    ts_tensor *dl = ts_zeros(2, s);
    float loss = ts_cross_entropy(logits, labels, dl);
    /* row 0: logsumexp(1,2,3) - 3; row 1: log(3) */
    double want = (log(exp(1.0) + exp(2.0) + exp(3.0)) - 3.0 + log(3.0)) / 2.0;
    CHECK_NEAR(loss, want, 1e-5, "cross entropy value");
    double gsum0 = dl->data[0] + dl->data[1] + dl->data[2];
    CHECK_NEAR(gsum0, 0.0, 1e-6, "grad rows sum to 0");
    CHECK(dl->data[3] < 0.0f, "grad is negative on the true class (row 1)");
    CHECK(dl->data[0] > 0.0f, "grad is positive on a wrong class (row 0)");

    float mv; int64_t mi;
    CHECK(ts_max(logits, &mv, &mi) == 0 && mi == 2 && mv == 3.0f, "ts_max");
    int64_t am[2] = { -1, -1 };
    CHECK(ts_argmax_rows(logits, am) == 0 && am[0] == 2 && am[1] == 0, "argmax rows");

    ts_free(logits); ts_free(p); ts_free(dl);
}

static void test_norm(void) {
    int64_t s[2] = { 1, 4 };
    ts_tensor *x = ts_new(2, s);
    float v[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    for (int i = 0; i < 4; i++) x->data[i] = v[i];
    ts_tensor *o = ts_zeros(2, s);

    CHECK(ts_layernorm(x, NULL, NULL, 1e-5f, o) == 0, "layernorm ok");
    CHECK_NEAR(o->data[0], -1.3416, 1e-3, "ln first element");
    CHECK_NEAR(ts_mean(o), 0.0, 1e-5, "layernorm zero mean");

    CHECK(ts_rmsnorm(x, NULL, 1e-5f, o) == 0, "rmsnorm ok");
    double rms = sqrt((1.0 + 4.0 + 9.0 + 16.0) / 4.0);
    CHECK_NEAR(o->data[3], 4.0 / rms, 1e-4, "rmsnorm last element");
    ts_free(x); ts_free(o);
}

static void test_embedding_and_save(void) {
    int64_t st[2] = { 5, 3 };
    ts_tensor *table = ts_rand_normal(2, st, 1.0f, NULL);
    int32_t ids[2] = { 1, 4 };
    int64_t so[2] = { 2, 3 };
    ts_tensor *out = ts_zeros(2, so);
    CHECK(ts_embedding(table, ids, 2, out) == 0, "embedding ok");
    for (int j = 0; j < 3; j++) {
        CHECK_NEAR(out->data[j], table->data[3 + j], 0.0, "row 0 copied");
        CHECK_NEAR(out->data[3 + j], table->data[12 + j], 0.0, "row 1 copied");
    }
    int32_t bad[1] = { 9 };
    int64_t so1[2] = { 1, 3 };
    ts_tensor *o1 = ts_zeros(2, so1);
    CHECK(ts_embedding(table, bad, 1, o1) != 0, "rejects out-of-range id");
    ts_free(o1);

    const char *path = "/tmp/ts_test_tensor.bin";
    CHECK(ts_save(path, table) == 0, "save ok");
    ts_tensor *loaded = ts_load(path);
    CHECK(loaded != NULL, "load ok");
    if (loaded) {
        CHECK(loaded->ndim == table->ndim && loaded->size == table->size, "round-trip shape");
        int same = 1;
        for (int64_t i = 0; i < table->size; i++) if (loaded->data[i] != table->data[i]) same = 0;
        CHECK(same, "round-trip values");
        ts_free(loaded);
    }
    remove(path);
    CHECK(ts_load("/tmp/does_not_exist.bin") == NULL, "missing file returns NULL");

    ts_free(table); ts_free(out);
}

static void test_gradient(void) {
    /* numerical check of d/dx of softmax-CE on a small linear model */
    uint64_t seed = 12345;
    int64_t sx[2] = { 4, 3 }, sw[2] = { 3, 2 }, sl[2] = { 4, 2 }, sp[2] = { 4, 2 };
    ts_tensor *x = ts_rand_normal(2, sx, 1.0f, &seed);
    ts_tensor *w = ts_rand_normal(2, sw, 1.0f, &seed);
    int32_t labels[4] = { 0, 1, 0, 1 };
    ts_tensor *logits = ts_zeros(2, sl);
    ts_tensor *dl = ts_zeros(2, sp);
    ts_tensor *gw = ts_zeros(2, sw);
    ts_tensor *tmp = ts_zeros(2, sw);

    ts_mm(x, w, 0, 0, logits);
    ts_cross_entropy(logits, labels, dl);
    /* dW = X^T dL */
    ts_mm(x, dl, 1, 0, gw);

    float eps = 1e-3f;
    int ok = 1;
    for (int i = 0; i < w->size; i++) {
        float orig = w->data[i];
        w->data[i] = orig + eps;
        ts_mm(x, w, 0, 0, logits);
        float lp = ts_cross_entropy(logits, labels, NULL);
        w->data[i] = orig - eps;
        ts_mm(x, w, 0, 0, logits);
        float lm = ts_cross_entropy(logits, labels, NULL);
        w->data[i] = orig;
        float numeric = (lp - lm) / (2.0f * eps);
        if (fabsf(numeric - gw->data[i]) > 2e-2f) {
            ok = 0;
            printf("  grad mismatch at %d: numeric %.5f analytic %.5f\n", i, numeric, gw->data[i]);
        }
    }
    CHECK(ok, "dW matches finite differences");

    /* SGD must reduce the loss */
    ts_mm(x, w, 0, 0, logits);
    float before = ts_cross_entropy(logits, labels, dl);
    ts_mm(x, dl, 1, 0, gw);
    ts_sgd_step(w, gw, 0.5f);
    ts_mm(x, w, 0, 0, logits);
    float after = ts_cross_entropy(logits, labels, NULL);
    CHECK(after < before, "sgd step reduces loss");

    (void)tmp;
    ts_free(x); ts_free(w); ts_free(logits); ts_free(dl); ts_free(gw); ts_free(tmp);
}

static void test_reshape(void) {
    int64_t s[2] = { 2, 3 }, s2[1] = { 6 };
    ts_tensor *t = ts_filled(2, s, 1.0f);
    ts_tensor *v = ts_reshape(t, 1, s2);
    CHECK(v != NULL && v->size == 6, "reshape to 1-D");
    CHECK(v->data == t->data, "reshape shares storage");
    int64_t bad[1] = { 5 };
    CHECK(ts_reshape(t, 1, bad) == NULL, "reshape rejects size change");
    ts_free(v);
    ts_free(t);
}

int main(void) {
    printf("tensor library %s - running tests\n", ts_version());
    test_creation();
    test_elementwise();
    test_activations();
    test_mm();
    test_softmax_and_ce();
    test_norm();
    test_embedding_and_save();
    test_gradient();
    test_reshape();
    printf("%d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
