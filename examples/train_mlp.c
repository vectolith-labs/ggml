/* examples/train_mlp.c - trains a 2-layer MLP from scratch with the ts_* library.
 *
 * Task: 4-class classification of 2-D points drawn from four gaussian blobs.
 * Everything (forward, backward, SGD) is written by hand here, so the library
 * only has to provide tensors and the primitive ops.
 */
#include "tensor.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define N_SAMPLES 512
#define N_CLASSES 4
#define N_HIDDEN  32
#define N_FEATURES 2
#define STEPS 2000
#define LR 0.35f

static void col_sum(const ts_tensor *m, ts_tensor *out) {
    /* out[j] = sum_i m[i, j] */
    int64_t rows = m->shape[0], cols = m->shape[1];
    for (int64_t j = 0; j < cols; j++) {
        float s = 0.0f;
        for (int64_t i = 0; i < rows; i++) s += m->data[i * cols + j];
        out->data[j] = s;
    }
}

static float accuracy(const ts_tensor *logits, const int32_t *labels) {
    int64_t n = logits->shape[0];
    int64_t *pred = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    ts_argmax_rows(logits, pred);
    int64_t correct = 0;
    for (int64_t i = 0; i < n; i++) if (pred[i] == labels[i]) correct++;
    free(pred);
    return (float)correct / (float)n;
}

int main(void) {
    printf("ts tensor library %s - MLP example\n", ts_version());

    uint64_t seed = 42;

    /* ---- synthetic data: 4 gaussian blobs ---- */
    int64_t sx[2] = { N_SAMPLES, N_FEATURES };
    ts_tensor *x = ts_zeros(2, sx);
    int32_t *labels = (int32_t *)malloc((size_t)N_SAMPLES * sizeof(int32_t));
    const float cx[N_CLASSES] = { 2.0f, -2.0f, 2.0f, -2.0f };
    const float cy[N_CLASSES] = { 2.0f, 2.0f, -2.0f, -2.0f };
    for (int i = 0; i < N_SAMPLES; i++) {
        int c = i % N_CLASSES;
        int64_t shape[2] = { 1, 2 };
        ts_tensor *noise = ts_rand_normal(2, shape, 0.55f, &seed);
        x->data[i * 2 + 0] = cx[c] + noise->data[0];
        x->data[i * 2 + 1] = cy[c] + noise->data[1];
        labels[i] = (int32_t)c;
        ts_free(noise);
    }

    /* ---- parameters ---- */
    int64_t s1[2] = { N_FEATURES, N_HIDDEN };
    int64_t s2[2] = { N_HIDDEN, N_CLASSES };
    int64_t sb1[1] = { N_HIDDEN };
    int64_t sb2[1] = { N_CLASSES };
    ts_tensor *w1 = ts_rand_normal(2, s1, sqrtf(1.0f / N_FEATURES), &seed);
    ts_tensor *w2 = ts_rand_normal(2, s2, sqrtf(1.0f / N_HIDDEN), &seed);
    ts_tensor *b1 = ts_zeros(1, sb1);
    ts_tensor *b2 = ts_zeros(1, sb2);

    /* ---- activations / grads ---- */
    int64_t sh[2] = { N_SAMPLES, N_HIDDEN };
    int64_t sl[2] = { N_SAMPLES, N_CLASSES };
    ts_tensor *h = ts_zeros(2, sh);
    ts_tensor *hpre = ts_zeros(2, sh);
    ts_tensor *logits = ts_zeros(2, sl);
    ts_tensor *dlogits = ts_zeros(2, sl);
    ts_tensor *dh = ts_zeros(2, sh);
    ts_tensor *dhpre = ts_zeros(2, sh);
    ts_tensor *gw1 = ts_zeros(2, s1);
    ts_tensor *gw2 = ts_zeros(2, s2);
    ts_tensor *gb1 = ts_zeros(1, sb1);
    ts_tensor *gb2 = ts_zeros(1, sb2);

    float first_loss = 0.0f, loss = 0.0f;
    for (int step = 0; step < STEPS; step++) {
        /* forward: z1 = x W1 + b1, h = relu(z1), logits = h W2 + b2 */
        if (ts_mm(x, w1, 0, 0, hpre) != 0) return 1;
        if (ts_add_bias(hpre, b1, hpre) != 0) return 1;
        if (ts_relu(hpre, h) != 0) return 1;
        if (ts_mm(h, w2, 0, 0, logits) != 0) return 1;
        if (ts_add_bias(logits, b2, logits) != 0) return 1;

        loss = ts_cross_entropy(logits, labels, dlogits);
        if (step == 0) first_loss = loss;

        /* backward */
        if (ts_mm(h, dlogits, 1, 0, gw2) != 0) return 1;      /* dW2 = H^T dL */
        col_sum(dlogits, gb2);
        if (ts_mm(dlogits, w2, 0, 1, dh) != 0) return 1;      /* dH = dL W2^T */
        for (int64_t i = 0; i < dh->size; i++)
            dhpre->data[i] = hpre->data[i] > 0.0f ? dh->data[i] : 0.0f;
        if (ts_mm(x, dhpre, 1, 0, gw1) != 0) return 1;        /* dW1 = X^T dZ1 */
        col_sum(dhpre, gb1);

        ts_sgd_step(w1, gw1, LR);
        ts_sgd_step(w2, gw2, LR);
        ts_sgd_step(b1, gb1, LR);
        ts_sgd_step(b2, gb2, LR);

        if (step % 200 == 0 || step == STEPS - 1)
            printf("step %4d  loss %.6f  acc %.3f\n", step, loss, accuracy(logits, labels));
    }

    printf("\nfirst loss %.6f -> final loss %.6f\n", first_loss, loss);
    printf("final accuracy %.3f\n", accuracy(logits, labels));

    /* a couple of predictions to show it generalises to fresh points */
    int64_t st[2] = { 4, 2 };
    ts_tensor *probe = ts_zeros(2, st);
    float pts[8] = { 2.1f, 1.9f, -1.8f, 2.2f, 1.9f, -2.1f, -2.2f, -1.7f };
    for (int i = 0; i < 8; i++) probe->data[i] = pts[i];
    int64_t sph[2] = { 4, N_HIDDEN };
    ts_tensor *ph = ts_zeros(2, sph);
    ts_tensor *pz = ts_zeros(2, sph);
    int64_t spl[2] = { 4, N_CLASSES };
    ts_tensor *plog = ts_zeros(2, spl);
    ts_tensor *dummy = ts_zeros(2, spl);
    (void)dummy;
    ts_mm(probe, w1, 0, 0, pz);
    ts_add_bias(pz, b1, pz);
    ts_relu(pz, ph);
    ts_mm(ph, w2, 0, 0, plog);
    ts_add_bias(plog, b2, plog);
    int64_t pred[4];
    ts_argmax_rows(plog, pred);
    printf("probes:\n");
    for (int i = 0; i < 4; i++)
        printf("  (%.1f, %.1f) -> class %lld\n", pts[i * 2], pts[i * 2 + 1], (long long)pred[i]);

    ts_tensor *saved = NULL;
    if (ts_save("/tmp/ts_mlp_w1.bin", w1) == 0) {
        saved = ts_load("/tmp/ts_mlp_w1.bin");
        printf("\ncheckpoint round-trip: %s\n", saved ? "ok" : "failed");
    }

    ts_free(x); ts_free(w1); ts_free(w2); ts_free(b1); ts_free(b2);
    ts_free(h); ts_free(hpre); ts_free(logits); ts_free(dlogits); ts_free(dh); ts_free(dhpre);
    ts_free(gw1); ts_free(gw2); ts_free(gb1); ts_free(gb2);
    ts_free(probe); ts_free(ph); ts_free(pz); ts_free(plog); ts_free(dummy);
    if (saved) ts_free(saved);
    free(labels);
    remove("/tmp/ts_mlp_w1.bin");
    return loss < 0.15f ? 0 : 2;
}
