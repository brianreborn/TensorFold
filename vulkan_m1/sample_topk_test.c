// Run in vulkan_m1 after compiling shaders. No checkpoint required.
// cc sample_topk_test.c vk_layer0.c -lvulkan -lpthread -o sample_topk_test
#include "vk_layer0.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
enum { N = 248320, ROWS = 4, K = 20 };
typedef struct { float score; uint32_t id; } Candidate;
typedef struct { uint32_t vocab; float penalty; uint32_t row, tentative[3], k, merge; } Params;

static int order(const void *x, const void *y) {
    const Candidate *a = x, *b = y;
    if (a->score == b->score) return (int)a->id - (int)b->id;
    return a->score > b->score ? -1 : 1;
}

int main(void) {
    uint32_t code[16384];
    FILE *f = fopen("shaders/spv/sample_topk.spv", "rb");
    CHECK(f);
    size_t bytes = fread(code, 1, sizeof(code), f);
    CHECK(bytes && feof(f));
    fclose(f);
    TfVkSpv pipe = {code, bytes, 4, sizeof(Params)};
    void *vk = tf_vk_l0_open(&pipe, 1);
    CHECK(vk);
    size_t sizes[] = {ROWS * N * 2, N / 8, ROWS * K * 256 * sizeof(Candidate), ROWS * K * sizeof(Candidate)};
    int32_t ids[4];
    void *buf[4];
    for (int i=0; i<4; ++i) {
        ids[i] = tf_vk_l0_alloc(vk, sizes[i], &buf[i]);
        CHECK(ids[i] >= 0);
        memset(buf[i], 0, sizes[i]);
    }
    int32_t set = tf_vk_l0_make_set(vk, 0, ids, 4);
    CHECK(set >= 0);
    uint16_t *logits = buf[0];
    uint32_t *seen = buf[1];
    Candidate *results = buf[3], *ref = malloc(sizeof(Candidate)*N);
    CHECK(ref);
    for (int i=0; i<ROWS*N; ++i)
        logits[i] = (uint16_t)(0x3f00 + rand()%300 + (rand()%2)*0x8000);
    for (int r=0; r<ROWS; ++r) {
        for (int i=0; i<15; ++i) logits[r*N + 23 + i*16384] = 0x4200;
        logits[r*N + N-1] = 0x4201;
    }
    seen[0] = 1u << 23;
    for (int pass=0; pass<4; ++pass) {
        Params pc = {N, pass ? 1.5f : 0, 0, {N-1, 23, 16407}, pass == 2 ? 3 : K, 0};
        if (pass == 3) logits[5] = 0x7fc0;
        CHECK(tf_vk_l0_begin(vk) == 0);
        for (pc.merge=0; pc.merge<2; ++pc.merge) {
            for (pc.row=0; pc.row<ROWS; ++pc.row)
                tf_vk_l0_dispatch_nb(vk, 0, set, &pc, sizeof(pc), pc.merge ? 1 : 256, 1, 1);
            tf_vk_l0_barrier(vk);
        }
        CHECK(tf_vk_l0_submit_wait(vk) == 0);
        if (pass == 3) { CHECK(isinf(results[0].score)); break; }
        for (int row=0; row<ROWS; ++row) {
            for (unsigned i=0; i<N; ++i) {
                uint32_t bits = (uint32_t)logits[row*N+i] << 16;
                memcpy(&ref[i].score, &bits, 4);
                ref[i].id = i;
                int hit = i == 23;
                for (int j=0; j<row; ++j) hit |= i == pc.tentative[j];
                if (hit) ref[i].score -= pc.penalty;
            }
            qsort(ref, N, sizeof(Candidate), order);
            CHECK(!memcmp(ref, results + row*K, pc.k * sizeof(Candidate)));
        }
    }
    free(ref);
    tf_vk_l0_close(vk);
    puts("GPU top-k matches sorted reference");
}
