// Run from vulkan_m1 after compiling the shaders. No model weights required.
// cc presence_test.c vk_layer0.c -lvulkan -lpthread -o presence_test
#include "vk_layer0.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "failed: %s\n", #x); exit(1); } } while (0)
enum { VOCAB = 65536, ROWS = 4 };
typedef struct { uint32_t vocab; float penalty; uint32_t row, tentative[3]; } Params;

int main(void) {
    uint32_t code[8192];
    FILE *f = fopen("shaders/spv/argmax_presence.spv", "rb");
    CHECK(f);
    size_t bytes = fread(code, 1, sizeof(code), f);
    CHECK(bytes && feof(f));
    fclose(f);
    TfVkSpv pipe = {code, bytes, 5, sizeof(Params)};
    void *vk = tf_vk_l0_open(&pipe, 1);
    CHECK(vk);
    size_t sizes[] = {ROWS * VOCAB * 2, ROWS * 1024, ROWS * 1024, ROWS * 1024, VOCAB / 8};
    int32_t ids[5];
    void *buf[5];
    for (int i = 0; i < 5; ++i) {
        ids[i] = tf_vk_l0_alloc(vk, sizes[i], &buf[i]);
        CHECK(ids[i] >= 0);
        memset(buf[i], 0, sizes[i]);
    }
    int32_t set = tf_vk_l0_make_set(vk, 0, ids, 5);
    CHECK(set >= 0);
    // All candidates reduce in group zero. A repeated candidate in a draft
    // must get exactly one subtraction, even when it was already committed.
    for (int row = 0; row < ROWS; ++row) {
        uint16_t *l = (uint16_t *)buf[0] + row * VOCAB;
        l[31] = 0x4100; // 8
        l[32] = 0x40f0; // 7.5
        l[63] = 0x40e0; // 7
        l[64] = 0x40d0; // 6.5
    }
    uint32_t *seen = buf[4], *indices = buf[2];
    float *values = buf[1];
    for (int pass = 0; pass < 3; ++pass) {
        seen[0] = pass == 1 ? 0 : 1u << 31;
        CHECK(tf_vk_l0_begin(vk) == 0);
        for (unsigned row = 0; row < ROWS; ++row) {
            Params pc = {VOCAB, pass == 2 ? 0.5f : 2.f, row, {32, 31, 63}};
            tf_vk_l0_dispatch_nb(vk, 0, set, &pc, sizeof(pc), 256, 1, 1);
        }
        CHECK(tf_vk_l0_submit_wait(vk) == 0);
        const unsigned expected[][4] = {{32,63,63,64}, {31,31,63,64}, {31,31,31,31}};
        for (int row = 0; row < ROWS; ++row) {
            CHECK(indices[row * 256] == expected[pass][row]);
            if (pass == 2) CHECK(values[row * 256] == 7.5f);
        }
    }
    tf_vk_l0_close(vk);
    puts("presence argmax passed");
}
