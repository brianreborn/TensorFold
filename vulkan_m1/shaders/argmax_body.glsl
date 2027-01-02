#include "common.glsl"

// Pass 1 of exact GPU argmax over BF16 logits (strict smaller-index tie-break + nonfinite detection).
// Dispatch: (256, 1, 1) with 64 threads/group (Adreno 840 subgroup=64).
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) readonly buffer LBuf { uint L2[]; };
layout(set = 0, binding = 1) writeonly buffer PVBuf { float PV[]; };
layout(set = 0, binding = 2) writeonly buffer PIBuf { uint PI[]; };
layout(set = 0, binding = 3) writeonly buffer PNFBuf { uint PNF[]; };

layout(push_constant) uniform PC {
    uint vocab;
#ifdef PRESENCE
    float penalty;
    uint row;
    uint tentative[3];
#endif
} pc;

#ifdef PRESENCE
layout(set = 0, binding = 4) readonly buffer SeenBuf { uint seen[]; };
// Only the prefix through this verification row has been generated here.
float adjust(float score, uint id) {
    bool hit = (seen[id >> 5u] & (1u << (id & 31u))) != 0u;
    for (uint j = 0u; j < pc.row; ++j) hit = hit || pc.tentative[j] == id;
    return hit ? score - pc.penalty : score;
}
#endif

shared float sh_v[64];
shared uint sh_i[64];
shared uint sh_nf[64];

void main() {
    uint lane = gl_LocalInvocationID.x;
    float bv = uintBitsToFloat(0xff800000u); // -inf
    uint bi = 0xffffffffu;
    uint nf = 0u;
    uint n2 = pc.vocab >> 1u;
    uint row = 0u;
#ifdef PRESENCE
    row = pc.row;
#endif
    uint stride = 256u * 64u;
    for (uint i = gl_GlobalInvocationID.x; i < n2; i += stride) {
        uint w = L2[row * n2 + i];
        uint i0 = i << 1u;
        uint b0 = (w & 0xffffu) << 16u;
        uint b1 = w & 0xffff0000u;
        if ((b0 & 0x7f800000u) == 0x7f800000u) nf = 1u;
        if ((b1 & 0x7f800000u) == 0x7f800000u) nf = 1u;
        float v0 = uintBitsToFloat(b0);
#ifdef PRESENCE
        v0 = adjust(v0, i0);
#endif
        if (v0 > bv || (v0 == bv && i0 < bi)) { bv = v0; bi = i0; }
        float v1 = uintBitsToFloat(b1);
        uint i1 = i0 + 1u;
#ifdef PRESENCE
        v1 = adjust(v1, i1);
#endif
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
    }
    if (gl_SubgroupSize >= 64u) {
        for (uint mask = 32u; mask > 0u; mask >>= 1u) {
            float ov = subgroupShuffleXor(bv, mask);
            uint oi = subgroupShuffleXor(bi, mask);
            uint onf = subgroupShuffleXor(nf, mask);
            nf |= onf;
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
    } else {
        sh_v[lane] = bv;
        sh_i[lane] = bi;
        sh_nf[lane] = nf;
        barrier();
        for (uint s = 32u; s > 0u; s >>= 1u) {
            if (lane < s) {
                float ov = sh_v[lane + s];
                uint oi = sh_i[lane + s];
                sh_nf[lane] |= sh_nf[lane + s];
                if (ov > sh_v[lane] || (ov == sh_v[lane] && oi < sh_i[lane])) {
                    sh_v[lane] = ov;
                    sh_i[lane] = oi;
                }
            }
            barrier();
        }
        bv = sh_v[0];
        bi = sh_i[0];
        nf = sh_nf[0];
    }
    if (lane == 0u) {
        PV[row * 256u + gl_WorkGroupID.x] = bv;
        PI[row * 256u + gl_WorkGroupID.x] = bi;
        PNF[row * 256u + gl_WorkGroupID.x] = nf;
    }
}
