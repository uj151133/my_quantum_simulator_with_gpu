#ifndef HEIAN_SHARED_H
#define HEIAN_SHARED_H

// Metal シェーダ専用のヘッダ。Heian.metal と MEMOtails.metal が共有する型と関数。
// ★ Heian.mm の GPUInputHeader / JobDescMetal / BatchOutHost と並び・型を一致させること
#include <metal_stdlib>
using namespace metal;

struct GPUInputHeader {
    uint kind;
    float root_re;
    float root_im;
    uint dim;      // sv.size（=行列の一辺）
    uint hasRe;    // 0 なら実部バッファを持たない（全要素ゼロ）。inRe は参照しない
    uint hasIm;    // 0 なら虚部バッファを持たない（全要素ゼロ）。inIm は参照しない
    uint pad;      // 単位行列パディング倍率。実効の一辺は dim*pad。Heian.mm と一致させること
    uint store;    // 密葉のバッファの持ち方（Heian.metal の STORE_*）
};

// 要素ハッシュと MEMOtails の id で使う混ぜ関数（Heian.cu の fmix64 と同じ）
inline ulong fmix64(ulong k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdul;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ul;
    k ^= k >> 33;
    return k;
}

// 一括処理の 1 threadgroup のスレッド数
constant constexpr uint BATCH_TG = 256;

struct JobDesc {
    GPUInputHeader hdrA;           //   0
    GPUInputHeader hdrB;           //  32
    uint edgeOffA;                 //  64  エッジ連結バッファ内の先頭（QMDD のとき）
    uint edgeOffB;                 //  68
    uint dim;                      //  72  結果の一辺
    uint total;                    //  76  結果の要素数（持ち方で決まる）
    uint firstBlock;               //  80  このジョブの先頭 threadgroup 番号
    uint partialOff;               //  84  部分和バッファ内のオフセット
    uint nBlocks;                  //  88
    uint outStore;                 //  92  結果の持ち方（次のポインタはちょうど 8 バイト境界）
    const device float* inReA;     //  96
    const device float* inImA;     // 104
    const device float* inReB;     // 112
    const device float* inImB;     // 120
    device float* outRe;           // 128
    device float* outIm;           // 136
};                                 // 144
static_assert(sizeof(GPUInputHeader) == 32, "GPUInputHeader の大きさが Heian.mm と合わない");
static_assert(sizeof(JobDesc) == 144, "JobDesc の大きさが Heian.mm の JobDescMetal と合わない");

struct BatchOut {
    float coefRe;                  //  0
    float coefIm;                  //  4
    uint  zeroRe;                  //  8  実部が全要素ゼロなら 1
    uint  zeroIm;                  // 12
    ulong hash;                    // 16
};                                 // 24
static_assert(sizeof(BatchOut) == 24, "BatchOut の大きさが Heian.mm の BatchOutHost と合わない");

#endif // HEIAN_SHARED_H
