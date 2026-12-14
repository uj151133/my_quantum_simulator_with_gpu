#ifndef ARRAYLEAF_HPP
#define ARRAYLEAF_HPP

#include <cstdint>
#include <cstddef>
#include <ostream>
#include <atomic>

#ifdef __cplusplus
extern "C" {
#endif
    void releaseGpuBuffer(void* p);
#ifdef __cplusplus
}
#endif

extern "C" bool copyGpuBufferToHostDouble(void* gpuHandle, double* dst, size_t count);

extern "C" bool copyGpuBufferToHostFloat(void* gpuHandle, float* dst, size_t count);

// MEMOheads が中身の一致を確かめる 1 組（葉 a と葉 b の実部・虚部、count 要素）。
// nullptr は「その成分は全部ゼロ」で、a と b でそろっている前提（そろっていなければ呼ぶ前に別物と分かる）。
struct LeafCmp { void* aRe; void* bRe; void* aIm; void* bIm; uint64_t count; };

// n 組をまとめて比べ、equal[i] にビット単位で同じなら 1、違えば 0 を入れる。
// CUDA は 1 本の比較カーネルで 1 回の往復、Metal は共有メモリをそのまま CPU で比べる。
extern "C" void gpuLeafBuffersEqualMany(const LeafCmp* pairs, int n, uint8_t* equal);

using namespace std;

// 密葉のバッファの持ち方。GPU カーネル（Heian.cu / Heian.metal）も同じ値を使う。
//   GENERAL  … dim×dim を行優先で全部持つ
//   COLUMN   … 第 0 列だけを持つ（dim 要素）。他の列はゼロ
//   DIAGONAL … 対角だけを持つ（dim 要素）。非対角はゼロ
//   SCALAR   … スカラー×単位行列（w·I）。w を 1 つだけ持つ（1 要素）
enum LeafStore : uint32_t { STORE_GENERAL = 0, STORE_COLUMN = 1, STORE_DIAGONAL = 2, STORE_SCALAR = 3 };

inline size_t leafElemCount(uint32_t store, size_t dim) {
    return store == STORE_GENERAL ? dim * dim : store == STORE_SCALAR ? 1 : dim;
}

struct ArrayLeaf {
    void*   reBuf;
    void*   imBuf;
    int64_t id;
    int16_t level;
    uint16_t store;                       // LeafStore
    std::atomic<uint32_t> refCount{0};
    uint64_t contentHash;                 // GPU が計算した中身のハッシュ（持ち方・大きさは含まない）
    bool memoed = false;                  // MEMOheads に登録済み（解放時に墓標にする）
    ArrayLeaf(size_t dim, void* reBuf, void* imBuf, int64_t id = 0, uint32_t store = STORE_GENERAL, uint64_t contentHash = 0);

    size_t dim() const { return size_t(1) << this->level; }
    // バッファに実際に入っている要素数
    size_t elemCount() const { return leafElemCount(this->store, this->dim()); }

    ArrayLeaf(const ArrayLeaf&) = delete;
    ArrayLeaf& operator=(const ArrayLeaf&) = delete;
    ~ArrayLeaf();
};
ostream& operator<<(std::ostream& os, const ArrayLeaf& sv);



#endif