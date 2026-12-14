#ifndef HEIAN_CUH
#define HEIAN_CUH

// CUDA バックエンドのヘッダ。Heian.cu だけが実装し、CPU 側は USE_CUDA のときだけ見る。
// Metal 版は Heian.h。公開 API（BatchJob と各 Wrapper）は両者で一致させること。
//   公開 API を変えたら Heian.h も直す
//   CUDA 固有部分（GPUInputHeaderCUDA 以下）は Metal 側に対応物がある: Heian.h の GPUInputHeader
#include <cstddef>
#include <cstdint>
#include <vector>
#include "backend.hpp"

// === 公開 API（Heian.h と一致させること）====================================
// 互いに独立な演算をまとめて 1 往復で処理する。
// オペランドのサイズは演算ごとに違ってよい。
//   CUDA  … threadgroup(block)→演算番号の対応表を持つカーネルを 6 本、CUDA Graph で 1 回起動
//   Metal … 同じ対応表で 6 本を 1 エンコーダに積み 1 回 commit（Metal 3 / macOS 13 以降。
//           それ未満か threadgroup 256 を起動できない GPU なら、ジョブごとに積む従来版）
struct BatchJob {
    const GPUInput* A;
    const GPUInput* B;
    uint32_t outStore = 0;        // 結果の持ち方（LeafStore。outputStore() で決める）
    // --- 以下は実行後に埋まる ---
    void*    outRe   = nullptr;
    void*    outIm   = nullptr;   // 成分が全ゼロなら nullptr
    int64_t  outId   = 0;
    gpu_precision outCoef[2] = {0, 0};
    uint32_t dim     = 0;         // 結果の一辺（mul/add は A.dim、kron は A.dim*B.dim）
    // MEMOtails（GPU 側の表）で見つけた同じ中身の葉の候補。id = 0 なら候補なし
    int64_t  memoId  = 0;
    void*    memoRe  = nullptr;
    void*    memoIm  = nullptr;
};

#ifdef __cplusplus
extern "C" {
#endif
void runMulAny2Wrapper(
    const GPUInput& A, const GPUInput& B, uint32_t outStore,
    void** outRe, void** outIm, int64_t* outId, gpu_precision* outCoef
);
void runAddAny2Wrapper(
    const GPUInput& A, const GPUInput& B, uint32_t outStore,
    void** outRe, void** outIm, int64_t* outId, gpu_precision* outCoef
);
void runKronAny2Wrapper(
    const GPUInput& A, const GPUInput& B, uint32_t outStore,
    void** outRe, void** outIm, int64_t* outId, gpu_precision* outCoef
);

void runMulBatchWrapper(BatchJob* jobs, int nJobs);
void runAddBatchWrapper(BatchJob* jobs, int nJobs);
void runKronBatchWrapper(BatchJob* jobs, int nJobs);

void releaseGpuBuffer(void* p);

bool copyGpuBufferToHostFloat(void* gpuHandle, float* dst, size_t count);

bool copyGpuBufferToHostDouble(void* gpuHandle, double* dst, size_t count);
#ifdef __cplusplus
}
#endif

// === 以下は CUDA 固有。nvcc でコンパイルするときだけ有効 ======================
// CPU 側（g++）もこのヘッダを include するので、CUDA 構文はここから下に閉じ込める。
#ifdef __CUDACC__

constexpr uint32_t KIND_QMDD     = 1; // SonKind::QMDDNode
constexpr uint32_t KIND_SV       = 2; // SonKind::ArrayLeaf

// Heian.h の GPUInputHeader と役割が同じ（精度と全ゼロの伝え方だけ違う）:
//   CUDA  … ハンドルをそのまま nullptr で渡し、カーネル内で null 判定
//   Metal … hasRe / hasIm フラグで伝える（nil バッファの参照を避けるため）
struct GPUInputHeaderCUDA {
    uint32_t kind;
    double root_re;
    double root_im;
    uint32_t dim;      // 元の（小さい）一辺
    uint32_t pad;      // 単位行列パディング倍率。実効の一辺は dim*pad
    uint32_t store;    // ArrayLeaf のバッファの持ち方（LeafStore）
};
__device__ __host__ inline uint32_t effDimH(const GPUInputHeaderCUDA& h) { return h.dim * h.pad; }

struct Cx {
    double re;
    double im;
};

// 1 op の結果（係数とハッシュ）をまとめて 1 回で転送するための箱
struct PostOut {
    double   coefRe;
    double   coefIm;
    uint64_t hash;
    uint32_t zeroRe;   // 実部が全要素ゼロなら 1
    uint32_t zeroIm;   // 虚部が全要素ゼロなら 1
    // MEMOtails（GPU 側の表）で見つけて中身が一致した葉の id とバッファ。0 なら候補なし
    uint64_t memoId;
    uint64_t memoRe;
    uint64_t memoIm;
    uint32_t memoDiff; // 候補と比べて違う要素があれば 1
    uint32_t memoPad;
};

// splitmix64 / MurmurHash3 の fmix64（要素ハッシュと MEMOtails の id で使う）
__device__ inline uint64_t fmix64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull;
    k ^= k >> 33;
    return k;
}

// バッチ実行の 1 ジョブ分の記述子（Heian.cu と MEMOtails.cu のカーネルが読む）
struct JobDescCUDA {
    GPUInputHeaderCUDA hdrA, hdrB;
    const GPUEdge* edgesA;
    const GPUEdge* edgesB;
    const double*  inReA;  const double* inImA;
    const double*  inReB;  const double* inImB;
    double*        outRe;  double*       outIm;
    uint32_t dim;          // 結果の一辺
    uint32_t total;        // 結果の要素数（持ち方で決まる。GENERAL なら dim*dim、列・対角なら dim）
    uint32_t outStore;     // 結果の持ち方（LeafStore）
    uint32_t firstBlock;   // このジョブの先頭ブロック番号
    uint32_t partialOff;   // 部分和バッファ内のオフセット
    uint32_t nBlocks;
};

// L2 正規化後は全要素 <= 1 なので、この絶対値閾値がそのまま相対誤差になる
#ifndef QMDD_GPU_ZERO_EPS
#define QMDD_GPU_ZERO_EPS 1e-13
#endif

inline GPUInputHeaderCUDA makeHeader(const GPUInput& in) {
    GPUInputHeaderCUDA h{};
    h.kind = static_cast<uint32_t>(in.kind);
    h.root_re = static_cast<double>(in.root_re);
    h.root_im = static_cast<double>(in.root_im);
    h.dim = static_cast<uint32_t>(in.dim);
    h.pad = in.pad ? in.pad : 1u;
    h.store = in.store;
    return h;
}

#define CUDA_CHECK(expr) do {                                  \
    cudaError_t _e = (expr);                                   \
    if (_e != cudaSuccess) {                                   \
        throw std::runtime_error(cudaGetErrorString(_e));      \
    }                                                          \
} while (0)

#endif  // __CUDACC__
#endif  // HEIAN_CUH
