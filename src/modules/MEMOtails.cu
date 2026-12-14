#include "MEMOtails.cuh"

#include <cstdlib>
#include <mutex>

// GPU 上の直接写像の表。CPU 側の MEMOheads が正本で、こちらは「同じ中身の葉の候補」を見つけるための手がかり。
// 項目は非 atomic に書くので古い・壊れた値を読むこともあるが、CPU が「その id の葉が生きていて、
// 比べたバッファがその葉のもの」と確かめてから使うので、取り違えは起きない。
// 表は最初に使うときに確保して 0 で埋める。大きさは 2^QMDD_MEMO_GPU_BITS 項目（既定 22 = 128 MiB）
struct MEMOtails {
    struct Entry {
        uint64_t id;      // 0 = 空き
        uint64_t re;      // 実部のバッファ（全部ゼロなら 0）
        uint64_t im;      // 虚部のバッファ（全部ゼロなら 0）
        uint32_t meta;    // 持ち方 | (level << 8) | 有効の印
        uint32_t pad;
    };
    Entry*         tab  = nullptr;
    uint64_t       mask = 0;      // 項目数 - 1。場所は (id >> 6) & mask
    std::once_flag once;
};
static MEMOtails g_memoTails;

__device__ inline uint32_t memoLevel(uint32_t dim) { return dim > 1 ? 31u - __clz(dim) : 0u; }

// MEMOheads の firstId と同じ式（MEMOheads.cpp）
__device__ inline uint64_t memoFirstId(uint64_t hash, uint32_t store, uint32_t dim) {
    const uint64_t k = fmix64(hash ^ (static_cast<uint64_t>(store) << 56) ^ (static_cast<uint64_t>(memoLevel(dim) & 0xffffu) << 40));
    return k | 0x8000000000000000ull;
}

__device__ inline uint32_t memoMeta(uint32_t store, uint32_t dim) { return store | (memoLevel(dim) << 8) | 0x80000000u; }

// 1) 表を引いて候補を決める（ジョブごとに 1 スレッド）
__global__ void batch_memo_probe_kernel(const JobDescCUDA* jobs, uint32_t nJobs, PostOut* out,
                                        const MEMOtails::Entry* tab, uint64_t mask) {
    const uint32_t op = blockIdx.x * blockDim.x + threadIdx.x;
    if (op >= nJobs) return;
    const JobDescCUDA j = jobs[op];
    PostOut& o = out[op];
    o.memoId = 0; o.memoRe = 0; o.memoIm = 0; o.memoDiff = 0;
    if (j.total == 0 || (o.zeroRe && o.zeroIm)) return;
    const uint64_t id = memoFirstId(o.hash, j.outStore, j.dim);
    const MEMOtails::Entry e = tab[(id >> 6) & mask];
    if (e.id == id && e.meta == memoMeta(j.outStore, j.dim)
        && ((e.re == 0) == (o.zeroRe != 0)) && ((e.im == 0) == (o.zeroIm != 0))) {
        o.memoId = id; o.memoRe = e.re; o.memoIm = e.im;
    }
}

// 2) 候補と中身を比べる（要素ごと。batch_op_kernel と同じブロック割り当て）
__global__ void batch_memo_compare_kernel(const JobDescCUDA* jobs, const uint32_t* blockToOp, PostOut* out) {
    const uint32_t op = blockToOp[blockIdx.x];
    const JobDescCUDA j = jobs[op];
    const uint32_t tid = (blockIdx.x - j.firstBlock) * blockDim.x + threadIdx.x;
    if (tid >= j.total) return;
    PostOut& o = out[op];
    if (o.memoId == 0) return;
    bool d = false;
    if (o.memoRe) d |= __double_as_longlong(j.outRe[tid]) != __double_as_longlong(reinterpret_cast<const double*>(o.memoRe)[tid]);
    if (o.memoIm) d |= __double_as_longlong(j.outIm[tid]) != __double_as_longlong(reinterpret_cast<const double*>(o.memoIm)[tid]);
    if (d) o.memoDiff = 1u;   // 書く値は必ず 1
}

// 3) 一致しなかったジョブは、自分の結果を表に書く（次に同じ中身が来たときの候補になる）
__global__ void batch_memo_finalize_kernel(const JobDescCUDA* jobs, uint32_t nJobs, PostOut* out,
                                           MEMOtails::Entry* tab, uint64_t mask) {
    const uint32_t op = blockIdx.x * blockDim.x + threadIdx.x;
    if (op >= nJobs) return;
    const JobDescCUDA j = jobs[op];
    PostOut& o = out[op];
    if (j.total == 0 || (o.zeroRe && o.zeroIm)) return;
    if (o.memoId != 0 && o.memoDiff == 0) return;   // 一致した
    o.memoId = 0; o.memoRe = 0; o.memoIm = 0;
    const uint64_t id = memoFirstId(o.hash, j.outStore, j.dim);
    MEMOtails::Entry e;
    e.id   = id;
    e.re   = o.zeroRe ? 0 : reinterpret_cast<uint64_t>(j.outRe);
    e.im   = o.zeroIm ? 0 : reinterpret_cast<uint64_t>(j.outIm);
    e.meta = memoMeta(j.outStore, j.dim);
    e.pad  = 0;
    tab[(id >> 6) & mask] = e;
}

void memoTailsEnsure() {
    std::call_once(g_memoTails.once, [] {
        const char* e = getenv("QMDD_MEMO_GPU_BITS");
        const int bits = e ? atoi(e) : 22;
        const size_t n = size_t(1) << bits;
        CUDA_CHECK(cudaMalloc(&g_memoTails.tab, n * sizeof(MEMOtails::Entry)));
        CUDA_CHECK(cudaMemset(g_memoTails.tab, 0, n * sizeof(MEMOtails::Entry)));
        CUDA_CHECK(cudaDeviceSynchronize());
        g_memoTails.mask = n - 1;
    });
}

void memoTailsEncode(cudaStream_t s, const JobDescCUDA* jobs, uint32_t nJobs, uint32_t finBlocks,
                     const uint32_t* blockToOp, uint32_t gridTotal, uint32_t block, PostOut* out) {
    batch_memo_probe_kernel   <<<finBlocks, 256, 0, s>>>(jobs, nJobs, out, g_memoTails.tab, g_memoTails.mask);
    batch_memo_compare_kernel <<<gridTotal, block, 0, s>>>(jobs, blockToOp, out);
    batch_memo_finalize_kernel<<<finBlocks, 256, 0, s>>>(jobs, nJobs, out, g_memoTails.tab, g_memoTails.mask);
}

void memoTailsClear() {
    if (!g_memoTails.tab) return;
    cudaDeviceSynchronize();
    cudaMemset(g_memoTails.tab, 0, (g_memoTails.mask + 1) * sizeof(MEMOtails::Entry));
    cudaDeviceSynchronize();
}
