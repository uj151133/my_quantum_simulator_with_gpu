#include <metal_stdlib>
using namespace metal;

#include "HeianShared.h"

// ============================================================================
// MEMOtails（GPU 側の Memo）— MEMOtails.cu の batch_memo_*_kernel と同じ動き
// GPU 上の直接写像の表。CPU 側の MEMOheads が正本で、こちらは「同じ中身の葉の候補」を見つけるための手がかり。
// 項目は非 atomic に書くので古い値を読むこともあるが、MEMOheads が「その id の葉が生きていて、
// 比べたバッファがその葉のもの」と確かめてから使うので、取り違えは起きない。
// CUDA と違い、表には GPU が読むための gpuAddress と、MEMOheads に返すためのハンドル（ArrayLeaf の
// reBuf / imBuf と同じ値）の両方を持つ。候補のバッファは MEMOtails.mm の常駐セットで常駐させてある。
// ★ MEMOtails.mm の MemoEntryHost / MemoOutHost と並び・型を一致させること
// ============================================================================
struct MemoEntry {
    ulong id;                      //  0  0 = 空き
    const device float* re;        //  8  実部のバッファ（全部ゼロなら 0）
    const device float* im;        // 16
    ulong reHandle;                // 24  実部のハンドル（MEMOheads に返す）
    ulong imHandle;                // 32
    uint  meta;                    // 40  持ち方 | (level << 8) | 有効の印
    uint  pad;                     // 44
};                                 // 48
static_assert(sizeof(MemoEntry) == 48, "MemoEntry の大きさが MEMOtails.mm の MemoEntryHost と合わない");

// ジョブごとの MEMOtails の結果（BatchOut とは別のバッファ）
struct MemoOut {
    ulong id;                      //  0  候補の id（0 なら候補なし）
    const device float* re;        //  8  候補のバッファ（比べるときに読む）
    const device float* im;        // 16
    ulong reHandle;                // 24  候補のハンドル（MEMOheads に返す）
    ulong imHandle;                // 32
    uint  diff;                    // 40  候補と比べて違う要素があれば 1
    uint  pad;                     // 44
};                                 // 48
static_assert(sizeof(MemoOut) == 48, "MemoOut の大きさが MEMOtails.mm の MemoOutHost と合わない");

inline uint memoLevel(uint dim) { return dim > 1u ? 31u - clz(dim) : 0u; }

// MEMOheads の firstId と同じ式（MEMOheads.cpp）
inline ulong memoFirstId(ulong hash, uint store, uint dim) {
    const ulong k = fmix64(hash ^ ((ulong)store << 56) ^ ((ulong)(memoLevel(dim) & 0xffffu) << 40));
    return k | 0x8000000000000000ul;
}

inline uint memoMeta(uint store, uint dim) { return store | (memoLevel(dim) << 8) | 0x80000000u; }

// 1) 表を引いて候補を決める（ジョブごとに 1 スレッド）
kernel void batch_memo_probe(
    const device JobDesc*   jobs  [[buffer(0)]],
    const device BatchOut*  out   [[buffer(1)]],
    device MemoOut*         mo    [[buffer(2)]],
    const device MemoEntry* tab   [[buffer(3)]],
    constant ulong&         mask  [[buffer(4)]],
    constant uint&          nJobs [[buffer(5)]],
    uint op                       [[thread_position_in_grid]]
) {
    if (op >= nJobs) return;
    const device JobDesc& j = jobs[op];
    const BatchOut o = out[op];
    device MemoOut& m = mo[op];
    m.id = 0ul; m.re = nullptr; m.im = nullptr; m.reHandle = 0ul; m.imHandle = 0ul; m.diff = 0u; m.pad = 0u;
    if (j.total == 0u || (o.zeroRe != 0u && o.zeroIm != 0u)) return;
    const ulong id = memoFirstId(o.hash, j.outStore, j.dim);
    const MemoEntry e = tab[(id >> 6) & mask];
    if (e.id == id && e.meta == memoMeta(j.outStore, j.dim)
        && ((e.re == nullptr) == (o.zeroRe != 0u)) && ((e.im == nullptr) == (o.zeroIm != 0u))) {
        m.id = id; m.re = e.re; m.im = e.im; m.reHandle = e.reHandle; m.imHandle = e.imHandle;
    }
}

// 2) 候補と中身を比べる（要素ごと。batch_op と同じ threadgroup 割り当て）
kernel void batch_memo_compare(
    const device JobDesc* jobs      [[buffer(0)]],
    const device uint*    blockToOp [[buffer(1)]],
    device MemoOut*       mo        [[buffer(2)]],
    uint bid                        [[threadgroup_position_in_grid]],
    uint lt                         [[thread_index_in_threadgroup]],
    uint tgsz                       [[threads_per_threadgroup]]
) {
    const uint op = blockToOp[bid];
    const device JobDesc& j = jobs[op];
    const uint tid = (bid - j.firstBlock) * tgsz + lt;
    if (tid >= j.total) return;
    device MemoOut& m = mo[op];
    if (m.id == 0ul) return;
    bool d = false;
    if (m.re != nullptr) d = d || (as_type<uint>(j.outRe[tid]) != as_type<uint>(m.re[tid]));
    if (m.im != nullptr) d = d || (as_type<uint>(j.outIm[tid]) != as_type<uint>(m.im[tid]));
    if (d) m.diff = 1u;   // 書く値は必ず 1
}

// 3) 一致しなかったジョブは、自分の結果を表に書く（次に同じ中身が来たときの候補になる）
kernel void batch_memo_finalize(
    const device JobDesc*  jobs    [[buffer(0)]],
    const device BatchOut* out     [[buffer(1)]],
    device MemoOut*        mo      [[buffer(2)]],
    device MemoEntry*      tab     [[buffer(3)]],
    constant ulong&        mask    [[buffer(4)]],
    constant uint&         nJobs   [[buffer(5)]],
    const device ulong*    handles [[buffer(6)]],   // ジョブごとの結果のハンドル（実部, 虚部）
    uint op                        [[thread_position_in_grid]]
) {
    if (op >= nJobs) return;
    const device JobDesc& j = jobs[op];
    const BatchOut o = out[op];
    device MemoOut& m = mo[op];
    if (j.total == 0u || (o.zeroRe != 0u && o.zeroIm != 0u)) return;
    if (m.id != 0ul && m.diff == 0u) return;   // 一致した
    m.id = 0ul; m.re = nullptr; m.im = nullptr; m.reHandle = 0ul; m.imHandle = 0ul;
    const ulong id = memoFirstId(o.hash, j.outStore, j.dim);
    MemoEntry e;
    e.id       = id;
    e.re       = (o.zeroRe != 0u) ? nullptr : j.outRe;
    e.im       = (o.zeroIm != 0u) ? nullptr : j.outIm;
    e.reHandle = (o.zeroRe != 0u) ? 0ul : handles[op * 2u];
    e.imHandle = (o.zeroIm != 0u) ? 0ul : handles[op * 2u + 1u];
    e.meta     = memoMeta(j.outStore, j.dim);
    e.pad      = 0u;
    tab[(id >> 6) & mask] = e;
}
