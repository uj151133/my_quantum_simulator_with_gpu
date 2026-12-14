#ifndef MEMOTAILS_H
#define MEMOTAILS_H

// MEMOtails（GPU 側の Memo、Metal 版）。Heian.mm から呼ぶ（Objective-C++ 専用）。
// CUDA 版は MEMOtails.cuh / MEMOtails.cu、カーネルは MEMOtails.metal。
//
// Metal ではカーネルが gpuAddress で読むバッファを常駐させておく必要がある。表の候補は
// どのまとめ投げにも束ねていない古い葉のバッファなので、プールが確保したバッファを全部
// 常駐セット（MTLResidencySet、macOS 15 以降）に入れておく。macOS 15 未満では MEMOtails を使わない
// （MEMOheads だけで動く）。下の関数はどれも macOS 15 未満で呼んでよい（何もしない）。
#import <Metal/Metal.h>
#include <cstddef>
#include <cstdint>
#include <functional>

// 使えるようにする。最初の 1 回だけ表と常駐セットを作る。使えなければ false。
//   batchTG           … 一括処理の threadgroup の大きさ（batch_memo_compare もこれで起動する）
//   forEachPoolBuffer … プールが確保済みのバッファ（ハンドル）を全部 f に渡す。プールのロックを持ったまま呼ぶこと
bool memoTailsEnsure(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> queue, NSUInteger batchTG,
                     const std::function<void(const std::function<void(void*)>&)>& forEachPoolBuffer);

// プールがバッファを確保した / 手放すときに呼ぶ（常駐セットに出し入れする）
void memoTailsResidencyAdd(void* h);
void memoTailsResidencyRemove(void* h);
// 出し入れを GPU に反映する（変えていなければ何もしない）
void memoTailsResidencyCommit();

// 表を空にし、それより前に投げた仕事（表の古い候補を読みうる）が終わるのを待つ。
// プールがバッファを手放す前に呼ぶ（表が無ければ何もしない）
void memoTailsClear(id<MTLCommandQueue> queue);

// 一括処理 1 回分の準備。
//   memoOutBytes … 結果バッファに要るバイト数（ジョブ 1 つ分 × nJobs）
//   makeHandles  … ジョブごとの結果のハンドル（実部, 虚部）を詰めたバッファ。表に書くときに使う
size_t        memoTailsOutBytes(uint32_t nJobs);
id<MTLBuffer> memoTailsMakeHandles(id<MTLDevice> dev, void* const* outReH, void* const* outImH, uint32_t nJobs);

// 一括処理のハッシュを出した後に、表を引く・候補と比べる・表に書く の 3 本を enc に積む。
//   desc / out / blockToOp / gridTG / tgs … batch_op と同じもの
void memoTailsEncode(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> desc, id<MTLBuffer> out, id<MTLBuffer> blockToOp,
                     id<MTLBuffer> memoOut, id<MTLBuffer> handles, uint32_t nJobs, MTLSize gridTG, MTLSize tgs);

// i 番目のジョブの結果（同じ中身の葉の候補。id = 0 なら候補なし）
void memoTailsReadHint(id<MTLBuffer> memoOut, uint32_t i, int64_t* outId, void** outRe, void** outIm);

#endif // MEMOTAILS_H
