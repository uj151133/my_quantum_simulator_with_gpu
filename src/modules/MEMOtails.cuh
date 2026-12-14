#ifndef MEMOTAILS_CUH
#define MEMOTAILS_CUH

// MEMOtails（GPU 側の Memo、CUDA 版）。Heian.cu の一括処理から呼ぶ。
// Metal 版は MEMOtails.h / MEMOtails.mm / MEMOtails.metal。
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include "Heian.cuh"

// 最初に使うときに表を確保して 0 で埋める（2 回目以降は何もしない）
void memoTailsEnsure();

// 一括処理のハッシュを出した後に、表を引く・候補と比べる・表に書く の 3 本を s に積む。
// CUDA Graph の取り込み中に呼んでよい（表の番地は確保後に変わらない）。
//   jobs/out … 一括処理の記述子と結果（nJobs 個。finBlocks = ceil(nJobs / 256)）
//   blockToOp/gridTotal/block … batch_op_kernel と同じブロック割り当て
void memoTailsEncode(cudaStream_t s, const JobDescCUDA* jobs, uint32_t nJobs, uint32_t finBlocks,
                     const uint32_t* blockToOp, uint32_t gridTotal, uint32_t block, PostOut* out);

// 表を空にする。表が指すバッファを cudaFree する前に呼ぶ（表が無ければ何もしない）
void memoTailsClear();

#endif // MEMOTAILS_CUH
