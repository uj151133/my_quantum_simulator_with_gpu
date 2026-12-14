#import <Metal/Metal.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "MEMOtails.h"

// MEMOtails（GPU 側の Memo、Metal 版）。CUDA 版（MEMOtails.cu）と同じ直接写像の表。
// 項目は MEMOtails.metal の MemoEntry。表の大きさは 2^QMDD_MEMO_GPU_BITS 項目
// （既定 22。Metal は 1 項目 48 バイトなので 192 MiB）。
// このファイルは ARC 前提（CMakeLists.txt で -fobjc-arc を付けている）。
#if !__has_feature(objc_arc)
#error "MEMOtails.mm は ARC（-fobjc-arc）でビルドすること"
#endif

// ★ MEMOtails.metal の MemoEntry / MemoOut と並び・型を一致させること
struct MemoEntryHost {
    uint64_t id;
    uint64_t re, im;               // gpuAddress（全部ゼロなら 0）
    uint64_t reHandle, imHandle;   // ハンドル（ArrayLeaf の reBuf / imBuf と同じ値）
    uint32_t meta;
    uint32_t pad;
};
static_assert(sizeof(MemoEntryHost) == 48, "MemoEntryHost の大きさが MEMOtails.metal の MemoEntry と合わない");
struct MemoOutHost {
    uint64_t id;
    uint64_t re, im;
    uint64_t reHandle, imHandle;
    uint32_t diff;
    uint32_t pad;
};
static_assert(sizeof(MemoOutHost) == 48, "MemoOutHost の大きさが MEMOtails.metal の MemoOut と合わない");

struct MEMOtails {
    id<MTLBuffer>  tab = nil;       // MemoEntryHost × (mask + 1)
    uint64_t       mask = 0;        // 項目数 - 1。場所は (id >> 6) & mask
    id<MTLComputePipelineState> probe = nil, compare = nil, finalize = nil;
    id             residency = nil; // id<MTLResidencySet>（macOS 15 以降）
    bool           dirty = false;   // 常駐セットを変えたが commit していない
    std::mutex     mx;              // residency と dirty を守る（プールのロックの内側で取る）
    std::once_flag once;
};
static MEMOtails g_memoTails;

static inline id<MTLBuffer> peekHandle(void* p) { return (__bridge id<MTLBuffer>)p; }

static id<MTLComputePipelineState> makePSO(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    id<MTLFunction> f = [lib newFunctionWithName:name];
    if (f == nil) return nil;
    NSError* err = nil;
    return [dev newComputePipelineStateWithFunction:f error:&err];
}

bool memoTailsEnsure(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> queue, NSUInteger batchTG,
                     const std::function<void(const std::function<void(void*)>&)>& forEachPoolBuffer) {
    if (@available(macOS 15.0, *)) {
        std::call_once(g_memoTails.once, [&] {
            id<MTLComputePipelineState> pp = makePSO(dev, lib, @"batch_memo_probe");
            id<MTLComputePipelineState> pc = makePSO(dev, lib, @"batch_memo_compare");
            id<MTLComputePipelineState> pf = makePSO(dev, lib, @"batch_memo_finalize");
            // batch_memo_compare は batch_op と同じく threadgroup batchTG 前提で添字を計算する
            if (pp == nil || pf == nil || pc == nil || pc.maxTotalThreadsPerThreadgroup < batchTG) {
                fprintf(stderr, "[MEMOtails.mm] batch_memo_* を threadgroup %zu で起動できないため MEMOtails を使いません\n",
                        (size_t)batchTG);
                return;
            }
            const char* e = getenv("QMDD_MEMO_GPU_BITS");
            const int bits = e ? atoi(e) : 22;
            const size_t n = size_t(1) << bits;
            id<MTLBuffer> tab = [dev newBufferWithLength:n * sizeof(MemoEntryHost) options:MTLResourceStorageModeShared];
            if (tab == nil) {
                throw std::runtime_error("GPU out of memory: " + std::to_string(n * sizeof(MemoEntryHost)) +
                                         " bytes required (MEMOtails)");
            }
            std::memset(tab.contents, 0, n * sizeof(MemoEntryHost));
            MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
            d.label = @"MEMOtails";
            NSError* err = nil;
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:d error:&err];
            if (rs == nil) {
                fprintf(stderr, "[MEMOtails.mm] 常駐セットを作れないため MEMOtails を使いません: %s\n",
                        err ? err.localizedDescription.UTF8String : "");
                return;
            }
            {   // ここから先にプールが確保した分は memoTailsResidencyAdd で入る
                std::lock_guard<std::mutex> lk(g_memoTails.mx);
                g_memoTails.residency = rs;
            }
            forEachPoolBuffer([&](void* h) {   // 既に確保済みの分も入れる（プールのロックの内側）
                std::lock_guard<std::mutex> lk(g_memoTails.mx);
                [rs addAllocation:peekHandle(h)];
            });
            {
                std::lock_guard<std::mutex> lk(g_memoTails.mx);
                [rs commit];
                g_memoTails.dirty = false;
            }
            [queue addResidencySet:rs];
            g_memoTails.probe    = pp;
            g_memoTails.compare  = pc;
            g_memoTails.finalize = pf;
            g_memoTails.mask = n - 1;
            g_memoTails.tab  = tab;
        });
        return g_memoTails.tab != nil;
    }
    return false;
}

void memoTailsResidencyAdd(void* h) {
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(g_memoTails.mx);
        if (!g_memoTails.residency || !h) return;
        [(id<MTLResidencySet>)g_memoTails.residency addAllocation:peekHandle(h)];
        g_memoTails.dirty = true;
    }
}

void memoTailsResidencyRemove(void* h) {
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(g_memoTails.mx);
        if (!g_memoTails.residency || !h) return;
        [(id<MTLResidencySet>)g_memoTails.residency removeAllocation:peekHandle(h)];
        g_memoTails.dirty = true;
    }
}

void memoTailsResidencyCommit() {
    if (@available(macOS 15.0, *)) {
        std::lock_guard<std::mutex> lk(g_memoTails.mx);
        if (g_memoTails.residency && g_memoTails.dirty) {
            [(id<MTLResidencySet>)g_memoTails.residency commit];
            g_memoTails.dirty = false;
        }
    }
}

void memoTailsClear(id<MTLCommandQueue> queue) {
    if (!g_memoTails.tab) return;
    // 表は解放済みのバッファを指していることがある。先に表を空にし、
    // それより前に投げた仕事（表の古い候補を読みうる）が終わるのを待つ。
    // 同じキューのコマンドバッファは投げた順に完了する。
    std::memset(g_memoTails.tab.contents, 0, (g_memoTails.mask + 1) * sizeof(MemoEntryHost));
    id<MTLCommandBuffer> fence = [queue commandBuffer];
    [fence commit];
    [fence waitUntilCompleted];
}

size_t memoTailsOutBytes(uint32_t nJobs) { return static_cast<size_t>(nJobs) * sizeof(MemoOutHost); }

id<MTLBuffer> memoTailsMakeHandles(id<MTLDevice> dev, void* const* outReH, void* const* outImH, uint32_t nJobs) {
    std::vector<uint64_t> hs(static_cast<size_t>(nJobs) * 2);
    for (uint32_t i = 0; i < nJobs; ++i) {
        hs[2 * i]     = reinterpret_cast<uint64_t>(outReH[i]);
        hs[2 * i + 1] = reinterpret_cast<uint64_t>(outImH[i]);
    }
    const NSUInteger len = hs.size() * sizeof(uint64_t);
    id<MTLBuffer> b = [dev newBufferWithBytes:hs.data() length:len options:MTLResourceStorageModeShared];
    if (b == nil) {
        throw std::runtime_error("GPU out of memory: " + std::to_string((size_t)len) + " bytes required (MEMOtails)");
    }
    return b;
}

void memoTailsEncode(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> desc, id<MTLBuffer> out, id<MTLBuffer> blockToOp,
                     id<MTLBuffer> memoOut, id<MTLBuffer> handles, uint32_t nJobs, MTLSize gridTG, MTLSize tgs) {
    const uint64_t mask = g_memoTails.mask;
    const MTLSize perJob = MTLSizeMake(nJobs, 1, 1);
    auto perJobTG = [&](id<MTLComputePipelineState> p) {
        NSUInteger n = p.maxTotalThreadsPerThreadgroup;
        if (n > nJobs) n = nJobs;
        return MTLSizeMake(n, 1, 1);
    };

    // 1) 表を引く（1 スレッド = 1 ジョブ）
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:g_memoTails.probe];
    [enc setBuffer:desc            offset:0 atIndex:0];
    [enc setBuffer:out             offset:0 atIndex:1];
    [enc setBuffer:memoOut         offset:0 atIndex:2];
    [enc setBuffer:g_memoTails.tab offset:0 atIndex:3];
    [enc setBytes:&mask  length:sizeof(uint64_t) atIndex:4];
    [enc setBytes:&nJobs length:sizeof(uint32_t) atIndex:5];
    [enc dispatchThreads:perJob threadsPerThreadgroup:perJobTG(g_memoTails.probe)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 2) 候補と中身を比べる（要素ごと）
    [enc setComputePipelineState:g_memoTails.compare];
    [enc setBuffer:desc      offset:0 atIndex:0];
    [enc setBuffer:blockToOp offset:0 atIndex:1];
    [enc setBuffer:memoOut   offset:0 atIndex:2];
    [enc dispatchThreadgroups:gridTG threadsPerThreadgroup:tgs];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // 3) 一致しなかったジョブは自分の結果を表に書く（1 スレッド = 1 ジョブ）
    [enc setComputePipelineState:g_memoTails.finalize];
    [enc setBuffer:desc            offset:0 atIndex:0];
    [enc setBuffer:out             offset:0 atIndex:1];
    [enc setBuffer:memoOut         offset:0 atIndex:2];
    [enc setBuffer:g_memoTails.tab offset:0 atIndex:3];
    [enc setBytes:&mask  length:sizeof(uint64_t) atIndex:4];
    [enc setBytes:&nJobs length:sizeof(uint32_t) atIndex:5];
    [enc setBuffer:handles         offset:0 atIndex:6];
    [enc dispatchThreads:perJob threadsPerThreadgroup:perJobTG(g_memoTails.finalize)];
}

void memoTailsReadHint(id<MTLBuffer> memoOut, uint32_t i, int64_t* outId, void** outRe, void** outIm) {
    const MemoOutHost& m = static_cast<const MemoOutHost*>(memoOut.contents)[i];
    *outId = static_cast<int64_t>(m.id);
    *outRe = reinterpret_cast<void*>(m.reHandle);
    *outIm = reinterpret_cast<void*>(m.imHandle);
}
