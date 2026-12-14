#include "MEMOheads.hpp"

namespace {

inline uint64_t fmix64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull;
    k ^= k >> 33;
    return k;
}

// 密葉の id は最上位ビットを立てた負値（終端 = 0、ノードのキー = 正の 63 ビットと重ならない）
constexpr uint64_t kLeafBit = 0x8000000000000000ull;

// 最初に試す id。中身のハッシュに持ち方と大きさを混ぜる（同じ値の並びでも持ち方が違えば別の行列）
int64_t firstId(const ArrayLeaf& l) {
    const uint64_t k = fmix64(l.contentHash ^ (uint64_t(l.store) << 56) ^ (uint64_t(uint16_t(l.level)) << 40));
    return static_cast<int64_t>(k | kLeafBit);
}

// 参照カウントが 0 でなければ +1 する（不可分）。0 なら解放の途中なので拾わない
bool tryRetain(ArrayLeaf* l) {
    uint32_t c = l->refCount.load(std::memory_order_acquire);
    while (c != 0) {
        if (l->refCount.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return true;
    }
    return false;
}

void dropRef(ArrayLeaf* l) {
    if (l->refCount.fetch_sub(1, std::memory_order_acq_rel) == 1) delete l;
}

// 比べる前に分かる違い（持ち方・大きさ・ゼロの成分の有無）
bool sameShape(const ArrayLeaf& a, const ArrayLeaf& b) {
    return a.store == b.store && a.level == b.level
        && (a.reBuf == nullptr) == (b.reBuf == nullptr)
        && (a.imBuf == nullptr) == (b.imBuf == nullptr);
}

}  // namespace

MEMOheads& MEMOheads::getInstance() {
    static MEMOheads* instance = new MEMOheads();   // 終了時の破棄順の問題を避けるため解放しない
    return *instance;
}

int64_t MEMOheads::rehash(int64_t id) {
    const uint64_t mask = kShards - 1;
    const uint64_t low  = static_cast<uint64_t>(id) & mask;
    return static_cast<int64_t>((fmix64(static_cast<uint64_t>(id)) & ~mask) | low | kLeafBit);
}

MEMOheads::Slot* MEMOheads::find(Shard& s, int64_t id) {
    const size_t cap = s.slots.size();
    if (cap == 0) return nullptr;
    for (size_t i = slotOf(id, cap);; i = (i + 1) & (cap - 1)) {
        Slot& e = s.slots[i];
        if (e.id == 0) return nullptr;
        if (e.id == id) return &e;
    }
}

void MEMOheads::grow(Shard& s) {
    const size_t cap = s.slots.empty() ? 1024 : s.slots.size() * 2;
    std::vector<Slot> old;
    old.swap(s.slots);
    s.slots.assign(cap, Slot{});
    for (const Slot& e : old) {
        if (e.id == 0) continue;
        size_t i = slotOf(e.id, cap);
        while (s.slots[i].id != 0) i = (i + 1) & (cap - 1);
        s.slots[i] = e;
    }
}

void MEMOheads::internBatch(ArrayLeaf* const* fresh, size_t n, ArrayLeaf** out, uint8_t* shared, const Hint* hints) {
    std::vector<int64_t>    ids(n);
    std::vector<ArrayLeaf*> cand(n, nullptr);
    std::vector<uint8_t>    done(n, 0);
    for (size_t i = 0; i < n; ++i) ids[i] = firstId(*fresh[i]);

    // GPU が比べた候補。その id の葉がまだ生きていて、比べたバッファがその葉のものなら一致（比べ直さない）
    if (hints) {
        for (size_t i = 0; i < n; ++i) {
            const Hint& h = hints[i];
            if (h.id == 0) continue;
            Shard& s = this->shards_[shardOf(h.id)];
            std::lock_guard<std::mutex> lk(s.mx);
            Slot* e = find(s, h.id);
            ArrayLeaf* l = e ? e->leaf : nullptr;
            if (l && sameShape(*l, *fresh[i]) && l->reBuf == h.re && l->imBuf == h.im && tryRetain(l)) {
                out[i] = l; shared[i] = 1; done[i] = 1;
            }
        }
    }

    std::vector<size_t>  pend;
    std::vector<LeafCmp> pairs;
    std::vector<uint8_t> eq;
    for (;;) {
        // 1) 各葉について、登録するか、比べる候補を 1 つ拾うところまで進める
        pend.clear(); pairs.clear();
        for (size_t i = 0; i < n; ++i) {
            if (done[i]) continue;
            for (;;) {
                Shard& s = this->shards_[shardOf(ids[i])];
                std::lock_guard<std::mutex> lk(s.mx);
                Slot* e = find(s, ids[i]);
                if (!e) {                                   // 空き → この id で登録
                    if ((s.used + 1) * 2 > s.slots.size()) grow(s);
                    const size_t cap = s.slots.size();
                    size_t k = slotOf(ids[i], cap);
                    while (s.slots[k].id != 0) k = (k + 1) & (cap - 1);
                    s.slots[k] = Slot{ids[i], fresh[i]};
                    ++s.used;
                    fresh[i]->id = ids[i];
                    fresh[i]->memoed = true;
                    out[i] = fresh[i]; shared[i] = 0; done[i] = 1;
                    break;
                }
                ArrayLeaf* l = e->leaf;
                if (l && sameShape(*l, *fresh[i]) && tryRetain(l)) { cand[i] = l; break; }
                ids[i] = rehash(ids[i]);                    // 墓標か、見るまでもなく別物 → 次の id
            }
            if (!done[i]) {
                pend.push_back(i);
                pairs.push_back(LeafCmp{cand[i]->reBuf, fresh[i]->reBuf, cand[i]->imBuf, fresh[i]->imBuf, fresh[i]->elemCount()});
            }
        }
        if (pend.empty()) return;

        // 2) 中身をまとめて比べる（ロックの外で。GPU の完了待ちで fiber が譲るため）
        eq.assign(pairs.size(), 0);
        gpuLeafBuffersEqualMany(pairs.data(), static_cast<int>(pairs.size()), eq.data());

        // 3) 同じなら共有、違えば再ハッシュして次の回へ
        for (size_t t = 0; t < pend.size(); ++t) {
            const size_t i = pend[t];
            if (eq[t]) { out[i] = cand[i]; shared[i] = 1; done[i] = 1; }
            else       { dropRef(cand[i]); ids[i] = rehash(ids[i]); }
            cand[i] = nullptr;
        }
    }
}

void MEMOheads::erase(const ArrayLeaf* leaf) {
    if (!leaf->memoed) return;
    Shard& s = this->shards_[shardOf(leaf->id)];
    std::lock_guard<std::mutex> lk(s.mx);
    Slot* e = find(s, leaf->id);
    if (e && e->leaf == leaf) e->leaf = nullptr;   // 墓標（id は残す）
}
