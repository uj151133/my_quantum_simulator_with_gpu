#ifndef MEMOHEADS_HPP
#define MEMOHEADS_HPP

#include <cstdint>
#include <mutex>
#include <vector>
#include "arrayLeaf.hpp"

// 密葉の表（MEMOheads）。同じ中身の葉を 1 枚にまとめ、葉の id を中身から決める。
//
// id は中身のハッシュ（持ち方・大きさ込み）から作る。同じ id の場所に別の中身の葉があったら、
// id を混ぜ直して（再ハッシュ）次の場所を探す。中身が同じかは GPU 上のバッファを全部比べて確かめるので、
// ハッシュが衝突しても別の中身を取り違えない。
//
// 表はオープンアドレス法。葉が解放されたら、その場所は墓標（leaf = nullptr）として id を持ったまま残す。
// 解放された id を別の中身に振り直すと、演算キャッシュに残った古い結果がその葉に返ってしまうため、
// 一度使った id は二度と別の中身には使わない。
//
// 表はシャードに分ける。id の下位ビットでシャードを決め、再ハッシュでも下位ビットは変えない。
class MEMOheads {
public:
    static MEMOheads& getInstance();

    // GPU が比べて見つけた候補（GPU の表、CUDA のみ）。id = 0 なら候補なし。
    // re / im は GPU が比べた相手のバッファ。CPU 側でその id の葉が生きていて、バッファが同じなら一致とみなす。
    struct Hint { int64_t id = 0; void* re = nullptr; void* im = nullptr; };

    // 作ったばかりの葉 fresh[0..n)（参照 0）をまとめて引く。
    // 同じ中身の生きた葉があれば out[i] にそれを入れる（参照 +1 済み、shared[i] = 1）。
    // なければ fresh[i] を登録して id を振り（fresh[i]->id に入れる）、out[i] = fresh[i]（shared[i] = 0、参照は増やさない）。
    // GPU の候補で決まらなかった分は、中身を 1 回の呼び出しでまとめて比べる。
    void internBatch(ArrayLeaf* const* fresh, size_t n, ArrayLeaf** out, uint8_t* shared, const Hint* hints = nullptr);

    // 葉の解放時に呼ぶ。その葉の場所を墓標にする。
    void erase(const ArrayLeaf* leaf);

    MEMOheads(const MEMOheads&) = delete;
    MEMOheads& operator=(const MEMOheads&) = delete;

private:
    MEMOheads() = default;

    struct Slot {
        int64_t    id   = 0;         // 0 = 空き
        ArrayLeaf* leaf = nullptr;   // nullptr かつ id != 0 = 墓標
    };
    struct Shard {
        std::mutex        mx;
        std::vector<Slot> slots;     // 大きさは 2 のべき
        size_t            used = 0;  // 生きた葉 + 墓標
    };
    static constexpr size_t kShardBits = 6;
    static constexpr size_t kShards    = size_t(1) << kShardBits;
    Shard shards_[kShards];

    static size_t shardOf(int64_t id) { return static_cast<uint64_t>(id) & (kShards - 1); }
    static size_t slotOf(int64_t id, size_t cap) { return (static_cast<uint64_t>(id) >> kShardBits) & (cap - 1); }
    static Slot*  find(Shard& s, int64_t id);
    static void   grow(Shard& s);
    static int64_t rehash(int64_t id);   // シャードの下位ビットと葉の印（最上位ビット）は変えない
};

#endif
