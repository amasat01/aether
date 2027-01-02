//! Fixed C++ text of the host lane features: the interchanged lane loops, the sample split's entries and the mask helpers.
/// The mask helpers of the host text; `@FINISH_LANES@` stands for the finished-count commit, `FINISH_LANES`, of a unit that
/// finishes.
const HOST_MASK_HELPERS: &str = r####"#if (defined(__AVX512F__) && defined(__GNUC__) && !defined(__clang__)) || defined(__aarch64__)
#define HAWK_HOST_LANE_GUARDS 1
#else
#define HAWK_HOST_LANE_GUARDS 0
#endif

namespace hawk_abi {

// Samples per block of the lane-guarded loop (one zmm of guard bytes).
inline constexpr aether::offset_t kHostLaneBlock = 64;

static inline aether::offset_t lane_block_end(aether::offset_t lo, aether::offset_t hi)
{
    return hi - lo < kHostLaneBlock ? hi : lo + kHostLaneBlock;
}

struct HostLaneMaskRef {
    HAWK_LANE_T lane;
    bool eval() const { return lane != 0.0; }
};

// A block's guards, one float64 lane per sample of [base, base + kHostLaneBlock).
struct HostLaneMask {
    const HAWK_LANE_T* lanes;
    aether::offset_t base;
    HostLaneMaskRef operator[](const aether::SampleIndex& at) const
    {
        return HostLaneMaskRef{ lanes[at.global() - base] };
    }
};

struct HostMaskRef {
    const unsigned char* at;
    bool eval() const { return *at != 0; }
};

struct HostMask {
    const unsigned char* data;
    HostMaskRef operator[](const aether::SampleIndex& at) const
    {
        return HostMaskRef{ data + at.global() };
    }
    // Widen the guards of samples [lo, hi) into out[0, hi - lo).
    HostLaneMask lanes(HAWK_LANE_T* out, aether::offset_t lo, aether::offset_t hi) const
    {
        for (aether::offset_t s = lo; s < hi; ++s)
            out[s - lo] = data[s] != 0 ? 1.0 : 0.0;
        return HostLaneMask{ out, lo };
    }
};

static inline HostMask host_mask(const eagle::plugin::ScalarHandle& m)
{
    return HostMask{ static_cast<const unsigned char*>(m.data) };
}

#if HAWK_HOST_LANE_GUARDS
struct HostLaneFinishRef {
    HAWK_LANE_T* lane;
    void operator=(bool v) const { *lane = v ? 1.0 : 0.0; }
};

// The finish epilogue's mask writes inside a lane-guarded block land in the
// sample's own guard lane, so the block's loop stores no byte and calls nothing.
struct HostLaneFinish {
    HAWK_LANE_T* lanes;
    aether::offset_t base;
    HostLaneFinishRef operator[](const aether::SampleIndex& at) const
    {
        return HostLaneFinishRef{ lanes + (at.global() - base) };
    }
};

// The finish epilogue's count inside a lane-guarded block: a plain increment
// of the block's own tally, which finish_lanes adds to the counter at once.
// (A float64 tally keeps the loop's narrowest type the float64 lane; it
// counts at most kHostLaneBlock, exactly.)
struct HostLaneTally {
    HAWK_LANE_T* finished;
};

static inline void finish_count(const HostLaneTally& tally) { *tally.finished += 1.0; }

@FINISH_LANES@#endif

}  // namespace hawk_abi
"####;
/// The statement that asks the compiler to vectorize a loop whose iterations are independent.
///
/// Clang's `vectorize(enable)` asks for vectorization and leaves the legality check to the compiler. The stronger
/// `vectorize(assume_safety)` is not used: it removes every memory dependence from the check, including the one through
/// a stack object that a loop body declares and every iteration reuses at one address (an item written at an index only
/// known at run time). The vectorizer then keeps one store and one load of that object for a whole vector of iterations
/// and every lane reads the last lane's value.
pub const INDEPENDENT_ITERATIONS: &str = r####"#if defined(__clang__)
#pragma clang loop vectorize(enable)
#elif defined(__GNUC__)
#pragma GCC ivdep
#endif"####;
/// The statement that asks the compiler to vectorize a loop whose body declares an array of the body's frame. The array is the
/// loop body's own, which the compiler keeps at one address for every iteration: no promise of independent iterations may
/// stand over it. Clang keeps `vectorize(enable)` and its legality check; gcc is given no `ivdep`, which like clang's
/// `assume_safety` lets the lanes share the one array (a run under that promise gave 500 of 1003 values wrong).
pub const FRAME_ITERATIONS: &str = r####"#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif"####;
/// [`TRIP_ITERATIONS`] for a trip loop whose body declares an array of the body's frame: the iteration hint stays and gcc's
/// promise of independent iterations goes, for the reason [`FRAME_ITERATIONS`] gives.
pub const FRAME_TRIP_ITERATIONS: &str = r####"#if defined(__clang__) && defined(__aarch64__)
#pragma clang loop vectorize(enable) interleave_count(4)
#elif defined(__clang__)
#pragma clang loop vectorize(enable)
#endif"####;
/// The helpers of the interchanged lane loops.
pub const INTERCHANGE_HELPERS: &str = r####"#if defined(__aarch64__)
#include <algorithm>
#endif
namespace hawk_abi {

template <aether::offset_t Tile, class T>
static inline void lane_put(T* lanes, aether::offset_t t, const T& v)
{
    lanes[t] = v;
}

template <aether::offset_t Tile, class T, std::size_t... Es>
static inline void lane_put(T* lanes, aether::offset_t t,
                            const aether::Item<T, Es...>& v)
{
    for (std::size_t c = 0; c < (std::size_t{1} * ... * Es); ++c)
        lanes[static_cast<aether::offset_t>(c) * Tile + t] = v.data()[c];
}

// A finished lane keeps its old value: `on ? v : old`, one select per row.
template <aether::offset_t Tile, class T>
static inline void lane_keep(T* lanes, aether::offset_t t, bool on, const T& v)
{
    lanes[t] = blend(on, v, lanes[t]);
}

template <aether::offset_t Tile, class T, std::size_t... Es>
static inline void lane_keep(T* lanes, aether::offset_t t, bool on,
                             const aether::Item<T, Es...>& v)
{
    for (std::size_t c = 0; c < (std::size_t{1} * ... * Es); ++c) {
        T& slot = lanes[static_cast<aether::offset_t>(c) * Tile + t];
        slot = blend(on, v.data()[c], slot);
    }
}

template <class V>
struct LaneOf {
    using type = V;
    static V get(const V* lanes, aether::offset_t, aether::offset_t t)
    {
        return lanes[t];
    }
};

template <class T, std::size_t... Es>
struct LaneOf<aether::Item<T, Es...>> {
    using type = T;
    static aether::Item<T, Es...> get(const T* lanes, aether::offset_t tile,
                                      aether::offset_t t)
    {
        aether::Item<T, Es...> v;
        for (std::size_t c = 0; c < (std::size_t{1} * ... * Es); ++c)
            v.data()[c] = lanes[static_cast<aether::offset_t>(c) * tile + t];
        return v;
    }
};

template <class V, aether::offset_t Tile>
static inline V lane_get(const typename LaneOf<V>::type* lanes, aether::offset_t t)
{
    return LaneOf<V>::get(lanes, Tile, t);
}

// The lanes one chunk of the interchanged loop advances together: one vector
// register of float64 (8 under AVX-512, 4 under AVX, 2 otherwise), so a
// chunk's carried values stay in registers across its trips.
#if defined(__AVX512F__)
inline constexpr aether::offset_t kHostChunk = 8;
#elif defined(__AVX__)
inline constexpr aether::offset_t kHostChunk = 4;
#else
inline constexpr aether::offset_t kHostChunk = 2;
#endif
// Chunks' worth of vector registers the target wants on top of the step's own
// (chunk_vectors): four on aarch64, whose cores issue four NEON FMAs a cycle.
#if defined(__aarch64__)
inline constexpr aether::offset_t kHostChunkVectors = 4;
#else
inline constexpr aether::offset_t kHostChunkVectors = 1;
#endif

}  // namespace hawk_abi
"####;
/// The helper that writes one row of lanes.
pub const LANE_ROW_HELPER: &str = r####"namespace hawk_abi {

template <class T, std::size_t W, aether::offset_t Tile>
struct TileLane {
    using element_type = T;
    using element_extents = aether::extents<W>;
    T* base;
    T& at(std::size_t k) const { return base[k]; }
    /** the row as an aether expression (a stride-0 sample mode: every sample reads this lane's row) */
    auto expr() const
    {
        using Ext = aether::extents<W, aether::dyn>;
        using V = aether::View<T, Ext, aether::layout_stride>;
        return V(base, typename V::mapping_type(Ext(1), {std::size_t{1}, std::size_t{0}}), aether::Device{});
    }
};

template <class T, std::size_t W, aether::offset_t Tile>
static inline TileLane<T, W, Tile> tile_lane(T* rows, aether::offset_t t)
{
    return TileLane<T, W, Tile>{rows + static_cast<std::size_t>(t) * W};
}

}  // namespace hawk_abi
"####;
/// The helpers of the loop entries.
pub const LOOP_HELPERS: &str = r####"namespace hawk_abi {

#if defined(__AVX512F__)
inline constexpr aether::offset_t kHostVectorBytes = 64;
#elif defined(__AVX__)
inline constexpr aether::offset_t kHostVectorBytes = 32;
#else
inline constexpr aether::offset_t kHostVectorBytes = 16;
#endif
inline constexpr aether::offset_t kHostLoopRegisters = 8;
inline constexpr aether::offset_t kHostLoopTile =
    kHostLoopRegisters * kHostVectorBytes / static_cast<aether::offset_t>(sizeof(HAWK_LANE_T));

}  // namespace hawk_abi
"####;
/// The prelude of the loop entries.
pub const LOOP_PRELUDE: &str = r####"#ifndef HAWK_HOST_INTERCHANGE
#define HAWK_HOST_INTERCHANGE 1
#endif
// hawk host loop interchange: tile = hawk_abi::kHostLoopTile
"####;
/// The statement that keeps the compiler from unrolling a copy-in loop.
pub const COPY_IN_NO_UNROLL: &str = r####"#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 1
#endif"####;
/// The statement that sets the trip loop's iteration hint; it asks for vectorization the way
/// [`INDEPENDENT_ITERATIONS`] does and for the same reason.
pub const TRIP_ITERATIONS: &str = r####"#if defined(__clang__) && defined(__aarch64__)
#pragma clang loop vectorize(enable) interleave_count(4)
#elif defined(__clang__)
#pragma clang loop vectorize(enable)
#elif defined(__GNUC__)
#pragma GCC ivdep
#endif"####;

/// The commit of a block's finished samples, at the count's type `@COUNT@`.
const FINISH_LANES: &str = r####"// Commit a block's guard lanes back to the mask bytes of samples [lo, hi) (a
// set lane is a set byte), then its tally to the counter in ONE relaxed add:
// the same total as one increment per newly finished sample.
template <class ViewT>
static inline void finish_lanes(const HostMask& m, const HAWK_LANE_T* lanes,
                                aether::offset_t lo, aether::offset_t hi,
                                HAWK_LANE_T tally, const ViewT& counter)
{
    unsigned char* bytes = const_cast<unsigned char*>(m.data);
    for (aether::offset_t s = lo; s < hi; ++s) {
        if (lanes[s - lo] != 0.0)
            bytes[s] = 1;
    }
    const auto finished = static_cast<@COUNT@>(tally);
    if (finished != 0) {
        auto* cell = const_cast<@COUNT@*>(
            reinterpret_cast<const @COUNT@*>(counter.data()));
        std::atomic_ref<@COUNT@>(*cell).fetch_add(finished, std::memory_order_relaxed);
    }
}
"####;

/// The mask helpers of the host text; `count` is the C++ type of the count of finished samples, for a unit that finishes.
pub fn host_mask_helpers(count: Option<&str>) -> String {
    let commit = count.map_or(String::new(), |count| {
        FINISH_LANES.replace("@COUNT@", count)
    });
    HOST_MASK_HELPERS.replace("@FINISH_LANES@", &commit)
}
