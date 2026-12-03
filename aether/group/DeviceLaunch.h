// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file DeviceLaunch.h
 * @brief `aether::launchGroups` on a CUDA device: runs a group kernel natively,
 * one thread block per group.
 *
 * The device sibling of `aether/group/Launch.h`; a translation unit includes
 * one of the two. A lane is a thread: its place is `threadIdx.x`, the size of
 * its group is the block's, and `barrier()` is the block barrier. The combines
 * and the scratch planes live in the block's dynamic shared memory. The
 * reductions add in the order of the host launcher.
 *
 *     struct Total {
 *         const double* x;
 *         double* y;
 *         AETHER_DEVICE() void operator()(std::size_t lane) const
 *         {
 *             groupTotal(x[lane], y[lane]);
 *         }
 *     };
 *     aether::launchGroups(aether::lanes(8), laneCount, Total{ x, y });
 *
 * A kernel written without execution-space annotations is made callable on the
 * device by a `__host__ __device__` declaration ahead of the header that
 * defines it.
 *
 * Under `key(plane, keys)` the keys are read back to the host, the lanes are
 * ordered by key there, and the groups of one size make one grid of blocks of
 * that size. The plane is a view of one integer per lane that the device reads.
 *
 * A launch the device cannot run (a group above the block limit or above its
 * `maxSize`, a key out of range) stops before it starts. A misuse only the
 * lanes can see (a membership other than the launch's, a second declaration, a
 * scratch misuse) is recorded by the first lane that sees it, and the launch
 * stops by name after its blocks have run: what they wrote is then not to be
 * used.
 */

#if !defined(__CUDACC__) || !defined(AETHER_HAS_CUDA)
#error                                                                         \
    "aether/group/DeviceLaunch.h needs the device compiler of a CUDA build; include aether/group/Launch.h to run on the host"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "aether/backend/cuda/Launch.h"
#include "aether/chunk/Chunk.h"
#include "aether/group/Group.h"
#include "aether/index/Offset.h"
#include "aether/macros.h"

#include <cuda_runtime.h>

namespace aether {

/** @brief One axis of a launch: its label and its extent in lanes. */
struct GridAxis {
    const char* label;
    std::size_t extent;
};

namespace detail {

/** @brief The bytes one lane's value takes in a combine's slot. */
inline constexpr std::size_t slotBytes = 32;

/** @brief The most scratch planes of one group. */
inline constexpr int scratchPlanes = 16;

/** @brief The block shared memory the scratch planes of a group may take:
 * `scratchBytes + scratchBytesPerLane * size`, less when the block has less. */
inline constexpr std::size_t scratchBytes        = 1024;
inline constexpr std::size_t scratchBytesPerLane = 64;

/** @brief The characters of a scratch plane's name a stop message shows. */
inline constexpr std::size_t shownName = 32;

/** @brief Stops the program with the one message form of this library: what
 * is wrong; what to do. */
[[noreturn]] AETHER_HOST() inline void stopGroup(
    const std::string& entry, const std::string& wrong, const std::string& todo)
{
    std::fprintf(stderr, "aether::%s: %s; %s\n", entry.c_str(), wrong.c_str(),
        todo.c_str());
    std::abort();
}

/** @brief Stops the host side of a member that only a lane on the device can
 * run. */
[[noreturn]] AETHER_HOST() inline void stopOnHost(const char* entry)
{
    stopGroup(entry, "called on the host",
        "include aether/group/Launch.h to run a group kernel on the host");
}

/** @brief The characters of the axis labels of an `over` membership, written
 * as `"row, col"`. */
inline constexpr std::size_t labelBytes = 64;

/** @brief How the lanes of a launch are put into groups, as a launcher is given
 * it and as a kernel's body declares it. */
struct Membership {
    enum class Kind { count, axes, key };

    Kind kind = Kind::count;
    /** @brief `count`: the lanes of one group. */
    long count = -1;
    /** @brief `axes`: the labels of the axes one group spans. */
    char labels[labelBytes] = {};
    /** @brief `key`: every key lies in `[0, keys)`. */
    long keys = -1;
    /** @brief `key`: the largest group, or -1 when not stated. */
    long maxSize = -1;
    /** @brief `key`: the data of the plane of keys (the plane's identity). */
    const void* planeData = nullptr;
    /** @brief `key`, as the launcher is given it on the host: the plane and
     * the reader of the keys of its first lanes. */
    const void* plane                                 = nullptr;
    void (*readKeys)(const void*, std::size_t, long*) = nullptr;

    /** @brief Appends the axis `label` to the labels; false, leaving them as
     * they are, when there is no label or no room for it. */
    AETHER_DEVICEHOST() bool addAxis(const char* label)
    {
        std::size_t end = 0;
        while (labels[end] != '\0') {
            ++end;
        }
        std::size_t length = 0;
        while (label != nullptr && label[length] != '\0') {
            ++length;
        }
        const std::size_t separator = end > 0 ? 2 : 0;
        if (length == 0 || end + separator + length >= labelBytes) {
            return false;
        }
        if (separator > 0) {
            labels[end++] = ',';
            labels[end++] = ' ';
        }
        for (std::size_t k = 0; k < length; ++k) {
            labels[end + k] = label[k];
        }
        return true;
    }

    /** @brief Whether `other` names the same membership. */
    AETHER_DEVICEHOST() bool operator==(const Membership& other) const
    {
        for (std::size_t k = 0; k < labelBytes; ++k) {
            if (labels[k] != other.labels[k]) {
                return false;
            }
        }
        return kind == other.kind && count == other.count && keys == other.keys
            && maxSize == other.maxSize && planeData == other.planeData;
    }

    /** @brief The membership as its author spells it, for a message. */
    AETHER_HOST() std::string spelled() const
    {
        std::string text;
        switch (kind) {
        case Kind::count:
            text = "lanes(" + std::to_string(count) + ")";
            break;
        case Kind::axes:
            text = std::string("over(") + labels + ")";
            break;
        case Kind::key:
            text = "key(plane, " + std::to_string(keys) + ")";
            break;
        }
        if (maxSize >= 0) {
            text += ", maxSize(" + std::to_string(maxSize) + ")";
        }
        return text;
    }
};

/** @brief Copies to `keys` the keys of the first `lanes` lanes of the plane
 * `plane`, a view of one integer per lane that the device reads. */
template<class Plane>
void copyKeys(const void* plane, std::size_t lanes, long* keys)
{
    using Element = std::remove_cv_t<typename Plane::element_type>;
    static_assert(std::is_integral_v<Element> && Plane::rank() == 1,
        "aether::key takes a view of one integer per lane");
    if (lanes == 0) {
        return;
    }
    const Plane& view = *static_cast<const Plane*>(plane);
    const auto offset = [&view](std::size_t lane) {
        return static_cast<std::size_t>(
            view.mapping()(static_cast<offset_t>(lane)));
    };
    // one copy of the stretch of memory the lanes' keys lie in, whatever the
    // view's stride
    std::vector<Element> held(offset(lanes - 1) - offset(0) + 1);
    AETHER_CHECK_CUDA(cudaMemcpy(held.data(), view.data() + offset(0),
        held.size() * sizeof(Element), cudaMemcpyDefault));
    for (std::size_t lane = 0; lane < lanes; ++lane) {
        keys[lane] = static_cast<long>(held[offset(lane) - offset(0)]);
    }
}

/** @brief What a lane can find wrong while its launch runs. */
enum class GroupStop : int {
    none,
    mismatch,
    twice,
    planeTypes,
    planeRoom,
    place,
    ruledPlace,
};

/** @brief One launch as its lanes see it, in device memory: the membership it
 * was given and the first misuse a lane found. */
struct GroupStatus {
    Membership given;
    int stop;
    /** @brief `mismatch`: the membership the body declares. */
    Membership declared;
    /** @brief `place`, `ruledPlace`: the place asked for and the plane's size.
     */
    long place;
    long size;
    /** @brief `planeTypes`, `planeRoom`: the plane's name. */
    char plane[shownName];
};

/** @brief One scratch plane of a block. */
struct PlaneEntry {
    const char* name;
    const void* type;
    std::size_t at;
};

/** @brief The head of a block's dynamic shared memory. After it come one flag
 * per lane (set when the lane has declared its group), one combine slot per
 * lane and the scratch planes. */
struct BlockHeader {
    GroupStatus* status;
    /** @brief The bytes the scratch planes may take and the bytes taken. */
    std::size_t capacity;
    std::size_t used;
    int planes;
    PlaneEntry plane[scratchPlanes];
    /** @brief The answer to the declaration in progress: where the plane
     * starts, whether it is new, whether it was refused. */
    std::size_t at;
    bool fresh;
    bool refused;
};

/** @brief `bytes` rounded up to the alignment of the parts of a block's shared
 * memory. */
AETHER_DEVICEHOST() constexpr std::size_t aligned(std::size_t bytes)
{
    return (bytes + 15) / 16 * 16;
}

/** @brief Where the lanes' flags start in the shared memory of a block. */
AETHER_DEVICEHOST() constexpr std::size_t flagsAt()
{
    return aligned(sizeof(BlockHeader));
}

/** @brief Where the combine slots start in a block of `size` lanes. */
AETHER_DEVICEHOST() constexpr std::size_t slotsAt(std::size_t size)
{
    return flagsAt() + aligned(size);
}

/** @brief Where the scratch planes start in a block of `size` lanes. */
AETHER_DEVICEHOST() constexpr std::size_t scratchAt(std::size_t size)
{
    return slotsAt(size) + aligned(size * slotBytes);
}

/** @brief The dynamic shared memory of a block that runs a group. */
extern __shared__ __align__(16) unsigned char groupShared[];

/** @brief The head of the calling block's shared memory. */
AETHER_DEVICE() inline BlockHeader& blockHeader()
{
    return *reinterpret_cast<BlockHeader*>(groupShared);
}

/** @brief Records that a lane found `why`; returns the launch's status to the
 * lane that is first, which adds the details, and null to every other. */
AETHER_DEVICE() inline GroupStatus* recordStop(GroupStop why)
{
    GroupStatus* status = blockHeader().status;
    return atomicCAS(&status->stop, 0, static_cast<int>(why)) == 0 ? status
                                                                   : nullptr;
}

/** @brief The combine slots of a block, as the lanes' values of type `V`. */
template<class V>
struct Slots {
    unsigned char* bytes;

    /** @brief The slot of the lane of place `rank`. */
    AETHER_DEVICE() V& operator[](int rank) const
    {
        return *reinterpret_cast<V*>(
            bytes + static_cast<std::size_t>(rank) * slotBytes);
    }
};

/** @brief Records a read or store of `place` outside a plane of `size` places
 * and gives the lane its own combine slot to go on with. */
template<class T>
AETHER_DEVICE()
T& strayPlace(GroupStop why, int place, int size)
{
    if (GroupStatus* status = recordStop(why)) {
        status->place = place;
        status->size  = size;
    }
    const Slots<T> slots{ groupShared + slotsAt(blockDim.x) };
    return slots[static_cast<int>(threadIdx.x)];
}

/** @brief An address that differs from one element type to another. */
template<class T>
AETHER_DEVICE()
const void* typeTag()
{
    static __device__ const char tag = 0;
    return &tag;
}

/** @brief Whether the two texts are equal. */
AETHER_DEVICE() inline bool sameText(const char* a, const char* b)
{
    while (*a != '\0' && *a == *b) {
        ++a;
        ++b;
    }
    return *a == *b;
}

/** @brief Refuses the declaration in progress of the plane `name`. */
AETHER_DEVICE() inline void refusePlane(GroupStop why, const char* name)
{
    blockHeader().refused = true;
    if (GroupStatus* status = recordStop(why)) {
        for (std::size_t k = 0; k + 1 < shownName && name[k] != '\0'; ++k) {
            status->plane[k] = name[k];
        }
    }
}

/** @brief Answers, in the block's header, the declaration of the plane `name`
 * of `bytes` bytes: the plane of that name, made if the block has none. Run by
 * one lane of the block while the others wait. */
AETHER_DEVICE()
inline void declarePlane(const char* name, const void* type, std::size_t bytes)
{
    BlockHeader& block = blockHeader();
    block.fresh        = false;
    block.refused      = false;
    for (int k = 0; k < block.planes; ++k) {
        if (sameText(block.plane[k].name, name)) {
            if (block.plane[k].type != type) {
                refusePlane(GroupStop::planeTypes, name);
            }
            block.at = block.plane[k].at;
            return;
        }
    }
    if (block.planes == scratchPlanes || bytes > block.capacity - block.used) {
        refusePlane(GroupStop::planeRoom, name);
        return;
    }
    block.plane[block.planes++] = PlaneEntry{ name, type, block.used };
    block.at                    = block.used;
    block.used += bytes;
    block.fresh = true;
}

/** @brief The fold of `Group::sum`: the two halves of the lanes are added, the
 * width halving down to one, each addition by the lane of its left place. */
struct TreeSum {
    template<class V>
    AETHER_DEVICE()
    V operator()(const Slots<V>& slot, int rank, int size) const
    {
        int width = 1;
        while (width * 2 < size) {
            width *= 2;
        }
        for (; width >= 1; width /= 2) {
            if (rank < width && rank < size - width) {
                slot[rank] = slot[rank] + slot[rank + width];
            }
            __syncthreads();
        }
        return slot[0];
    }
};

/** @brief A fold of the lanes' values one after the other in rank order, made
 * by the first lane and read by all. */
template<class Step>
struct InRankOrder {
    template<class V>
    AETHER_DEVICE()
    V operator()(const Slots<V>& slot, int rank, int size) const
    {
        if (rank == 0) {
            V total = slot[0];
            for (int k = 1; k < size; ++k) {
                total = Step{}(total, slot[k]);
            }
            slot[0] = total;
        }
        __syncthreads();
        return slot[0];
    }
};

/** @brief The step of an ordered sum. */
struct Add {
    template<class V>
    AETHER_DEVICE()
    V operator()(const V& total, const V& next) const
    {
        return total + next;
    }
};

/** @brief The step of a minimum: the first of the smallest values stays. */
struct Lower {
    template<class V>
    AETHER_DEVICE()
    V operator()(const V& total, const V& next) const
    {
        return next < total ? next : total;
    }
};

/** @brief The step of a maximum: the first of the largest values stays. */
struct Higher {
    template<class V>
    AETHER_DEVICE()
    V operator()(const V& total, const V& next) const
    {
        return total < next ? next : total;
    }
};

/** @brief The step of `any`. */
struct Either {
    template<class B>
    AETHER_DEVICE()
    B operator()(const B& total, const B& next) const
    {
        return static_cast<B>(bool(total) || bool(next));
    }
};

/** @brief The step of `all`. */
struct Both {
    template<class B>
    AETHER_DEVICE()
    B operator()(const B& total, const B& next) const
    {
        return static_cast<B>(bool(total) && bool(next));
    }
};

/** @brief The fold of the inclusive `scan`. */
struct SumThrough {
    template<class V>
    AETHER_DEVICE()
    V operator()(const Slots<V>& slot, int rank, int) const
    {
        V total = slot[0];
        for (int k = 1; k <= rank; ++k) {
            total = total + slot[k];
        }
        return total;
    }
};

/** @brief The fold of the exclusive `scan`. */
struct SumBefore {
    template<class V>
    AETHER_DEVICE()
    V operator()(const Slots<V>& slot, int rank, int) const
    {
        V total{};
        for (int k = 0; k < rank; ++k) {
            total = total + slot[k];
        }
        return total;
    }
};

/** @brief The lanes of the groups of consecutive lanes from `first` on. */
struct ConsecutiveLanes {
    std::size_t first;

    /** @brief The lane of place `place` of the group of block `block`. */
    AETHER_DEVICE()
    std::size_t operator()(unsigned block, unsigned place) const
    {
        return first + static_cast<std::size_t>(block) * blockDim.x + place;
    }
};

/** @brief The most axes of the grid of a launch. */
inline constexpr std::size_t gridRank = 8;

/** @brief The lanes of the groups along some axes of a grid (the last axis
 * varying fastest): the block counts through the coordinates of the other axes,
 * the place through those of the spanned ones, both in lane order. */
struct GridLanes {
    std::size_t rank;
    std::size_t extent[gridRank];
    bool spanned[gridRank];

    /** @brief The lane of place `place` of the group of block `block`. */
    AETHER_DEVICE()
    std::size_t operator()(unsigned block, unsigned place) const
    {
        std::size_t group  = block;
        std::size_t member = place;
        std::size_t lane   = 0;
        std::size_t stride = 1;
        for (std::size_t a = rank; a-- > 0;) {
            std::size_t& rest = spanned[a] ? member : group;
            lane += rest % extent[a] * stride;
            rest /= extent[a];
            stride *= extent[a];
        }
        return lane;
    }
};

/** @brief The labels of the axes an `over` membership names. */
inline std::vector<std::string> axisLabels(const Membership& m)
{
    const std::string all = m.labels;
    std::vector<std::string> labels;
    for (std::size_t first = 0; first < all.size();) {
        const std::size_t end = std::min(all.find(", ", first), all.size());
        labels.push_back(all.substr(first, end - first));
        first = end + 2;
    }
    return labels;
}

/** @brief Stops a launch whose membership needs a grid but was given none, or
 * the reverse. */
inline void needGrid(const Membership& m, bool hasGrid)
{
    const bool wantsGrid = m.kind == Membership::Kind::axes;
    if (wantsGrid != hasGrid) {
        stopGroup("launchGroups",
            wantsGrid ? "over(...) needs the extents of the launch's axes"
                      : m.spelled() + " takes the number of lanes, not a grid",
            wantsGrid ? "pass the grid, one GridAxis per axis"
                      : "pass the lane count");
    }
}

/** @brief The lanes of the groups of a `key` membership: `order` holds the
 * lanes sorted by key, in lane order within a key, and the run of the group of
 * block `block` starts at `starts[block]`. */
struct KeyedLanes {
    const std::size_t* order;
    const std::size_t* starts;

    /** @brief The lane of place `place` of the group of block `block`. */
    AETHER_DEVICE()
    std::size_t operator()(unsigned block, unsigned place) const
    {
        return order[starts[block] + place];
    }
};

/** @brief The groups of a `key` membership as formed on the host. */
struct KeyRuns {
    /** @brief The lanes sorted by key, in lane order within a key. */
    std::vector<std::size_t> order;
    /** @brief Where the runs of each size start in `order`, the largest size
     * first; a key no lane holds has no run. */
    std::map<std::size_t, std::vector<std::size_t>, std::greater<>> starts;
};

/** @brief The groups of `laneCount` lanes under `key(plane, keys)`; stops on a
 * key out of range and on a group above `maxSize`. */
inline KeyRuns formByKey(const Membership& m, std::size_t laneCount)
{
    std::vector<long> keyOf(laneCount);
    m.readKeys(m.plane, laneCount, keyOf.data());
    std::vector<std::size_t> end(static_cast<std::size_t>(m.keys) + 1, 0);
    for (std::size_t lane = 0; lane < laneCount; ++lane) {
        if (keyOf[lane] < 0 || keyOf[lane] >= m.keys) {
            stopGroup("launchGroups",
                "lane " + std::to_string(lane) + " holds key "
                    + std::to_string(keyOf[lane]) + " outside [0, "
                    + std::to_string(m.keys) + ")",
                "keep every key of the plane below the number of keys");
        }
        ++end[static_cast<std::size_t>(keyOf[lane]) + 1];
    }
    KeyRuns runs;
    for (std::size_t k = 0; k + 1 < end.size(); ++k) {
        const std::size_t size = end[k + 1];
        if (m.maxSize >= 0 && size > static_cast<std::size_t>(m.maxSize)) {
            stopGroup("launchGroups",
                "the group of key " + std::to_string(k) + " holds "
                    + std::to_string(size) + " lanes, above maxSize("
                    + std::to_string(m.maxSize) + ")",
                "raise the maxSize or give the lanes more keys");
        }
        end[k + 1] += end[k];
        if (size > 0) {
            runs.starts[size].push_back(end[k]);
        }
    }
    runs.order.resize(laneCount);
    for (std::size_t lane = 0; lane < laneCount; ++lane) {
        runs.order[end[static_cast<std::size_t>(keyOf[lane])]++] = lane;
    }
    return runs;
}

/** @brief A copy of `values` in the memory of the current device. */
inline Chunk onDevice(const void* values, std::size_t bytes)
{
    int device = 0;
    AETHER_CHECK_CUDA(cudaGetDevice(&device));
    Chunk held = Chunk::allocate(Device{ kDLCUDA, device }, bytes);
    AETHER_CHECK_CUDA(
        cudaMemcpy(held.data(), values, bytes, cudaMemcpyHostToDevice));
    return held;
}

/** @brief Runs the groups of `laneCount` lanes under `key(plane, keys)`, the
 * groups of one size together, the largest first. */
template<class Body>
void runByKey(const Membership& m, std::size_t laneCount, const Body& body,
    GroupStatus* status)
{
    if (laneCount == 0) {
        return;
    }
    const KeyRuns runs = formByKey(m, laneCount);
    std::vector<std::size_t> starts;
    for (const auto& [size, ofSize] : runs.starts) {
        starts.insert(starts.end(), ofSize.begin(), ofSize.end());
    }
    const Chunk order
        = onDevice(runs.order.data(), laneCount * sizeof(std::size_t));
    const Chunk firsts
        = onDevice(starts.data(), starts.size() * sizeof(std::size_t));
    KeyedLanes lanesOf{ reinterpret_cast<const std::size_t*>(order.data()),
        reinterpret_cast<const std::size_t*>(firsts.data()) };
    for (const auto& [size, ofSize] : runs.starts) {
        runBlocks(ofSize.size(), size, lanesOf, body, status);
        lanesOf.starts += ofSize.size();
    }
}

/** @brief The kernel of a launch: each block is one group, each thread the lane
 * `lanesOf(block, place)`, and runs `body(lane)`. */
template<class Lanes, class Body>
AETHER_KERNEL()
void groupBlocks(
    Lanes lanesOf, Body body, GroupStatus* status, std::size_t capacity)
{
    if (threadIdx.x == 0) {
        BlockHeader& block = blockHeader();
        block.status       = status;
        block.capacity     = capacity;
        block.used         = 0;
        block.planes       = 0;
    }
    groupShared[flagsAt() + threadIdx.x] = 0;
    __syncthreads();
    body(lanesOf(blockIdx.x, threadIdx.x));
}

/** @brief Runs `blocks` groups of `size` lanes each and waits for them. */
template<class Lanes, class Body>
void runBlocks(std::size_t blocks, std::size_t size, const Lanes& lanesOf,
    const Body& body, GroupStatus* status)
{
    if (blocks == 0) {
        return;
    }
    cudaFuncAttributes kernel{};
    AETHER_CHECK_CUDA(cudaFuncGetAttributes(
        &kernel, reinterpret_cast<const void*>(&groupBlocks<Lanes, Body>)));
    const auto limit = static_cast<std::size_t>(kernel.maxThreadsPerBlock);
    if (size > limit) {
        stopGroup("launchGroups",
            "a group of " + std::to_string(size)
                + " lanes is above the block limit of " + std::to_string(limit)
                + " lanes of this kernel",
            "give every group at most that many lanes");
    }
    int device = 0;
    int shared = 0;
    AETHER_CHECK_CUDA(cudaGetDevice(&device));
    AETHER_CHECK_CUDA(cudaDeviceGetAttribute(
        &shared, cudaDevAttrMaxSharedMemoryPerBlock, device));
    const std::size_t fixed = scratchAt(size);
    const std::size_t taken = fixed + kernel.sharedSizeBytes;
    const std::size_t room  = static_cast<std::size_t>(shared) > taken
         ? static_cast<std::size_t>(shared) - taken
         : 0;
    const std::size_t capacity
        = std::min(scratchBytes + scratchBytesPerLane * size, room);
    groupBlocks<Lanes, Body>
        <<<static_cast<unsigned>(blocks), static_cast<unsigned>(size),
            fixed + capacity>>>(lanesOf, body, status, capacity);
    cuda::checkLastLaunch("aether::launchGroups");
}

/** @brief Stops by name when a lane of the launch recorded a misuse. */
inline void stopOnMisuse(const GroupStatus& status)
{
    const std::string place = "place " + std::to_string(status.place)
        + " is outside the group of " + std::to_string(status.size);
    const std::string plane = std::string("the plane ") + status.plane;
    switch (static_cast<GroupStop>(status.stop)) {
    case GroupStop::none:
        return;
    case GroupStop::mismatch:
        stopGroup("group",
            "the body declares " + status.declared.spelled()
                + " and the launcher was given " + status.given.spelled(),
            "give the launcher the membership the body declares");
    case GroupStop::twice:
        stopGroup("group", "the body declares its group twice",
            "declare the group once, as the first statement of the body");
    case GroupStop::planeTypes:
        stopGroup("Group::scratch",
            plane + " is declared with two element types",
            "give each scratch plane of the group one name and one type");
    case GroupStop::planeRoom:
        stopGroup("Group::scratch",
            plane + " does not fit the block: a group holds at most "
                + std::to_string(scratchPlanes) + " planes in "
                + std::to_string(scratchBytes) + " bytes and "
                + std::to_string(scratchBytesPerLane)
                + " per lane of block shared memory",
            "declare fewer or smaller scratch planes");
    case GroupStop::place:
        stopGroup("Scratch::operator[]", place,
            "index with a place of the group or read with at(place, rule)");
    case GroupStop::ruledPlace:
        stopGroup("Scratch::at", place + " under the rule given",
            "use edge::clamp or edge::wrap, or a place of the group");
    }
}

/** @brief Runs the launches `launch(status)` makes under the membership
 * `given`, then stops if a lane of one of them recorded a misuse. */
template<class Launch>
void underStatus(const Membership& given, const Launch& launch)
{
    GroupStatus status{};
    status.given      = given;
    const Chunk held  = onDevice(&status, sizeof(GroupStatus));
    auto* const there = reinterpret_cast<GroupStatus*>(held.data());
    launch(there);
    AETHER_CHECK_CUDA(cudaMemcpy(
        &status, there, sizeof(GroupStatus), cudaMemcpyDeviceToHost));
    stopOnMisuse(status);
}

} // namespace detail

template<class T>
AETHER_DEVICEHOST()
T& Scratch<T>::operator[]([[maybe_unused]] const Int & place) const
{
#if defined(__CUDA_ARCH__)
    if (place < 0 || place >= size_) {
        return detail::strayPlace<T>(detail::GroupStop::place, place, size_);
    }
    return elements_[place];
#else
    detail::stopOnHost("Scratch::operator[]");
#endif
}

template<class T>
AETHER_DEVICEHOST()
T Scratch<T>::at(
    [[maybe_unused]] const Int& place, [[maybe_unused]] EdgeRule rule) const
{
#if defined(__CUDA_ARCH__)
    // a refused plane has no place, and a rule may not be asked about none
    if (size_ > 0) {
        const std::size_t index = rule(place, static_cast<std::size_t>(size_));
        if (index < static_cast<std::size_t>(size_)) {
            return elements_[index];
        }
    }
    return detail::strayPlace<T>(detail::GroupStop::ruledPlace, place, size_);
#else
    detail::stopOnHost("Scratch::at");
#endif
}

template<class T>
AETHER_DEVICEHOST()
Scratch<T> Group::scratch([[maybe_unused]] const char* name) const
{
    static_assert(
        std::is_trivially_copyable_v<T> && sizeof(T) <= detail::slotBytes,
        "aether::Group::scratch holds plain values of at most 32 bytes");
#if defined(__CUDA_ARCH__)
    detail::BlockHeader& block = detail::blockHeader();
    if (rank_ == 0) {
        detail::declarePlane(name, detail::typeTag<T>(),
            detail::aligned(sizeof(T) * static_cast<std::size_t>(size_)));
    }
    __syncthreads();
    const bool refused = block.refused;
    T* elements        = reinterpret_cast<T*>(detail::groupShared
               + detail::scratchAt(static_cast<std::size_t>(size_)) + block.at);
    if (!refused && block.fresh) {
        elements[rank_] = T{};
    }
    // no lane stores into a new plane before every element is zero, and the
    // next declaration waits until every lane has read this answer
    __syncthreads();
    return Scratch<T>(elements, refused ? 0 : size_);
#else
    detail::stopOnHost("Group::scratch");
#endif
}

template<class V, class Fold>
AETHER_DEVICEHOST()
V Group::combine([[maybe_unused]] const V& x, [[maybe_unused]] Fold fold) const
{
    static_assert(
        std::is_trivially_copyable_v<V> && sizeof(V) <= detail::slotBytes,
        "aether::Group combines plain values of at most 32 bytes");
#if defined(__CUDA_ARCH__)
    const detail::Slots<V> slots{ detail::groupShared
        + detail::slotsAt(static_cast<std::size_t>(size_)) };
    slots[rank_] = x;
    __syncthreads();
    const V folded = fold(slots, rank_, size_);
    __syncthreads();
    return folded;
#else
    detail::stopOnHost("Group");
#endif
}

template<class V>
AETHER_DEVICEHOST()
V Group::sum(const V& x) const
{
    return combine(x, detail::TreeSum{});
}

template<class V>
AETHER_DEVICEHOST()
V Group::sum(const V& x, order::Lane) const
{
    return combine(x, detail::InRankOrder<detail::Add>{});
}

template<class V>
AETHER_DEVICEHOST()
V Group::min(const V& x) const
{
    return combine(x, detail::InRankOrder<detail::Lower>{});
}

template<class V>
AETHER_DEVICEHOST()
V Group::max(const V& x) const
{
    return combine(x, detail::InRankOrder<detail::Higher>{});
}

template<class B>
AETHER_DEVICEHOST()
B Group::any(const B& flag) const
{
    // a group of one makes no step, so the answer is made a truth value here
    return static_cast<B>(
        bool(combine(flag, detail::InRankOrder<detail::Either>{})));
}

template<class B>
AETHER_DEVICEHOST()
B Group::all(const B& flag) const
{
    return static_cast<B>(
        bool(combine(flag, detail::InRankOrder<detail::Both>{})));
}

template<class V>
AETHER_DEVICEHOST()
V Group::scan(const V& x) const
{
    return combine(x, detail::SumThrough{});
}

template<class V>
AETHER_DEVICEHOST()
V Group::scan(const V& x, Exclusive) const
{
    return combine(x, detail::SumBefore{});
}

/** @brief Membership: `count` consecutive lanes make a group. */
AETHER_DEVICEHOST() inline detail::Membership lanes(long count)
{
    detail::Membership m;
    m.count = count;
    return m;
}

/** @brief Membership: the lanes whose integer `plane` value is equal make a
 * group; every value lies in `[0, keys)`. */
template<class Plane, class Keys>
AETHER_DEVICEHOST()
detail::Membership key(const Plane& plane, Keys keys)
{
    detail::Membership m;
    m.kind      = detail::Membership::Kind::key;
    m.keys      = static_cast<long>(keys);
    m.planeData = plane.data();
#if !defined(__CUDA_ARCH__)
    m.plane    = &plane;
    m.readKeys = &detail::copyKeys<Plane>;
#endif
    return m;
}

/** @brief The group of the calling block. The first statement of a kernel's
 * body, once; the membership must be the one the launcher was given. */
AETHER_DEVICEHOST()
inline Group group([[maybe_unused]] const detail::Membership& membership)
{
#if defined(__CUDA_ARCH__)
    unsigned char& declared
        = detail::groupShared[detail::flagsAt() + threadIdx.x];
    if (declared != 0) {
        detail::recordStop(detail::GroupStop::twice);
    } else if (!(membership == detail::blockHeader().status->given)) {
        if (auto* status = detail::recordStop(detail::GroupStop::mismatch)) {
            status->declared = membership;
        }
    }
    declared = 1;
    return Group::of(
        static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x));
#else
    detail::stopOnHost("group");
#endif
}

/** @brief Membership: the lanes along the named axes make a group; the other
 * axes of the launch tell the groups apart. */
template<std::size_t... Extents>
AETHER_DEVICEHOST()
detail::Membership over(const Axis<Extents>&... axes)
{
    detail::Membership m;
    m.kind           = detail::Membership::Kind::axes;
    const bool named = (m.addAxis(axes.label()) && ...);
#if !defined(__CUDA_ARCH__)
    if (!named) {
        detail::stopGroup("over",
            "an axis has no label, or the labels pass "
                + std::to_string(detail::labelBytes - 1) + " characters",
            "construct each axis with its name: Axis<N>(\"name\")");
    }
#else
    // an axis left out makes the membership differ from the launch's, which
    // stops it
    static_cast<void>(named);
#endif
    return m;
}

/** @brief The group a `key` membership and its `maxSize` describe. */
AETHER_DEVICEHOST()
inline Group group(detail::Membership membership, const MaxSize& largest)
{
    membership.maxSize = largest.lanes;
    return group(membership);
}

/** @brief Runs `body(lane)` on the device for each of `laneCount` lanes under
 * the membership `lanes(n)` (the last group may be partial and has its real
 * size) or `key(plane, keys)` (a key no lane holds is an empty group), one
 * block per group, and returns when they have run. `body` is a copyable
 * object whose `operator()(std::size_t) const` is device code. */
template<class Body>
void launchGroups(const detail::Membership& membership, std::size_t laneCount,
    const Body& body)
{
    detail::needGrid(membership, false);
    if (membership.kind == detail::Membership::Kind::key) {
        detail::underStatus(membership, [&](detail::GroupStatus* status) {
            detail::runByKey(membership, laneCount, body, status);
        });
        return;
    }
    if (membership.count < 1) {
        detail::stopGroup("launchGroups", membership.spelled() + " is empty",
            "give a group at least one lane");
    }
    const auto size        = static_cast<std::size_t>(membership.count);
    const std::size_t full = laneCount / size;
    const std::size_t rest = laneCount % size;
    detail::underStatus(membership, [&](detail::GroupStatus* status) {
        detail::runBlocks(
            full, size, detail::ConsecutiveLanes{ 0 }, body, status);
        detail::runBlocks(rest > 0 ? 1 : 0, rest,
            detail::ConsecutiveLanes{ full * size }, body, status);
    });
}

/** @brief The same under `key(plane, keys)` with the largest group stated. */
template<class Body>
void launchGroups(detail::Membership membership, const MaxSize& largest,
    std::size_t laneCount, const Body& body)
{
    membership.maxSize = largest.lanes;
    launchGroups(membership, laneCount, body);
}

/** @brief Runs `body(lane)` on the device for each lane of the launch shape
 * `grid` (the last axis varying fastest), the lanes along the axes of
 * `over(...)` one block, and returns when they have run. */
template<class Body>
void launchGroups(const detail::Membership& membership,
    const std::vector<GridAxis>& grid, const Body& body)
{
    detail::needGrid(membership, true);
    if (grid.size() > detail::gridRank) {
        detail::stopGroup("launchGroups",
            "the grid has " + std::to_string(grid.size()) + " axes",
            "a launch takes at most " + std::to_string(detail::gridRank));
    }
    detail::GridLanes lanesOf{};
    lanesOf.rank = grid.size();
    for (const std::string& label : detail::axisLabels(membership)) {
        bool found = false;
        for (std::size_t a = 0; a < grid.size(); ++a) {
            if (label == grid[a].label) {
                lanesOf.spanned[a] = found = true;
            }
        }
        if (!found) {
            detail::stopGroup("launchGroups", "the grid has no axis " + label,
                "name in the grid every axis the group spans");
        }
    }
    std::size_t size   = 1;
    std::size_t groups = 1;
    for (std::size_t a = 0; a < grid.size(); ++a) {
        lanesOf.extent[a] = grid[a].extent;
        (lanesOf.spanned[a] ? size : groups) *= grid[a].extent;
    }
    detail::underStatus(membership, [&](detail::GroupStatus* status) {
        detail::runBlocks(size > 0 ? groups : 0, size, lanesOf, body, status);
    });
}

} // namespace aether
