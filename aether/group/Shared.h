// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file Shared.h
 * @brief What the lanes of one group share while a launcher runs them: the
 * membership a launch was given, the group's barrier, its scratch planes and
 * the slots a combine stores into; and the one thread-local that tells a lane
 * which launch it belongs to. Host only.
 */

#include <barrier>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <typeindex>
#include <vector>

namespace aether::detail {

/** @brief Stops the program with the one message form of this library: what
 * is wrong; what to do. */
[[noreturn]] inline void stopGroup(
    const std::string& entry, const std::string& wrong, const std::string& todo)
{
    std::fprintf(stderr, "aether::%s: %s; %s\n", entry.c_str(), wrong.c_str(),
        todo.c_str());
    std::abort();
}

/** @brief How the lanes of a launch are put into groups, as a launcher is given
 * it and as a kernel's body declares it. */
struct Membership {
    enum class Kind { count, axes, key };

    Kind kind = Kind::count;
    /** @brief `count`: the lanes of one group. */
    long count = -1;
    /** @brief `key`: every key lies in `[0, keys)`. */
    long keys = -1;
    /** @brief `key`: the largest group, or -1 when not stated. */
    long maxSize = -1;
    /** @brief `axes`: the labels of the axes one group spans. */
    std::vector<std::string> labels;
    /** @brief `key`: the plane the keys are read from, its data (the plane's
     * identity) and the reader of the key of one lane. */
    const void* plane                         = nullptr;
    const void* planeData                     = nullptr;
    long (*readKey)(const void*, std::size_t) = nullptr;

    /** @brief Whether `other` names the same membership. */
    bool operator==(const Membership& other) const
    {
        return kind == other.kind && count == other.count && keys == other.keys
            && maxSize == other.maxSize && labels == other.labels
            && planeData == other.planeData;
    }

    /** @brief The membership as its author spells it, for a message. */
    std::string spelled() const
    {
        std::string text;
        switch (kind) {
        case Kind::count:
            text = "lanes(" + std::to_string(count) + ")";
            break;
        case Kind::axes:
            text = "over(";
            for (std::size_t k = 0; k < labels.size(); ++k) {
                text += (k > 0 ? ", " : "") + labels[k];
            }
            text += ")";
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

/** @brief The bytes one lane's value takes in a combine's slot. */
inline constexpr std::size_t slotBytes = 32;

/** @brief One group while its lanes run: made by the launcher, shared by the
 * lanes of the group, gone when the group has run. */
class GroupShared {
public:
    explicit GroupShared(int size)
        : size_(size)
        , sync_(size)
        , slots_(static_cast<std::size_t>(size) * slotBytes)
    {
    }

    /** @brief The number of lanes of the group. */
    int size() const { return size_; }

    /** @brief The barrier of the group's lanes. */
    std::barrier<>& sync() { return sync_; }

    /** @brief The slot of the lane of place `rank`. */
    std::byte* slot(int rank)
    {
        return slots_.data() + static_cast<std::size_t>(rank) * slotBytes;
    }

    /** @brief The plane `name` of `size()` elements of `elementBytes` bytes,
     * zero at first; made by the first lane that asks, the same for all. */
    std::byte* plane(const std::string& name, std::type_index type,
        std::size_t elementBytes, bool& sameType)
    {
        std::lock_guard<std::mutex> hold(planesLock_);
        auto found = planes_.find(name);
        if (found == planes_.end()) {
            Plane made{ type,
                std::vector<std::byte>(
                    elementBytes * static_cast<std::size_t>(size_)) };
            found = planes_.emplace(name, std::move(made)).first;
        }
        sameType = found->second.type == type;
        return found->second.bytes.data();
    }

private:
    struct Plane {
        std::type_index type;
        std::vector<std::byte> bytes;
    };

    int size_;
    std::barrier<> sync_;
    std::vector<std::byte> slots_;
    std::mutex planesLock_;
    std::map<std::string, Plane> planes_;
};

/** @brief What a lane thread knows about the launch it runs under. */
struct LaneState {
    GroupShared* shared;
    const Membership* membership;
    int rank;
    /** @brief Set when the body has declared its group. */
    bool declared;
};

/** @brief The lane state of the calling thread; null outside a launcher. The
 * only mutable state of the library that is not owned by a launch. */
inline LaneState*& currentLane()
{
    thread_local LaneState* lane = nullptr;
    return lane;
}

/** @brief The lane state of the calling thread, or a stop naming `entry`
 * when no launcher runs it. */
inline LaneState& laneOf(const char* entry)
{
    LaneState* lane = currentLane();
    if (lane == nullptr) {
        stopGroup(entry, "called outside aether::launchGroups",
            "run the kernel through aether::launchGroups");
    }
    return *lane;
}

} // namespace aether::detail
