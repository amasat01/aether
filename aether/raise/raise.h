// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file raise.h
 * @brief The entry the raise driver's generated main calls.
 *
 * It makes the arguments of a kernel from its declaration (the scalar type from
 * the compiler, the role and the name from the source text), records the kernel
 * twice and writes `<name>.ir` and
 * `<name>.planes`.
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "aether/group/Tags.h"
#include "aether/raise/finish.h"
#include "aether/raise/group.h"
#include "aether/raise/real.h"
#include "aether/raise/reduce.h"
#include "aether/raise/samples.h"
#include "aether/raise/scatter.h"
#include "aether/raise/views.h"

namespace aether::trace::raising {

/** @brief One parameter as the reader reports it. */
struct Param {
    const char* name;
    const char* role;
};

/** @brief The view planes of the recording, kept at stable addresses for the
 * life of the process. */
inline std::deque<planes::ViewPlane>& viewStorage()
{
    static auto* kept = new std::deque<planes::ViewPlane>;
    return *kept;
}

/** @brief The values of type `T` that the recording hands out as mutable
 * parameters, kept at stable addresses for the life of the process. */
template<class T>
std::deque<T>& storage()
{
    static auto* kept = new std::deque<T>;
    return *kept;
}

/** @brief What one recording collects: the planes the kernel writes and one
 * line per parameter. */
struct Run {
    std::vector<std::pair<std::string, Var*>> written;
    std::vector<std::string> declared;
    /** @brief The view planes, and where in `declared` the line of each goes
     * once its use is known.
     */
    std::vector<std::pair<planes::ViewPlane*, std::size_t>> views;
};

/** @brief The collection of the recording in progress; one per process. */
inline Run& run()
{
    static Run current;
    return current;
}

/** @brief A parameter taken by value is read: a leaf of its role. */
template<class T>
struct Arg {
    static T make(const Param& p)
    {
        const std::string role  = p.role;
        const std::string dtype = T().dtype();
        if (role != "plane_in" && role != "uniform") {
            std::fprintf(stderr,
                "raise: parameter %s is taken by value and has the role %s\n",
                p.name, p.role);
            std::exit(4);
        }
        run().declared.push_back(role + " " + p.name + " " + dtype);
        const char* kind = role == "uniform" ? "uniform" : "vocab_read";
        return T(makeNode("Leaf", dtype.c_str(), { },
            leafFields(kind, role.c_str(), p.name)));
    }
};

/** @brief A parameter taken by reference is written: the value it ends with
 * becomes an assign. */
template<class T>
struct Arg<T&> {
    static T& make(const Param& p)
    {
        if (std::string(p.role) != "mutable") {
            std::fprintf(stderr,
                "raise: parameter %s is taken by reference and has the role "
                "%s\n",
                p.name, p.role);
            std::exit(4);
        }
        storage<T>().emplace_back();
        run().declared.push_back(std::string("mutable ") + p.name + " "
            + storage<T>().back().dtype());
        run().written.emplace_back(p.name, &storage<T>().back());
        if constexpr (std::is_same_v<T, Real>)
            storage<T>().back().startsFrom(p.name);
        return storage<T>().back();
    }
};

/** @brief A view parameter: a plane of the kernel, read or written by what its
 * declaration says. */
template<class T, class E, class L, bool Volatile, bool ReadOnly>
struct Arg<aether::View<T, E, L, Volatile, ReadOnly>> {
    static aether::View<T, E, L, Volatile, ReadOnly> make(const Param& p)
    {
        const std::string role = p.role;
        if (role != "view_read" && role != "view_write") {
            std::fprintf(stderr,
                "raise: parameter %s is a view and has the role %s\n", p.name,
                p.role);
            std::exit(4);
        }
        using Kind = planes::Element<std::remove_const_t<T>>;
        viewStorage().emplace_back(p.name, Kind::dtype, Kind::tag,
            planes::ElementShape<E>::get(), role == "view_read");
        run().views.emplace_back(&viewStorage().back(), run().declared.size());
        run().declared.emplace_back();
        return aether::View<T, E, L, Volatile, ReadOnly>(&viewStorage().back());
    }
};

/** @brief The sample index parameter: no plane, the kernel runs for the one
 * sample traced. */
template<>
struct Arg<aether::SampleIndex> {
    static aether::SampleIndex make(const Param& p)
    {
        if (std::string(p.role) != "sample_index") {
            std::fprintf(stderr,
                "raise: parameter %s is a sample index and has the role %s\n",
                p.name, p.role);
            std::exit(4);
        }
        return { };
    }
};

/** @brief An axis parameter: a sample axis of the launch, named by the parameter.
 * It adds no plane; the group may span it. */
template<std::size_t Extent>
struct Arg<aether::Axis<Extent>> {
    static aether::Axis<Extent> make(const Param& p)
    {
        if (std::string(p.role) != "axis") {
            std::fprintf(stderr,
                "raise: parameter %s is an axis and has the role %s\n", p.name,
                p.role);
            std::exit(4);
        }
        const bool runtime = Extent == aether::dyn;
        groups::state().grid.emplace_back(
            p.name, runtime ? -1 : static_cast<long>(Extent));
        run().declared.push_back(std::string("axis ") + p.name + " "
            + (runtime ? std::string("dyn") : std::to_string(Extent)));
        return aether::Axis<Extent>(p.name);
    }
};

/** @brief The terminated mask parameter: finished by the one assignment of the
 * kernel, named by the parameter. */
template<>
struct Arg<aether::Terminated> {
    static aether::Terminated make(const Param& p)
    {
        if (std::string(p.role) != "terminated") {
            std::fprintf(stderr,
                "raise: parameter %s is a terminated mask and has the role "
                "%s\n",
                p.name, p.role);
            std::exit(4);
        }
        run().declared.push_back(std::string("terminated ") + p.name + " bool");
        return aether::Terminated(p.name);
    }
};

/**
 * @brief The arguments of a kernel; braces fix the order they are made in, so
 * the leaves follow the parameters.
 */
template<class... A, std::size_t... I>
std::tuple<A...> arguments(
    const std::array<Param, sizeof...(A)>& params, std::index_sequence<I...>)
{
    return std::tuple<A...>{ Arg<A>::make(params[I])... };
}

/** @brief The sample-sum sink that stores `value` to the plane `plane`, or
 * `kNone` when `value` is not a scalar reduction over all the samples. A
 * reduction written straight to a plane is stored as the sink the front end
 * for Python makes of it, which holds the operation and not the contract: the
 * launch sums its rows in one fixed way. */
inline rx_node storedSum(const std::string& plane, rx_node value)
{
    int reduction = 0;
    check(rx_is_a(tape().ctx, value, "reduce_samples", &reduction), "stored");
    if (!reduction)
        return kNone;
    // an unkeyed reduction answers RX_ABSENT: it has no key to hold
    std::size_t keys = 0;
    const int asked = rx_field_nodes(tape().ctx, value, "key", nullptr, 0, &keys);
    if (asked != RX_ABSENT)
        return kNone;
    rx_type type;
    check(rx_ttype_of(tape().ctx, value, &type), "stored");
    if (type.rank != 0)
        return kNone;
    rx_node sink  = kNone;
    std::size_t n = 0;
    check(rw_cells_stored(tape().ctx, value, plane.c_str(), &sink, 1, &n),
        "stored");
    return sink;
}

/** @brief One recording of a kernel: the IR text of what it assigns. */
template<class... A>
std::string record(
    void (*body)(A...), const std::array<Param, sizeof...(A)>& params)
{
    run()           = Run{ };
    groups::state() = groups::State{ };
    tape().sinks.clear();
    tape().sinkPlanes.clear();
    tape().finishes.clear();
    std::tuple<A...> args
        = arguments<A...>(params, std::index_sequence_for<A...>{ });
    char entry       = 0; // the kernel's frames lie below this local
    tape().stackBase = &entry;
    std::apply(body, args);
    tape().stackBase = nullptr;
    std::vector<std::pair<std::string, rx_node>> assigned;
    for (auto& [plane, value] : run().written) {
        if (const rx_node sum = storedSum(plane, value->node()); sum != kNone)
            assigned.emplace_back(plane, sum);
        else
            assigned.emplace_back(plane,
                makeNode("Assign", value->dtype(), { value->node() },
                    assignFields(plane)));
    }
    for (auto& [plane, at] : run().views) {
        run().declared[at] = plane->report();
        if (const rx_node root = plane->assignRoot(); root != kNone)
            assigned.emplace_back(plane->name, root);
    }
    std::vector<rx_node> roots;
    if (groups::state().declared) {
        // The group is the rest of the body: the sinks made in the author's
        // order, then the planes assigned, are its body and it is the root.
        roots = tape().sinks;
        for (const auto& [plane, root] : assigned)
            roots.push_back(root);
        roots = { groups::build(roots) };
    } else {
        // Every sink is listed under the parameter it commits to, an update
        // by key and an assigned plane alike, in the order of the parameters;
        // the updates of one parameter keep the author's order. This is the
        // order hawk lists the sinks of a kernel in, so the two digests agree.
        const auto position = [&](const std::string& name) {
            return std::find_if(params.begin(), params.end(),
                       [&](const Param& p) { return name == p.name; })
                - params.begin();
        };
        std::vector<std::pair<std::ptrdiff_t, rx_node>> placed;
        for (std::size_t at = 0; at < tape().sinks.size(); ++at)
            placed.emplace_back(
                position(tape().sinkPlanes[at]), tape().sinks[at]);
        for (const auto& [plane, root] : assigned)
            placed.emplace_back(position(plane), root);
        std::stable_sort(placed.begin(), placed.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [at, root] : placed)
            roots.push_back(root);
    }
    roots.insert(roots.end(), tape().finishes.begin(), tape().finishes.end());
    for (auto& [plane, at] : run().views) {
        if (const rx_node companion = plane->companionRoot();
            companion != kNone)
            roots.push_back(companion);
    }
    std::size_t length = 0;
    rx_dump(tape().ctx, roots.data(), roots.size(), nullptr, 0, &length);
    std::string text(length + 1, '\0');
    check(rx_dump(tape().ctx, roots.data(), roots.size(), text.data(),
              text.size(), &length),
        "dump");
    text.resize(length);
    return text;
}

/** @brief A kernel name as a file name: `a::b` becomes `a_b`. */
inline std::string fileName(std::string name)
{
    for (std::size_t at; (at = name.find("::")) != std::string::npos;)
        name.replace(at, 2, "_");
    return name;
}

} // namespace aether::trace::raising

namespace aether::trace {

/**
 * @brief Raises `body`, a plain function whose parameters have the roles in
 * `params`, and writes the IR and the plane list into `directory`. The kernel
 * is recorded TWICE: one whose result depends on state that outlives a call (a
 * global, a static, the heap) records differently the second time and is
 * refused.
 */
template<class... A>
void raise(const char* name, void (*body)(A...),
    std::array<raising::Param, sizeof...(A)> params, const char* directory)
{
    using namespace raising;
    const std::string text = record(body, params);
    if (record(body, params) != text) {
        std::fprintf(stderr,
            "raise: kernel %s records differently when recorded again: it "
            "reads or writes "
            "state that outlives a call (a global, a static, the heap)\n",
            name);
        std::exit(5);
    }
    const std::string base = std::string(directory) + "/" + fileName(name);
    std::ofstream(base + ".ir") << text;
    std::ofstream planes(base + ".planes");
    for (const auto& line : run().declared)
        planes << line << "\n";
    std::printf("raised %s: %zu lines\n", name,
        static_cast<std::size_t>(std::count(text.begin(), text.end(), '\n')));
}

} // namespace aether::trace
