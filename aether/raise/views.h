// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file views.h
 * @brief The traced `aether::View`, `SampleIndex` and element access, with the
 * spelling of the library's own view.
 *
 * Each access records an element the IR already has: a leaf read or an assign
 * for the sample's own element, a component read or write for vectors, `At` for
 * a read at a computed index, and an `Update` (op `store` or `add`) for a store
 * or an accumulate there. The role of a plane within read or written comes from
 * the kernel's declaration; which kind of plane it is comes from how it is
 * used.
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "aether/layout/Extents.h"
#include "aether/raise/item.h"
#include "aether/raise/real.h"
#include "aether/view/Edge.h"
#include "aether/view/Filter.h"

namespace aether {

/** @brief Layouts of a view; the trace arm does not tell them apart. */
struct layout_right { };
/** @brief The strided layout of a view; see `layout_right`. */
struct layout_stride { };

/** @brief The sample a kernel runs for; in the trace arm every access is to the
 * sample being traced. */
class SampleIndex {
public:
    static constexpr SampleIndex make(std::size_t) { return { }; }
};

namespace trace::planes {

/** @brief Stops the raise with `message`; `code` tells the refusal apart in the
 * exit status. */
[[noreturn]] inline void refuse(int code, const std::string& message)
{
    std::fprintf(stderr, "raise: %s\n", message.c_str());
    std::exit(code);
}

/** @brief The IR text of the edge rule `rule` of an indexed read
 * (`aether::edge::clamp`, `wrap`, `zero` or `unchecked`); any other function
 * is refused. The parameter is the type of `aether::EdgeRule`, which
 * `aether/group/Tags.h` declares after it includes this header's.
 */
inline const char* edgeName(std::size_t (*rule)(int, std::size_t))
{
    if (rule == &edge::clamp<int>)
        return "clamp";
    if (rule == &edge::wrap<int>)
        return "wrap";
    if (rule == &edge::zero<int>)
        return "zero";
    if (rule == &edge::unchecked<int>)
        return "unchecked";
    refuse(4,
        "an edge rule is aether::edge::clamp, aether::edge::wrap or "
        "aether::edge::unchecked, or aether::edge::zero");
}

/** @brief The element type of a view: the traced value it reads as, and its
 * leaf type. */
template<class T>
struct Element;
/** @brief A view of `double` reads as a traced `Real` leaf of type `f64`. */
template<>
struct Element<double> {
    using Value                        = Real;
    static constexpr const char* dtype = "f64";
    static constexpr const char* tag   = nullptr;
};
/** @brief A view of `std::int32_t` reads as a traced `Int` leaf of type
 * `int32`, tagged `index`. */
template<>
struct Element<std::int32_t> {
    using Value                        = Int;
    static constexpr const char* dtype = "int32";
    static constexpr const char* tag   = "index";
};

/** @brief The traced item a view's element reads as: the static modes before
 * the sample mode. */
template<class E, class Modes>
struct ElementItemOf;
/** @brief The `Item` of the extents `Es` selected by `Is`; `type` names it. */
template<std::size_t... Es, std::size_t... Is>
struct ElementItemOf<extents<Es...>, std::index_sequence<Is...>> {
    static constexpr std::array<std::size_t, sizeof...(Es)> all{ Es... };
    using type = Item<Real, all[Is]...>;
};
/** @brief The traced `Item` of one element of a view with extents `E`. */
template<class E>
using ElementItem =
    typename ElementItemOf<E, std::make_index_sequence<E::Rank - 1>>::type;

/** @brief The static modes before the sample mode. */
template<class E>
struct ElementShape;
/** @brief The shape of the static modes `Es` before the last; `get` refuses a
 * runtime mode there. */
template<std::size_t... Es>
struct ElementShape<extents<Es...>> {
    static Shape get()
    {
        const std::vector<std::size_t> all{ Es... };
        Shape shape;
        for (std::size_t i = 0; i + 1 < all.size(); ++i) {
            if (all[i] == dyn)
                refuse(4,
                    "a view has a runtime mode before its sample mode; only "
                    "the last mode "
                    "may be dyn");
            shape.push_back(static_cast<std::int64_t>(all[i]));
        }
        return shape;
    }
};

/**
 * @brief The value a written plane holds while the kernel runs: assigned as a
 * whole or by component. A branch that leaves one side without a value reads
 * the plane's value from before the launch.
 */
class PlaneValue final : public Var {
public:
    PlaneValue(std::string name, const char* dtype, Shape shape)
        : Var(kNone, dtype, std::move(shape))
        , name_(std::move(name))
    {
    }

    rx_node priorNode() const override
    {
        if (prior_ == kNone) {
            prior_ = makeNode("Leaf", dtype(), shape(), { },
                leafFields("prior_read", "mutable", name_));
        }
        return prior_;
    }

private:
    std::string name_;
    mutable rx_node prior_ = kNone;
};

/** @brief A view parameter of the kernel: its declaration, and how the kernel
 * used it. */
struct ViewPlane {
    std::string name;
    const char* dtype;
    const char* tag;
    Shape shape;
    bool readOnly;
    bool sampleRead = false, computedRead = false;
    bool sampleWrite = false, computedStore = false, computedAccum = false;
    rx_node leaf = kNone;
    PlaneValue value;
    /** @brief Whether a compensated accumulate into the plane has made its
     * companion plane. */
    bool compensated     = false;
    rx_node companionKey = kNone;
    /** @brief The end of the name this tracer gives the companion plane that
     * holds the correction of a compensated add; the report states which plane
     * it corrects, and no reader takes it from the name. */
    static constexpr const char* companionSuffix = "_c";

    ViewPlane(std::string n, const char* d, const char* t, Shape s, bool ro)
        : name(std::move(n))
        , dtype(d)
        , tag(t)
        , shape(std::move(s))
        , readOnly(ro)
        , value(name, d, shape)
    {
    }

    void requireWritable(const char* what) const
    {
        if (readOnly)
            refuse(4,
                "plane " + name + " is read-only (a const view) and the kernel "
                    + what + " it");
    }
    void requireReadable(const char* what) const
    {
        if (!readOnly)
            refuse(4,
                "plane " + name
                    + " is written (not a const view) and the kernel " + what
                    + " it; a written plane is read back only by `+=` and "
                      "`-=`, so keep a value the kernel needs again in a "
                      "local variable");
    }

    /** @brief The read leaf of the plane at the sample being traced. */
    rx_node sampleLeaf()
    {
        requireReadable("reads");
        sampleRead = true;
        if (leaf == kNone) {
            leaf = makeNode("Leaf", dtype, shape, { },
                leafFields("vocab_read", "plane_in", name), tag);
        }
        return leaf;
    }

    /** @brief The read leaf of the plane as a lookup table. */
    rx_node tableLeaf()
    {
        requireReadable("reads");
        computedRead = true;
        if (leaf == kNone)
            leaf = makeNode("Leaf", dtype, { }, { },
                leafFields("table_read", "lookup", name), tag);
        return leaf;
    }

    /** @brief The traced value of a read node: an index plane is cast to the
     * index type. */
    rx_node valueOf(rx_node node) const
    {
        return tag == nullptr ? node : makeOp("cast", { node }, "'i32'");
    }

    /** @brief The plane's role in the signature report, from how the kernel
     * used it. */
    std::string role() const
    {
        const int kinds = sampleRead + computedRead + sampleWrite
            + computedStore + computedAccum;
        if (kinds > 1)
            refuse(4,
                "plane " + name
                    + " is used in more than one way (sample element, computed "
                      "read, store, "
                      "accumulate); use each plane one way");
        if (computedRead)
            return "lookup";
        if (computedStore || computedAccum)
            return "plane_out";
        if (readOnly)
            return "plane_in";
        return "mutable";
    }

    /** @brief The report line: role, name, element type, shape and extent of a
     * lookup plane. */
    std::string report() const
    {
        std::string dims = "-";
        for (std::size_t i = 0; i < shape.size(); ++i)
            dims = (i ? dims + "x" : std::string()) + std::to_string(shape[i]);
        const std::string type = tag == nullptr ? dtype : "index";
        const std::string line = role() + " " + name + " " + type + " " + dims
            + " " + (computedRead ? "dyn" : "-");
        if (!compensated)
            return line;
        // The companion plane is declared like the plane it corrects, and states which plane that is.
        return line + "\n" + role() + " " + name + companionSuffix + " " + type
            + " " + dims + " - corrects " + name;
    }

    /** @brief The assign of a written sample element that the kernel set, or
     * `kNone`. */
    rx_node assignRoot() const
    {
        if (value.node() == kNone)
            return kNone;
        // the plane keeps the tag of the value stored into it (a quaternion
        // stays one)
        rx_type stored;
        check(rx_ttype_of(tape().ctx, value.node(), &stored), "Assign");
        return makeNode("Assign", dtype, shape, { value.node() },
            assignFields(name), stored.tag[0] != '\0' ? stored.tag : nullptr);
    }

    /** @brief `plane[i] = v` (and `+=`, `-=` through `base`): the sample's own
     * element. */
    void storeOwn(rx_node node)
    {
        requireWritable("writes");
        if (!shape.empty())
            refuse(4,
                "plane " + name
                    + " holds a vector per sample: write it by component, "
                      "plane[i].at(k) = v");
        sampleWrite = true;
        value.rebind(node);
    }

    /** @brief `plane[i] = item`: the whole vector element at once, as the
     * library's store of an expression into a vector plane. */
    void storeElement(rx_node node)
    {
        requireWritable("writes");
        sampleWrite = true;
        value.rebind(node);
    }

    /** @brief The value written so far, for `+=` and `-=`: the plane's value
     * before the launch when the kernel has stored nothing yet. */
    rx_node written()
    {
        return value.node() == kNone ? value.priorNode() : value.node();
    }

    /** @brief Component `index` of the vector element set to `node`. */
    void storeComponent(rx_node index, rx_node node)
    {
        requireWritable("writes");
        if (shape.size() != 1)
            refuse(4,
                "plane " + name
                    + " has no vector element to write by component");
        sampleWrite  = true;
        rx_node base = value.node();
        if (base == kNone)
            base = tape().branchDepth > 0 ? value.priorNode() : zeros();
        value.rebind(makeNode("Op", dtype, shape, { base, index, node },
            "(('kind', 'set_component_at'), ('literal', None))"));
    }

    /**
     * @brief A store or accumulate at a computed index commits at once, so it
     * may not sit in a branch or in the body of a loop recorded as one loop.
     * A loop that runs once per iteration commits each iteration's store, and
     * the run that only discovers what a loop body carries keeps none.
     */
    void requireUnconditional(const char* what) const
    {
        const auto& t = tape();
        if (t.branchDepth > 0
            || (t.loopDepth > t.unrolledDepth && !t.discovering)) {
            refuse(6,
                std::string(what) + " on plane " + name
                    + " sits in a branch or a loop body; it would commit "
                      "whether or not the "
                      "branch is taken; write it outside");
        }
    }

    /**
     * @brief The update of the plane at `index` with the operation `op`,
     * written as the library's default output plane with no edge rule: the
     * caller's index is taken as in range.
     */
    rx_node update(const std::string& target, const char* op,
        const char* summation, rx_node value_, rx_node index,
        const char* order = "any", const char* edge = "unchecked") const
    {
        return makeNode("Update", dtype, { value_, index },
            std::string(
                "(('kind', 'update'), ('role', 'plane_out'), ('name', '")
                + target + "'), ('op', '" + op
                + "'), ('conflict', 'unique'), ('summation', '" + summation
                + "'), ('order', '" + order
                + "'), ('returns_old', False), ('reduced', "
                  "None), ('edge', '"
                + std::string(edge) + "'), ('axes', ()))");
    }

    void scatter(rx_node value_, rx_node index)
    {
        requireWritable("stores to");
        requireUnconditional("a store at a computed index");
        computedStore = true;
        tape().commit(update(name, "store", "auto", value_, index), name);
    }

    /** @brief The accumulate of `value_` into the plane at `index` under the
     * summation and the order a contract states. */
    void accumulate(rx_node value_, rx_node index,
        const char* summation = "plain", const char* order = "any",
        const char* edge = "unchecked")
    {
        requireWritable("accumulates into");
        requireUnconditional("an accumulate at a computed index");
        computedAccum = true;
        tape().commit(
            update(name, "add", summation, value_, index, order, edge), name);
        if (std::string(summation) == "compensated" && !compensated) {
            compensated  = true;
            companionKey = index;
        }
    }

    /** @brief The fold of `value_` into the plane at `index` by `op` (`min` or
     * `max`), in the order a contract states. */
    void fold(rx_node value_, rx_node index, const char* op, const char* order,
        const char* edge)
    {
        requireWritable("folds into");
        requireUnconditional("a fold at a computed index");
        computedAccum = true;
        tape().commit(
            update(name, op, "auto", value_, index, order, edge), name);
    }

    /** @brief The zero commit into the companion plane of a compensated add,
     * at the key of its first add, or `kNone`. The correction of each add lands
     * in the companion plane; the commit binds the plane, once, after the
     * kernel's own statements. */
    rx_node companionRoot() const
    {
        if (!compensated)
            return kNone;
        return update(name + companionSuffix, "add", "auto", Real(0.0).node(),
            companionKey);
    }

    /** @brief The read at a computed index under the edge rule `edge`. */
    rx_node gather(rx_node index, const char* edge)
    {
        return makeNode("At", dtype, { tableLeaf(), index },
            std::string("(('kind', 'at'), ('literal', None), ('edge', '") + edge
                + "'))");
    }

    /** @brief The read at the real coordinate `x` under `filter` and `edge`:
     * the node the IR core writes the sampled read as. */
    rx_node sampled(rx_node x, const char* filter, const char* edge)
    {
        const rx_node read = makeNode("Sample", dtype, { tableLeaf(), x },
            std::string("(('kind', 'sample'), ('literal', None), ('filter', '")
                + filter + "'), ('edge', '" + edge + "'), ('hardware', False))");
        rx_node written = 0;
        check(rw_sample_expand(tape().ctx, read, &written), "sample");
        return written;
    }

    /** @brief The extent of axis `axis` of the plane as a table. */
    rx_node axisExtent(long axis)
    {
        return makeNode("AxisExtent", "i32", { tableLeaf() },
            "(('axis', " + std::to_string(axis) + "),)");
    }

    /** @brief Component `k` of the sample's vector element. */
    rx_node component(long k)
    {
        return makeOp("component", { sampleLeaf() }, std::to_string(k));
    }
    rx_node componentAt(rx_node k)
    {
        return makeOp("component_at", { sampleLeaf(), k });
    }

private:
    rx_node zeros() const
    {
        std::vector<rx_node> parts;
        for (std::int64_t i = 0; i < shape[0]; ++i)
            parts.push_back(Real(0.0).node());
        return makeOp("vec", parts);
    }
};

/** @brief A component index: a plain integer is a constant of the IR, a traced
 * one (a loop index) is a node. */
inline rx_node indexNode(long k)
{
    return Int(static_cast<int>(k)).node();
}
/** @brief The node of a loop index. */
inline rx_node indexNode(const detail::Index& k)
{
    return k.node;
}
/** @brief The node of a traced integer. */
inline rx_node indexNode(const Int& k)
{
    return k.node();
}

/** @brief `plane[i].at(k)` and `plane(k)`: one element of a plane, read as a
 * value or written. */
template<class Value>
class Slot {
public:
    Slot(ViewPlane& plane, rx_node index, bool component, long literal,
        bool dynamic)
        : plane_(plane)
        , index_(index)
        , component_(component)
        , literal_(literal)
        , dynamic_(dynamic)
    {
    }

    /** @brief The element's value. */
    operator Value() const
    { // NOLINT(google-explicit-constructor): a slot reads as its value
        if (component_) {
            return Value(dynamic_ ? plane_.componentAt(index_)
                                  : plane_.component(literal_));
        }
        return Value(plane_.valueOf(plane_.gather(index_, "unchecked")));
    }
    Slot& operator=(const Value& v)
    {
        if (component_)
            plane_.storeComponent(
                dynamic_ ? index_ : indexNode(literal_), v.node());
        else
            plane_.scatter(v.node(), index_);
        return *this;
    }
    Slot& operator+=(const Value& v)
    {
        if (component_)
            refuse(4,
                "plane " + plane_.name
                    + ": a component is stored with =, accumulate with a "
                      "computed index");
        plane_.accumulate(v.node(), index_);
        return *this;
    }

    /** @brief The plane the slot is in. */
    ViewPlane& plane() const { return plane_; }
    /** @brief The computed index of the slot; a component of the sample's own
     * element has none, and an update by key refuses it. */
    rx_node key() const
    {
        if (component_)
            refuse(4,
                "plane " + plane_.name
                    + ": an atomic update needs an element at a computed "
                      "index, plane(k)");
        return index_;
    }

private:
    ViewPlane& plane_;
    rx_node index_;
    bool component_;
    long literal_;
    bool dynamic_;
};

} // namespace trace::planes

/** @brief The traced view of a plane: a handle the raise makes for each view
 * parameter of a kernel.
 */
template<class T, class Ext, class Layout = layout_right, bool Volatile = false,
    bool ReadOnly = false>
class View;

/** @brief The proxy of one sample's element, as the library's `SampleRef` and
 * `ConstSampleRef`. */
template<class V>
class SampleRef {
public:
    using Value = typename std::remove_const_t<V>::Value;
    explicit SampleRef(trace::planes::ViewPlane& plane)
        : plane_(plane)
    {
    }

    /** @brief The element: a scalar, or the `Item` of a vector element. */
    auto get() const
    {
        if constexpr (std::remove_const_t<V>::element_extents::Rank == 1)
            return read(plane_.sampleLeaf());
        else
            return trace::planes::ElementItem<
                typename std::remove_const_t<V>::element_extents>(
                plane_.sampleLeaf());
    }
    /** @brief Component `K...` of a vector element. */
    template<std::size_t... Ks>
    Value eval() const
    {
        if constexpr (sizeof...(Ks) == 0)
            return read(plane_.sampleLeaf());
        else
            return Value(plane_.component(static_cast<long>(Ks)...));
    }
    /** @brief The slot of component `k`, read as a value or assigned. */
    template<class K>
    trace::planes::Slot<Value> at(const K& k) const
    {
        if constexpr (std::is_integral_v<K>) {
            return { plane_, kNoneNode(), true, static_cast<long>(k), false };
        } else {
            return { plane_, trace::planes::indexNode(k), true, 0, true };
        }
    }
    SampleRef& operator=(const Value& v)
    {
        plane_.storeOwn(v.node());
        return *this;
    }
    /** @brief `view[i] = item`: the whole element of a vector view. */
    template<class I>
        requires(std::remove_const_t<V>::element_extents::Rank > 1)
        && (std::is_same_v<I,
            trace::planes::ElementItem<
                typename std::remove_const_t<V>::element_extents>>)
    SampleRef& operator=(const I& item)
    {
        plane_.storeElement(item.node());
        return *this;
    }
    SampleRef& operator+=(const Value& v)
    {
        plane_.storeOwn(trace::makeOp("add", { plane_.written(), v.node() }));
        return *this;
    }
    SampleRef& operator-=(const Value& v)
    {
        plane_.storeOwn(trace::makeOp("sub", { plane_.written(), v.node() }));
        return *this;
    }
    /** @brief `view[i] += item`: the whole element of a vector view. */
    template<class I>
        requires(std::remove_const_t<V>::element_extents::Rank > 1)
        && (std::is_same_v<I,
            trace::planes::ElementItem<
                typename std::remove_const_t<V>::element_extents>>)
    SampleRef& operator+=(const I& item)
    {
        plane_.storeElement(
            trace::makeOp("add", { plane_.written(), item.node() }));
        return *this;
    }
    /** @brief `view[i] -= item`: the whole element of a vector view. */
    template<class I>
        requires(std::remove_const_t<V>::element_extents::Rank > 1)
        && (std::is_same_v<I,
            trace::planes::ElementItem<
                typename std::remove_const_t<V>::element_extents>>)
    SampleRef& operator-=(const I& item)
    {
        plane_.storeElement(
            trace::makeOp("sub", { plane_.written(), item.node() }));
        return *this;
    }

private:
    static constexpr rx_node kNoneNode() { return trace::kNone; }
    Value read(rx_node leaf) const { return Value(plane_.valueOf(leaf)); }
    trace::planes::ViewPlane& plane_;
};

template<class T, class Ext, class Layout, bool Volatile, bool ReadOnly>
class View {
public:
    using element_type = std::remove_const_t<T>;
    using Value        = typename trace::planes::Element<element_type>::Value;
    using element_extents = Ext;

    View() = default;
    explicit View(trace::planes::ViewPlane* plane)
        : plane_(plane)
    {
    }

    SampleRef<View> operator[](const SampleIndex&) const
    {
        return SampleRef<View>(*plane_);
    }
    /**
     * @brief The element at a computed index: a read through the plane as a
     * table, or a store or accumulate when assigned.
     */
    trace::planes::Slot<Value> operator()(const Int& k) const
    {
        return { *plane_, k.node(), false, 0, true };
    }
    /** @brief The plane this view stands for, as the recording of a scatter
     * reaches it. */
    trace::planes::ViewPlane& plane() const { return *plane_; }
    /** @brief The element at a computed index under the edge rule `rule`
     * (`aether::edge::clamp`, `wrap`, `zero` or `unchecked`), read as a
     * table. */
    Value at(const Int& k, std::size_t (*rule)(int, std::size_t)) const
    {
        return Value(plane_->valueOf(
            plane_->gather(k.node(), trace::planes::edgeName(rule))));
    }
    /** @brief The element at the real coordinate `x` under the filter `how`
     * and the edge rule `rule`, read as a table. */
    Value sample(const Real& x, filter::Rule how,
        std::size_t (*rule)(int, std::size_t)) const
    {
        return Value(plane_->valueOf(plane_->sampled(x.node(),
            how == filter::nearest ? "nearest" : "linear",
            trace::planes::edgeName(rule))));
    }
    /** @brief The extent of mode `i` of the plane as a table; a mode of the
     * element itself is not an axis and is refused. */
    Int extent(std::size_t i) const
    {
        const std::size_t modes = plane_->shape.size();
        if (i < modes)
            trace::planes::refuse(4,
                "plane " + plane_->name
                    + ": extent(i) asks for a mode of the element, not an "
                      "axis");
        return Int(plane_->axisExtent(static_cast<long>(i - modes)));
    }

private:
    trace::planes::ViewPlane* plane_ = nullptr;
};

} // namespace aether
