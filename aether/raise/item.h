// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file item.h
 * @brief The traced `aether::Item`: a vector or a matrix value of a kernel,
 * with the spelling of the library's own `Item`.
 *
 * The value holds one node of the IR, of the vector's or the matrix's shape.
 * `dot`, `cross`, `norm`, `outer`, the matrix products `A * x` and `A * B`,
 * `transpose`, the quaternion operations, the component-wise arithmetic and the
 * read of one component each record the operation the IR has for it; nothing is
 * unrolled into scalars. A `Real` element is the only element type the trace
 * arm has.
 */

#include <array>
#include <cstddef>
#include <initializer_list>
#include <string>

#include "aether/layout/Extents.h"
#include "aether/raise/real.h"

namespace aether {

/** @brief A traced vector (one extent) or matrix (two extents) of `Real`. */
template<class T, std::size_t... Es>
class Item;

/** @brief The traced `Item` of `Real` with extents `Es`; one IR node stands for
 * the whole value. */
template<std::size_t... Es>
class Item<trace::Real, Es...> final : public trace::Var {
    static_assert(sizeof...(Es) == 1 || sizeof...(Es) == 2,
        "a traced Item is a vector or a matrix");

public:
    using element_type    = trace::Real;
    using element_extents = extents<Es...>;

    /** @brief Number of modes. */
    static constexpr std::size_t Rank = sizeof...(Es);
    /** @brief Total element count. */
    static constexpr std::size_t Size = (Es * ... * std::size_t{ 1 });

    /** @brief A value not yet assigned. */
    Item()
        : Var(trace::kNone, "f64", { static_cast<std::int64_t>(Es)... })
    {
    }

    /** @brief The value of the node `node`, which has this shape. */
    explicit Item(rx_node node)
        : Var(node, "f64", { static_cast<std::int64_t>(Es)... })
    {
    }

    /** @brief A vector from its components, as the library's component
     * constructor. */
    template<class... Vs>
        requires(Rank == 1 && sizeof...(Vs) == Size && Size >= 2)
    Item(const Vs&... components)
        : Item(trace::makeOp("vec", { nodeOf(components)... }))
    {
    }

    /** @brief The value whose every component is `value`: a splat. */
    static Item filled(const trace::Real& value)
    {
        return Item(trace::makeOp("splat", { value.node() }, shapeLiteral()));
    }

    /** @brief The component at the static position `Is...`. */
    template<std::size_t... Is>
    trace::Real get() const
    {
        static_assert(sizeof...(Is) == Rank,
            "Item::get<Is...>(): wrong number of indices");
        return (*this)(Is...);
    }

    /** @brief The component at the position `ks...`, given as integers. */
    template<class... Ks>
    trace::Real operator()(Ks... ks) const
    {
        static_assert(
            sizeof...(Ks) == Rank, "Item::operator(): wrong number of indices");
        return trace::Real(trace::makeOp("component", { node() },
            componentLiteral({ static_cast<std::size_t>(ks)... })));
    }

    /** @brief The dot product with a vector of the same length. */
    trace::Real dot(const Item& other) const
    {
        static_assert(Rank == 1, "Item::dot: only vectors have a dot product");
        return trace::Real(trace::makeOp("dot", { node(), other.node() }));
    }

    /** @brief The Euclidean length of a vector. */
    trace::Real norm() const
    {
        static_assert(Rank == 1, "Item::norm: only vectors have a length");
        return trace::Real(trace::makeOp("norm", { node() }));
    }

    /** @brief The sum of the components of a vector. */
    trace::Real sum() const
    {
        static_assert(
            Rank == 1, "Item::sum: only vectors have a component sum");
        return trace::Real(trace::makeOp("sum", { node() }));
    }

    /** @brief The transpose of a matrix. */
    auto transpose() const
    {
        static_assert(
            Rank == 2, "Item::transpose: only matrices have a transpose");
        constexpr std::array<std::size_t, 2> modes{ Es... };
        return Item<trace::Real, modes[1], modes[0]>(
            trace::makeOp("transpose", { node() }));
    }

    /** @brief The component-wise product with an item of the same shape. */
    Item cwiseMul(const Item& other) const
    {
        return Item(trace::makeOp("mul", { node(), other.node() }));
    }

    /** @brief The cross product with another 3-vector. */
    Item cross(const Item& other) const
    {
        static_assert(Rank == 1 && Size == 3,
            "Item::cross: only 3-vectors have a cross product");
        return Item(trace::makeOp("cross", { node(), other.node() }));
    }

    /** @brief The Hamilton product of two quaternions (`w, x, y, z`). */
    Item quatMul(const Item& other) const
    {
        static_assert(Rank == 1 && Size == 4,
            "Item::quatMul: only 4-vectors are quaternions");
        return Item(trace::makeOp("quat_mul", { node(), other.node() }));
    }

    /** @brief The conjugate of a quaternion. */
    Item quatConj() const
    {
        static_assert(Rank == 1 && Size == 4,
            "Item::quatConj: only 4-vectors are quaternions");
        return Item(trace::makeOp("quat_conj", { node() }));
    }

    /** @brief The reciprocal of a quaternion. */
    Item quatReciprocal() const
    {
        static_assert(Rank == 1 && Size == 4,
            "Item::quatReciprocal: only 4-vectors are quaternions");
        return Item(trace::makeOp("quat_recip", { node() }));
    }

    /** @brief The 3-vector `v` rotated by this unit quaternion. */
    Item<trace::Real, 3> quatRotate(const Item<trace::Real, 3>& v) const
    {
        static_assert(Rank == 1 && Size == 4,
            "Item::quatRotate: only 4-vectors are quaternions");
        return Item<trace::Real, 3>(
            trace::makeOp("quat_rotate", { node(), v.node() }));
    }

    /** @brief A 3-vector as the quaternion with no real part. */
    Item<trace::Real, 4> asPureQuaternion() const
    {
        static_assert(Rank == 1 && Size == 3,
            "Item::asPureQuaternion: only 3-vectors have a pure quaternion");
        return Item<trace::Real, 4>(trace::makeOp("as_pure", { node() }));
    }

    /** @brief The vector part of a quaternion. */
    Item<trace::Real, 3> asBack3DVector() const
    {
        static_assert(Rank == 1 && Size == 4,
            "Item::asBack3DVector: only quaternions have a vector part");
        return Item<trace::Real, 3>(trace::makeOp("as_vec3", { node() }));
    }

private:
    /** @brief The IR's text of this shape: `(3,)` for a vector, `(3, 3)` for a
     * matrix. */
    static std::string shapeLiteral()
    {
        std::string text;
        for (const std::size_t extent : { Es... })
            text += (text.empty() ? "" : ", ") + std::to_string(extent);
        return "(" + text + (Rank == 1 ? ",)" : ")");
    }

    static rx_node nodeOf(const trace::Real& value) { return value.node(); }

    /** @brief The IR's text of a component position: the integer of a vector,
     * the tuple of a matrix. */
    static std::string componentLiteral(std::initializer_list<std::size_t> at)
    {
        std::string text;
        for (const std::size_t k : at)
            text += (text.empty() ? "" : ", ") + std::to_string(k);
        return Rank == 1 ? text : "(" + text + ")";
    }
};

/** @brief Component-wise `a + b`. */
template<std::size_t... Es>
Item<trace::Real, Es...> operator+(
    const Item<trace::Real, Es...>& a, const Item<trace::Real, Es...>& b)
{
    return Item<trace::Real, Es...>(
        trace::makeOp("add", { a.node(), b.node() }));
}

/** @brief Component-wise `a - b`. */
template<std::size_t... Es>
Item<trace::Real, Es...> operator-(
    const Item<trace::Real, Es...>& a, const Item<trace::Real, Es...>& b)
{
    return Item<trace::Real, Es...>(
        trace::makeOp("sub", { a.node(), b.node() }));
}

/** @brief Component-wise `a - bound`: the scalar is subtracted from every component. */
template<std::size_t... Es>
Item<trace::Real, Es...> operator-(
    const Item<trace::Real, Es...>& a, const trace::Real& bound)
{
    return Item<trace::Real, Es...>(
        trace::makeOp("sub", { a.node(), bound.node() }));
}

/** @brief Component-wise `a * b` of two vectors; two matrices multiply as
 * matrices, their component-wise product is `cwiseMul`. */
template<std::size_t N>
Item<trace::Real, N> operator*(
    const Item<trace::Real, N>& a, const Item<trace::Real, N>& b)
{
    return Item<trace::Real, N>(trace::makeOp("mul", { a.node(), b.node() }));
}

/** @brief The product of a matrix and a vector. */
template<std::size_t N, std::size_t K>
Item<trace::Real, N> operator*(
    const Item<trace::Real, N, K>& m, const Item<trace::Real, K>& v)
{
    return Item<trace::Real, N>(trace::makeOp("mv", { m.node(), v.node() }));
}

/** @brief The product of two matrices. */
template<std::size_t N, std::size_t K, std::size_t M>
Item<trace::Real, N, M> operator*(
    const Item<trace::Real, N, K>& a, const Item<trace::Real, K, M>& b)
{
    return Item<trace::Real, N, M>(trace::makeOp("mm", { a.node(), b.node() }));
}

/** @brief Every component negated. */
template<std::size_t... Es>
Item<trace::Real, Es...> operator-(const Item<trace::Real, Es...>& a)
{
    return Item<trace::Real, Es...>(trace::makeOp("neg", { a.node() }));
}

/** @brief `scale * v`, component-wise. */
template<std::size_t... Es>
Item<trace::Real, Es...> operator*(
    const trace::Real& scale, const Item<trace::Real, Es...>& v)
{
    return Item<trace::Real, Es...>(
        trace::makeOp("mul", { scale.node(), v.node() }));
}

/** @brief `v * scale`, component-wise. */
template<std::size_t... Es>
Item<trace::Real, Es...> operator*(
    const Item<trace::Real, Es...>& v, const trace::Real& scale)
{
    return Item<trace::Real, Es...>(
        trace::makeOp("mul", { v.node(), scale.node() }));
}

/** @brief `v / scale`, component-wise. */
template<std::size_t... Es>
Item<trace::Real, Es...> operator/(
    const Item<trace::Real, Es...>& v, const trace::Real& scale)
{
    return Item<trace::Real, Es...>(
        trace::makeOp("div", { v.node(), scale.node() }));
}

/** @brief The outer product `u v^T` of two vectors, a matrix. */
template<std::size_t N, std::size_t M>
Item<trace::Real, N, M> outer(
    const Item<trace::Real, N>& u, const Item<trace::Real, M>& v)
{
    return Item<trace::Real, N, M>(
        trace::makeOp("outer", { u.node(), v.node() }));
}

/** @brief The component-wise comparison `kind` of two items of one shape: a traced tensor of booleans, which
 * `select` takes as its condition. */
template<std::size_t... Es>
trace::Bool compareItems(const char* kind, const Item<trace::Real, Es...>& a,
    const Item<trace::Real, Es...>& b)
{
    return { trace::makeOp(kind, { a.node(), b.node() }) };
}

/** @brief The component-wise comparison `kind` of an item with a scalar bound. */
template<std::size_t... Es>
trace::Bool compareItems(const char* kind, const Item<trace::Real, Es...>& a,
    const trace::Real& bound)
{
    return { trace::makeOp(kind, { a.node(), bound.node() }) };
}

/** @brief `a == b`, component-wise: the library's `cwiseEq`, recording the IR's `eq`. */
template<std::size_t... Es, class B>
trace::Bool cwiseEq(const Item<trace::Real, Es...>& a, const B& b)
{
    return compareItems("eq", a, b);
}

/** @brief `a != b`, component-wise. @see cwiseEq. */
template<std::size_t... Es, class B>
trace::Bool cwiseNe(const Item<trace::Real, Es...>& a, const B& b)
{
    return compareItems("ne", a, b);
}

/** @brief `a < b`, component-wise. @see cwiseEq. */
template<std::size_t... Es, class B>
trace::Bool cwiseLt(const Item<trace::Real, Es...>& a, const B& b)
{
    return compareItems("lt", a, b);
}

/** @brief `a <= b`, component-wise. @see cwiseEq. */
template<std::size_t... Es, class B>
trace::Bool cwiseLe(const Item<trace::Real, Es...>& a, const B& b)
{
    return compareItems("le", a, b);
}

/** @brief `a > b`, component-wise. @see cwiseEq. */
template<std::size_t... Es, class B>
trace::Bool cwiseGt(const Item<trace::Real, Es...>& a, const B& b)
{
    return compareItems("gt", a, b);
}

/** @brief `a >= b`, component-wise. @see cwiseEq. */
template<std::size_t... Es, class B>
trace::Bool cwiseGe(const Item<trace::Real, Es...>& a, const B& b)
{
    return compareItems("ge", a, b);
}

/** @brief The library's `select(condition, a, b)` of two items of one shape: the IR's select, the condition one
 * boolean or one per component. */
template<std::size_t... Es>
Item<trace::Real, Es...> select(const trace::Bool& condition,
    const Item<trace::Real, Es...>& a, const Item<trace::Real, Es...>& b)
{
    return Item<trace::Real, Es...>(trace::makeNode("Select", "f64",
        { static_cast<std::int64_t>(Es)... },
        { condition.node, a.node(), b.node() }, "()"));
}

namespace math {
/** @brief Component-wise `pow(a, b)` of two items of one shape. */
template<std::size_t... Es>
Item<trace::Real, Es...> pow(
    const Item<trace::Real, Es...>& a, const Item<trace::Real, Es...>& b)
{
    return Item<trace::Real, Es...>(
        trace::makeOp("pow", { a.node(), b.node() }));
}
} // namespace math

} // namespace aether
