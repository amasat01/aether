// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file trace.h
 * @brief The trace arm's scalar and recording calls: a scalar type whose
 * operations build IR nodes through the IR's C interface, and the calls a
 * control statement on a traced value is rewritten into.
 *
 * The arm is chosen at build: the normal arm computes with plain numbers
 * (`aether/raise/real.h`).
 */

#include <algorithm>
#include <array>
#include <charconv>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "raptor_ir.h"
#include "raptor_ir_front.h"
#include "raptor_ir_query.h"
#include "raptor_wings_front.h"

namespace aether::trace {

class Var;

/** @brief A new IR context that declares, besides the core classes, the
 * wing kinds a front end records (a sum in sample order is one of them). */
inline rx_ctx* newContext()
{
    rx_ctx* c = rx_ctx_new();
    if (rw_declare_kinds(c) != 0) {
        std::fprintf(
            stderr, "trace arm: the wing kinds could not be declared\n");
        std::abort();
    }
    return c;
}

/** @brief The state of one raise: the IR context, the traced variables alive
 * now, the sinks made so far. */
struct Tape {
    rx_ctx* ctx = newContext();
    std::vector<Var*> live;
    std::vector<rx_node> sinks;
    /// The plane each sink commits to, sink by sink; empty for a sink that
    /// commits to no plane.
    std::vector<std::string> sinkPlanes;
    /** @brief Record `sink`, which commits to the plane `plane`. */
    void commit(rx_node sink, std::string plane = { })
    {
        sinks.push_back(sink);
        sinkPlanes.push_back(std::move(plane));
    }
    /// The finishes of the terminated masks: they close the kernel's roots,
    /// after every plane it assigns.
    std::vector<rx_node> finishes;
    int loopDepth   = 0;
    int branchDepth = 0; // traced branches being recorded now
    /// Loops among `loopDepth` that run once per iteration at trace time: a
    /// store by key there commits per iteration, as in an unrolled loop.
    int unrolledDepth = 0;
    /// Whether the body of a loop is being run only to find what it carries
    /// and whether it stores: its stores are not kept.
    bool discovering = false;
    const char* stackBase
        = nullptr; // above the kernel's frames: set by whoever calls the kernel
};

/**
 * @brief The one tape of the process, made on first use and never destroyed.
 */
inline Tape& tape()
{
    static Tape* t = new Tape; // never destroyed: traced variables of static
                               // lifetime outlive it
    return *t;
}

/** @brief Stops the raise with the library's own message when a call is
 * refused. */
inline void check(int status, const char* what)
{
    if (status != RX_OK) {
        std::fprintf(
            stderr, "raise: %s: %s\n", what, rx_last_error(tape().ctx));
        std::exit(2);
    }
}

/** @brief The fields of a leaf of `kind` that binds the slot `(role, name)`;
 * the plane has no named axes (one runtime axis). */
inline std::string leafFields(
    const char* kind, const char* role, const std::string& name)
{
    return std::string("(('kind', '") + kind + "'), ('role', '" + role
        + "'), ('name', '" + name
        + "'), ('quantity', None), ('wire_index', 0), ('sorted', False), "
          "('axes', ()))";
}

/** @brief The fields of the assign of the written plane `name`. */
inline std::string assignFields(const std::string& name)
{
    return "(('kind', 'assign'), ('role', 'mutable'), ('name', '" + name
        + "'), ('axes', ()))";
}

/** @brief The shape of a value: empty for a scalar, the extents of a vector
 * (one) or a matrix (two). */
using Shape = std::vector<std::int64_t>;

/** @brief A node of class `cls` with the given type; `tag` is the type's tag
 * (null: none). */
inline rx_node makeNode(const char* cls, const char* dtype, const Shape& shape,
    const std::vector<rx_node>& ops, const std::string& fields,
    const char* tag = nullptr)
{
    rx_node out = 0;
    check(rx_make(tape().ctx, cls, dtype, shape.data(), shape.size(), tag,
              ops.data(), ops.size(), fields.c_str(), fields.size(), &out),
        cls);
    return out;
}

/** @brief A scalar node of class `cls` with the operands `ops`. */
inline rx_node makeNode(const char* cls, const char* dtype,
    const std::vector<rx_node>& ops, const std::string& fields)
{
    return makeNode(cls, dtype, Shape{ }, ops, fields);
}

/** @brief A node the IR builds from constructor parameters, its type decided by
 * the IR; `#i` in `params` is `refs[i]`. */
inline rx_node makeNew(const char* cls, const std::string& params,
    const std::vector<rx_node>& refs = { })
{
    rx_node out = 0;
    check(rx_new(tape().ctx, cls, params.c_str(), params.size(), refs.data(),
              refs.size(), &out),
        cls);
    return out;
}

/** @brief The node of a value that has not been set. */
constexpr rx_node kNone = 0xffffffffu;

/** @brief An operation whose result type the IR infers; `literal` is the text
 * of its literal field.
 */
inline rx_node makeOp(const char* kind, const std::vector<rx_node>& ops,
    const std::string& literal = "")
{
    rx_node out = 0;
    check(rx_make_op(tape().ctx, kind, ops.data(), ops.size(), literal.c_str(),
              literal.size(), &out),
        kind);
    return out;
}

/** @brief The text of a real literal as the IR's value text spells it (shortest
 * form that reads back). */
inline std::string literalText(double x)
{
    char buf[40];
    auto end = std::to_chars(buf, buf + sizeof buf, x).ptr;
    std::string text(buf, end);
    if (text.find_first_of(".en") == std::string::npos)
        text += ".0";
    return text;
}

/** @brief A traced boolean: the node of a comparison. */
struct Bool {
    rx_node node;
};

/**
 * @brief A traced variable of some scalar type, or of a vector or matrix shape
 * for a plane. Every live one is known to the tape, so that a recorded branch
 * or loop can see which variables its body assigned.
 */
class Var {
public:
    Var(const Var& other)
        : node_(other.node_)
        , dtype_(other.dtype_)
        , shape_(other.shape_)
    {
        enter();
    }
    Var& operator=(const Var& other)
    {
        node_ = other.node_;
        return *this;
    }
    virtual ~Var()
    {
        auto& live = tape().live;
        live.erase(std::find(live.rbegin(), live.rend(), this).base() - 1);
    }
    rx_node node() const { return node_; }
    const char* dtype() const { return dtype_; }
    const Shape& shape() const { return shape_; }
    void rebind(rx_node node) { node_ = node; }
    /**
     * @brief The value the variable has before the kernel runs, for a branch
     * that leaves one side without a value of its own; `kNone` when it has
     * none.
     */
    virtual rx_node priorNode() const;

protected:
    Var(rx_node node, const char* dtype, Shape shape = { })
        : node_(node)
        , dtype_(dtype)
        , shape_(std::move(shape))
    {
        enter();
    }

private:
    void enter() { tape().live.push_back(this); }
    rx_node node_;
    const char* dtype_;
    Shape shape_;
};

inline rx_node Var::priorNode() const
{
    return kNone;
}

class Int;
namespace detail {
struct Index;
}

/** @brief A traced real value. */
class Real : public Var {
public:
    Real()
        : Var(kNone, "f64")
    {
    }
    Real(double literal) // NOLINT(google-explicit-constructor): a literal is a
                         // value
        : Var(makeNode("Const", "f64", { },
                  "(('literal', " + literalText(literal) + "),)"),
              "f64")
    {
    }
    explicit Real(rx_node node)
        : Var(node, "f64")
    {
    }
    /** @brief The real value of an integer, as `Real(i)` converts in the
     * normal arm. */
    explicit Real(const Int& i);
    /** @brief The real value of a loop index, as the traced integer it
     * converts to. */
    explicit Real(const detail::Index& i);
    Real(const Real&) = default;
    /** @brief Assignment takes the value only: the plane a written parameter
     * starts from stays with the variable. */
    Real& operator=(const Real& other)
    {
        Var::operator=(other);
        return *this;
    }
    /** @brief Names the plane this written parameter holds before the kernel
     * runs, which `+=` and `-=` read when the kernel has stored nothing yet. */
    void startsFrom(std::string plane) { plane_ = std::move(plane); }
    /** @brief `plane += v`: the plane's value so far plus `v`. */
    Real& operator+=(const Real& v)
    {
        rebind(makeOp("add", { soFar(), v.node() }));
        return *this;
    }
    /** @brief `plane -= v`: the plane's value so far less `v`. */
    Real& operator-=(const Real& v)
    {
        rebind(makeOp("sub", { soFar(), v.node() }));
        return *this;
    }

private:
    /** @brief The value stored so far, else the plane's value before the
     * launch. */
    rx_node soFar() const
    {
        if (node() != kNone)
            return node();
        if (plane_.empty()) {
            std::fprintf(stderr,
                "raise: a value is updated with += or -= before it was "
                "assigned; assign it first\n");
            std::exit(4);
        }
        return makeNode("Leaf", "f64", { },
            leafFields("prior_read", "mutable", plane_));
    }
    std::string plane_;
};

/** @brief A traced integer value: a kernel integer that changes with the data.
 */
class Int : public Var {
public:
    Int()
        : Var(kNone, "i32")
    {
    }
    Int(int literal) // NOLINT(google-explicit-constructor): a literal is a
                     // value
        : Var(makeNode("Const", "i32", { },
                  "(('literal', " + std::to_string(literal) + "),)"),
              "i32")
    {
    }
    explicit Int(rx_node node)
        : Var(node, "i32")
    {
    }
    /**
     * @brief The integer of a real value, as `aether::Int(x)` converts in the
     * normal arm: the value truncated toward zero, so the whole index of a real
     * coordinate is `aether::Int(aether::math::floor(x))`. Only a value inside
     * the range of `Int` has a meaning here: the normal arm's plain cast does
     * not define a value outside it or NaN (the generated host kernels spell
     * the same cast), and the embedded-C kernels saturate at the limits of the
     * type and map NaN to 0.
     */
    explicit Int(const Real& x)
        : Var(makeOp("cast", { x.node() }, "'i32'"), "i32")
    {
    }
};
/** @brief The `add` node of two traced integers. */
inline Int operator+(const Int& a, const Int& b)
{
    return Int(makeOp("add", { a.node(), b.node() }));
}
/** @brief The `sub` node of two traced integers. */
inline Int operator-(const Int& a, const Int& b)
{
    return Int(makeOp("sub", { a.node(), b.node() }));
}
/** @brief The `mul` node of two traced integers. */
inline Int operator*(const Int& a, const Int& b)
{
    return Int(makeOp("mul", { a.node(), b.node() }));
}
/** @brief The `neg` node of a traced integer. */
inline Int operator-(const Int& a)
{
    return Int(makeOp("neg", { a.node() }));
}
inline Real::Real(const Int& i)
    : Var(makeOp("cast", { i.node() }, "'f64'"), "f64")
{
}

/**
 * @brief A traced 32-bit integer: the status of a factorisation, which the
 * normal arm holds as `std::int32_t`. It is not `Int`, the wide integer, and
 * the IR refuses to mix the two without a conversion.
 */
class Int32 : public Var {
public:
    Int32()
        : Var(kNone, "int32")
    {
    }
    Int32(int literal) // NOLINT(google-explicit-constructor): a literal is a
                       // value
        : Var(makeNode("Const", "int32", { },
                  "(('literal', " + std::to_string(literal) + "),)"),
              "int32")
    {
    }
    explicit Int32(rx_node node)
        : Var(node, "int32")
    {
    }
};
/** @brief The `lnot` node of a traced condition. */
inline Bool operator!(Bool b)
{
    return { makeOp("lnot", { b.node }) };
}

/**
 * @brief The logical joins of two traced conditions: the `land` and `lor`
 * nodes. An overloaded `&&` or `||` evaluates both operands, so a traced
 * condition never short-circuits; the two operands are recorded in the order
 * written. That is the same program only while an operand has no side
 * effect. Text the writers emit has none: a condition is spelled from the
 * IR's operation nodes, which assign nothing (an assignment is a statement of
 * its own). Hand-written source keeps the rule itself: an assignment inside
 * the second operand would run on every sample, not only where the first
 * operand leaves the outcome open.
 */
inline Bool operator&&(Bool a, Bool b)
{
    return { makeOp("land", { a.node, b.node }) };
}
/** @brief The `lor` node of two traced conditions; see `operator&&`. */
inline Bool operator||(Bool a, Bool b)
{
    return { makeOp("lor", { a.node, b.node }) };
}

/** @brief A node of the operation `kind` over two traced reals. */
inline Real binary(const char* kind, const Real& a, const Real& b)
{
    return Real(makeOp(kind, { a.node(), b.node() }));
}
/** @brief The `add` node of two traced reals. */
inline Real operator+(const Real& a, const Real& b)
{
    return binary("add", a, b);
}
/** @brief The `sub` node of two traced reals. */
inline Real operator-(const Real& a, const Real& b)
{
    return binary("sub", a, b);
}
/** @brief The `mul` node of two traced reals. */
inline Real operator*(const Real& a, const Real& b)
{
    return binary("mul", a, b);
}
/** @brief The `div` node of two traced reals. */
inline Real operator/(const Real& a, const Real& b)
{
    return binary("div", a, b);
}
/** @brief The `neg` node of a traced real. */
inline Real operator-(const Real& a)
{
    return Real(makeOp("neg", { a.node() }));
}
/** @brief The `gt` node comparing two traced reals. */
inline Bool operator>(const Real& a, const Real& b)
{
    return { makeOp("gt", { a.node(), b.node() }) };
}
/** @brief The `lt` node comparing two traced reals. */
inline Bool operator<(const Real& a, const Real& b)
{
    return { makeOp("lt", { a.node(), b.node() }) };
}
/** @brief The `ge` node comparing two traced reals. */
inline Bool operator>=(const Real& a, const Real& b)
{
    return { makeOp("ge", { a.node(), b.node() }) };
}
/** @brief The `le` node comparing two traced reals. */
inline Bool operator<=(const Real& a, const Real& b)
{
    return { makeOp("le", { a.node(), b.node() }) };
}
/** @brief The `eq` node comparing two traced reals. */
inline Bool operator==(const Real& a, const Real& b)
{
    return { makeOp("eq", { a.node(), b.node() }) };
}
/** @brief The `ne` node comparing two traced reals. */
inline Bool operator!=(const Real& a, const Real& b)
{
    return { makeOp("ne", { a.node(), b.node() }) };
}
/** @brief The `gt` node comparing two traced integers. */
inline Bool operator>(const Int& a, const Int& b)
{
    return { makeOp("gt", { a.node(), b.node() }) };
}
/** @brief The `lt` node comparing two traced integers. */
inline Bool operator<(const Int& a, const Int& b)
{
    return { makeOp("lt", { a.node(), b.node() }) };
}
/** @brief The `ge` node comparing two traced integers. */
inline Bool operator>=(const Int& a, const Int& b)
{
    return { makeOp("ge", { a.node(), b.node() }) };
}
/** @brief The `le` node comparing two traced integers. */
inline Bool operator<=(const Int& a, const Int& b)
{
    return { makeOp("le", { a.node(), b.node() }) };
}
/** @brief The `eq` node comparing two traced integers. */
inline Bool operator==(const Int& a, const Int& b)
{
    return { makeOp("eq", { a.node(), b.node() }) };
}
/** @brief The `ne` node comparing two traced integers. */
inline Bool operator!=(const Int& a, const Int& b)
{
    return { makeOp("ne", { a.node(), b.node() }) };
}
/**
 * @brief An integer beside a real (or a real literal): the operation takes both as they are, as the IR does when a
 * loop index meets a real. These are templates over exactly those pairs, so that `Int + 1` and `Real + 1` keep
 * their one meaning.
 */
template<class A, class B>
concept IntBesideReal = (std::same_as<A, Int> && (std::same_as<B, Real> || std::same_as<B, double>))
    || (std::same_as<B, Int> && (std::same_as<A, Real> || std::same_as<A, double>));

/** @brief The IR node of a traced integer. */
inline rx_node nodeOf(const Int& i)
{
    return i.node();
}
/** @brief The IR node of a traced real. */
inline rx_node nodeOf(const Real& r)
{
    return r.node();
}
/** @brief The IR node of the constant `literal`. */
inline rx_node nodeOf(double literal)
{
    return Real(literal).node();
}

#define AETHER_TRACE_MIXED(symbol, kind, Result)                                    \
    template<class A, class B>                                                      \
    requires IntBesideReal<A, B>                                                    \
    inline Result operator symbol(const A& a, const B& b)                           \
    {                                                                               \
        return Result(makeOp(kind, { nodeOf(a), nodeOf(b) }));                      \
    }
AETHER_TRACE_MIXED(+, "add", Real)
AETHER_TRACE_MIXED(-, "sub", Real)
AETHER_TRACE_MIXED(*, "mul", Real)
AETHER_TRACE_MIXED(/, "div", Real)
#undef AETHER_TRACE_MIXED
#define AETHER_TRACE_MIXED(symbol, kind)                                            \
    template<class A, class B>                                                      \
    requires IntBesideReal<A, B>                                                    \
    inline Bool operator symbol(const A& a, const B& b)                             \
    {                                                                               \
        return { makeOp(kind, { nodeOf(a), nodeOf(b) }) };                          \
    }
AETHER_TRACE_MIXED(>, "gt")
AETHER_TRACE_MIXED(<, "lt")
AETHER_TRACE_MIXED(>=, "ge")
AETHER_TRACE_MIXED(<=, "le")
AETHER_TRACE_MIXED(==, "eq")
AETHER_TRACE_MIXED(!=, "ne")
#undef AETHER_TRACE_MIXED

/** @brief The `gt` node comparing two traced 32-bit integers. */
inline Bool operator>(const Int32& a, const Int32& b)
{
    return { makeOp("gt", { a.node(), b.node() }) };
}
/** @brief The `lt` node comparing two traced 32-bit integers. */
inline Bool operator<(const Int32& a, const Int32& b)
{
    return { makeOp("lt", { a.node(), b.node() }) };
}
/** @brief The `ge` node comparing two traced 32-bit integers. */
inline Bool operator>=(const Int32& a, const Int32& b)
{
    return { makeOp("ge", { a.node(), b.node() }) };
}
/** @brief The `le` node comparing two traced 32-bit integers. */
inline Bool operator<=(const Int32& a, const Int32& b)
{
    return { makeOp("le", { a.node(), b.node() }) };
}
/** @brief The `eq` node comparing two traced 32-bit integers. */
inline Bool operator==(const Int32& a, const Int32& b)
{
    return { makeOp("eq", { a.node(), b.node() }) };
}
/** @brief The `ne` node comparing two traced 32-bit integers. */
inline Bool operator!=(const Int32& a, const Int32& b)
{
    return { makeOp("ne", { a.node(), b.node() }) };
}

namespace detail {

/** @brief The nodes of every traced variable alive now. */
inline std::vector<rx_node> snapshot()
{
    std::vector<rx_node> nodes;
    for (Var* v : tape().live)
        nodes.push_back(v->node());
    return nodes;
}

inline void restore(const std::vector<rx_node>& nodes)
{
    for (std::size_t i = 0; i < nodes.size(); ++i)
        tape().live[i]->rebind(nodes[i]);
}

/**
 * @brief A condition that is not traced: `bool`, or anything an `if` accepts (a
 * pointer, a type with an explicit conversion to `bool`). The traced boolean is
 * neither, so it never lands here.
 */
template<class C>
concept PlainCondition = !std::same_as<std::remove_cvref_t<C>, Bool>
    && requires(C&& c) { static_cast<bool>(c); };

/** @brief `if` on a plain condition: the ordinary statement. */
template<PlainCondition C, class Then, class Else>
void branch(C&& condition, Then&& then, Else&& otherwise)
{
    if (condition)
        then();
    else
        otherwise();
}

/**
 * @brief The check that a recorded body wrote no PLAIN state: both sides of a
 * traced branch run, and a loop body runs more than once, so a plain variable
 * assigned there would hold a wrong value silently. It keeps the bytes of the
 * caller frames (from `boundary` up to the kernel's entry) and compares them
 * after the body ran; the storage of traced variables is exempt.
 *
 * `boundary` is the address of a local of a function that only calls the one
 * making the guard (see `branch`): every frame of the recording call lies below
 * it on any target, so no local of the recording function is compared, whatever
 * side of its frame the compiler puts the frame record on. The guard itself is
 * such a local, and the constructor stops the raise when it is not below the
 * boundary.
 */
class PlainStateGuard {
public:
    explicit PlainStateGuard(const void* boundary)
        : low_(static_cast<const char*>(boundary))
        , high_(tape().stackBase)
    {
        if (reinterpret_cast<const char*>(this) >= low_) {
            std::fprintf(stderr,
                "raise: the plain-state guard was made with a boundary that "
                "is not above the frame making it\n");
            std::exit(70);
        }
        if (high_ > low_)
            bytes_.assign(low_, high_);
    }
    void check(const char* where) const
    {
        refuse(where, " assigns a plain variable (not a traced value) under a traced condition; make it a traced "
                      "value (aether::Int, aether::Real)");
    }
    /** @brief Stops the raise when a plain byte of the enclosing frames has
     * changed since the guard was made; `where` and `advice` make the message.
     */
    void refuse(const char* where, const char* advice) const
    {
        if (bytes_.empty())
            return;
        const std::vector<char> exempt = tracedBytes();
        for (std::size_t i = 0; i < bytes_.size(); ++i) {
            if (exempt[i] || low_[i] == bytes_[i])
                continue;
            std::fprintf(stderr, "raise: %s%s\n", where, advice);
            std::exit(3);
        }
    }
    /** @brief Puts back every plain byte of the enclosing frames that has
     * changed since the guard was made: a run that must leave no trace of
     * itself (the discovery run of a loop) calls it. */
    void undo() const
    {
        if (bytes_.empty())
            return;
        const std::vector<char> exempt = tracedBytes();
        char* frames                   = const_cast<char*>(low_);
        for (std::size_t i = 0; i < bytes_.size(); ++i)
            if (!exempt[i])
                frames[i] = bytes_[i];
    }

private:
    /** @brief One flag per saved byte: the byte belongs to a traced variable,
     * which the tape restores itself. */
    std::vector<char> tracedBytes() const
    {
        std::vector<char> traced(bytes_.size(), 0);
        for (const Var* v : tape().live) {
            const char* at = reinterpret_cast<const char*>(v);
            if (at < low_ || at >= high_)
                continue;
            std::fill_n(traced.begin() + (at - low_), sizeof(Var), 1);
        }
        return traced;
    }
    const char* low_;
    const char* high_;
    std::vector<char> bytes_;
};

/** @brief Every variable either side of a branch assigned becomes the select of
 * its two values. */
inline void merge(Bool condition, const std::vector<rx_node>& before,
    const std::vector<rx_node>& afterThen,
    const std::vector<rx_node>& afterElse)
{
    for (std::size_t i = 0; i < before.size(); ++i) {
        if (afterThen[i] == before[i] && afterElse[i] == before[i])
            continue;
        Var* variable    = tape().live[i];
        rx_node thenNode = afterThen[i];
        rx_node elseNode = afterElse[i];
        if (thenNode == kNone || elseNode == kNone) {
            const rx_node prior = variable->priorNode();
            if (prior == kNone) {
                std::fprintf(stderr,
                    "raise: a variable or plane gets its first value on one "
                    "side of a "
                    "branch only; give it a value before the branch or on both "
                    "sides\n");
                std::exit(2);
            }
            if (thenNode == kNone)
                thenNode = prior;
            if (elseNode == kNone)
                elseNode = prior;
        }
        variable->rebind(makeNode("Select", variable->dtype(),
            variable->shape(), { condition.node, thenNode, elseNode }, "()"));
    }
}

/** @brief `if` on a traced condition: both sides run and their assignments are
 * merged. */
template<class Then, class Else>
__attribute__((noinline)) void branchBelow(const char* boundary,
    Bool condition, Then&& then, Else&& otherwise)
{
    const PlainStateGuard guard(boundary);
    const auto before = snapshot();
    ++tape().branchDepth;
    then();
    guard.check("a branch");
    const auto afterThen = snapshot();
    restore(before);
    otherwise();
    --tape().branchDepth;
    guard.check("a branch");
    merge(condition, before, afterThen, snapshot());
}

/** @brief `branchBelow`, from a frame of its own that bounds the guard's range:
 * the local `edge` lies above every frame `branchBelow` has. */
template<class Then, class Else>
__attribute__((noinline)) void branch(
    Bool condition, Then&& then, Else&& otherwise)
{
    char edge = 0;
    branchBelow(&edge, condition, then, otherwise);
}

/** @brief A branch whose sides each return a value, on a plain condition: the
 * ordinary choice. */
template<PlainCondition C, class Then, class Else>
auto choose(C&& condition, Then&& then, Else&& otherwise)
    -> std::common_type_t<decltype(then()), decltype(otherwise())>
{
    if (condition)
        return then();
    return otherwise();
}

/** @brief A choice between two plain real numbers on a traced condition: the
 * select of the two constants. */
template<class Then, class Else>
    requires(std::is_floating_point_v<std::invoke_result_t<Then&>>
        && std::is_floating_point_v<std::invoke_result_t<Else&>>)
Real choose(Bool condition, Then&& then, Else&& otherwise)
{
    return Real(makeNode("Select", "f64", { },
        { condition.node, Real(then()).node(), Real(otherwise()).node() },
        "()"));
}

/**
 * @brief A branch whose sides each return a value (an early `return`), on a
 * traced condition: both sides run, their assignments are merged, and the value
 * is the select of the two.
 */
template<class Then, class Else>
__attribute__((noinline)) auto chooseBelow(const char* boundary,
    Bool condition, Then&& then, Else&& otherwise)
    -> std::common_type_t<decltype(then()), decltype(otherwise())>
{
    using Value = std::common_type_t<decltype(then()), decltype(otherwise())>;
    const PlainStateGuard guard(boundary);
    const auto before = snapshot();
    ++tape().branchDepth;
    Value a = then();
    guard.check("a branch that returns");
    const auto afterThen = snapshot();
    restore(before);
    Value b = otherwise();
    --tape().branchDepth;
    guard.check("a branch that returns");
    merge(condition, before, afterThen, snapshot());
    // a choice between two traced conditions is a condition: the select of two truth values
    if constexpr (std::is_same_v<Value, Bool>)
        return Bool { makeNode(
            "Select", "bool", { }, { condition.node, a.node, b.node }, "()") };
    else
        return Value(makeNode("Select", a.dtype(), a.shape(),
            { condition.node, a.node(), b.node() }, "()"));
}

/** @brief `chooseBelow`, from a frame of its own that bounds the guard's range
 * (see `branch`). */
template<class Then, class Else>
__attribute__((noinline)) auto choose(
    Bool condition, Then&& then, Else&& otherwise)
    -> std::common_type_t<decltype(then()), decltype(otherwise())>
{
    char edge = 0;
    return chooseBelow(&edge, condition, then, otherwise);
}

/** @brief How a loop body is being run: to find what it carries, to record it,
 * or once per iteration. */
enum class Pass { Discover, Record, Unroll };

/** @brief The exit of a loop: the condition of its one `break` and the carried
 * values there. */
struct Exit {
    Pass pass = Pass::Discover;
    std::vector<Var*> carried;
    rx_node condition = kNone;
    std::vector<rx_node> values;

    /** @brief A plain condition breaks for real; a traced one is recorded and
     * the body goes on. */
    template<PlainCondition C>
    bool when(C&& condition_) const
    {
        return static_cast<bool>(condition_);
    }
    bool when(Bool condition_)
    {
        if (pass == Pass::Unroll
            || (pass == Pass::Record && condition != kNone)) {
            std::fprintf(stderr,
                pass == Pass::Unroll ? "raise: a loop whose index is used as a "
                                       "plain integer may not break "
                                       "on a traced value\n"
                                     : "raise: a counted `for` holds one `if (condition) break;` "
                                       "on a traced value at the top level of its body; join the two "
                                       "conditions with `||`, or split the loop in two\n");
            std::exit(2);
        }
        if (pass == Pass::Record) {
            condition = condition_.node;
            for (Var* v : carried)
                values.push_back(v->node());
        }
        return false;
    }
};

/**
 * @brief The index a loop body receives. Read as a plain integer (a subscript,
 * a plain argument) it makes the loop run once per iteration at trace time;
 * read as a traced integer it stays one loop.
 */
struct Index {
    rx_node node;
    long value;
    bool* readPlain;
    bool unrolled; // the loop runs once per iteration: the index is a constant
    operator int() const
    { // NOLINT(google-explicit-constructor)
        *readPlain = true;
        return static_cast<int>(value);
    }
    operator Int() const
    { // NOLINT(google-explicit-constructor)
        return unrolled ? Int(static_cast<int>(value)) : Int(node);
    }
};

} // namespace detail
inline Real::Real(const detail::Index& i)
    : Real(Int(i))
{
}
namespace detail {

/** @brief The node of a loop index: the traced integer it converts to. */
inline rx_node nodeOf(const Index& i)
{
    return Int(i).node();
}

/**
 * @brief The loop index beside a traced real is the integer beside a real, as `Int` is: the operation takes both as
 * they are, which is what the IR records for a loop index that meets a real. They sit beside `Index`, where the lookup
 * of the operands finds them, and take a traced `Real` exactly, so a whole number beside the index keeps its built-in
 * meaning. Beside a plain `double` the index stays a plain integer (and the loop runs once per turn): a plain number
 * and a literal are the same type, so the two cannot be told apart.
 */
#define AETHER_TRACE_INDEX_BESIDE_REAL(symbol)                                      \
    template<class R>                                                               \
        requires std::is_same_v<R, Real>                                            \
    inline auto operator symbol(const Index& a, const R& b)                         \
    {                                                                               \
        return Int(a) symbol b;                                                     \
    }                                                                               \
    template<class R>                                                               \
        requires std::is_same_v<R, Real>                                            \
    inline auto operator symbol(const R& a, const Index& b)                         \
    {                                                                               \
        return a symbol Int(b);                                                     \
    }
AETHER_TRACE_INDEX_BESIDE_REAL(+)
AETHER_TRACE_INDEX_BESIDE_REAL(-)
AETHER_TRACE_INDEX_BESIDE_REAL(*)
AETHER_TRACE_INDEX_BESIDE_REAL(/)
AETHER_TRACE_INDEX_BESIDE_REAL(>)
AETHER_TRACE_INDEX_BESIDE_REAL(<)
AETHER_TRACE_INDEX_BESIDE_REAL(>=)
AETHER_TRACE_INDEX_BESIDE_REAL(<=)
AETHER_TRACE_INDEX_BESIDE_REAL(==)
AETHER_TRACE_INDEX_BESIDE_REAL(!=)
#undef AETHER_TRACE_INDEX_BESIDE_REAL

/** @brief A variable of the enclosing scope and the name it has in the source.
 */
struct Named {
    const void* variable; // any variable the statement text names; only traced
                          // ones are carried
    const char* name;
};

/**
 * @brief `for` with a trip count known at trace time, over a body that may
 * assign traced variables: the body runs once to find the variables it carries,
 * then once more against carry nodes. A body that reads the index as a plain
 * integer, or that stores into a plane by key, runs once per iteration instead:
 * each iteration's store is its own commit at the index of that iteration.
 */
template<class Body>
__attribute__((noinline)) void loopBelow(const char* boundary, long start,
    long stop, long step, const char* indexName,
    std::initializer_list<Named> names, Body&& body)
{
    auto& t                  = tape();
    const int depth          = t.loopDepth++;
    const long trip          = step > 0 ? (stop - start + step - 1) / step
                                        : (start - stop - step - 1) / -step;
    if (trip <= 0) { // a loop that never runs: its body is not even tried
        --t.loopDepth;
        return;
    }
    const std::string bounds = "(" + std::to_string(start) + ", "
        + std::to_string(start + (trip - 1) * step) + ")";
    const rx_node index = makeNode("LoopIndex", "i32", { },
        "(('depth', " + std::to_string(depth) + "), ('name', '" + indexName
            + "'), ('bounds', " + bounds + "))");

    const auto before      = snapshot();
    const auto sinksBefore = t.sinks.size();
    bool readPlain         = false;
    Exit discovery;
    const PlainStateGuard guard(boundary);
    const bool outerDiscovering = std::exchange(t.discovering, true);
    body(Index{ index, start, &readPlain, false }, discovery);
    t.discovering = outerDiscovering;
    // A loop that runs once per turn (it read its index as a plain integer) is run afresh below, so the
    // trial run must leave the plain variables of the enclosing frames as they were; one that is recorded
    // runs its body once more and cannot carry a plain variable from turn to turn.
    if (readPlain)
        guard.undo();
    else
        guard.refuse("a recorded loop",
            " cannot carry a plain variable from one turn to the next; make it a traced value (aether::Real, "
            "aether::Int) or read the loop index in the body, which runs the loop once per turn");
    const auto after = snapshot();
    restore(before);
    const bool stores = t.sinks.size() > sinksBefore;
    t.sinks.resize(sinksBefore); // the discovery run commits nothing
    t.sinkPlanes.resize(sinksBefore);
    if (readPlain || stores) { // one run per iteration, each at its own index
        Exit unrolled;
        unrolled.pass = Pass::Unroll;
        ++t.unrolledDepth;
        for (long at = start; step > 0 ? at < stop : at > stop; at += step)
            body(Index{ index, at, &readPlain, true }, unrolled);
        --t.unrolledDepth;
        --t.loopDepth;
        return;
    }

    Exit exit;
    exit.pass = Pass::Record;
    std::vector<rx_node> carries, inits;
    for (std::size_t i = 0; i < before.size(); ++i) {
        if (after[i] == before[i])
            continue;
        Var* variable    = t.live[i];
        std::string name = "c" + std::to_string(carries.size());
        for (const Named& n : names)
            if (n.variable == static_cast<const void*>(variable))
                name = n.name;
        carries.push_back(makeNode("LoopCarry", variable->dtype(), { },
            "(('depth', " + std::to_string(depth) + "), ('slot', "
                + std::to_string(carries.size()) + "), ('name', '" + name
                + "'))"));
        inits.push_back(before[i]);
        variable->rebind(carries.back());
        exit.carried.push_back(variable);
    }
    body(Index{ index, start, &readPlain, false }, exit);
    std::vector<rx_node> nexts;
    for (Var* v : exit.carried)
        nexts.push_back(v->node());

    rx_node made = 0;
    check(
        rx_new_loop(t.ctx, index, carries.data(), carries.size(), inits.data(),
            nexts.data(), start, stop, step, nullptr, 0,
            exit.condition == kNone ? nullptr : &exit.condition,
            exit.values.data(), exit.values.size(), nullptr, 0, nullptr, &made),
        "Loop");
    for (std::size_t slot = 0; slot < exit.carried.size(); ++slot) {
        const std::string params
            = "(('loop', #0), ('slot', " + std::to_string(slot) + "))";
        rx_node value = 0;
        check(rx_new(t.ctx, "LoopValue", params.c_str(), params.size(), &made,
                  1, &value),
            "LoopValue");
        exit.carried[slot]->rebind(value);
    }
    --t.loopDepth;
}

/** @brief `loopBelow`, from a frame of its own that bounds the guard's range
 * (see `branch`). */
template<class Body>
__attribute__((noinline)) void loop(long start, long stop, long step,
    const char* indexName, std::initializer_list<Named> names, Body&& body)
{
    char edge = 0;
    loopBelow(&edge, start, stop, step, indexName, names, body);
}

} // namespace detail
} // namespace aether::trace
