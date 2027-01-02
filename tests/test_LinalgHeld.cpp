// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/**
 * @file test_LinalgHeld.cpp
 * @brief `aether::linalg` factorisations whose parts lie in a sample's held slices (AETHER_CPP_MODE): `Lu`, `Cholesky`,
 *        `Eigh` and `EighValues` stored as the items of contiguous slices and as the proxies of element-major views give
 *        the bits of the array structs, read and write nothing outside the sample's slice, and state `info` the same.
 *
 * Each part's plane holds three slices and the sample's is the middle one, so a write past either edge of the slice lands
 * in a neighbour still holding its canary. The array structs are the reference: the routines are the same code over either
 * storage, so every bit must agree.
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "aether/index/SampleIndex.h"
#include "aether/linalg/linalg.h"
#include "aether/view/Item.h"
#include "aether/view/View.h"

namespace aether_tests {
namespace linalg_held {
namespace {

namespace al = aether::linalg;

/** @brief Slices of every plane; the sample's is the middle one. */
constexpr std::size_t kSlices = 3;
constexpr std::size_t kSample = 1;

template<class T>
constexpr T kCanary = T(-7);

/** @brief A held part as the contiguous layout keeps it: slice `s` is `count` elements from `s * count`, read as its item. */
struct Contiguous {
    template<class T, std::size_t... E>
    struct Part {
        static constexpr std::size_t count = (E * ...);
        using Slice = aether::Item<T, E...>;
        std::vector<T> values = std::vector<T>(count * kSlices, kCanary<T>);

        Slice& ref() { return aether::itemAt<Slice>(values.data() + kSample * count); }
        static std::size_t at(std::size_t k, std::size_t slice) { return slice * count + k; }
    };
};

/** @brief A held part as the element-major layout keeps it: element `k` of slice `s` at `k * kSlices + s`, read as the
 *         proxy of the plane's view at the sample. */
struct ElementMajor {
    template<class T, std::size_t... E>
    struct Part {
        static constexpr std::size_t count = (E * ...);
        using Extents = aether::extents<E..., aether::dyn>;
        std::vector<T> values = std::vector<T>(count * kSlices, kCanary<T>);
        aether::View<T, Extents, aether::layout_right> view{ values.data(),
                                                             aether::layout_right::mapping<Extents>(Extents(kSlices)),
                                                             aether::Device(kDLCPU, 0) };

        Part() = default;
        Part(const Part&) = delete;  // the view points into this part's own values

        auto ref() { return view[aether::SampleIndex::make(kSample)]; }
        static std::size_t at(std::size_t k, std::size_t slice) { return k * kSlices + slice; }
    };
};

/** @brief The sample's slice of a part, in row-major order. */
template<class Part>
auto sliceOf(const Part& p)
{
    std::vector<typename decltype(p.values)::value_type> out(Part::count);
    for (std::size_t k = 0; k < Part::count; ++k) {
        out[k] = p.values[Part::at(k, kSample)];
    }
    return out;
}

/** @brief The elements of the other slices of a part that no longer hold their canary. */
template<class Part>
std::size_t othersWritten(const Part& p)
{
    using T = typename decltype(p.values)::value_type;
    std::size_t written = 0;
    for (std::size_t s = 0; s < kSlices; ++s) {
        for (std::size_t k = 0; s != kSample && k < Part::count; ++k) {
            const T canary = kCanary<T>;
            written += std::memcmp(&p.values[Part::at(k, s)], &canary, sizeof(T)) != 0;
        }
    }
    return written;
}

/** @brief Whether `n` values agree bit for bit. */
template<class T>
bool sameBits(const T* a, const T* b, std::size_t n)
{
    return std::memcmp(a, b, n * sizeof(T)) == 0;
}

template<class T>
bool sameBits(const std::vector<T>& a, const T* b)
{
    return sameBits(a.data(), b, a.size());
}

template<class T>
bool sameBits(const std::vector<T>& a, const std::vector<T>& b)
{
    return a.size() == b.size() && sameBits(a.data(), b.data(), a.size());
}

/** @brief A general matrix `a` with a dominant diagonal, a symmetric positive definite `s = a a^T + I`, a right-hand side
 *         `b` and a right-hand side `rhs` of three columns. */
template<std::size_t N>
struct Inputs {
    std::vector<double> a = std::vector<double>(N * N);
    std::vector<double> s = std::vector<double>(N * N);
    std::vector<double> b = std::vector<double>(N);
    std::vector<double> rhs = std::vector<double>(N * 3);

    Inputs()
    {
        std::mt19937_64 gen(7919 * N);
        std::normal_distribution<double> d;
        for (std::size_t i = 0; i < N * N; ++i) {
            a[i] = d(gen) / std::sqrt(static_cast<double>(N)) + (i % (N + 1) == 0 ? 2.0 : 0.0);
        }
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                double acc = i == j ? 1.0 : 0.0;
                for (std::size_t k = 0; k < N; ++k) {
                    acc += a[i * N + k] * a[j * N + k];
                }
                s[i * N + j] = acc;
            }
        }
        for (auto& v : b) {
            v = d(gen);
        }
        for (auto& v : rhs) {
            v = d(gen);
        }
    }
};

/** @brief Everything the routines read from an LU factor: three solves, the transposed one, the inverse and `det`. */
template<std::size_t N, class F>
std::vector<double> luReads(const F& f, const Inputs<N>& in)
{
    std::vector<double> x(N * 3), xt(N), inverse(N * N);
    al::luSolve<3>(f, in.rhs.data(), x.data());
    al::luSolveT(f, in.b.data(), xt.data());
    al::luInverse(f, inverse.data());
    x.insert(x.end(), xt.begin(), xt.end());
    x.insert(x.end(), inverse.begin(), inverse.end());
    x.push_back(al::luDet(f));
    return x;
}

/** @brief Everything the routines read from a Cholesky factor: the solves, the factor and both triangular solves. */
template<std::size_t N, class F>
std::vector<double> choleskyReads(const F& f, const Inputs<N>& in)
{
    std::vector<double> x(N * 3), factor(N * N), lower(N), upper(N * 3);
    al::choSolve<3>(f, in.rhs.data(), x.data());
    al::choleskyFactor(f, factor.data());
    al::triLower<N>(f.l, in.b.data(), lower.data());
    al::triUpperT<N, 3>(f.l, in.rhs.data(), upper.data());
    for (const auto* part : { &factor, &lower, &upper }) {
        x.insert(x.end(), part->begin(), part->end());
    }
    return x;
}

template<class Layout, std::size_t N>
void luHeldGivesTheArrayBits()
{
    const Inputs<N> in;
    al::Lu<double, N> stock;
    al::lu<N>(stock, in.a.data());
    typename Layout::template Part<double, N, N> a;
    typename Layout::template Part<std::int32_t, N + 1> ints;
    using Held = al::Lu<double, N, decltype(a.ref()), decltype(ints.ref())>;
    {
        Held f{ a.ref(), ints.ref() };
        al::lu<N>(f, in.a.data());
    }
    EXPECT_TRUE(sameBits(sliceOf(a), stock.a)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(ints), stock.ints)) << "n=" << N;
    const Held f{ a.ref(), ints.ref() };  // bound again, as a step reads it
    EXPECT_EQ(al::info(f), al::info(stock));
    EXPECT_TRUE(sameBits(luReads(f, in), luReads(stock, in))) << "n=" << N;
    EXPECT_EQ(othersWritten(a) + othersWritten(ints), 0u) << "n=" << N;
}

template<class Layout, std::size_t N>
void choleskyHeldGivesTheArrayBits()
{
    const Inputs<N> in;
    al::Cholesky<double, N> stock, stockFrom;
    al::cholesky<N>(stock, in.s.data());
    al::choleskyFrom<N>(stockFrom, stock.l);
    typename Layout::template Part<double, N, N> l, lFrom;
    typename Layout::template Part<std::int32_t, 1> ints, intsFrom;
    using Held = al::Cholesky<double, N, decltype(l.ref()), decltype(ints.ref())>;
    {
        Held f{ l.ref(), ints.ref() };
        al::cholesky<N>(f, in.s.data());
        Held g{ lFrom.ref(), intsFrom.ref() };
        al::choleskyFrom<N>(g, f.l);
    }
    EXPECT_TRUE(sameBits(sliceOf(l), stock.l)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(lFrom), stockFrom.l)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(ints), stock.ints)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(intsFrom), stockFrom.ints)) << "n=" << N;
    const Held f{ l.ref(), ints.ref() };
    EXPECT_EQ(al::info(f), 0);
    EXPECT_TRUE(sameBits(choleskyReads(f, in), choleskyReads(stock, in))) << "n=" << N;
    EXPECT_EQ(othersWritten(l) + othersWritten(ints) + othersWritten(lFrom) + othersWritten(intsFrom), 0u) << "n=" << N;
}

template<class Layout, std::size_t N>
void eighHeldGivesTheArrayBits()
{
    const Inputs<N> in;
    al::Eigh<double, N> stock;
    al::eigh<N>(stock, in.s.data());
    al::EighValues<double, N> stockValues;
    al::eighValues<N>(stockValues, in.s.data());
    typename Layout::template Part<double, N> w, wValues, wOwnWork;
    typename Layout::template Part<double, N, N> v, vOwnWork, work, workValues;
    typename Layout::template Part<std::int32_t, 1> ints, intsValues, intsOwnWork;
    {
        al::Eigh<double, N, decltype(w.ref()), decltype(v.ref()), decltype(ints.ref())> r{ w.ref(), v.ref(), ints.ref() };
        al::eigh<N>(r, in.s.data(), work.ref());
        EXPECT_EQ(al::info(r), al::info(stock));
        al::EighValues<double, N, decltype(wValues.ref()), decltype(intsValues.ref())> values{ wValues.ref(),
                                                                                               intsValues.ref() };
        al::eighValues<N>(values, in.s.data(), workValues.ref());
        EXPECT_EQ(al::info(values), al::info(stockValues));
        al::Eigh<double, N, decltype(wOwnWork.ref()), decltype(vOwnWork.ref()), decltype(intsOwnWork.ref())> own{
            wOwnWork.ref(), vOwnWork.ref(), intsOwnWork.ref()
        };
        al::eigh<N>(own, in.s.data());  // the work part in the thread, the result held
    }
    EXPECT_TRUE(sameBits(sliceOf(w), stock.w)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(v), stock.v)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(ints), stock.ints)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(wValues), stockValues.w)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(intsValues), stockValues.ints)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(wOwnWork), stock.w)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(vOwnWork), stock.v)) << "n=" << N;
    EXPECT_TRUE(sameBits(sliceOf(intsOwnWork), stock.ints)) << "n=" << N;
    EXPECT_EQ(othersWritten(w) + othersWritten(v) + othersWritten(ints) + othersWritten(work), 0u) << "n=" << N;
    EXPECT_EQ(othersWritten(wValues) + othersWritten(intsValues) + othersWritten(workValues), 0u) << "n=" << N;
    EXPECT_EQ(othersWritten(wOwnWork) + othersWritten(vOwnWork) + othersWritten(intsOwnWork), 0u) << "n=" << N;
}

TEST(LinalgHeld, LuInContiguousSlicesGivesTheArrayBitsAndWritesNoOtherSlice)
{
    luHeldGivesTheArrayBits<Contiguous, 5>();
    luHeldGivesTheArrayBits<Contiguous, 16>();
    luHeldGivesTheArrayBits<Contiguous, 32>();
}

TEST(LinalgHeld, LuInElementMajorPlanesGivesTheArrayBitsAndWritesNoOtherSlice)
{
    luHeldGivesTheArrayBits<ElementMajor, 5>();
    luHeldGivesTheArrayBits<ElementMajor, 16>();
    luHeldGivesTheArrayBits<ElementMajor, 32>();
}

TEST(LinalgHeld, CholeskyInContiguousSlicesGivesTheArrayBitsAndWritesNoOtherSlice)
{
    choleskyHeldGivesTheArrayBits<Contiguous, 5>();
    choleskyHeldGivesTheArrayBits<Contiguous, 16>();
    choleskyHeldGivesTheArrayBits<Contiguous, 32>();
}

TEST(LinalgHeld, CholeskyInElementMajorPlanesGivesTheArrayBitsAndWritesNoOtherSlice)
{
    choleskyHeldGivesTheArrayBits<ElementMajor, 5>();
    choleskyHeldGivesTheArrayBits<ElementMajor, 16>();
    choleskyHeldGivesTheArrayBits<ElementMajor, 32>();
}

TEST(LinalgHeld, EighAndItsValuesInContiguousSlicesGiveTheArrayBitsAndWriteNoOtherSlice)
{
    eighHeldGivesTheArrayBits<Contiguous, 5>();
    eighHeldGivesTheArrayBits<Contiguous, 16>();
    eighHeldGivesTheArrayBits<Contiguous, 32>();
}

TEST(LinalgHeld, EighAndItsValuesInElementMajorPlanesGiveTheArrayBitsAndWriteNoOtherSlice)
{
    eighHeldGivesTheArrayBits<ElementMajor, 5>();
    eighHeldGivesTheArrayBits<ElementMajor, 16>();
    eighHeldGivesTheArrayBits<ElementMajor, 32>();
}

TEST(LinalgHeld, InfoIsTheLastIntegerOfEachFactorisation)
{
    al::Lu<double, 3> lu{};
    lu.ints[3] = 2;
    EXPECT_EQ(al::info(lu), 2);
    al::Cholesky<double, 3> chol{};
    chol.ints[0] = 3;
    EXPECT_EQ(al::info(chol), 3);
    al::Eigh<double, 3> eigh{};
    eigh.ints[0] = 1;
    EXPECT_EQ(al::info(eigh), 1);
    al::EighValues<double, 3> values{};
    values.ints[0] = 2;
    EXPECT_EQ(al::info(values), 2);
}

} // namespace
} // namespace linalg_held
} // namespace aether_tests
