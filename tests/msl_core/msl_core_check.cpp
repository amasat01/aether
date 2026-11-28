// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

/**
 * @file msl_core_check.cpp
 * @brief Runs every f32 function of the C reference corpus three ways and
 *        reports where the MSL core meets the C core's bits.
 *
 * Usage: msl_core_check <check_kernels.metal> [check_kernels.metallib]
 *
 * The sources come from tools/msl_core/mint_msl_check.py (check_table.h holds
 * one row per function). Over CCore's input corpus (tests/test_CCore_common.h,
 * here in f32):
 *
 * - stage 0, the renderer check: the MSL core compiled on the host must equal
 *   the C core bit for bit (or both NaN) on every row of every function. Both
 *   sides call the same host libm, so a difference is a spelling bug in
 *   aether_dsc/msl_core.py. The GPU stages do not run until stage 0 passes.
 * - stage 1: the .metal text compiled at runtime with default options (MSL 4.0;
 *   the pasted prelude itself pins safe math and no contraction), on the GPU,
 *   against the C core. Tier A (A0: no libm; A1: sqrt/fmin/fmax/
 *   fabs/copysign/fmod) must meet the Metal contract on every row; Tier B
 *   (exp, sin, pow, ...) is reported, not gated.
 * - stage 2, when the .metallib is given: the offline build must give the
 *   runtime build's bits on every row.
 *
 * The Metal contract (docs/content/msl_core.rst, "Known differences on Apple
 * GPUs"): a GPU row equals the C core, or the C core run with flush-to-zero
 * (on the inputs, or on the inputs with subnormals zeroed);
 * in a function calling fmin/fmax/fmod it may also differ in the sign of a
 * zero, or, given a subnormal input, return one of its inputs, a zero or NaN.
 * ``compare`` sorts every differing row into one of those causes or a ulp
 * bucket; a Tier A row in a ulp bucket (or a zero-sign row outside fmin/fmax/
 * fmod) violates the contract.
 *
 * ``msl_core_check --self-test`` runs ``compare`` on hand-built rows instead and
 * exits 0 when every row lands in the documented cause.
 *
 * Exit: 0 gate passes, 1 gate fails, 2 setup error (no device, compile error,
 * no flush-to-zero mode on the host to build the flush reference with).
 */

#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <algorithm>
#include <cfloat>
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "check_table.h"

namespace {

struct Pick
{
    unsigned i, j, k;
    bool spread;
};

struct Corpus
{
    std::vector<float> specials; // the specials, then the in-domain values
    std::vector<float> spread;
};

Corpus makeCorpus()
{
    Corpus c;
    const float inf = std::numeric_limits<float>::infinity();
    c.specials = {std::numeric_limits<float>::quiet_NaN(), inf, -inf, 0.0f, -0.0f,
                  std::numeric_limits<float>::denorm_min(), FLT_MIN, FLT_MAX, 1.0f, -1.0f, 0.5f, 3.0f,
                  0.1f, -0.1f, 0.75f, -0.75f, 2.5f, -2.5f, 1e-3f, -1e-3f};
    std::mt19937_64 rng(20261004);
    std::uniform_real_distribution<double> draw(-1e3, 1e3);
    for (int n = 0; n < 64; ++n) {
        c.spread.push_back(static_cast<float>(draw(rng)));
    }
    return c;
}

/// The picks a function with ``nParams`` parameters sees: every special-value
/// tuple over the axes it uses (i alone for one parameter, (i, j) for two,
/// (i, j, k) for three or more; parameters past the second share the k axis),
/// then the 64 spread windows (i, i+1, i+2). So no input is repeated across
/// an axis the function does not read.
std::vector<Pick> picksFor(const Corpus& c, unsigned nParams)
{
    std::vector<Pick> picks;
    const unsigned s = static_cast<unsigned>(c.specials.size());
    const unsigned nj = nParams >= 2 ? s : 1, nk = nParams >= 3 ? s : 1;
    for (unsigned i = 0; i < s; ++i) {
        for (unsigned j = 0; j < nj; ++j) {
            for (unsigned k = 0; k < nk; ++k) {
                picks.push_back({i, j, k, false});
            }
        }
    }
    const unsigned n = static_cast<unsigned>(c.spread.size());
    for (unsigned i = 0; i < n; ++i) {
        picks.push_back({i, (i + 1) % n, (i + 2) % n, true});
    }
    return picks;
}

/// Parameter 0 is the window at i, parameter 1 the window at j, parameter
/// n >= 2 the window at k plus the sizes of parameters 2..n-1. Windows wrap.
std::vector<float> makeInputs(const AmcEntry& e, const Corpus& c, const std::vector<Pick>& picks)
{
    std::vector<float> in(picks.size() * e.n_in);
    for (std::size_t r = 0; r < picks.size(); ++r) {
        const Pick& p = picks[r];
        const std::vector<float>& pool = p.spread ? c.spread : c.specials;
        unsigned offset = 0, extra = 0;
        for (unsigned n = 0; n < e.n_params; ++n) {
            unsigned start = n == 0 ? p.i : n == 1 ? p.j : p.k + extra;
            for (unsigned q = 0; q < e.param_size[n]; ++q) {
                in[r * e.n_in + offset + q] = pool[(start + q) % pool.size()];
            }
            if (n >= 2) {
                extra += e.param_size[n];
            }
            offset += e.param_size[n];
        }
    }
    return in;
}

std::uint32_t bitsOf(float v)
{
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

bool same(float a, float b)
{
    return bitsOf(a) == bitsOf(b) || (std::isnan(a) && std::isnan(b));
}

constexpr std::int64_t kNanMismatch = -1;
constexpr std::int64_t kMismatch = std::numeric_limits<std::int64_t>::max();

/// |ulp distance| at f32 width with tools/ulp_oracle/ulp.h's semantics: -0 equals
/// +0, both NaN and same-sign infinities are 0, other infinity pairings are
/// kMismatch, and NaN against a number is kNanMismatch.
std::int64_t ulp32(float ref, float got)
{
    if (std::isnan(ref) || std::isnan(got)) {
        return std::isnan(ref) && std::isnan(got) ? 0 : kNanMismatch;
    }
    if (std::isinf(ref) || std::isinf(got)) {
        return ref == got ? 0 : kMismatch;
    }
    auto key = [](float v) -> std::int64_t {
        std::uint32_t b = bitsOf(v);
        if (b == 0x80000000u) {
            b = 0;
        }
        const std::int64_t mag = b & 0x7FFFFFFFu;
        return (b >> 31) ? -mag : mag;
    };
    const std::int64_t d = key(got) - key(ref);
    return d < 0 ? -d : d;
}

bool subnormal(float v)
{
    return std::fpclassify(v) == FP_SUBNORMAL;
}

/// The axes the function reads: "(i)", "(i, j)" or "(i, j, k)", and whether they index the spread.
std::string pickText(const Pick& p, unsigned nParams)
{
    char buf[64];
    if (p.spread || nParams >= 3) {
        std::snprintf(buf, sizeof(buf), "(%u, %u, %u)%s", p.i, p.j, p.k, p.spread ? " spread" : "");
    } else if (nParams == 2) {
        std::snprintf(buf, sizeof(buf), "(%u, %u)", p.i, p.j);
    } else {
        std::snprintf(buf, sizeof(buf), "(%u)", p.i);
    }
    return buf;
}

std::string hex(float v)
{
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08" PRIx32, bitsOf(v));
    return buf;
}

/// Runs ``fn`` with the host's flush-to-zero mode on (subnormal inputs and
/// results of single-precision arithmetic become signed zeros) and names the
/// mode; nullptr when the host has none (the flush reference cannot be built).
template <class Fn>
const char* withFlushToZero(Fn fn)
{
#if defined(__aarch64__)
    std::uint64_t fpcr = 0;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr) : : "memory");
    __asm__ volatile("msr fpcr, %0" : : "r"(fpcr | (1ull << 24)) : "memory");
    fn();
    __asm__ volatile("msr fpcr, %0" : : "r"(fpcr) : "memory");
    return "arm64 FPCR.FZ";
#elif defined(__x86_64__) || defined(__i386__)
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040u);  // FTZ (bit 15) and DAZ (bit 6)
    fn();
    _mm_setcsr(csr);
    return "x86 MXCSR FTZ|DAZ";
#else
    (void)fn;
    return nullptr;
#endif
}

/// How one component of one GPU row relates to the C core, the first cause
/// that fits:
/// - ftz: equals the C core run with flush-to-zero, on the inputs as given or
///   with their subnormals zeroed;
/// - zero-sign: differs only in the sign of a zero;
/// - daz-select: in a componentwise fmin/fmax/fmod function (``daz_select``),
///   one of its two operands is subnormal and the result is one of them, a zero
///   or NaN (Apple GPUs compare a subnormal operand as zero but return its bits,
///   and fmod of subnormals is fmod(0, 0));
/// - other: a ulp distance from the C value, or nan-mismatch when one side is
///   NaN and the other is not.
/// A row is classed by its worst component, and violates the contract when a
/// component is "other", or is a zero sign outside fmin/fmax/fmod.
enum class Cause { Same, Ftz, ZeroSign, DazSelect, Other };

struct Row
{
    unsigned rows = 0, exact = 0, ftz = 0, zeroSign = 0, dazSelect = 0, u1 = 0, u4 = 0, u16 = 0, ubig = 0, nan = 0;
    long firstViolation = -1;  // first row the contract does not allow
    unsigned violationComp = 0;  // its first "other" component, else its first zero-sign one
    long firstFar = -1;        // first ulp>16 or nan-mismatch row
    unsigned farComp = 0;
    long firstZeroSign = -1;
    unsigned zeroSignComp = 0;

    void add(const Row& o)
    {
        rows += o.rows, exact += o.exact, ftz += o.ftz, zeroSign += o.zeroSign, dazSelect += o.dazSelect;
        u1 += o.u1, u4 += o.u4, u16 += o.u16, ubig += o.ubig, nan += o.nan;
    }
};

std::string rowText(const AmcEntry& e, const std::vector<Pick>& picks, const std::vector<float>& in,
                    const std::vector<float>& ref, const std::vector<float>& ftz, const std::vector<float>& daz,
                    const std::vector<float>& got, std::size_t r, unsigned comp)
{
    std::string args;
    for (unsigned q = 0; q < e.n_in; ++q) {
        args += (q ? " " : "") + hex(in[r * e.n_in + q]);
    }
    const std::size_t at = r * e.n_out + comp;
    return std::string(e.name) + " pick " + pickText(picks[r], e.n_params) + " in [" + args + "] out[" +
           std::to_string(comp) + "]: c=" + hex(ref[at]) + " ftz=" + hex(ftz[at]) + " daz=" + hex(daz[at]) +
           " gpu=" + hex(got[at]);
}

Row compare(const AmcEntry& e, unsigned rows, const std::vector<float>& in, const std::vector<float>& ref,
            const std::vector<float>& ftz, const std::vector<float>& daz, const std::vector<float>& got)
{
    // daz-select applies to componentwise binaries only: out[q]'s operands are in[q] and in[n_out + q]
    const bool allowed = e.daz_select != 0;
    const bool componentwise = e.n_params == 2 && e.param_size[0] == e.n_out && e.param_size[1] == e.n_out;
    Row s;
    s.rows = rows;
    for (std::size_t r = 0; r < rows; ++r) {
        const float* x = &in[r * e.n_in];
        const float* a = &ref[r * e.n_out];
        const float* z = &ftz[r * e.n_out];
        const float* zd = &daz[r * e.n_out];
        const float* b = &got[r * e.n_out];
        Cause cause = Cause::Same;
        long compAny = -1, compZero = -1, compOther = -1;
        bool nan = false;
        std::int64_t worst = 0;
        for (unsigned q = 0; q < e.n_out; ++q) {
            if (same(a[q], b[q])) {
                continue;
            }
            if (compAny < 0) {
                compAny = q;
            }
            Cause c = Cause::Other;
            if (same(z[q], b[q]) || same(zd[q], b[q])) {
                c = Cause::Ftz;
            } else if (a[q] == 0.0f && b[q] == 0.0f) {
                c = Cause::ZeroSign;
                if (compZero < 0) {
                    compZero = q;
                }
            } else {
                const bool dazOperand = componentwise && (subnormal(x[q]) || subnormal(x[e.n_out + q]));
                const bool selected = dazOperand && (b[q] == 0.0f || std::isnan(b[q]) || same(x[q], b[q]) ||
                                                     same(x[e.n_out + q], b[q]));
                if (allowed && selected) {
                    c = Cause::DazSelect;
                } else {
                    if (compOther < 0) {
                        compOther = q;
                    }
                    const std::int64_t d = ulp32(a[q], b[q]);
                    if (d == kNanMismatch) {
                        nan = true;
                    } else {
                        worst = std::max(worst, d);
                    }
                }
            }
            cause = std::max(cause, c);
        }
        const unsigned comp = static_cast<unsigned>(compOther >= 0 ? compOther : compZero >= 0 ? compZero : compAny);
        bool violation = false;
        switch (cause) {
        case Cause::Same:
            ++s.exact;
            continue;
        case Cause::Ftz:
            ++s.ftz;
            continue;
        case Cause::ZeroSign:
            ++s.zeroSign;
            if (s.firstZeroSign < 0) {
                s.firstZeroSign = static_cast<long>(r);
                s.zeroSignComp = comp;
            }
            violation = !allowed;
            break;
        case Cause::DazSelect:  // only ever assigned when allowed, so its zero-sign components are allowed too
            ++s.dazSelect;
            break;
        case Cause::Other:
            if (nan || worst > 16) {
                ++(nan ? s.nan : s.ubig);
                if (s.firstFar < 0) {
                    s.firstFar = static_cast<long>(r);
                    s.farComp = comp;
                }
            } else if (worst <= 1) {
                ++s.u1;
            } else if (worst <= 4) {
                ++s.u4;
            } else {
                ++s.u16;
            }
            violation = true;
            break;
        }
        if (violation && s.firstViolation < 0) {
            s.firstViolation = static_cast<long>(r);
            s.violationComp = comp;
        }
    }
    return s;
}

/// ``compare`` on hand-built rows of a componentwise fmin-like function (3 components, two operands
/// each). Returns 0 when every row lands in its documented cause.
int selfTest()
{
    const float dn = std::numeric_limits<float>::denorm_min(), qnan = std::numeric_limits<float>::quiet_NaN();
    AmcEntry minLike{"selftest_min", "amc_selftest", 2u, {3, 3}, 6u, 3u, "A1", 1u, nullptr, nullptr};
    AmcEntry plain = minLike;
    plain.daz_select = 0u;
    struct Case
    {
        const char* name;
        const AmcEntry* e;
        std::vector<float> in, ref, ftz, daz, got;
        unsigned exact, ftzRows, zeroSign, dazSelect, other, nan;  // nan: how many of `other` are nan-mismatch
        long violationRow;  // -1: none
        unsigned violationComp;
    };
    const std::vector<Case> cases = {
        {"exact", &minLike, {1, 2, 3, 4, 5, 6}, {1, 2, 3}, {1, 2, 3}, {1, 2, 3}, {1, 2, 3}, 1, 0, 0, 0, 0, 0, -1, 0},
        {"ftz result", &minLike, {dn, 2, 3, 4, 5, 6}, {dn, 2, 3}, {0, 2, 3}, {0, 2, 3}, {0, 2, 3}, 0, 1, 0, 0, 0, 0, -1, 0},
        {"zero sign, allowed", &minLike, {-0.0f, 1, 2, 0, 1, 2}, {-0.0f, 1, 2}, {-0.0f, 1, 2}, {-0.0f, 1, 2},
         {0, 1, 2}, 0, 0, 1, 0, 0, 0, -1, 0},
        {"zero sign, not allowed", &plain, {-0.0f, 1, 2, 0, 1, 2}, {-0.0f, 1, 2}, {-0.0f, 1, 2}, {-0.0f, 1, 2},
         {0, 1, 2}, 0, 0, 1, 0, 0, 0, 0, 0},
        {"daz-select returns the subnormal operand", &minLike, {dn, 1, 2, -0.0f, 1, 2}, {-0.0f, 1, 2},
         {-0.0f, 1, 2}, {-0.0f, 1, 2}, {dn, 1, 2}, 0, 0, 0, 1, 0, 0, -1, 0},
        {"zero sign and daz-select in one row", &minLike, {-0.0f, dn, 1, 0, -0.0f, 1}, {-0.0f, -0.0f, 1},
         {-0.0f, -0.0f, 1}, {-0.0f, -0.0f, 1}, {0, dn, 1}, 0, 0, 0, 1, 0, 0, -1, 0},
        {"zero sign then a 1-ulp component names the ulp one", &minLike, {-0.0f, 1, 2, 0, 1, 2}, {-0.0f, 1, 2},
         {-0.0f, 1, 2}, {-0.0f, 1, 2}, {0, 1.00000012f, 2}, 0, 0, 0, 0, 1, 0, 0, 1},
        {"a value equal to an unrelated input is not daz-select", &minLike, {dn, 1, 2, 3, 4, 5}, {dn, 1, 2},
         {0, 1, 2}, {0, 1, 2}, {4, 1, 2}, 0, 0, 0, 0, 1, 0, 0, 0},
        {"matches only the zeroed-input reference", &minLike, {dn, 1, 2, 1, 1, 2}, {dn, 1, 2}, {0, 1, 2},
         {qnan, 1, 2}, {qnan, 1, 2}, 0, 1, 0, 0, 0, 0, -1, 0},
        {"daz-select shape outside fmin/fmax/fmod is a violation", &plain, {dn, 1, 2, -0.0f, 1, 2}, {-0.0f, 1, 2},
         {-0.0f, 1, 2}, {-0.0f, 1, 2}, {dn, 1, 2}, 0, 0, 0, 0, 1, 0, 0, 0},
        {"NaN against a number is nan-mismatch", &minLike, {1, 2, 3, 4, 5, 6}, {1, 2, 3}, {1, 2, 3}, {1, 2, 3},
         {qnan, 2, 3}, 0, 0, 0, 0, 1, 1, 0, 0},
    };
    int failures = 0;
    for (const Case& c : cases) {
        const Row s = compare(*c.e, 1, c.in, c.ref, c.ftz, c.daz, c.got);
        const unsigned other = s.u1 + s.u4 + s.u16 + s.ubig + s.nan;
        const bool ok = s.exact == c.exact && s.ftz == c.ftzRows && s.zeroSign == c.zeroSign &&
                        s.dazSelect == c.dazSelect && other == c.other && s.nan == c.nan &&
                        s.firstViolation == c.violationRow && (c.violationRow < 0 || s.violationComp == c.violationComp);
        std::printf("self-test: %-52s %s (exact %u ftz %u zero-sign %u daz-select %u other %u violation %ld/%u)\n",
                    c.name, ok ? "ok" : "FAIL", s.exact, s.ftz, s.zeroSign, s.dazSelect, other, s.firstViolation,
                    s.violationComp);
        failures += !ok;
    }
    return failures ? 1 : 0;
}

/// Releases main's autorelease pool on every path out of it.
struct PoolGuard
{
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    ~PoolGuard() { pool->release(); }
};

std::string readFile(const char* path)
{
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

const char* describe(NS::Error* err)
{
    return err ? err->localizedDescription()->utf8String() : "(no error object)";
}

/// One dispatch of ``e.kernel`` over every row; false (with a message) on a setup error.
bool runGpu(MTL::Device* dev, MTL::CommandQueue* queue, MTL::Library* lib, const AmcEntry& e,
            const std::vector<float>& in, std::vector<float>& out, unsigned rows, std::string& error)
{
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    bool ok = false;
    MTL::Function* fn = lib->newFunction(NS::String::string(e.kernel, NS::UTF8StringEncoding));
    if (!fn) {
        error = std::string("kernel not found in library: ") + e.kernel;
        pool->release();
        return false;
    }
    NS::Error* err = nullptr;
    MTL::ComputePipelineState* pso = dev->newComputePipelineState(fn, &err);
    if (!pso) {
        error = std::string("pipeline for ") + e.kernel + ": " + describe(err);
    } else {
        MTL::Buffer* bin = dev->newBuffer(in.data(), in.size() * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::Buffer* bout = dev->newBuffer(out.size() * sizeof(float), MTL::ResourceStorageModeShared);
        MTL::CommandBuffer* cmd = queue->commandBuffer();
        MTL::ComputeCommandEncoder* enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        enc->setBuffer(bin, 0, 0);
        enc->setBuffer(bout, 0, 1);
        const NS::UInteger tg = std::min<NS::UInteger>(pso->maxTotalThreadsPerThreadgroup(), rows);
        enc->dispatchThreads(MTL::Size(rows, 1, 1), MTL::Size(tg, 1, 1));
        enc->endEncoding();
        cmd->commit();
        cmd->waitUntilCompleted();
        if (cmd->status() != MTL::CommandBufferStatusCompleted) {
            error = std::string("dispatch of ") + e.kernel + " failed: " + describe(cmd->error());
        } else {
            std::memcpy(out.data(), bout->contents(), out.size() * sizeof(float));
            ok = true;
        }
        bin->release();
        bout->release();
        pso->release();
    }
    fn->release();
    pool->release();
    return ok;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        return selfTest();
    }
    if (argc < 2 || argc > 3) {
        std::fprintf(stderr, "usage: %s <check_kernels.metal> [check_kernels.metallib] | --self-test\n", argv[0]);
        return 2;
    }
    PoolGuard pool;
    const Corpus corpus = makeCorpus();

    // ---- stage 0: the MSL core on the host against the C core ----
    std::vector<std::vector<Pick>> picks(AMC_COUNT);
    std::vector<unsigned> rows(AMC_COUNT);
    std::vector<std::vector<float>> inputs(AMC_COUNT), refs(AMC_COUNT);
    unsigned rendererFailures = 0;
    for (unsigned f = 0; f < AMC_COUNT; ++f) {
        const AmcEntry& e = AMC_TABLE[f];
        picks[f] = picksFor(corpus, e.n_params);
        rows[f] = static_cast<unsigned>(picks[f].size());
        inputs[f] = makeInputs(e, corpus, picks[f]);
        refs[f].assign(std::size_t(rows[f]) * e.n_out, 0.0f);
        std::vector<float> host(refs[f].size());
        for (unsigned r = 0; r < rows[f]; ++r) {
            e.c_twin(inputs[f].data(), refs[f].data(), r);
            e.msl_host(inputs[f].data(), host.data(), r);
        }
        for (std::size_t q = 0; q < host.size(); ++q) {
            if (!same(refs[f][q], host[q])) {
                std::printf("renderer: %s pick %s: c=%s msl=%s\n", e.kernel + 4,
                            pickText(picks[f][q / e.n_out], e.n_params).c_str(), hex(refs[f][q]).c_str(),
                            hex(host[q]).c_str());
                ++rendererFailures;
                break;
            }
        }
    }
    if (rendererFailures) {
        std::printf("stage 0: %u of %u functions differ; GPU stages not run\n", rendererFailures, AMC_COUNT);
        return 1;
    }
    std::printf("stage 0: %u functions, exact\n", AMC_COUNT);

    // The two flush references: the C core under flush-to-zero, and the same on inputs whose
    // subnormals are zeroed first (libm calls such as powf are software, so FZ alone does not
    // zero their operands the way the GPU does).
    std::vector<std::vector<float>> ftzRefs(AMC_COUNT), dazRefs(AMC_COUNT), zeroed(inputs);
    for (std::vector<float>& in : zeroed) {  // before FZ is on: under FZ a subnormal classifies as zero
        for (float& v : in) {
            if (std::fpclassify(v) == FP_SUBNORMAL) {
                v = std::copysign(0.0f, v);
            }
        }
    }
    const char* ftzMode = withFlushToZero([&] {
        for (unsigned f = 0; f < AMC_COUNT; ++f) {
            ftzRefs[f].assign(refs[f].size(), 0.0f);
            dazRefs[f].assign(refs[f].size(), 0.0f);
            for (unsigned r = 0; r < rows[f]; ++r) {
                AMC_TABLE[f].c_twin(inputs[f].data(), ftzRefs[f].data(), r);
                AMC_TABLE[f].c_twin(zeroed[f].data(), dazRefs[f].data(), r);
            }
        }
    });
    if (!ftzMode) {
        std::fprintf(stderr, "setup: this host has no flush-to-zero mode (arm64 FPCR.FZ or x86 MXCSR); "
                             "the flush reference cannot be built\n");
        return 2;
    }

    // ---- stage 1: runtime-compiled MSL on the GPU ----
    MTL::Device* dev = MTL::CreateSystemDefaultDevice();
    if (!dev) {
        std::fprintf(stderr, "setup: no Metal device\n");
        return 2;
    }
    std::printf("device: %s\n", dev->name()->utf8String());
    MTL::CommandQueue* queue = dev->newCommandQueue();

    const std::string source = readFile(argv[1]);
    if (source.empty()) {
        std::fprintf(stderr, "setup: cannot read %s\n", argv[1]);
        return 2;
    }
    // Default options apart from the language version: an end user's runtime path. The pasted
    // prelude, not these options, must pin safe math and no contraction.
    MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
    opts->setLanguageVersion(MTL::LanguageVersion4_0);  // the offline build's -std=metal4.0
    NS::Error* err = nullptr;
    MTL::Library* runtimeLib =
        dev->newLibrary(NS::String::string(source.c_str(), NS::UTF8StringEncoding), opts, &err);
    if (!runtimeLib) {
        std::fprintf(stderr, "setup: runtime compile of %s failed: %s\n", argv[1], describe(err));
        return 2;
    }
    MTL::Library* offlineLib = nullptr;
    if (argc == 3) {
        offlineLib = dev->newLibrary(NS::URL::fileURLWithPath(NS::String::string(argv[2], NS::UTF8StringEncoding)), &err);
        if (!offlineLib) {
            std::fprintf(stderr, "setup: cannot load %s: %s\n", argv[2], describe(err));
            return 2;
        }
    }

    std::printf("\n| name | tier | rows | exact | ftz | zero-sign | daz-select | ulp≤1 | ulp≤4 | ulp≤16 | ulp>16 | "
                "nan-mismatch |\n");
    std::printf("|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    std::string gate, firstOffline, far;
    unsigned aExact = 0, aAllowed = 0, aFail = 0, aCount = 0, bCount = 0, offlineDiffer = 0;
    Row aTotal, bTotal;
    for (unsigned f = 0; f < AMC_COUNT; ++f) {
        const AmcEntry& e = AMC_TABLE[f];
        std::vector<float> got(refs[f].size());
        std::string error;
        if (!runGpu(dev, queue, runtimeLib, e, inputs[f], got, rows[f], error)) {
            std::fprintf(stderr, "setup: %s\n", error.c_str());
            return 2;
        }
        const Row s = compare(e, rows[f], inputs[f], refs[f], ftzRefs[f], dazRefs[f], got);
        std::printf("| %s | %s | %u | %u | %u | %u | %u | %u | %u | %u | %u | %u |\n", e.name, e.tier, s.rows,
                    s.exact, s.ftz, s.zeroSign, s.dazSelect, s.u1, s.u4, s.u16, s.ubig, s.nan);
        if (e.tier[0] == 'A') {
            ++aCount;
            aTotal.add(s);
            if (s.firstViolation >= 0) {
                ++aFail;
                if (gate.empty()) {
                    gate = "Tier A " + rowText(e, picks[f], inputs[f], refs[f], ftzRefs[f], dazRefs[f], got,
                                               std::size_t(s.firstViolation), s.violationComp);
                }
            } else if (s.exact == s.rows) {
                ++aExact;
            } else {
                ++aAllowed;
            }
        } else {
            ++bCount;
            bTotal.add(s);
            if (s.firstZeroSign >= 0) {
                far += "  " + rowText(e, picks[f], inputs[f], refs[f], ftzRefs[f], dazRefs[f], got, std::size_t(s.firstZeroSign),
                                      s.zeroSignComp) + " (" + std::to_string(s.zeroSign) + " zero-sign)\n";
            }
            if (s.firstFar >= 0) {
                far += "  " + rowText(e, picks[f], inputs[f], refs[f], ftzRefs[f], dazRefs[f], got, std::size_t(s.firstFar), s.farComp) +
                       " (" + std::to_string(s.ubig) + " ulp>16, " + std::to_string(s.nan) + " nan-mismatch)\n";
            }
        }

        // ---- stage 2: the offline build gives the runtime build's bits ----
        if (offlineLib) {
            std::vector<float> off(got.size());
            if (!runGpu(dev, queue, offlineLib, e, inputs[f], off, rows[f], error)) {
                std::fprintf(stderr, "setup: %s\n", error.c_str());
                return 2;
            }
            for (std::size_t q = 0; q < off.size(); ++q) {
                if (!same(got[q], off[q])) {
                    ++offlineDiffer;
                    if (firstOffline.empty()) {
                        firstOffline = std::string(e.name) + " pick " + pickText(picks[f][q / e.n_out], e.n_params) +
                                       ": runtime=" + hex(got[q]) + " offline=" + hex(off[q]);
                    }
                    if (gate.empty()) {
                        gate = "runtime vs offline " + firstOffline;
                    }
                    break;
                }
            }
        }
    }

    auto totals = [](const char* label, unsigned n, const Row& t) {
        std::printf("%s: %u functions, %u rows: exact %u, ftz %u, zero-sign %u, daz-select %u, ulp≤1 %u, ulp≤4 %u, "
                    "ulp≤16 %u, ulp>16 %u, nan-mismatch %u\n",
                    label, n, t.rows, t.exact, t.ftz, t.zeroSign, t.dazSelect, t.u1, t.u4, t.u16, t.ubig, t.nan);
    };
    std::printf("\n");
    totals("Tier A", aCount, aTotal);
    std::printf("Tier A: %u exact on every row, %u differ only as the contract allows, %u violate it "
                "(ftz = the C core under %s, inputs as given or subnormals zeroed)\n",
                aExact, aAllowed, aFail, ftzMode);
    totals("Tier B", bCount, bTotal);
    if (!far.empty()) {
        std::printf("Tier B rows of a sign-of-zero, over-16-ulp or NaN-on-one-side difference, first per function:\n%s",
                    far.c_str());
    }
    if (offlineLib) {
        // named on its own line: a Tier A violation may already hold the gate message
        std::printf("runtime vs offline: %s\n",
                    offlineDiffer ? (std::to_string(offlineDiffer) + " functions differ -- first: " + firstOffline).c_str()
                                  : "identical");
    } else {
        std::printf("runtime vs offline: offline route off\n");
    }
    std::printf("gate: %s\n", gate.empty() ? "PASS" : ("FAIL -- " + gate).c_str());
    return gate.empty() ? 0 : 1;
}
