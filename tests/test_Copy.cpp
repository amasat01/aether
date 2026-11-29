// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// Chunk copy tests (host / AETHER_CPP_MODE build; test_Copy.cu is the
// CUDA-build twin): the CUDA build adds a GPU-touching
// H<->CUDAHost<->D<->D round-trip that this file cannot cover (no CUDA
// backend here). "Illegal path" is exercised via a 0-byte kDLCUDA-labelled
// Chunk (see test_Chunk.cpp's
// ZeroByteChunkValidEvenForAKindThisBuildCannotAllocate) rather than a real
// CUDA allocation.

#include <cstddef>
#include <cstring>
#include <string>

#include <gtest/gtest.h>

#include <aether/chunk/Chunk.h>
#include <aether/chunk/Copy.h>
#include <aether/device/Device.h>
#include <aether/err/Error.h>

namespace aether_tests {
namespace {

class CopyTest : public ::testing::Test { };

TEST_F(CopyTest, CpuToCpuBlockingIsBitExact)
{
    aether::Device cpu(kDLCPU);
    auto src = aether::Chunk::allocate(cpu, 64);
    auto dst = aether::Chunk::allocate(cpu, 64);
    for (std::size_t i = 0; i < src.size(); ++i)
        src.data()[i] = static_cast<std::byte>((i * 37 + 11) & 0xFF);

    aether::copy(dst, src);

    EXPECT_EQ(std::memcmp(src.data(), dst.data(), src.size()), 0);
}

TEST_F(CopyTest, ZeroByteCopyIsANoOp)
{
    aether::Device cpu(kDLCPU);
    auto src = aether::Chunk::allocate(cpu, 0);
    auto dst = aether::Chunk::allocate(cpu, 0);
    EXPECT_NO_THROW(aether::copy(dst, src));
}

TEST_F(CopyTest, SizeMismatchThrows)
{
    aether::Device cpu(kDLCPU);
    auto src = aether::Chunk::allocate(cpu, 64);
    auto dst = aether::Chunk::allocate(cpu, 32);
    EXPECT_THROW(aether::copy(dst, src), aether::Error);
}

TEST_F(CopyTest, IllegalCpuCudaDirectPathThrows)
{
    // bytes==0 lets us construct a kDLCUDA-labelled Chunk without a real
    // CUDA allocation; copy()'s illegal-path check runs BEFORE the
    // zero-byte short-circuit, so this still exercises the guard.
    auto cpu = aether::Chunk::allocate(aether::Device(kDLCPU), 0);
    auto fakeCuda = aether::Chunk::allocate(aether::Device(kDLCUDA), 0);
    EXPECT_THROW(aether::copy(fakeCuda, cpu), aether::Error);
    EXPECT_THROW(aether::copy(cpu, fakeCuda), aether::Error);
}

TEST_F(CopyTest, MetalPairIsRefusedNamingMetal)
{
    // A kDLMetal record is a device record: aether has no Metal runtime, so a copy touching one is
    // refused by name, and the CUDA staging hint is not offered for it.
    static_assert(aether::Device(kDLMetal, 1).is_metal() && !aether::Device(kDLCUDA).is_metal());
    auto cpu = aether::Chunk::allocate(aether::Device(kDLCPU), 0);
    auto metal = aether::Chunk::allocate(aether::Device(kDLMetal), 0);
    try {
        aether::copy(metal, cpu);
        FAIL() << "a CPU -> Metal copy was not refused";
    } catch (const aether::Error& e) {
        const std::string what = e.what();
        EXPECT_NE(what.find("CPU[0] -> Metal[0]"), std::string::npos) << what;
        EXPECT_EQ(what.find("CUDAHost"), std::string::npos) << what;
    }
}

} // namespace
} // namespace aether_tests
