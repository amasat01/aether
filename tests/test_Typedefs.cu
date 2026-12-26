// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

// The address type of the index family (`aether::idx_t`, `dims_t`,
// `offset_t`) is the contract's `raptor_address_t`: four bytes by default,
// eight when the build defines RAPTOR_ADDRESS_BITS=64. Run at both widths
// (the 64-bit arm is tests/compile_fail/check_address_width.sh). Paired with
// test_Typedefs.cpp (identical content): host-only checks, no device code.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>

#include <aether/aether.h>
#include <aether/raise/real.h>

namespace aether_tests {

static_assert(std::is_same_v<aether::idx_t, aether::offset_t>, "idx_t must be exactly offset_t");
static_assert(std::is_same_v<aether::dims_t, aether::offset_t>, "dims_t must be exactly offset_t");
static_assert(std::is_same_v<aether::index_base_t, raptor_address_t>, "the index family is the contract's address type");

class TypedefsTest : public ::testing::Test { };

TEST_F(TypedefsTest, AddressTypeIsFourBytesByDefaultAndEightUnderRaptorAddressBits64)
{
#if RAPTOR_ADDRESS_BITS == 64
    constexpr std::size_t stated = 8;
#else
    constexpr std::size_t stated = 4;
#endif
    EXPECT_EQ(sizeof(aether::idx_t), stated);
    EXPECT_EQ(sizeof(aether::dims_t), stated);
    EXPECT_EQ(sizeof(aether::offset_t), stated);
    EXPECT_EQ(aether::index_bytes, stated);
    EXPECT_TRUE(std::is_unsigned_v<aether::idx_t>);
}

TEST_F(TypedefsTest, LargestOffsetIsTheLargestValueOfTheAddressType)
{
    // Independent reference: the all-ones value of an unsigned integer of the stated byte count.
    const std::uint64_t allOnes = aether::index_bytes == 8 ? UINT64_MAX : UINT64_C(0xFFFFFFFF);
    EXPECT_EQ(static_cast<std::uint64_t>(aether::offset_max), allOnes);
}

TEST_F(TypedefsTest, AuthorIntegersAreTheContractsThirtyTwoBitIntegers)
{
    EXPECT_TRUE((std::is_same_v<aether::Int, std::int32_t>));
    EXPECT_TRUE((std::is_same_v<aether::Int32, std::int32_t>));
}

} // namespace aether_tests
