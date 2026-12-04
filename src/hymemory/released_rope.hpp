#pragma once

#include <array>
#include <cstdint>

namespace hymemory::native::detail {
// Released HYV3 nonpersistent CPU inverse-frequency buffer, before transfer.
// Derived by untouched Torch a8ec1f47 and verified against the actual model
// buffer. F32 payload SHA-256:
// fb848783e4523a7300eb0834a82ed2ca056077d5a032d4e359e2bf47f70f9b61
// Reproduction and provenance: tests/capture_rope_profile.py and
// tests/fixtures/hy_memory_rope_profile.json. Scalar powf differs by one ULP
// at index 48, which changes a captured rotary output at position 573.
inline constexpr std::array<std::uint32_t, 64> kReleasedRopeFrequencyBits{
    0x3f800000U, 0x3f46aa30U, 0x3f1a2bb4U, 0x3eef4896U, 0x3eb9b137U,
    0x3e901a83U, 0x3e5fa89cU, 0x3e2d9119U, 0x3e06b19dU, 0x3dd10dd5U,
    0x3da23badU, 0x3d7bcc04U, 0x3d436730U, 0x3d17a3b6U, 0x3ceb5adbU,
    0x3cb6a4bdU, 0x3c8dbcd6U, 0x3c5bfc8fU, 0x3c2ab795U, 0x3c047b7bU,
    0x3bcd9f29U, 0x3b9f91ccU, 0x3b77a9b1U, 0x3b4031e4U, 0x3b15265cU,
    0x3ae77da5U, 0x3ab3a513U, 0x3a8b691aU, 0x3a585fefU, 0x3a27ea0cU,
    0x3a024ea6U, 0x39ca3eebU, 0x399cf31dU, 0x397398bfU, 0x393d0a15U,
    0x3912b379U, 0x38e3b0adU, 0x38b0b203U, 0x38891f26U, 0x3854d280U,
    0x3825284aU, 0x38002af5U, 0x37c6ecdcU, 0x379a5f72U, 0x376f98e4U,
    0x3739ef89U, 0x37104ae0U, 0x36dff3acU, 0x36adcb5aU, 0x3686ded1U,
    0x365153fdU, 0x3622721fU, 0x35fc2085U, 0x35c3a8c4U, 0x3597d69bU,
    0x356ba9d9U, 0x3536e209U, 0x350dec67U, 0x34dc4663U, 0x34aaf0e0U,
    0x3484a7f2U, 0x344de42cU, 0x341fc759U, 0x33f7fcd0U,
};
}  // namespace hymemory::native::detail
