#pragma once

// The target a program runs on: QEMU's MPS2 machines (board_mps2.cpp) or a Nucleo board
// (board_nucleo_f446re.cpp, board_nucleo_f767zi.cpp), one of which each program links. The startup
// code calls Board::setup() before the static constructors, and a program that reports cycles names
// the board and its clock, since a cycle count means nothing without the wait states and caches it
// was counted under.

#include <cstdint>

namespace Board
{

/// The 32-bit memory-mapped register at \a address.
[[nodiscard]] inline std::uint32_t volatile &
reg(std::uintptr_t address)
{
    return *reinterpret_cast<std::uint32_t volatile *>(address);
}

/// Waits until \a mask's bits of the register at \a address read as \a value.
inline void
waitFor(std::uintptr_t address, std::uint32_t mask, std::uint32_t value)
{
    while ((reg(address) & mask) != value)
    {}
}

/// Sets the clocks, the flash wait states, and the caches the programs run under. Under QEMU, which
/// models none of them, it does nothing.
void
setup();

/// The target's name, with what setup() set: its core clock, flash wait states, and caches.
[[nodiscard]] char const *
description();

/// The core clock in hertz after setup(), or zero under QEMU.
[[nodiscard]] std::uint32_t
coreClock();

}  // namespace Board
