#pragma once

// The core's cycle counter, the DWT unit's CYCCNT (Armv7-M Architecture Reference Manual, C1.8),
// which counts every cycle of the core clock. It is 32 bits wide, so it wraps after 23 s at
// 180 MHz, far longer than any step timed here. QEMU does not model it, so only a board counts.

#include "board.h"

#include <cstdint>

namespace CycleCounter
{

/// Turns the counter on: trace enabled in DEMCR, the DWT unlocked where its lock register is
/// implemented (the Cortex-M7's), and CYCCNT enabled.
inline void
enable()
{
    using Board::reg;
    reg(0xE000'EDFC) = reg(0xE000'EDFC) | (1u << 24);  // DEMCR.TRCENA
    reg(0xE000'1FB0) = 0xC5AC'CE55;                    // DWT_LAR
    reg(0xE000'1004) = 0;                              // DWT_CYCCNT
    reg(0xE000'1000) = reg(0xE000'1000) | 1u;          // DWT_CTRL.CYCCNTENA
}

/// Gives \a object's address to code the compiler cannot see, as Google Benchmark's DoNotOptimize()
/// does, so that it keeps the object in memory, where now()'s barrier orders its every access,
/// rather than in registers, from which a computation on it could move across the barrier.
template <typename T>
inline void
escape(T const & object)
{
    asm volatile("" : : "r"(&object) : "memory");
}

/// The count now. The compiler moves no access to memory that has escaped across the read, so
/// the code between two reads that works on such memory is the code they time.
[[nodiscard]] inline std::uint32_t
now()
{
    asm volatile("" ::: "memory");
    std::uint32_t const count = Board::reg(0xE000'1004);
    asm volatile("" ::: "memory");
    return count;
}

}  // namespace CycleCounter
