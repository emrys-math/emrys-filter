// QEMU's MPS2 machines (mps2.ld), whose clocks, wait states, and caches QEMU does not model: there
// is nothing to set up, and no cycle counter to read.

#include "board.h"

void
Board::setup()
{}

char const *
Board::description()
{
    return "QEMU MPS2";
}

std::uint32_t
Board::coreClock()
{
    return 0;  // no clock is modeled
}
