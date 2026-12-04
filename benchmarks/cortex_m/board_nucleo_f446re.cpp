// The NUCLEO-F446RE (nucleo_f446re.ld): the STM32F446RE's core at its rated 180 MHz, from the
// internal 16 MHz oscillator through the PLL, with the voltage regulator in over-drive, the 5 flash
// wait states the reference manual, RM0390, gives at 180 MHz and 3.3 V, and the flash's
// instruction cache, data cache, and prefetch on, as ST's own startup sets them. The internal
// oscillator is used because the board has no crystal fitted for the external one.

#include "board.h"

namespace
{

// RM0390's register addresses and bits.
constexpr std::uintptr_t RccCr = 0x4002'3800;
constexpr std::uintptr_t RccPllCfgr = 0x4002'3804;
constexpr std::uintptr_t RccCfgr = 0x4002'3808;
constexpr std::uintptr_t RccApb1Enr = 0x4002'3840;
constexpr std::uintptr_t PwrCr = 0x4000'7000;
constexpr std::uintptr_t PwrCsr = 0x4000'7004;
constexpr std::uintptr_t FlashAcr = 0x4002'3C00;

constexpr std::uint32_t PllOn = 1u << 24;
constexpr std::uint32_t PllReady = 1u << 25;
constexpr std::uint32_t PwrEnable = 1u << 28;
constexpr std::uint32_t VoltageScale1 = 3u << 14;
constexpr std::uint32_t OverDrive = 1u << 16;
constexpr std::uint32_t OverDriveSwitch = 1u << 17;
constexpr std::uint32_t FlashLatency = 5;
constexpr std::uint32_t FlashPrefetch = 1u << 8;
constexpr std::uint32_t FlashInstructionCache = 1u << 9;
constexpr std::uint32_t FlashDataCache = 1u << 10;

// The PLL: 16 MHz / M 8 = 2 MHz in, x N 180 = 360 MHz, / P 2 = 180 MHz. Q and R feed clocks no
// program uses and are left in their allowed ranges.
constexpr std::uint32_t PllM = 8;
constexpr std::uint32_t PllN = 180;
constexpr std::uint32_t PllP = 0;  // divide by 2
constexpr std::uint32_t PllQ = 8;
constexpr std::uint32_t PllR = 2;

// AHB at the core clock, APB1 at a quarter (45 MHz, its limit), APB2 at half (90 MHz, its limit).
constexpr std::uint32_t Apb1Div4 = 5u << 10;
constexpr std::uint32_t Apb2Div2 = 4u << 13;
constexpr std::uint32_t SwitchMask = 3u;
constexpr std::uint32_t SwitchPll = 2u;
constexpr std::uint32_t SwitchStatusPll = 2u << 2;

}  // namespace

void
Board::setup()
{
    using Board::reg;
    reg(RccApb1Enr) = reg(RccApb1Enr) | PwrEnable;
    [[maybe_unused]] std::uint32_t const enabled = reg(RccApb1Enr);  // waits for the enable to take effect
    reg(PwrCr) = reg(PwrCr) | VoltageScale1;
    reg(RccPllCfgr) = PllM | (PllN << 6) | (PllP << 16) | (PllQ << 24) | (PllR << 28);  // source HSI
    reg(RccCr) = reg(RccCr) | PllOn;
    waitFor(RccCr, PllReady, PllReady);
    reg(PwrCr) = reg(PwrCr) | OverDrive;
    waitFor(PwrCsr, OverDrive, OverDrive);
    reg(PwrCr) = reg(PwrCr) | OverDriveSwitch;
    waitFor(PwrCsr, OverDriveSwitch, OverDriveSwitch);
    reg(FlashAcr) = FlashLatency | FlashPrefetch | FlashInstructionCache | FlashDataCache;
    waitFor(FlashAcr, 0xFu, FlashLatency);
    reg(RccCfgr) = Apb1Div4 | Apb2Div2;
    reg(RccCfgr) = (reg(RccCfgr) & ~SwitchMask) | SwitchPll;
    waitFor(RccCfgr, 3u << 2, SwitchStatusPll);
}

char const *
Board::description()
{
    return "NUCLEO-F446RE, Cortex-M4F at 180 MHz, 5 flash wait states, ART cache and prefetch on";
}

std::uint32_t
Board::coreClock()
{
    return 180'000'000;
}
