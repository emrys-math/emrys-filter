// The NUCLEO-F767ZI (nucleo_f767zi.ld): the STM32F767ZI's core at its rated 216 MHz, from the
// internal 16 MHz oscillator through the PLL, with the voltage regulator in over-drive, the 7 flash
// wait states the reference manual, RM0410, gives at 216 MHz and 3.3 V, and the core's
// instruction and data caches on, as ST's own examples set them. The code runs from flash over the
// AXI bus, so the instruction cache, not the flash's ART accelerator on the ITCM bus, is what hides
// the wait states; the data and the stack are in DTCM, which is not cached. The internal oscillator
// is used so that the setup is the same whatever clock the board's ST-LINK supplies.

#include "board.h"

namespace
{

// RM0410's register addresses and bits.
constexpr std::uintptr_t RccCr = 0x4002'3800;
constexpr std::uintptr_t RccPllCfgr = 0x4002'3804;
constexpr std::uintptr_t RccCfgr = 0x4002'3808;
constexpr std::uintptr_t RccApb1Enr = 0x4002'3840;
constexpr std::uintptr_t PwrCr1 = 0x4000'7000;
constexpr std::uintptr_t PwrCsr1 = 0x4000'7004;
constexpr std::uintptr_t FlashAcr = 0x4002'3C00;

constexpr std::uint32_t PllOn = 1u << 24;
constexpr std::uint32_t PllReady = 1u << 25;
constexpr std::uint32_t PwrEnable = 1u << 28;
constexpr std::uint32_t VoltageScale1 = 3u << 14;
constexpr std::uint32_t OverDrive = 1u << 16;
constexpr std::uint32_t OverDriveSwitch = 1u << 17;
constexpr std::uint32_t FlashLatency = 7;

// The PLL: 16 MHz / M 8 = 2 MHz in, x N 216 = 432 MHz, / P 2 = 216 MHz. Q and R feed clocks no
// program uses and are left in their allowed ranges.
constexpr std::uint32_t PllM = 8;
constexpr std::uint32_t PllN = 216;
constexpr std::uint32_t PllP = 0;  // divide by 2
constexpr std::uint32_t PllQ = 9;
constexpr std::uint32_t PllR = 2;

// AHB at the core clock, APB1 at a quarter (54 MHz, its limit), APB2 at half (108 MHz, its limit).
constexpr std::uint32_t Apb1Div4 = 5u << 10;
constexpr std::uint32_t Apb2Div2 = 4u << 13;
constexpr std::uint32_t SwitchMask = 3u;
constexpr std::uint32_t SwitchPll = 2u;
constexpr std::uint32_t SwitchStatusPll = 2u << 2;

// The Cortex-M7's cache maintenance registers (Armv7-M Architecture Reference Manual, B3.2).
constexpr std::uintptr_t ScbCcr = 0xE000'ED14;
constexpr std::uintptr_t ScbCcsidr = 0xE000'ED80;
constexpr std::uintptr_t ScbCsselr = 0xE000'ED84;
constexpr std::uintptr_t ScbIciallu = 0xE000'EF50;
constexpr std::uintptr_t ScbDcisw = 0xE000'EF60;
constexpr std::uint32_t DataCacheEnable = 1u << 16;
constexpr std::uint32_t InstructionCacheEnable = 1u << 17;

/// Waits for every memory access and instruction before it.
void
barrier()
{
    asm volatile("dsb\n\tisb" ::: "memory");
}

/// Invalidates and enables the instruction cache, then the data cache, set by set and way, as
/// CMSIS's SCB_EnableICache() and SCB_EnableDCache() do for the Cortex-M7's 4-way caches of
/// 32-byte lines.
void
enableCaches()
{
    using Board::reg;
    barrier();
    reg(ScbIciallu) = 0;
    barrier();
    reg(ScbCcr) = reg(ScbCcr) | InstructionCacheEnable;
    barrier();
    reg(ScbCsselr) = 0;  // the level 1 data cache
    barrier();
    std::uint32_t const geometry = reg(ScbCcsidr);
    std::uint32_t const sets = ((geometry >> 13) & 0x7FFFu) + 1;
    std::uint32_t const ways = ((geometry >> 3) & 0x3FFu) + 1;
    for (std::uint32_t set = 0; set < sets; ++set)
    {
        for (std::uint32_t way = 0; way < ways; ++way)
        {
            reg(ScbDcisw) = ((set << 5) & 0x3FE0u) | (way << 30);
        }
    }
    barrier();
    reg(ScbCcr) = reg(ScbCcr) | DataCacheEnable;
    barrier();
}

}  // namespace

void
Board::setup()
{
    using Board::reg;
    reg(RccApb1Enr) = reg(RccApb1Enr) | PwrEnable;
    [[maybe_unused]] std::uint32_t const enabled = reg(RccApb1Enr);  // waits for the enable to take effect
    reg(PwrCr1) = reg(PwrCr1) | VoltageScale1;
    reg(RccPllCfgr) = PllM | (PllN << 6) | (PllP << 16) | (PllQ << 24) | (PllR << 28);  // source HSI
    reg(RccCr) = reg(RccCr) | PllOn;
    waitFor(RccCr, PllReady, PllReady);
    reg(PwrCr1) = reg(PwrCr1) | OverDrive;
    waitFor(PwrCsr1, OverDrive, OverDrive);
    reg(PwrCr1) = reg(PwrCr1) | OverDriveSwitch;
    waitFor(PwrCsr1, OverDriveSwitch, OverDriveSwitch);
    reg(FlashAcr) = FlashLatency;
    waitFor(FlashAcr, 0xFu, FlashLatency);
    reg(RccCfgr) = Apb1Div4 | Apb2Div2;
    reg(RccCfgr) = (reg(RccCfgr) & ~SwitchMask) | SwitchPll;
    waitFor(RccCfgr, 3u << 2, SwitchStatusPll);
    enableCaches();
}

char const *
Board::description()
{
    return "NUCLEO-F767ZI, Cortex-M7 at 216 MHz, 7 flash wait states, L1 instruction and data caches on, data in DTCM";
}

std::uint32_t
Board::coreClock()
{
    return 216'000'000;
}
