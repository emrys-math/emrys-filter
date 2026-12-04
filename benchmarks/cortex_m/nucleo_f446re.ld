/* The NUCLEO-F446RE's STM32F446RE (Cortex-M4F): code in its 512 KiB of flash, from which it
 * boots, and data and the stack in its 128 KiB of SRAM. */

MEMORY
{
    FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 512K
    SRAM (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}

REGION_ALIAS("CODE", FLASH);
REGION_ALIAS("DATA", SRAM);

INCLUDE sections.ld
