/* The NUCLEO-F767ZI's STM32F767ZI (Cortex-M7): code in its 2 MiB of flash on the AXI bus, through
 * the core's instruction cache, and data and the stack in its 128 KiB of DTCM, which the core
 * reads with no wait state and which no cache sits in front of. */

MEMORY
{
    FLASH (rx) : ORIGIN = 0x08000000, LENGTH = 2048K
    DTCM (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}

REGION_ALIAS("CODE", FLASH);
REGION_ALIAS("DATA", DTCM);

INCLUDE sections.ld
