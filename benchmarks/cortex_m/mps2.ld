/* QEMU's MPS2 machines, mps2-an386 (Cortex-M4) and mps2-an500 (Cortex-M7): every program runs
 * from the boards' 4 MB of SSRAM at address 0, where QEMU loads the image and starts from the
 * vector table at its base. The stack is the top of the memory. */

MEMORY
{
    RAM (rwx) : ORIGIN = 0x00000000, LENGTH = 4M
}

REGION_ALIAS("CODE", RAM);
REGION_ALIAS("DATA", RAM);

INCLUDE sections.ld
