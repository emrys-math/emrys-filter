/* The sections of every program here, included by the memory map of each target (mps2.ld,
 * nucleo_f446re.ld, nucleo_f767zi.ld), which names two regions: CODE, which holds the vector table,
 * the code, the constants, and the initial values of .data, and DATA, which holds .data, .bss, and
 * the stack. On QEMU's machines both are the same RAM; on a board CODE is flash. The startup code
 * copies .data from its load address in CODE to DATA when the two differ. */

ENTRY(resetHandler)

SECTIONS
{
    .vectors : { KEEP(*(.vectors)) } > CODE

    .text :
    {
        *(.text*)
        *(.rodata*)
        . = ALIGN(4);
    } > CODE

    .ARM.exidx : { *(.ARM.exidx*) } > CODE

    .init_array :
    {
        __init_array_start = .;
        KEEP(*(SORT(.init_array.*)))
        KEEP(*(.init_array))
        __init_array_end = .;
    } > CODE

    .data :
    {
        . = ALIGN(4);
        __data_start = .;
        *(.data*)
        . = ALIGN(4);
        __data_end = .;
    } > DATA AT > CODE
    __data_load = LOADADDR(.data);

    .bss (NOLOAD) :
    {
        __bss_start = .;
        *(.bss*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    } > DATA

    __stack_top = ORIGIN(DATA) + LENGTH(DATA);
}
