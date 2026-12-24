# The Cortex-M build [embedded-builds]: the ranging benchmark's float tests for the Cortex-M4F and
# the Cortex-M7, with no heap, no exceptions, and no RTTI, run under QEMU or on a board, the code
# size and stack use of the ranging EKF at each of its three sizes by each implementation,
# EmrysFilter, hand-coded Eigen (the EKF written with Eigen's LLT), and TinyEKF, and of the ranging
# EKF in U-D form by EmrysFilter and KFCore, beside the simulator they share, and on a board the
# cycles of a step of each (claim 6). A project of its own, built with the Arm GNU toolchain
# (arm-none-eabi.cmake):
#
#   cmake -S benchmarks/cortex_m -B build/cortex-m -G Ninja
#   cmake --build build/cortex-m
#   ctest --test-dir build/cortex-m --output-on-failure
#   cmake --build build/cortex-m --target footprint
#
# EMRYS_CORTEX_M_TARGET picks where the programs run: mps2, QEMU's MPS2 machines (the default, and
# CI's), or nucleo, a NUCLEO-F446RE for the M4F and a NUCLEO-F767ZI for the M7, each flashed and
# run through its ST-LINK by OpenOCD, which serves the programs' semihosting. With two boards on
# one computer, EMRYS_CORTEX_M_M4_SERIAL and EMRYS_CORTEX_M_M7_SERIAL name each one's ST-LINK by its
# serial number, which `openocd -f interface/stlink.cfg -c init` prints. Each filter's cycles are
# a program of its own, the test cortex_m.cycles.<filter>.<core>, and the cycles target runs them
# and prints a table per board:
#
#   cmake -S benchmarks/cortex_m -B build/cortex-m-nucleo -G Ninja -DEMRYS_CORTEX_M_TARGET=nucleo
#     -DEMRYS_CORTEX_M_M4_SERIAL=... -DEMRYS_CORTEX_M_M7_SERIAL=...
#   cmake --build build/cortex-m-nucleo
#   ctest --test-dir build/cortex-m-nucleo --output-on-failure
#   cmake --build build/cortex-m-nucleo --target cycles
cmake_minimum_required(VERSION 3.28)

if(NOT CMAKE_TOOLCHAIN_FILE)
  set(CMAKE_TOOLCHAIN_FILE ${CMAKE_CURRENT_SOURCE_DIR}/arm-none-eabi.cmake)
endif()

project(EmrysFilterCortexM LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE MinSizeRel)
endif()

set(EMRYS_FILTER_BUILD_TESTS OFF)
set(EMRYS_FILTER_INSTALL OFF)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. EmrysFilter EXCLUDE_FROM_ALL)

set(EMRYS_CORTEX_M_TARGET mps2 CACHE STRING "Where the programs run: mps2 (QEMU) or nucleo (the boards)")
set_property(CACHE EMRYS_CORTEX_M_TARGET PROPERTY STRINGS mps2 nucleo)
set(EMRYS_CORTEX_M_M4_SERIAL "" CACHE STRING "The serial number of the NUCLEO-F446RE's ST-LINK")
set(EMRYS_CORTEX_M_M7_SERIAL "" CACHE STRING "The serial number of the NUCLEO-F767ZI's ST-LINK")
if(EMRYS_CORTEX_M_TARGET STREQUAL "mps2")
  find_program(EMRYS_RUNNER qemu-system-arm)
elseif(EMRYS_CORTEX_M_TARGET STREQUAL "nucleo")
  find_program(EMRYS_RUNNER openocd)
else()
  message(FATAL_ERROR "EMRYS_CORTEX_M_TARGET is mps2 or nucleo, not ${EMRYS_CORTEX_M_TARGET}")
endif()
find_program(EMRYS_ARM_SIZE arm-none-eabi-size REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Each core: its compiler flags, the QEMU machine that has it, and the board that has it, with
# OpenOCD's configuration of its chip and its ST-LINK's serial. The M4F's FPU is single precision,
# so double runs in software there; the M7's is double precision.
set(EMRYS_CORES m4 m7)
set(EMRYS_m4_FLAGS -mcpu=cortex-m4 -mfpu=fpv4-sp-d16)
set(EMRYS_m4_MACHINE mps2-an386)
set(EMRYS_m4_BOARD nucleo_f446re)
set(EMRYS_m4_OPENOCD_TARGET target/stm32f4x.cfg)
set(EMRYS_m4_SERIAL "${EMRYS_CORTEX_M_M4_SERIAL}")
set(EMRYS_m4_TCL_PORT 6661)
set(EMRYS_m7_FLAGS -mcpu=cortex-m7 -mfpu=fpv5-d16)
set(EMRYS_m7_MACHINE mps2-an500)
set(EMRYS_m7_BOARD nucleo_f767zi)
set(EMRYS_m7_OPENOCD_TARGET target/stm32f7x.cfg)
set(EMRYS_m7_SERIAL "${EMRYS_CORTEX_M_M7_SERIAL}")
set(EMRYS_m7_TCL_PORT 6662)

# TinyEKF, the EKF a user on a microcontroller would otherwise pick, fetched at the commit the
# desktop benchmarks fetch (benchmarks/CMakeLists.txt). Its one header comes in as a system include,
# since it is C that warns as C++ under these warnings; nothing of it is built.
include(FetchContent)
FetchContent_Declare(tinyekf
  URL https://github.com/simondlevy/TinyEKF/archive/ba0d2a90e22f2f4e4120a91cb05ca2ca6a8e8da3.tar.gz
  URL_HASH SHA256=78ed05682c5863b452741cfe07c10eee7896c4def8d43d5c07128a1407f1e6ed
)
FetchContent_MakeAvailable(tinyekf)

# KFCore, the U-D filter a user on a microcontroller would otherwise pick, fetched at the commit the
# desktop benchmarks fetch. Its U-D filter and the two files it calls are compiled as C into the
# KFCore programs, without warnings, since they are not this project's code. KALMAN_MAX_STATE_SIZE
# sizes its scratch arrays, which are on the stack; six is the largest state of the ranging cases.
FetchContent_Declare(kfcore
  URL https://github.com/jnz/KFCore/archive/e57d02843fc994893f38ad851175cbe4af99fa1f.tar.gz
  URL_HASH SHA256=8c01bc55705d505e335cacd4190cdb98b4e846f355e25417659454bf29bef10c
)
FetchContent_MakeAvailable(kfcore)
set(EMRYS_KFCORE_SOURCES
  ${kfcore_SOURCE_DIR}/c/kalman_udu.c
  ${kfcore_SOURCE_DIR}/c/linalg.c
  ${kfcore_SOURCE_DIR}/c/miniblas.c
)
set_source_files_properties(${EMRYS_KFCORE_SOURCES} PROPERTIES
  COMPILE_OPTIONS -w
  COMPILE_DEFINITIONS KALMAN_MAX_STATE_SIZE=6
)

# The KFCore sources and header for the program target.
function(emrys_cortex_m_kfcore target)
  target_sources(${target} PRIVATE ${EMRYS_KFCORE_SOURCES})
  target_include_directories(${target} SYSTEM PRIVATE ${kfcore_SOURCE_DIR}/c)
endfunction()

enable_testing()

# The program target for the core core from the sources that follow, with no heap, exceptions, or
# RTTI, linked for EMRYS_CORTEX_M_TARGET, and its test there, named test, when QEMU or OpenOCD is
# found. A board's tests take a lock on it, so that ctest runs one program on it at a time.
function(emrys_cortex_m_program target core test)
  set(flags ${EMRYS_${core}_FLAGS} -mthumb -mfloat-abi=hard)
  if(EMRYS_CORTEX_M_TARGET STREQUAL "nucleo")
    set(board ${EMRYS_${core}_BOARD})
  else()
    set(board mps2)
  endif()
  add_executable(${target} ${ARGN} board_${board}.cpp)
  set_target_properties(${target} PROPERTIES SUFFIX .elf)
  target_link_libraries(${target} PRIVATE EmrysFilter::EmrysFilter)
  # Eigen puts small scratch buffers on the stack with alloca where it knows the platform has it,
  # and otherwise on the heap; newlib declares alloca only outside strict ISO mode, so without this
  # a solve on a block whose size is known only at run time allocates. docs/install.md tells embedded
  # users the same.
  target_compile_definitions(${target} PRIVATE EIGEN_ALLOCA=__builtin_alloca)
  target_compile_options(${target} PRIVATE
    ${flags} $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions -fno-rtti> -ffunction-sections -fdata-sections
    -fstack-usage -Wall -Wextra -Wpedantic -Werror -Wno-psabi
  )
  # No startup files: startup.cpp is the startup, and its _sbrk fails any program that allocates.
  # The target's memory map includes sections.ld, found in this directory by -L.
  target_link_options(${target} PRIVATE
    ${flags} -nostartfiles --specs=nano.specs -L ${CMAKE_CURRENT_SOURCE_DIR}
    -T ${CMAKE_CURRENT_SOURCE_DIR}/${board}.ld
    -Wl,--gc-sections -Wl,-Map=$<TARGET_FILE_DIR:${target}>/${target}.map
  )
  set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/${board}.ld ${CMAKE_CURRENT_SOURCE_DIR}/sections.ld)
  if(NOT EMRYS_RUNNER)
    return()
  endif()
  if(board STREQUAL "mps2")
    add_test(NAME ${test}
      COMMAND ${EMRYS_RUNNER} -machine ${EMRYS_${core}_MACHINE} -nographic -monitor none -serial none
        -semihosting-config enable=on,target=native -kernel $<TARGET_FILE:${target}>
    )
  else()
    # OpenOCD writes the program to flash, enables semihosting, and resets the chip to run it, and
    # exits with the status the program's SYS_EXIT reports. Each board's OpenOCD opens one port of
    # its own, so that two boards' tests can run at once: with none, OpenOCD's wait for a connection
    # fails on Windows.
    set(serial)
    if(EMRYS_${core}_SERIAL)
      set(serial -c "adapter serial ${EMRYS_${core}_SERIAL}")
    endif()
    add_test(NAME ${test}
      COMMAND ${EMRYS_RUNNER} -d1 -f interface/stlink.cfg ${serial} -f ${EMRYS_${core}_OPENOCD_TARGET}
        -c "gdb_port disabled" -c "telnet_port disabled" -c "tcl_port ${EMRYS_${core}_TCL_PORT}" -c init -c "reset halt"
        -c "flash write_image erase $<TARGET_FILE:${target}>" -c "verify_image $<TARGET_FILE:${target}>"
        -c "arm semihosting enable" -c "reset run"
    )
    set_tests_properties(${test} PROPERTIES RESOURCE_LOCK ${board})
  endif()
  set_tests_properties(${test} PROPERTIES TIMEOUT 900)
endfunction()

# The footprint programs, by the values of FOOTPRINT_FILTER and FOOTPRINT_SIZE that footprint.cpp
# reads: each implementation, and the simulator alone, at each of the three sizes of
# ../ranging/scenario.h.
set(EMRYS_FOOTPRINT_PROGRAMS simulator emrysfilter eigen tinyekf emrysfilter_ud kfcore)
set(EMRYS_FOOTPRINT_SIZES small middle large)

set(footprint_arguments)
set(footprint_targets)
set(cycles_targets)
foreach(core IN LISTS EMRYS_CORES)
  emrys_cortex_m_program(ranging_${core} ${core} cortex_m.ranging.${core} ranging.cpp startup.cpp)
  foreach(size_index RANGE 2)
    list(GET EMRYS_FOOTPRINT_SIZES ${size_index} size)
    foreach(index RANGE 5)
      list(GET EMRYS_FOOTPRINT_PROGRAMS ${index} name)
      set(target footprint_${name}_${size}_${core})
      emrys_cortex_m_program(${target} ${core} cortex_m.footprint.${name}.${size}.${core} footprint.cpp startup.cpp)
      target_compile_definitions(${target} PRIVATE FOOTPRINT_FILTER=${index} FOOTPRINT_SIZE=${size_index})
      if(name STREQUAL "tinyekf")
        target_include_directories(${target} SYSTEM PRIVATE "${tinyekf_SOURCE_DIR}/src")
      elseif(name STREQUAL "kfcore")
        emrys_cortex_m_kfcore(${target})
      endif()
      list(APPEND footprint_arguments
        ${core} ${size} ${name} $<TARGET_FILE:${target}> ${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/${target}.dir)
      list(APPEND footprint_targets ${target})
    endforeach()
  endforeach()
  # The cycles of a step, on a board only, since QEMU does not model the cycle counter: a program
  # per filter, by the value of CYCLES_FILTER that cycles.cpp reads, numbered as the footprint's.
  if(EMRYS_CORTEX_M_TARGET STREQUAL "nucleo")
    foreach(index RANGE 1 5)
      list(GET EMRYS_FOOTPRINT_PROGRAMS ${index} name)
      set(target cycles_${name}_${core})
      emrys_cortex_m_program(${target} ${core} cortex_m.cycles.${name}.${core} cycles.cpp startup.cpp)
      target_compile_definitions(${target} PRIVATE CYCLES_FILTER=${index})
      if(name STREQUAL "tinyekf")
        target_include_directories(${target} SYSTEM PRIVATE "${tinyekf_SOURCE_DIR}/src")
      elseif(name STREQUAL "kfcore")
        emrys_cortex_m_kfcore(${target})
      endif()
      list(APPEND cycles_targets ${target})
    endforeach()
  endif()
endforeach()

# The cycles of a step per board, as Markdown tables with EmrysFilter's median over each other
# implementation's: runs the cycles tests one at a time and merges their rows.
if(EMRYS_CORTEX_M_TARGET STREQUAL "nucleo" AND EMRYS_RUNNER)
  add_custom_target(cycles
    COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/cycles.py ${CMAKE_CTEST_COMMAND}
      ${CMAKE_CURRENT_BINARY_DIR} ${EMRYS_CORES}
    DEPENDS ${cycles_targets}
    USES_TERMINAL
    VERBATIM
  )
endif()

# Code size and stack use per core and program, as Markdown tables.
add_custom_target(footprint
  COMMAND Python3::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/footprint.py ${EMRYS_ARM_SIZE} ${footprint_arguments}
  DEPENDS ${footprint_targets}
  VERBATIM
)
