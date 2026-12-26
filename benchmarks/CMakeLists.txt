# Benchmarks: each problem implemented with EmrysFilter and in plain Eigen.
#
# The agreement, consistency, and allocation tests that must pass before any timing counts build
# and run with the unit tests, so the two implementations can't drift apart. They are built with
# EIGEN_RUNTIME_NO_MALLOC, which the allocation test needs in every translation unit.
#
# The runners build with EMRYS_FILTER_BUILD_BENCHMARKS, and the benchmark target runs them; the
# *-bench presets configure a release build that does both.

# mherb/kalman, the other C++ library that runs the ranging problem, a third implementation of it
# (docs/design/benchmarks.md, claim 9). It is fetched at its last commit, for the benchmarks alone,
# and never becomes a dependency of the library. Its own CMakeLists.txt builds its tests and
# examples, so only its headers are used: SOURCE_SUBDIR names a directory without one, and the
# headers come in as system includes, since one of them warns under Clang.
option(EMRYS_FILTER_BENCHMARK_MHERB "Build the ranging benchmark against mherb/kalman, which is fetched" ON)
if(EMRYS_FILTER_BENCHMARK_MHERB)
  FetchContent_Declare(mherb_kalman
    URL https://github.com/mherb/kalman/archive/9f40c2f7bedb08e964297a00a2b9360036590896.tar.gz
    URL_HASH SHA256=6fe66ac2128ce73ffd98457827b63af33efbd6690a90ff23ba51035d4c2d6603
    SOURCE_SUBDIR headers-only
  )
  FetchContent_MakeAvailable(mherb_kalman)
  add_library(emrys_filter_mherb_kalman INTERFACE)
  target_include_directories(emrys_filter_mherb_kalman SYSTEM INTERFACE "${mherb_kalman_SOURCE_DIR}/include")
  target_link_libraries(emrys_filter_mherb_kalman INTERFACE Eigen3::Eigen)
  # In a Release build GCC 14 and 15 flag the packet loads of its square-root UKF in float with
  # -Warray-bounds, a load of four floats at an offset into a 16-byte allocation, which the size
  # checks at run time keep inside it; the system includes don't cover a warning on inlined code.
  target_compile_options(emrys_filter_mherb_kalman INTERFACE $<$<CXX_COMPILER_ID:GNU>:-Wno-array-bounds>)
endif()

# TinyEKF, a C EKF for microcontrollers, another implementation of the ranging EKF (claims 6 and 9).
# It is fetched at its last commit, for the benchmarks alone, like mherb/kalman. It is one header,
# src/tinyekf.h, which comes in as a system include, since it is C that warns as C++ under these
# warnings; the repository has no CMakeLists.txt, so nothing of it is built.
option(EMRYS_FILTER_BENCHMARK_TINYEKF "Build the ranging benchmark against TinyEKF, which is fetched" ON)
if(EMRYS_FILTER_BENCHMARK_TINYEKF)
  FetchContent_Declare(tinyekf
    URL https://github.com/simondlevy/TinyEKF/archive/ba0d2a90e22f2f4e4120a91cb05ca2ca6a8e8da3.tar.gz
    URL_HASH SHA256=78ed05682c5863b452741cfe07c10eee7896c4def8d43d5c07128a1407f1e6ed
  )
  FetchContent_MakeAvailable(tinyekf)
  add_library(emrys_filter_tinyekf INTERFACE)
  target_include_directories(emrys_filter_tinyekf SYSTEM INTERFACE "${tinyekf_SOURCE_DIR}/src")
endif()

# KFCore, a C Kalman filter library for microcontrollers, whose U-D filter is another
# implementation of the ranging EKF in U-D form (claims 6 and 9). It is fetched at its
# last commit, for the benchmarks alone, like mherb/kalman; the repository has no CMakeLists.txt,
# so its U-D filter and the two files it calls are built here as C, without the library's warnings,
# and its header comes in as a system include. KALMAN_MAX_STATE_SIZE sizes its scratch arrays,
# which are on the stack; six is the largest state of the ranging cases.
option(EMRYS_FILTER_BENCHMARK_KFCORE "Build the ranging benchmark against KFCore, which is fetched" ON)
if(EMRYS_FILTER_BENCHMARK_KFCORE)
  enable_language(C)
  FetchContent_Declare(kfcore
    URL https://github.com/jnz/KFCore/archive/e57d02843fc994893f38ad851175cbe4af99fa1f.tar.gz
    URL_HASH SHA256=8c01bc55705d505e335cacd4190cdb98b4e846f355e25417659454bf29bef10c
  )
  FetchContent_MakeAvailable(kfcore)
  add_library(emrys_filter_kfcore STATIC
    "${kfcore_SOURCE_DIR}/c/kalman_udu.c"
    "${kfcore_SOURCE_DIR}/c/linalg.c"
    "${kfcore_SOURCE_DIR}/c/miniblas.c"
  )
  set_target_properties(emrys_filter_kfcore PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON)
  target_compile_definitions(emrys_filter_kfcore PRIVATE KALMAN_MAX_STATE_SIZE=6)
  target_include_directories(emrys_filter_kfcore SYSTEM INTERFACE "${kfcore_SOURCE_DIR}/c")
  # The C math library is a library of its own only on Unix; Windows has none, whichever compiler.
  if(UNIX)
    target_link_libraries(emrys_filter_kfcore PRIVATE m)
  endif()
endif()

# sfwa/ukf, the unscented Kalman filter over quaternion states, another implementation of the
# attitude problem's UKF (docs/design/benchmarks.md, section 2). It is fetched at a pinned commit, for
# the benchmarks alone, like mherb/kalman. Its own CMakeLists.txt fetches an Eigen of its own, so
# only its headers are used: SOURCE_SUBDIR names a directory without one, and they come in as system
# includes. Its scalar is a macro for the whole target, double here.
option(EMRYS_FILTER_BENCHMARK_SFWA "Build the attitude benchmark against sfwa/ukf, which is fetched" ON)
if(EMRYS_FILTER_BENCHMARK_SFWA)
  FetchContent_Declare(sfwa_ukf
    URL https://github.com/sfwa/ukf/archive/da20332d63ee1ab5d7e27851f98e2a529f561602.tar.gz
    URL_HASH SHA256=6195faf037044cbf60f6e35417c7a9406dfe6fa2f20b2073b450d43428bb8fe2
    SOURCE_SUBDIR include
  )
  FetchContent_MakeAvailable(sfwa_ukf)
  add_library(emrys_filter_sfwa_ukf INTERFACE)
  target_include_directories(emrys_filter_sfwa_ukf SYSTEM INTERFACE "${sfwa_ukf_SOURCE_DIR}/include")
  target_compile_definitions(emrys_filter_sfwa_ukf INTERFACE UKF_DOUBLE_PRECISION)
  target_link_libraries(emrys_filter_sfwa_ukf INTERFACE Eigen3::Eigen)
endif()

# kalmanif, the Kalman filters on Lie groups over manif's groups, another implementation of the invariant filter's
# problem (docs/design/benchmarks.md, section 2b). Both are fetched at a pinned commit, for the benchmarks alone, like
# mherb/kalman, and only their headers are used, as system includes; manif's include tl::optional from its external/tl.
# kalmanif's assertions check each covariance at every step, which its own build turns off by KALMANIF_NO_DEBUG.
# manif reports its errors by exceptions, so a build without them, the gcc-no-exceptions preset, turns this off.
option(EMRYS_FILTER_BENCHMARK_KALMANIF "Build the invariant benchmark against kalmanif, which is fetched" ON)
if(EMRYS_FILTER_BENCHMARK_KALMANIF)
  FetchContent_Declare(manif
    URL https://github.com/artivis/manif/archive/65166b3bfd15b1020c29f3eaf6888e1009c79aea.tar.gz
    URL_HASH SHA256=c3106d309a25ef9d4d72fb83729539a8f633fda50f0d83e14c17efe50be6e1de
    SOURCE_SUBDIR include
  )
  FetchContent_Declare(kalmanif
    URL https://github.com/artivis/kalmanif/archive/9a97a822d1aaac9e95c3fcc2dfaa20a5b50645c9.tar.gz
    URL_HASH SHA256=eee14e1b879daab4788c7170f0e1f22af452ca55b149449896c02b09e7e3f5f6
    SOURCE_SUBDIR include
  )
  FetchContent_MakeAvailable(manif kalmanif)
  add_library(emrys_filter_kalmanif INTERFACE)
  target_include_directories(emrys_filter_kalmanif SYSTEM INTERFACE
    "${kalmanif_SOURCE_DIR}/include" "${manif_SOURCE_DIR}/include" "${manif_SOURCE_DIR}/external/tl")
  target_compile_definitions(emrys_filter_kalmanif INTERFACE KALMANIF_NO_DEBUG)
  target_link_libraries(emrys_filter_kalmanif INTERFACE Eigen3::Eigen)
endif()

# pf, a particle filter library on Eigen, another implementation of the bootstrap and the
# Rao-Blackwellized particle filters (docs/design/benchmarks.md, section 3). It is fetched at a pinned commit, for the benchmarks alone, like mherb/kalman,
# and only its headers are used, as system includes: its own CMakeLists.txt asks for Eigen 3.3 and links Catch2 to
# whatever uses it. Its resamplers include Boost.Math, whose archive at a release is fetched too and used without the
# rest of Boost, as BOOST_MATH_STANDALONE allows. That archive is tens of megabytes for one function that the filter
# never calls, so the option is off by default.
option(EMRYS_FILTER_BENCHMARK_PF "Build the particle benchmarks against pf, which is fetched with Boost.Math" OFF)
if(EMRYS_FILTER_BENCHMARK_PF)
  FetchContent_Declare(boost_math
    URL https://github.com/boostorg/math/archive/refs/tags/boost-1.93.0.tar.gz
    URL_HASH SHA256=b4b0e2913c3436948f51258aee23ce7783da4905460ebec34ea5b30c878e5662
    SOURCE_SUBDIR include
  )
  FetchContent_Declare(pf
    URL https://github.com/tbrown122387/pf/archive/a19f76974400ebd36e000cd91acff36618cdea88.tar.gz
    URL_HASH SHA256=13824be7a10d951b753616c9b14cbed3eba9190d277c15cc69463c051da31a93
    SOURCE_SUBDIR include
  )
  FetchContent_MakeAvailable(boost_math pf)
  add_library(emrys_filter_pf INTERFACE)
  target_include_directories(emrys_filter_pf SYSTEM INTERFACE
    "${pf_SOURCE_DIR}/include" "${boost_math_SOURCE_DIR}/include")
  target_compile_definitions(emrys_filter_pf INTERFACE BOOST_MATH_STANDALONE=1)
  target_link_libraries(emrys_filter_pf INTERFACE Eigen3::Eigen)
endif()

# OpenCV's cv::KalmanFilter, the Kalman filter of the computer-vision library, another
# implementation of the ranging EKF (claim 9). OpenCV is too large to fetch and build for a
# benchmark, and its users install it, so it is found rather than fetched: the option is off by
# default, and turning it on needs an OpenCV 4 or 5 with its core and video modules where
# find_package() looks (OpenCV_DIR). Its kalman.cpp is the same in 4.14.0 and 5.1.0.
option(EMRYS_FILTER_BENCHMARK_OPENCV "Build the ranging benchmark against OpenCV, which must be installed" OFF)
if(EMRYS_FILTER_BENCHMARK_OPENCV)
  find_package(OpenCV REQUIRED COMPONENTS core video)
  add_library(emrys_filter_opencv INTERFACE)
  target_include_directories(emrys_filter_opencv SYSTEM INTERFACE ${OpenCV_INCLUDE_DIRS})
  target_link_libraries(emrys_filter_opencv INTERFACE opencv_core opencv_video)
endif()

if(EMRYS_FILTER_BUILD_TESTS AND EMRYS_FILTER_TEST_SHARD_programs_1)
  # Included here as well as in tests/: before CMake 3.29 the module keeps the path of its discovery
  # script in a variable of the directory that includes it, and without it gtest_discover_tests()
  # below registers only a failing placeholder.
  include(GoogleTest)
  add_executable(emrys_filter_benchmark_tests
    heap_counter.cpp
    ranging/agreement_small.cpp
    ranging/agreement_middle.cpp
    ranging/agreement_large.cpp
    ranging/allocation_small.cpp
    ranging/allocation_middle.cpp
    ranging/allocation_large.cpp
    particles/agreement.cpp
    particles/allocation.cpp
    rao_blackwellized/agreement.cpp
    rao_blackwellized/allocation.cpp
    attitude/agreement.cpp
    attitude/allocation.cpp
    invariant/agreement.cpp
    invariant/allocation.cpp
  )
  target_link_libraries(emrys_filter_benchmark_tests PRIVATE
    EmrysFilter::EmrysFilter
    GTest::gtest_main
  )
  if(EMRYS_FILTER_BENCHMARK_MHERB)
    target_sources(emrys_filter_benchmark_tests PRIVATE
      ranging/mherb_agreement_small_ekf.cpp
      ranging/mherb_agreement_small_ukf.cpp
      ranging/mherb_agreement_small_sqrt_ekf.cpp
      ranging/mherb_agreement_small_sqrt_ukf.cpp
      ranging/mherb_agreement_middle_ekf.cpp
      ranging/mherb_agreement_middle_ukf.cpp
      ranging/mherb_agreement_middle_sqrt_ekf.cpp
      ranging/mherb_agreement_middle_sqrt_ukf.cpp
      ranging/mherb_agreement_large_ekf.cpp
      ranging/mherb_agreement_large_ukf.cpp
      ranging/mherb_agreement_large_sqrt_ekf.cpp
      ranging/mherb_agreement_large_sqrt_ukf.cpp
      ranging/mherb_allocation_small_ekf.cpp
      ranging/mherb_allocation_small_ukf.cpp
      ranging/mherb_allocation_small_sqrt_ekf.cpp
      ranging/mherb_allocation_small_sqrt_ukf.cpp
      ranging/mherb_allocation_middle_ekf.cpp
      ranging/mherb_allocation_middle_ukf.cpp
      ranging/mherb_allocation_middle_sqrt_ekf.cpp
      ranging/mherb_allocation_middle_sqrt_ukf.cpp
      ranging/mherb_allocation_large_ekf.cpp
      ranging/mherb_allocation_large_ukf.cpp
      ranging/mherb_allocation_large_sqrt_ekf.cpp
      ranging/mherb_allocation_large_sqrt_ukf_double.cpp
      ranging/mherb_allocation_large_sqrt_ukf_float.cpp
    )
    target_link_libraries(emrys_filter_benchmark_tests PRIVATE emrys_filter_mherb_kalman)
  endif()
  if(EMRYS_FILTER_BENCHMARK_TINYEKF)
    target_sources(emrys_filter_benchmark_tests PRIVATE
      ranging/tinyekf_agreement.cpp
      ranging/tinyekf_allocation.cpp
    )
    target_link_libraries(emrys_filter_benchmark_tests PRIVATE emrys_filter_tinyekf)
  endif()
  if(EMRYS_FILTER_BENCHMARK_KFCORE)
    target_sources(emrys_filter_benchmark_tests PRIVATE
      ranging/kfcore_agreement.cpp
      ranging/kfcore_allocation.cpp
    )
    target_link_libraries(emrys_filter_benchmark_tests PRIVATE emrys_filter_kfcore)
  endif()
  if(EMRYS_FILTER_BENCHMARK_SFWA)
    target_sources(emrys_filter_benchmark_tests PRIVATE
      attitude/sfwa_agreement.cpp
      attitude/sfwa_allocation.cpp
    )
    target_link_libraries(emrys_filter_benchmark_tests PRIVATE emrys_filter_sfwa_ukf)
  endif()
  if(EMRYS_FILTER_BENCHMARK_KALMANIF)
    target_sources(emrys_filter_benchmark_tests PRIVATE
      invariant/kalmanif_agreement.cpp
      invariant/kalmanif_allocation.cpp
    )
    target_link_libraries(emrys_filter_benchmark_tests PRIVATE emrys_filter_kalmanif)
  endif()
  if(EMRYS_FILTER_BENCHMARK_PF)
    target_sources(emrys_filter_benchmark_tests PRIVATE
      particles/pf_agreement.cpp
      particles/pf_allocation.cpp
      rao_blackwellized/pf_agreement.cpp
      rao_blackwellized/pf_allocation.cpp
    )
    target_link_libraries(emrys_filter_benchmark_tests PRIVATE emrys_filter_pf)
  endif()
  if(EMRYS_FILTER_BENCHMARK_OPENCV)
    target_sources(emrys_filter_benchmark_tests PRIVATE
      ranging/opencv_agreement.cpp
      ranging/opencv_allocation.cpp
    )
    target_link_libraries(emrys_filter_benchmark_tests PRIVATE emrys_filter_opencv)
  endif()
  target_compile_options(emrys_filter_benchmark_tests PRIVATE ${EMRYS_FILTER_WARNINGS})
  target_compile_definitions(emrys_filter_benchmark_tests PRIVATE EIGEN_RUNTIME_NO_MALLOC)
  gtest_discover_tests(emrys_filter_benchmark_tests)
endif()

if(EMRYS_FILTER_BUILD_BENCHMARKS)
  # One runner per problem, each timing its EmrysFilter implementation against its plain-Eigen one.
  foreach(problem ranging attitude invariant particles rao_blackwellized)
    add_executable(emrys_filter_${problem}_benchmark
      ${problem}/benchmark.cpp
    )
    target_link_libraries(emrys_filter_${problem}_benchmark PRIVATE EmrysFilter::EmrysFilter)
    target_compile_options(emrys_filter_${problem}_benchmark PRIVATE ${EMRYS_FILTER_WARNINGS})
  endforeach()

  set(benchmark_commands
    COMMAND emrys_filter_ranging_benchmark
    COMMAND emrys_filter_attitude_benchmark
    COMMAND emrys_filter_invariant_benchmark
    COMMAND emrys_filter_particles_benchmark
    COMMAND emrys_filter_rao_blackwellized_benchmark
  )
  # The ranging filters against mherb/kalman's, each filter kind's cases in each scalar in a
  # translation unit of their own (ranging/mherb_benchmark.h says why).
  if(EMRYS_FILTER_BENCHMARK_MHERB)
    add_executable(emrys_filter_mherb_benchmark
      ranging/mherb_benchmark.cpp
      ranging/mherb_benchmark_ekf_double.cpp
      ranging/mherb_benchmark_ekf_float.cpp
      ranging/mherb_benchmark_sqrt_ekf_double.cpp
      ranging/mherb_benchmark_sqrt_ekf_float.cpp
      ranging/mherb_benchmark_ukf_double.cpp
      ranging/mherb_benchmark_ukf_float.cpp
      ranging/mherb_benchmark_sqrt_ukf_double_2d.cpp
      ranging/mherb_benchmark_sqrt_ukf_double_3d.cpp
      ranging/mherb_benchmark_sqrt_ukf_float_2d.cpp
      ranging/mherb_benchmark_sqrt_ukf_float_3d.cpp
    )
    target_link_libraries(emrys_filter_mherb_benchmark PRIVATE EmrysFilter::EmrysFilter emrys_filter_mherb_kalman)
    target_compile_options(emrys_filter_mherb_benchmark PRIVATE ${EMRYS_FILTER_WARNINGS})
    list(APPEND benchmark_commands COMMAND emrys_filter_mherb_benchmark)
  endif()
  # The ranging EKF against TinyEKF's.
  if(EMRYS_FILTER_BENCHMARK_TINYEKF)
    add_executable(emrys_filter_tinyekf_benchmark ranging/tinyekf_benchmark.cpp)
    target_link_libraries(emrys_filter_tinyekf_benchmark PRIVATE EmrysFilter::EmrysFilter emrys_filter_tinyekf)
    target_compile_options(emrys_filter_tinyekf_benchmark PRIVATE ${EMRYS_FILTER_WARNINGS})
    list(APPEND benchmark_commands COMMAND emrys_filter_tinyekf_benchmark)
  endif()
  # The ranging U-D EKF against KFCore's, and the accuracy of each form in float.
  if(EMRYS_FILTER_BENCHMARK_KFCORE)
    add_executable(emrys_filter_kfcore_benchmark ranging/kfcore_benchmark.cpp)
    target_link_libraries(emrys_filter_kfcore_benchmark PRIVATE EmrysFilter::EmrysFilter emrys_filter_kfcore)
    target_compile_options(emrys_filter_kfcore_benchmark PRIVATE ${EMRYS_FILTER_WARNINGS})
    list(APPEND benchmark_commands COMMAND emrys_filter_kfcore_benchmark)
  endif()
  # The attitude UKF against sfwa/ukf's.
  if(EMRYS_FILTER_BENCHMARK_SFWA)
    add_executable(emrys_filter_sfwa_benchmark attitude/sfwa_benchmark.cpp)
    target_link_libraries(emrys_filter_sfwa_benchmark PRIVATE EmrysFilter::EmrysFilter emrys_filter_sfwa_ukf)
    target_compile_options(emrys_filter_sfwa_benchmark PRIVATE ${EMRYS_FILTER_WARNINGS})
    list(APPEND benchmark_commands COMMAND emrys_filter_sfwa_benchmark)
  endif()
  # The right-invariant EKF against kalmanif's.
  if(EMRYS_FILTER_BENCHMARK_KALMANIF)
    add_executable(emrys_filter_kalmanif_benchmark invariant/kalmanif_benchmark.cpp)
    target_link_libraries(emrys_filter_kalmanif_benchmark PRIVATE EmrysFilter::EmrysFilter emrys_filter_kalmanif)
    target_compile_options(emrys_filter_kalmanif_benchmark PRIVATE ${EMRYS_FILTER_WARNINGS})
    list(APPEND benchmark_commands COMMAND emrys_filter_kalmanif_benchmark)
  endif()
  # The particle filters against pf's: the Rao-Blackwellized runner times pf's filter beside the others, and the
  # bootstrap filter has a runner of its own, for pf's, whose arrays on the stack take 80 MB at a million particles.
  if(EMRYS_FILTER_BENCHMARK_PF)
    target_link_libraries(emrys_filter_rao_blackwellized_benchmark PRIVATE emrys_filter_pf)
    target_compile_definitions(emrys_filter_rao_blackwellized_benchmark PRIVATE EMRYS_BENCHMARK_PF)
    add_executable(emrys_filter_pf_benchmark particles/pf_benchmark.cpp)
    target_link_libraries(emrys_filter_pf_benchmark PRIVATE EmrysFilter::EmrysFilter emrys_filter_pf)
    target_compile_options(emrys_filter_pf_benchmark PRIVATE ${EMRYS_FILTER_WARNINGS})
    if(WIN32)
      target_link_options(emrys_filter_pf_benchmark PRIVATE LINKER:/STACK:134217728)
    endif()
    list(APPEND benchmark_commands COMMAND emrys_filter_pf_benchmark)
  endif()
  # The ranging EKF against OpenCV's.
  if(EMRYS_FILTER_BENCHMARK_OPENCV)
    add_executable(emrys_filter_opencv_benchmark ranging/opencv_benchmark.cpp)
    target_link_libraries(emrys_filter_opencv_benchmark PRIVATE EmrysFilter::EmrysFilter emrys_filter_opencv)
    target_compile_options(emrys_filter_opencv_benchmark PRIVATE ${EMRYS_FILTER_WARNINGS})
    list(APPEND benchmark_commands COMMAND emrys_filter_opencv_benchmark)
  endif()

  add_custom_target(benchmark
    ${benchmark_commands}
    USES_TERMINAL
    COMMENT "Timing each problem, EmrysFilter against plain Eigen, mherb/kalman, TinyEKF, KFCore, sfwa/ukf, kalmanif, pf, and OpenCV"
  )
endif()

if(EMRYS_FILTER_BUILD_BENCHMARKS)
  # The compile-cost table: tools/compile_cost.py times the compile commands of the translation
  # units below, which compile_cost_units.json lists. Each is an object library that nothing links,
  # so building it checks only that it compiles. They are, for each problem and linearization, the
  # EmrysFilter side and hand-coded Eigen, whose ratio is the claim; each umbrella header alone,
  # against Eigen/Dense alone; and the consumer project's main.cpp, where a new user starts.
  set(compile_cost_units)
  set(compile_cost_targets)
  function(emrys_filter_compile_cost_unit target source label reference)
    add_library(${target} OBJECT ${source})
    target_link_libraries(${target} PRIVATE EmrysFilter::EmrysFilter)
    target_compile_options(${target} PRIVATE ${EMRYS_FILTER_WARNINGS})
    target_compile_definitions(${target} PRIVATE ${ARGN})
    set(compile_cost_units ${compile_cost_units}
      "{\"target\": \"${target}\", \"label\": \"${label}\", \"reference\": \"${reference}\"}" PARENT_SCOPE)
    set(compile_cost_targets ${compile_cost_targets} ${target} PARENT_SCOPE)
  endfunction()

  foreach(problem IN ITEMS ranging attitude)
    foreach(kind IN ITEMS Analytic AutoDiff)
      string(TOLOWER "${problem}_${kind}" name)
      emrys_filter_compile_cost_unit(emrys_filter_compile_cost_${name}_eigen
        ${problem}/compile_cost.cpp "${problem}, ${kind}, hand-coded Eigen" ""
        COMPILE_COST_EMRYS=0 COMPILE_COST_KIND=${kind}
      )
      emrys_filter_compile_cost_unit(emrys_filter_compile_cost_${name}_emrys
        ${problem}/compile_cost.cpp "${problem}, ${kind}, EmrysFilter" emrys_filter_compile_cost_${name}_eigen
        COMPILE_COST_EMRYS=1 COMPILE_COST_KIND=${kind}
      )
    endforeach()
  endforeach()
  # The invariant filter has one linearization, the one its models return.
  emrys_filter_compile_cost_unit(emrys_filter_compile_cost_invariant_eigen
    invariant/compile_cost.cpp "invariant, hand-coded Eigen" "" COMPILE_COST_EMRYS=0
  )
  emrys_filter_compile_cost_unit(emrys_filter_compile_cost_invariant_emrys
    invariant/compile_cost.cpp "invariant, EmrysFilter" emrys_filter_compile_cost_invariant_eigen COMPILE_COST_EMRYS=1
  )
  # The hand-coded particle filter computes its likelihood one way, and is the reference for both
  # of EmrysFilter's.
  emrys_filter_compile_cost_unit(emrys_filter_compile_cost_particles_eigen
    particles/compile_cost.cpp "particles, hand-coded Eigen" "" COMPILE_COST_EMRYS=0
  )
  foreach(kind IN ITEMS Noise Own)
    string(TOLOWER "${kind}" name)
    emrys_filter_compile_cost_unit(emrys_filter_compile_cost_particles_${name}_emrys
      particles/compile_cost.cpp "particles, ${kind} likelihood, EmrysFilter" emrys_filter_compile_cost_particles_eigen
      COMPILE_COST_EMRYS=1 COMPILE_COST_KIND=${kind}
    )
  endforeach()

  # The Rao-Blackwellized filter, with one covariance for all particles on both sides.
  emrys_filter_compile_cost_unit(emrys_filter_compile_cost_rao_blackwellized_eigen
    rao_blackwellized/compile_cost.cpp "Rao-Blackwellized, hand-coded Eigen" "" COMPILE_COST_EMRYS=0
  )
  emrys_filter_compile_cost_unit(emrys_filter_compile_cost_rao_blackwellized_emrys
    rao_blackwellized/compile_cost.cpp "Rao-Blackwellized, EmrysFilter"
    emrys_filter_compile_cost_rao_blackwellized_eigen COMPILE_COST_EMRYS=1
  )

  set(reference)
  foreach(header IN ITEMS Eigen/Dense EmrysFilter/Core.h EmrysFilter/Spaces.h EmrysFilter/Distributions.h
                          EmrysFilter/Models.h EmrysFilter/Filters.h EmrysFilter/EmrysFilter.h)
    string(MAKE_C_IDENTIFIER "${header}" name)
    string(TOLOWER "${name}" name)
    set(source "${CMAKE_CURRENT_BINARY_DIR}/compile_cost/${name}.cpp")
    file(CONFIGURE OUTPUT "${source}" CONTENT "#include <${header}>\n")
    if(NOT header STREQUAL "Eigen/Dense")
      set(reference emrys_filter_compile_cost_eigen_dense)
    endif()
    emrys_filter_compile_cost_unit(emrys_filter_compile_cost_${name} "${source}" "#include <${header}>" "${reference}")
  endforeach()

  emrys_filter_compile_cost_unit(emrys_filter_compile_cost_consumer
    "${PROJECT_SOURCE_DIR}/examples/consumer/main.cpp" "examples/consumer/main.cpp" ""
  )

  list(JOIN compile_cost_units ",\n  " units)
  file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/compile_cost_units.json" CONTENT "[\n  ${units}\n]\n")
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    add_custom_target(compile_cost
      COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/compile_cost.py" "${CMAKE_BINARY_DIR}"
      USES_TERMINAL
      COMMENT "Timing the compile-cost units"
    )
    add_dependencies(compile_cost ${compile_cost_targets})
  endif()
endif()
