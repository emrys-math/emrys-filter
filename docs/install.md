# Installing EmrysFilter

This page says how to get the library into a project, how to build against it on a desktop and on a microcontroller, which compilers build it, and how to install the skills for a coding agent.

## Getting it

The library needs a C++23 compiler and standard library ([Compilers](#compilers) gives the oldest that build it) and Eigen 5.0, which its CMake project fetches when no installed Eigen 5.0 is found. Install it from a checkout with

```sh
cmake -S <checkout> -B <build directory> -DEMRYS_FILTER_BUILD_TESTS=OFF
cmake --install <build directory> --prefix <prefix>
```

which installs the headers and the CMake package, and, when it fetched Eigen, Eigen's headers and package beside them. Then find it, and link the target `EmrysFilter::EmrysFilter`:

```cmake
find_package(EmrysFilter 0.3 CONFIG REQUIRED)
target_link_libraries(my_estimator PRIVATE EmrysFilter::EmrysFilter)
```

configuring with `-DCMAKE_PREFIX_PATH=<prefix>` unless the prefix is one CMake searches. Or skip the install and fetch it, which finds an installed one first:

```cmake
include(FetchContent)
FetchContent_Declare(EmrysFilter
  GIT_REPOSITORY https://github.com/emrys-math/emrys-filter.git
  GIT_TAG dev
  FIND_PACKAGE_ARGS 0.3 CONFIG)
FetchContent_MakeAvailable(EmrysFilter)
```

Until 1.0, these pages and the examples describe the branch `dev`, which the code above fetches. A build that must not change fetches a commit of `dev` by its hash in place of `dev`. A release is fetched by its tag, such as `v0.3.0`, and its own pages, at that tag, describe it. An installed copy is found first, so install from a checkout of the same commit the pages describe.

Include `<EmrysFilter/EmrysFilter.h>` for everything, or one layer's header, such as `<EmrysFilter/Filters.h>`. The layers, in the order they build on each other, are `Core` (what the rest builds on), `Spaces` (where values live), `Distributions` (probability over a space), `Models` (how states move and are observed), `Filters` (the recursions), and `Smoothers` (estimates of past states from later data). Each is a directory of `include/EmrysFilter/`, and [the reference's file list](https://emrys-math.github.io/emrys-filter/files.html) gives each header with what it holds. Everything is in the namespace `Emrys`. Without a CMake project, one file compiles against the headers alone, as the examples do:

```sh
clang++ -std=c++23 -O2 -I <checkout>/include -isystem <eigen> \
  -o estimator estimator.cpp
```

[The benchmark results](https://github.com/emrys-math/emrys-filter/blob/dev/docs/benchmarks.md) give the compile time of `EmrysFilter.h` alone and of programs the size of the examples. The library's own tests are far heavier, since each instantiates many filters; a user's program is not.

To start a new project, copy the directory `examples/consumer/` from the repository. Its `CMakeLists.txt` finds or fetches the library, builds `main.cpp` in Debug with GCC's and Clang's template errors cut to their ends, and adds the target that installs the skills below.

On a microcontroller, the library builds with `-fno-exceptions -fno-rtti`, and a filter over fixed-size spaces never touches the heap. One setting is Eigen's: Eigen puts its small scratch buffers on the stack with `alloca` only on platforms it recognizes, and on the heap elsewhere. newlib, the C library of the Arm GNU toolchain, declares `alloca` only outside strict ISO mode, so with `-std=c++23` define `EIGEN_ALLOCA=__builtin_alloca`. Otherwise a solve over a block whose size is known only at run time allocates. A temporary that could be larger than `EIGEN_STACK_ALLOCATION_LIMIT` bytes goes on the heap, as Eigen's own do, such as the factored sigma-point transform's Jacobians over a large bounded block; define the limit larger to keep such a temporary on the stack. The repository's `benchmarks/cortex_m/` builds the ranging filter this way for the Cortex-M4F and M7. Its startup code fails any program that allocates, and it runs the filter under QEMU or on a Nucleo board.

Compile the code that steps a filter with `-O2` or `-O3`, not `-Os`, even where the rest of a firmware image is built for size. The library, like Eigen beneath it, is written for a compiler that inlines its small functions, and at `-Os` GCC inlines few of them: on the Cortex-M4F and M7 a step at `-Os` takes several times the cycles it takes at `-O3`, in exchange for less code. [The benchmark results](https://github.com/emrys-math/emrys-filter/blob/dev/docs/benchmarks.md) give both. In CMake, the option can be set on the source files that step the filter alone, so the rest of the image stays small:

```cmake
set_source_files_properties(estimator.cpp PROPERTIES COMPILE_OPTIONS -O2)
```

With Clang, at `-O2` or `-O3`, raising the inliner's threshold on the same files makes a small filter's step cheaper still. A step passes through a few large functions of the library, such as the linearization of a measurement and the Kalman update, and Clang keeps each out of line as too large by its default threshold, and with it the many small calls inside that it would otherwise inline and fold together. Hand code written as one function has no such layers. `-mllvm -inline-threshold=3000` lets Clang inline them all: on the ranging and invariant EKFs the library's instructions per step fell far more than the hand code's ([#132](https://github.com/emrys-math/emrys-filter/issues/132) gives the counts). Marking the library's functions for inlining recovers little of it, so the option is the build's to set, not the library's. Check its compile time and code size in your own build. GCC's and MSVC's counterparts have not been measured.

```cmake
set_source_files_properties(estimator.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mllvm;-inline-threshold=3000")
```

## Compilers

CI tests GCC, Clang, Apple Clang, and MSVC, each at the version that [the CI workflow](https://github.com/emrys-math/emrys-filter/blob/dev/.github/workflows/ci.yml) installs, Clang with both libstdc++ and libc++. The floor is GCC 14, Clang 20, and MSVC 19.52, with libstdc++ 13, libc++ 20, or MSVC's library. The table gives what the compilers and standard libraries below or beside those that CI tests did when they were tried on Linux on 2026-12-14, building the examples and the library's tests in Debug and running them, or less where it says so. Each libc++ was Ubuntu's package of it, linked statically. It names only what was tried: no MSVC before Visual Studio 2026 and no older Apple Clang.

| Compiler | Standard library | Result |
|---|---|---|
| Clang 21 | libstdc++ 13 | Builds, and the tests pass |
| Clang 20 | libstdc++ 13 and 14 | Builds, and the tests pass |
| Clang 20 | libc++ 20 | Builds, and the tests pass |
| Clang 20 | libc++ 17 | Builds the examples, which pass, and all but two of the test files, whose tests pass. The two fail in `Models/Transform.h`, where libc++'s `std::tuple_cat` of a one-element tuple of an Eigen matrix does not convert to its result |
| Clang 20 | libc++ 18 and 19 | Builds the examples, which pass, and fails on the same two test files as libc++ 17; the other test files were not built |
| Clang 20 | libc++ 16 | Stops at the check of `std::expected`, whose monadic operations libc++ 16 lacks |
| Clang 19 | libstdc++ 14 | Crashes on a type alias inside a lambda expanded over a pack, in three of the examples and some of the tests |
| Clang 18 | libstdc++ 13 and 14 | Fails at the first `std::expected`, which libstdc++ hides from a compiler whose concepts are older than C++20's |
| GCC 13 | libstdc++ 13 | Fails in the headers, where it rejects a lambda inside `decltype` in an alias template |
| MSVC 19.50 | MSVC's | Miscompiles the column norms of a `float` matrix, as [Known issues](usage.md#known-issues) says; tried on Windows |

`Core/Version.h` stops GCC before 14, Clang before 20, MSVC before 19.52, libc++ before 20, and any build without the `std::expected` of C++23, such as one below C++23, with a message that names the floor and before any other error. It stops no Apple Clang or Apple libc++, since no older one has been tried, nor Clang targeting Windows, which brings MSVC's library but not its optimizer. The Conan recipe refuses a profile below the floor before anything compiles, MSVC 19.50 and 19.51 among them when the profile gives `compiler.update`.

## Skills for a coding agent

The directory `skills/` holds skills for a coding agent, in the open [Agent Skills](https://agentskills.io) format. `emrys-filter-build-estimator` takes an agent through building an estimator and checking it in simulation. Install them from your `CMakeLists.txt`, so that they match the version you build against:

```cmake
emrys_filter_add_skills_target(DESTINATION .claude/skills)
```

and run `cmake --build <build directory> --target emrys_filter_skills`, which no other build runs. The destination is your agent's skills directory, relative to the calling directory: Claude Code reads `.claude/skills/`, Codex and Gemini CLI read `.agents/skills/`, and Copilot and Cursor read both, so install into one of them. The function comes with the library, whether found or fetched. Without a CMake project, run `cmake -DDESTINATION=<directory> -P <EmrysFilter>/tools/install_skills.cmake`, where `<EmrysFilter>` is a checkout or an install's `share/EmrysFilter`. Each skill is a directory named `emrys-filter-<name>`, with its own copies of this page, choosing.md, patterns.md, and the examples, and the install replaces those directories each time and leaves the rest alone.

An agent with neither the repository nor a skill reads these pages from the published reference: [llms.txt](https://emrys-math.github.io/emrys-filter/llms.txt) lists every page and example program, each as a plain file beside the HTML, so this page is `install.md` there. That copy follows the branch the reference is built from, not the version you build against.
