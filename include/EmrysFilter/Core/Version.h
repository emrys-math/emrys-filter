#pragma once

/** \file
 * The library's version, the same numbers as the CMake project's, and the compilers, standard
 * libraries, and Eigen version it requires. It includes only \c \<version\> and Eigen/Version, and
 * Macros.h includes it, so every header makes the version available and checks the requirements
 * first. Read Macros.h next.
 */

#include <version>

// The compilers below the floor that docs/install.md gives fail deep in a header, or crash, rather
// than with a message, so these name the floor first. Each rejects only a compiler that was tried
// and fails: GCC 13 rejects a lambda in decltype in an alias template, and Clang 19 crashes on a
// type alias in a lambda expanded over a pack. Apple Clang numbers its versions differently, and
// an older MSVC has not been tried, so neither is rejected here. A compiler goes on after #error,
// and Clang 19 then crashes, so each check also includes a file that doesn't exist, which stops it.
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 14
#    error "EmrysFilter requires GCC 14 or newer"
#    include <EmrysFilter/compiler-below-the-floor>
#endif
#if defined(__clang__) && !defined(__apple_build_version__) && __clang_major__ < 20
#    error "EmrysFilter requires Clang 20 or newer"
#    include <EmrysFilter/compiler-below-the-floor>
#endif
// libstdc++ hides std::expected from a compiler whose concepts are older than C++20's, Clang 18
// among them, and every standard library hides it below C++23.
#if !defined(__cpp_lib_expected) || __cpp_lib_expected < 202211L
#    error "EmrysFilter requires C++23 and a standard library with std::expected, such as libstdc++ 13 or newer"
#    include <EmrysFilter/compiler-below-the-floor>
#endif

// Eigen/Version is new in Eigen 5.0, and holds nothing but the version macros, so an older Eigen
// fails here with a message rather than with a missing file.
#if !__has_include(<Eigen/Version>)
#    error "EmrysFilter requires Eigen 5.0 or newer"
#endif
#include <Eigen/Version>

// The library is tested against Eigen 5.0.1 alone. Any 5.0 or later is accepted, 5.0.0 included,
// but untested.
static_assert(EIGEN_MAJOR_VERSION >= 5, "EmrysFilter requires Eigen 5.0 or newer");

namespace Emrys
{

/** \ingroup Core
 * The library's version, as major.minor.patch; the same numbers as the CMake project's.
 */
inline constexpr int versionMajor = 0;

/** \ingroup Core
 * The minor version. \sa versionMajor
 */
inline constexpr int versionMinor = 1;

/** \ingroup Core
 * The patch version. \sa versionMajor
 */
inline constexpr int versionPatch = 0;

}  // namespace Emrys
