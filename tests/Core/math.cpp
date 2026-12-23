// The constants and scalar functions of Core/Math.h: pi(), log2Pi(), scalarFromCount(), logGamma(), logOnePlus(),
// erfcOf(), erfOf(), floorOf(), atan2Of(), isFinite(), and isNaN() in each scalar kind they serve, a floating-point
// type, Eigen's AutoDiffScalar, and a scalar whose literal type is itself, standing in for a multiprecision type; and
// compileTimeSqrt(), in double.

#include <EmrysFilter/Core/Math.h>

#include <Eigen/Core>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>

#include <unsupported/Eigen/AutoDiff>

namespace
{

// \a x, read through a volatile so that the compiler cannot fold a call on it. GCC folds a libm
// call on a constant with MPFR, correctly rounded, which glibc's erfc at run time may miss by an
// ulp, so a test that compares two calls passes each the same run-time argument.
template <typename T>
T
atRunTime(T x)
{
    T volatile held = x;
    return held;
}

// A scalar that is not floating point and whose NumTraits literal is itself, as a multiprecision
// type's is. It carries a long double and counts the calls of its own atan and lgamma, so a test
// can tell that the library computed through them, and has a log for log2Pi().
struct Extended
{
    long double value{};

    Extended() = default;

    Extended(long double v)
        : value{v}
    {}

    friend Extended
    operator*(Extended a, Extended b)
    {
        return Extended{a.value * b.value};
    }
};

int atanCalls = 0;
int lgammaCalls = 0;

Extended
atan(Extended x)
{
    ++atanCalls;
    return Extended{std::atan(x.value)};
}

Extended
lgamma(Extended x)
{
    ++lgammaCalls;
    return Extended{std::lgamma(x.value)};
}

Extended
log(Extended x)
{
    return Extended{std::log(x.value)};
}

int erfcCalls = 0;

Extended
erfc(Extended x)
{
    ++erfcCalls;
    return Extended{std::erfc(x.value)};
}

int erfCalls = 0;

Extended
erf(Extended x)
{
    ++erfCalls;
    return Extended{std::erf(x.value)};
}

int atan2Calls = 0;

Extended
atan2(Extended y, Extended x)
{
    ++atan2Calls;
    return Extended{std::atan2(y.value, x.value)};
}

}  // namespace

template <>
struct Eigen::NumTraits<Extended> : Eigen::GenericNumTraits<Extended>
{
    using Real = Extended;
    using NonInteger = Extended;
    using Nested = Extended;
    using Literal = Extended;
};

namespace
{

using Dual = Eigen::AutoDiffScalar<Eigen::Vector2d>;

static_assert(Emrys::internal::isAutoDiffScalar<Dual>);
static_assert(!Emrys::internal::isAutoDiffScalar<double>);
static_assert(!Emrys::internal::isAutoDiffScalar<Extended>);

}  // namespace

// A floating-point scalar gets std::numbers::pi_v of its own type, exactly.
TEST(Math, PiOfAFloatingPointScalarIsTheStandardConstant)
{
    EXPECT_EQ(Emrys::pi<float>(), std::numbers::pi_v<float>);
    EXPECT_EQ(Emrys::pi<double>(), std::numbers::pi);
    EXPECT_EQ(Emrys::pi<long double>(), std::numbers::pi_v<long double>);
}

// log2Pi() of a floating-point scalar is log 2 pi correctly rounded to its type: the expected
// literals are 40 digits of log 2 pi computed with mpmath by tools/math_reference.py
// [reference-values], which the compiler rounds once, and casting the library's long double literal rounds twice to the
// same value for float and double (checked in exact rational arithmetic). std::log(2 * pi) is one ulp low in double,
// since pi is rounded before the log, so it is no reference.
TEST(Math, Log2PiOfAFloatingPointScalarIsCorrectlyRounded)
{
    EXPECT_EQ(Emrys::log2Pi<float>(), 1.837877066409345483560659472811235279723F);
    EXPECT_EQ(Emrys::log2Pi<double>(), 1.837877066409345483560659472811235279723);
    EXPECT_EQ(Emrys::log2Pi<long double>(), 1.837877066409345483560659472811235279723L);
    EXPECT_EQ(Emrys::log2Pi<double>(), std::nextafter(std::log(2 * std::numbers::pi), 2.0));
}

// An AutoDiffScalar, whose literal is double, gets pi_v<double> with zero derivatives: a constant
// does not depend on the variables.
TEST(Math, PiOfAnAutoDiffScalarIsAConstant)
{
    Dual const pi = Emrys::pi<Dual>();
    EXPECT_EQ(pi.value(), std::numbers::pi);
    EXPECT_EQ(pi.derivatives(), Eigen::Vector2d::Zero());
    Dual const log2Pi = Emrys::log2Pi<Dual>();
    EXPECT_EQ(log2Pi.value(), Emrys::log2Pi<double>());
    EXPECT_EQ(log2Pi.derivatives(), Eigen::Vector2d::Zero());
}

// A scalar whose literal is itself takes the log of twice its own pi, computed in its precision
// rather than taken from a double or long double literal.
TEST(Math, Log2PiOfAnotherScalarComesFromItsOwnPi)
{
    atanCalls = 0;
    Extended const log2Pi = Emrys::log2Pi<Extended>();
    EXPECT_EQ(atanCalls, 1);
    EXPECT_EQ(log2Pi.value, std::log(2 * (4 * std::atan(1.0L))));
}

// A scalar whose literal is itself computes pi as 4 atan 1 through its own atan, so it carries the
// type's precision rather than double's.
TEST(Math, PiOfAnotherScalarComesFromItsOwnArctangent)
{
    atanCalls = 0;
    Extended const pi = Emrys::pi<Extended>();
    EXPECT_EQ(atanCalls, 1);
    EXPECT_EQ(pi.value, 4 * std::atan(1.0L));
}

// scalarFromCount() converts an integer exactly in each scalar kind, and an AutoDiffScalar's count
// is a constant, with zero derivatives. Under MSVC's /W4 the Dual case is the one that used to warn
// (C4244) when written Scalar(count).
TEST(Math, ScalarFromCountInEachScalarKind)
{
    Eigen::Index const count = 3;
    EXPECT_EQ(Emrys::internal::scalarFromCount<double>(count), 3.0);
    EXPECT_EQ(Emrys::internal::scalarFromCount<float>(count), 3.0F);
    Dual const dual = Emrys::internal::scalarFromCount<Dual>(count);
    EXPECT_EQ(dual.value(), 3.0);
    EXPECT_EQ(dual.derivatives(), Eigen::Vector2d::Zero());
    EXPECT_EQ(Emrys::internal::scalarFromCount<Extended>(3).value, 3.0L);
}

// compileTimeSqrt() is exact on squares, above and below 1, is 0 at and below 0, and is within an
// ulp of std::sqrt elsewhere, over the arguments the methods give it: a dimension, and n + lambda.
TEST(Math, CompileTimeSqrtIsWithinAnUlpOfTheStandardOne)
{
    static_assert(Emrys::internal::compileTimeSqrt(4.0) == 2.0);
    static_assert(Emrys::internal::compileTimeSqrt(0.25) == 0.5);
    static_assert(Emrys::internal::compileTimeSqrt(0.0) == 0.0);
    static_assert(Emrys::internal::compileTimeSqrt(-1.0) == 0.0);
    constexpr std::array arguments{2.0, 3.0, 0.5, 6.0, 1e-3, 4096.0, 1e12};
    constexpr std::array roots{
        Emrys::internal::compileTimeSqrt(arguments[0]),
        Emrys::internal::compileTimeSqrt(arguments[1]),
        Emrys::internal::compileTimeSqrt(arguments[2]),
        Emrys::internal::compileTimeSqrt(arguments[3]),
        Emrys::internal::compileTimeSqrt(arguments[4]),
        Emrys::internal::compileTimeSqrt(arguments[5]),
        Emrys::internal::compileTimeSqrt(arguments[6]),
    };
    for (std::size_t i = 0; i < arguments.size(); ++i)
    {
        double const expected = std::sqrt(arguments[i]);
        EXPECT_GE(roots[i], std::nextafter(expected, 0.0)) << arguments[i];
        EXPECT_LE(roots[i], std::nextafter(expected, 2 * expected)) << arguments[i];
    }
}

// logGamma() is std::lgamma for floating-point scalars, the scalar's own lgamma otherwise, and for
// an AutoDiffScalar the value's lgamma with derivatives scaled by the digamma function. The
// expected digamma values are psi(1) = -gamma (the Euler-Mascheroni constant) and
// psi(1/2) = -gamma - 2 log 2, which Eigen's digamma reaches to a few ulp.
TEST(Math, LogGammaInEachScalarKind)
{
    EXPECT_EQ(Emrys::logGamma<double>(2.5), std::lgamma(2.5));
    EXPECT_EQ(Emrys::logGamma<long double>(2.5L), std::lgamma(2.5L));

    lgammaCalls = 0;
    EXPECT_EQ(Emrys::logGamma<Extended>(Extended{2.5L}).value, std::lgamma(2.5L));
    EXPECT_EQ(lgammaCalls, 1);

    auto const one = Dual{1.0, Eigen::Vector2d{1.0, 2.0}};
    Dual const logGammaOfOne = Emrys::logGamma<Dual>(one);
    EXPECT_EQ(logGammaOfOne.value(), 0.0);
    EXPECT_NEAR(logGammaOfOne.derivatives()(0), -std::numbers::egamma, 1e-14);
    EXPECT_NEAR(logGammaOfOne.derivatives()(1), -2 * std::numbers::egamma, 1e-14);

    auto const half = Dual{0.5, Eigen::Vector2d{1.0, 0.0}};
    Dual const logGammaOfHalf = Emrys::logGamma<Dual>(half);
    EXPECT_NEAR(logGammaOfHalf.value(), 0.5 * std::log(std::numbers::pi), 1e-15);
    EXPECT_NEAR(logGammaOfHalf.derivatives()(0), -std::numbers::egamma - 2 * std::numbers::ln2, 1e-14);
    EXPECT_EQ(logGammaOfHalf.derivatives()(1), 0.0);
}

// logOnePlus() of an AutoDiffScalar has the value log1p(x) and derivatives scaled by 1 / (1 + x),
// keeping log1p's accuracy for small x, and an expression of Duals converts to a Dual first.
TEST(Math, LogOnePlusCarriesDerivatives)
{
    EXPECT_EQ(Emrys::logOnePlus<double>(1e-20), 1e-20);
    auto const x = Dual{1e-20, Eigen::Vector2d{1.0, 0.0}};
    Dual const small = Emrys::logOnePlus<Dual>(x);
    EXPECT_EQ(small.value(), 1e-20);
    EXPECT_EQ(small.derivatives()(0), 1.0);
    auto const y = Dual{1.0, Eigen::Vector2d{0.0, 1.0}};
    Dual const sum = Emrys::logOnePlus<Dual>(x + y);
    EXPECT_EQ(sum.value(), std::log1p(1.0 + 1e-20));
    EXPECT_EQ(sum.derivatives(), Eigen::Vector2d(0.5, 0.5));
}

// erfcOf() is std::erfc for floating-point scalars, the scalar's own erfc otherwise, and for an
// AutoDiffScalar the value's erfc with derivatives scaled by -2 exp(-x^2) / sqrt(pi), an
// expression of Duals converting to a Dual first.
TEST(Math, ErfcOfInEachScalarKind)
{
    double const large = atRunTime(20.0);
    float const negative = atRunTime(-1.5f);
    long double const half = atRunTime(0.5L);
    EXPECT_EQ(Emrys::erfcOf<double>(large), std::erfc(large));
    EXPECT_EQ(Emrys::erfcOf<float>(negative), std::erfc(negative));
    EXPECT_EQ(Emrys::erfcOf<long double>(half), std::erfc(half));

    erfcCalls = 0;
    EXPECT_EQ(Emrys::erfcOf<Extended>(Extended{half}).value, std::erfc(half));
    EXPECT_EQ(erfcCalls, 1);

    auto const x = Dual{atRunTime(0.25), Eigen::Vector2d{1.0, 0.0}};
    auto const y = Dual{atRunTime(0.5), Eigen::Vector2d{0.0, 2.0}};
    Dual const value = Emrys::erfcOf<Dual>(x + y);
    double const slope = -2 / std::sqrt(std::numbers::pi) * std::exp(-0.75 * 0.75);
    EXPECT_EQ(value.value(), std::erfc(atRunTime(0.75)));
    EXPECT_NEAR(value.derivatives()(0), slope, 1e-16);
    EXPECT_NEAR(value.derivatives()(1), 2 * slope, 1e-16);
}

// erfOf() is std::erf for floating-point scalars, the scalar's own erf otherwise, and for an AutoDiffScalar the
// value's erf with derivatives scaled by 2 exp(-x^2) / sqrt(pi), an expression of Duals converting to a Dual first.
TEST(Math, ErfOfInEachScalarKind)
{
    double const tiny = atRunTime(1e-20);
    float const negative = atRunTime(-1.5f);
    long double const half = atRunTime(0.5L);
    EXPECT_EQ(Emrys::erfOf<double>(tiny), std::erf(tiny));
    EXPECT_EQ(Emrys::erfOf<float>(negative), std::erf(negative));
    EXPECT_EQ(Emrys::erfOf<long double>(half), std::erf(half));

    erfCalls = 0;
    EXPECT_EQ(Emrys::erfOf<Extended>(Extended{half}).value, std::erf(half));
    EXPECT_EQ(erfCalls, 1);

    auto const x = Dual{atRunTime(0.25), Eigen::Vector2d{1.0, 0.0}};
    auto const y = Dual{atRunTime(0.5), Eigen::Vector2d{0.0, 2.0}};
    Dual const value = Emrys::erfOf<Dual>(x + y);
    double const slope = 2 / std::sqrt(std::numbers::pi) * std::exp(-0.75 * 0.75);
    EXPECT_EQ(value.value(), std::erf(atRunTime(0.75)));
    EXPECT_NEAR(value.derivatives()(0), slope, 1e-16);
    EXPECT_NEAR(value.derivatives()(1), 2 * slope, 1e-16);
}

// floorOf() is std::floor for floating-point scalars, numext::floor otherwise, and for an
// AutoDiffScalar the value's floor with zero derivatives, an expression of Duals converting to a
// Dual first.
TEST(Math, FloorOfInEachScalarKind)
{
    EXPECT_EQ(Emrys::floorOf<double>(-2.5), -3.0);
    EXPECT_EQ(Emrys::floorOf<float>(2.5f), 2.0f);
    EXPECT_EQ(Emrys::floorOf<long double>(2.5L), 2.0L);

    auto const x = Dual{-2.5, Eigen::Vector2d{1.0, 0.0}};
    auto const y = Dual{5.0, Eigen::Vector2d{0.0, 1.0}};
    Dual const floor = Emrys::floorOf<Dual>(x + y);
    EXPECT_EQ(floor.value(), 2.0);
    EXPECT_EQ(floor.derivatives(), Eigen::Vector2d::Zero());
}

// atan2Of() is std::atan2 for floating-point scalars, the scalar's own atan2 otherwise, and for an AutoDiffScalar the
// values' atan2 with derivatives (x dy - y dx) / (x^2 + y^2) in the arguments' own derivative type, which Eigen's
// atan2 returns at a dynamic size. The expected values are by hand at (x, y) = (2, 1), where r^2 = 5: d/dy = 2 / 5 and
// d/dx = -1 / 5. An expression of Duals converts to a Dual first: atan2(y + x, x) at the same point has r^2 = 13,
// d/dy = 2 / 13, and d/dx = (2 - 3) / 13. A constant of run-time size, which has no derivatives, takes the other
// argument's size.
TEST(Math, Atan2OfInEachScalarKind)
{
    double const y = atRunTime(1.0);
    double const x = atRunTime(2.0);
    float const yFloat = atRunTime(1.0f);
    float const xFloat = atRunTime(-2.0f);
    long double const yLong = atRunTime(1.0L);
    long double const xLong = atRunTime(2.0L);
    EXPECT_EQ(Emrys::atan2Of<double>(y, x), std::atan2(y, x));
    EXPECT_EQ(Emrys::atan2Of<float>(yFloat, xFloat), std::atan2(yFloat, xFloat));
    EXPECT_EQ(Emrys::atan2Of<long double>(yLong, xLong), std::atan2(yLong, xLong));

    atan2Calls = 0;
    EXPECT_EQ(Emrys::atan2Of<Extended>(Extended{yLong}, Extended{xLong}).value, std::atan2(yLong, xLong));
    EXPECT_EQ(atan2Calls, 1);

    auto const dy = Dual{y, Eigen::Vector2d{1.0, 0.0}};
    auto const dx = Dual{x, Eigen::Vector2d{0.0, 1.0}};
    Dual const angle = Emrys::atan2Of<Dual>(dy, dx);
    EXPECT_EQ(angle.value(), std::atan2(y, x));
    EXPECT_NEAR(angle.derivatives()(0), 0.4, 1e-16);
    EXPECT_NEAR(angle.derivatives()(1), -0.2, 1e-16);

    Dual const ofSum = Emrys::atan2Of<Dual>(dy + dx, dx);
    EXPECT_EQ(ofSum.value(), std::atan2(atRunTime(3.0), x));
    EXPECT_NEAR(ofSum.derivatives()(0), 2.0 / 13.0, 1e-16);
    EXPECT_NEAR(ofSum.derivatives()(1), -1.0 / 13.0, 1e-16);

    using RunTimeDual = Eigen::AutoDiffScalar<Eigen::VectorXd>;
    auto const variable = RunTimeDual{y, 2, 0};
    auto const constant = RunTimeDual{x};
    ASSERT_EQ(constant.derivatives().size(), 0);
    RunTimeDual const ofVariable = Emrys::atan2Of<RunTimeDual>(variable, constant);
    ASSERT_EQ(ofVariable.derivatives().size(), 2);
    EXPECT_NEAR(ofVariable.derivatives()(0), 0.4, 1e-16);
    EXPECT_EQ(ofVariable.derivatives()(1), 0.0);
    RunTimeDual const ofConstant = Emrys::atan2Of<RunTimeDual>(RunTimeDual{y}, RunTimeDual{x, 2, 1});
    ASSERT_EQ(ofConstant.derivatives().size(), 2);
    EXPECT_EQ(ofConstant.derivatives()(0), 0.0);
    EXPECT_NEAR(ofConstant.derivatives()(1), -0.2, 1e-16);
}

// atan2Of() of a dual of duals, as hessians() differentiates in, carries the second derivatives of atan2(y, x),
// by hand at (x, y) = (2, 1), where r^4 = 25: d2/dy2 = -2xy / r^4 = -4 / 25, d2/dx2 = 2xy / r^4 = 4 / 25, and
// d2/dx dy = (y^2 - x^2) / r^4 = -3 / 25, the first derivatives as Atan2OfInEachScalarKind's. The second derivatives
// pass through more roundings than the first, so they are compared to 1e-15, a few ulps of their size.
TEST(Math, Atan2OfCarriesSecondDerivatives)
{
    using Inner = Eigen::AutoDiffScalar<Eigen::Vector2d>;
    using Outer = Eigen::AutoDiffScalar<Eigen::Matrix<Inner, 2, 1>>;
    auto const seed = [](double value, Eigen::Index i) {
        auto derivatives = Eigen::Matrix<Inner, 2, 1>::Constant(Inner{0.0, Eigen::Vector2d::Zero()}).eval();
        derivatives(i) = Inner{1.0, Eigen::Vector2d::Zero()};
        return Outer{Inner{value, Eigen::Vector2d::Unit(i)}, derivatives};
    };
    Outer const angle = Emrys::atan2Of<Outer>(seed(atRunTime(1.0), 0), seed(atRunTime(2.0), 1));
    EXPECT_EQ(angle.value().value(), std::atan2(atRunTime(1.0), atRunTime(2.0)));
    EXPECT_NEAR(angle.value().derivatives()(0), 0.4, 1e-16);
    EXPECT_NEAR(angle.value().derivatives()(1), -0.2, 1e-16);
    EXPECT_NEAR(angle.derivatives()(0).value(), 0.4, 1e-16);
    EXPECT_NEAR(angle.derivatives()(1).value(), -0.2, 1e-16);
    EXPECT_NEAR(angle.derivatives()(0).derivatives()(0), -0.16, 1e-15);
    EXPECT_NEAR(angle.derivatives()(0).derivatives()(1), -0.12, 1e-15);
    EXPECT_NEAR(angle.derivatives()(1).derivatives()(0), -0.12, 1e-15);
    EXPECT_NEAR(angle.derivatives()(1).derivatives()(1), 0.16, 1e-15);
}

// isFinite() and isNaN() of an AutoDiffScalar ask of its value, which Eigen's numext::isfinite
// and numext::isnan cannot do for it.
TEST(Math, FinitenessOfAnAutoDiffScalarIsItsValues)
{
    auto const finite = Dual{2.0, Eigen::Vector2d{1.0, 0.0}};
    auto const infinite = Dual{std::numeric_limits<double>::infinity(), Eigen::Vector2d{1.0, 0.0}};
    auto const nan = Dual{std::numeric_limits<double>::quiet_NaN(), Eigen::Vector2d{1.0, 0.0}};
    EXPECT_TRUE(Emrys::isFinite(finite));
    EXPECT_FALSE(Emrys::isFinite(infinite));
    EXPECT_FALSE(Emrys::isFinite(nan));
    EXPECT_FALSE(Emrys::isNaN(infinite));
    EXPECT_TRUE(Emrys::isNaN(nan));
    EXPECT_TRUE(Emrys::isFinite(finite * finite));
    EXPECT_FALSE(Emrys::isFinite(infinite * finite));

    auto matrix = Eigen::Matrix<Dual, 2, 2>{{finite, finite}, {finite, finite}};
    EXPECT_TRUE(Emrys::allFinite(matrix));
    matrix(1, 1) = nan;
    EXPECT_FALSE(Emrys::allFinite(matrix));
}

// maxCoeffAndIndex() returns the first of equal largest entries, and an index in range for NaN
// entries, where Eigen's maxCoeff(&index) is undefined.
TEST(Math, MaxCoeffAndIndexReturnsTheFirstLargestEntryAndStaysInRange)
{
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    Eigen::Index index = -1;

    EXPECT_EQ(Emrys::internal::maxCoeffAndIndex(Eigen::Vector3d{1.0, 3.0, 2.0}, index), 3.0);
    EXPECT_EQ(index, 1);

    // A tie goes to the lowest index.
    EXPECT_EQ(Emrys::internal::maxCoeffAndIndex(Eigen::Vector4d{2.0, 5.0, 5.0, 5.0}, index), 5.0);
    EXPECT_EQ(index, 1);
    EXPECT_EQ(Emrys::internal::maxCoeffAndIndex(Eigen::Vector2d{4.0, 4.0}, index), 4.0);
    EXPECT_EQ(index, 0);

    // A single entry.
    EXPECT_EQ(Emrys::internal::maxCoeffAndIndex(Eigen::Matrix<double, 1, 1>{7.0}, index), 7.0);
    EXPECT_EQ(index, 0);

    // A NaN after the first entry is passed over.
    EXPECT_EQ(Emrys::internal::maxCoeffAndIndex(Eigen::Vector3d{1.0, nan, 3.0}, index), 3.0);
    EXPECT_EQ(index, 2);
    EXPECT_EQ(Emrys::internal::maxCoeffAndIndex(Eigen::Vector3d{1.0, 2.0, nan}, index), 2.0);
    EXPECT_EQ(index, 1);

    // A first entry that is NaN stays, and the index is in range.
    EXPECT_TRUE(std::isnan(Emrys::internal::maxCoeffAndIndex(Eigen::Vector3d{nan, 1.0, 2.0}, index)));
    EXPECT_EQ(index, 0);

    // Every entry NaN: the first, a NaN.
    EXPECT_TRUE(std::isnan(Emrys::internal::maxCoeffAndIndex(Eigen::Vector3d{nan, nan, nan}, index)));
    EXPECT_EQ(index, 0);

    // An expression, and negative infinity.
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_EQ(Emrys::internal::maxCoeffAndIndex(Eigen::Vector3d{-inf, -inf, -inf}, index), -inf);
    EXPECT_EQ(index, 0);
    EXPECT_EQ(Emrys::internal::maxCoeffAndIndex(Eigen::Vector3d{1.0, -4.0, 3.0}.cwiseAbs(), index), 4.0);
    EXPECT_EQ(index, 1);
}
