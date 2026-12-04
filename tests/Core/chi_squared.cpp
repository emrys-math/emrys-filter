// The chi-squared CDF and quantile of Core/ChiSquared.h (step 2b): against closed forms, tabulated
// values, and each other, at the edges of their domains, in float, and in Eigen's AutoDiffScalar
// on each of the three expansions of the regularized incomplete gamma function; the incomplete
// gamma function itself against mpmath references at shapes up to 1e300, where Temme's
// expansion takes over; and a return at every degree of freedom [value-preconditions].

#include <EmrysFilter/Core/ChiSquared.h>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <type_traits>
#include <utility>

#include <unsupported/Eigen/AutoDiff>

using Emrys::chiSquaredCdf;
using Emrys::chiSquaredQuantile;

// The chi-squared CDF with 1, 2, and 4 degrees of freedom matches its closed forms (erf, the
// exponential, and the Erlang sum), the quantile with 2 degrees of freedom inverts the exponential,
// and three quantiles match tabulated values.
TEST(ChiSquared, MatchesClosedForms)
{
    for (double const x : {0.01, 0.5, 2.0, 7.5, 30.0})
    {
        EXPECT_NEAR(chiSquaredCdf<double>(x, 1), std::erf(std::sqrt(x / 2)), 1e-14) << x;
        EXPECT_NEAR(chiSquaredCdf<double>(x, 2), 1 - std::exp(-x / 2), 1e-14) << x;
        EXPECT_NEAR(chiSquaredCdf<double>(x, 4), 1 - std::exp(-x / 2) * (1 + x / 2), 1e-14) << x;
    }
    EXPECT_EQ(chiSquaredCdf<double>(0, 3), 0.0);
    for (double const p : {0.01, 0.5, 0.95, 0.997})
    {
        EXPECT_NEAR(chiSquaredQuantile<double>(p, 2), -2 * std::log(1 - p), 1e-12);
    }
    EXPECT_NEAR(chiSquaredQuantile<double>(0.95, 1), 3.841458820694124, 1e-12);
    EXPECT_NEAR(chiSquaredQuantile<double>(0.99, 10), 23.209251158954338, 1e-11);
    EXPECT_NEAR(chiSquaredQuantile<double>(0.05, 10), 3.9402991361190605, 1e-11);
}

// With two degrees of freedom the CDF and the quantile are the exponential's closed forms, bit for
// bit, in double and in float. Far down the lower tail the CDF is x / 2 - x^2 / 8 to well past a
// double's precision, and it matches that to 1e-15 relative, where the incomplete gamma function's
// series was 3.5e-14 off at 1e-300; above it the two agree to that tolerance. The CDF of the quantile
// returns the probability to 1e-15 relative from 1e-300 to near 1, and the edges are those of every
// other degree of freedom.
TEST(ChiSquared, TwoDegreesOfFreedomTakeTheClosedForm)
{
    for (double const x : {1e-300, 1e-12})
    {
        EXPECT_EQ(chiSquaredCdf<double>(x, 2), -std::expm1(-x / 2)) << x;
        double const series = x / 2 - x * x / 8;
        EXPECT_NEAR(chiSquaredCdf<double>(x, 2), series, 1e-15 * series) << x;
    }
    for (double const x : {0.01, 0.5, 2.0, 7.5, 30.0, 700.0})
    {
        EXPECT_EQ(chiSquaredCdf<double>(x, 2), -std::expm1(-x / 2)) << x;
        double const general = Emrys::internal::regularizedGammaP<double>(1, x / 2);
        EXPECT_NEAR(chiSquaredCdf<double>(x, 2), general, 1e-15 * general) << x;
    }
    for (double const p : {1e-300, 1e-6, 0.01, 0.5, 0.95, 0.997, 1 - 1e-12})
    {
        double const quantile = chiSquaredQuantile<double>(p, 2);
        EXPECT_EQ(quantile, -2 * std::log1p(-p)) << p;
        EXPECT_NEAR(chiSquaredCdf<double>(quantile, 2), p, 1e-15 * p) << p;
    }
    EXPECT_EQ(chiSquaredCdf<float>(3.0f, 2.0f), -std::expm1(-1.5f));
    EXPECT_EQ(chiSquaredQuantile<float>(0.997f, 2.0f), -2.0f * std::log1p(-0.997f));
    EXPECT_EQ(chiSquaredCdf<double>(0, 2), 0.0);
    EXPECT_EQ(chiSquaredCdf<double>(-1, 2), 0.0);
    EXPECT_EQ(chiSquaredCdf<double>(std::numeric_limits<double>::infinity(), 2), 1.0);
    EXPECT_TRUE(std::isnan(chiSquaredCdf<double>(std::numeric_limits<double>::quiet_NaN(), 2)));
}

// Across fractional, small, and large degrees of freedom and tail probabilities down to 1e-6, the
// CDF of the quantile returns the probability to 1e-12.
TEST(ChiSquared, QuantileInvertsTheCdf)
{
    for (double const dof : {0.5, 1.0, 3.0, 7.0, 50.0, 400.0})
    {
        for (double const p : {1e-6, 0.01, 0.5, 0.99, 1 - 1e-6})
        {
            double const x = chiSquaredQuantile<double>(p, dof);
            EXPECT_GT(x, 0.0);
            EXPECT_NEAR(chiSquaredCdf<double>(x, dof), p, 1e-12) << "dof " << dof << ", p " << p;
        }
    }
}

// At the degrees of freedom a cumulative monitor reaches over a long run, 1e4 to 1e6, the quantile
// matches references computed with mpmath by tools/chi_squared_reference.py [reference-values], at
// the tails a 0.999 test reads and at the median, to 1e-12 relative.
TEST(ChiSquared, QuantileHoldsAtLargeDegreesOfFreedom)
{
    struct Case
    {
        double dof;
        double probability;
        double quantile;
    };

    for (auto const & c : {
             Case{1e4, 5e-4, 9541.1908574959507844},
             Case{1e4, 0.5, 9999.3333412351448272},
             Case{1e4, 0.9995, 10471.912157626601739},
             Case{1e5, 5e-4, 98534.980270548135346},
             Case{1e5, 0.5, 99999.333334123462559},
             Case{1e5, 0.9995, 101478.1231103704511},
             Case{1e6, 5e-4, 995353.0431881858826},
             Case{1e6, 0.5, 999999.33333341234574},
             Case{1e6, 0.9995, 1004660.0602293107867},
         })
    {
        EXPECT_NEAR(chiSquaredQuantile<double>(c.probability, c.dof), c.quantile, 1e-12 * c.quantile)
            << "dof " << c.dof << ", p " << c.probability;
    }
}

// A small probability with a degree of freedom or less puts the quantile hundreds of orders of
// magnitude below one, where P(a, x) is x^a / Gamma(a + 1) to the precision of a double. The
// quantile reaches it, and comes out at most the smallest normal double where it underflows.
TEST(ChiSquared, QuantileFarBelowOne)
{
    for (auto const & [dof, p] :
         {std::pair{0.1, 1e-10}, std::pair{0.5, 1e-10}, std::pair{0.5, 1e-30}, std::pair{1.0, 1e-30}})
    {
        double const a = dof / 2;
        double const expected = 2 * std::pow(p * std::tgamma(a + 1), 1 / a);
        EXPECT_NEAR(chiSquaredQuantile<double>(p, dof), expected, 1e-12 * expected) << "dof " << dof << ", p " << p;
    }
    double const underflowed = chiSquaredQuantile<double>(1e-30, 0.01);
    EXPECT_GE(underflowed, 0.0);
    EXPECT_LE(underflowed, std::numeric_limits<double>::min());
}

// Far down the lower tail at many degrees of freedom Newton's steps from above shrink by a
// fraction of the quantile each, and the search bisects instead; the CDF of the quantile returns
// the probability.
TEST(ChiSquared, QuantileDeepInTheLowerTail)
{
    for (double const p : {1e-200, 1e-100})
    {
        double const x = chiSquaredQuantile<double>(p, 1000);
        EXPECT_NEAR(chiSquaredCdf<double>(x, 1000), p, 1e-11 * p) << p;
    }
}

// The CDF is 0 at zero and below, 1 at infinity, and NaN at NaN, and stays a probability where
// rounding takes its expansions past [0, 1]: the series' sum past 1 with almost no degrees of
// freedom, and the continued fraction's complement below 0 at a million degrees of freedom in
// float.
TEST(ChiSquared, CdfAtTheEdges)
{
    EXPECT_EQ(chiSquaredCdf<double>(-1.0, 3), 0.0);
    EXPECT_EQ(chiSquaredCdf<double>(std::numeric_limits<double>::infinity(), 3), 1.0);
    EXPECT_TRUE(std::isnan(chiSquaredCdf<double>(std::numeric_limits<double>::quiet_NaN(), 3)));
    EXPECT_EQ(chiSquaredCdf<double>(0.01, 1e-30), 1.0);
    float const rounded = chiSquaredCdf<float>(1588658.5f, 1588656.5f);
    EXPECT_GE(rounded, 0.0f);
    EXPECT_LE(rounded, 1.0f);
}

// In float the CDF and the quantile compute in float, return float, and agree with the double
// evaluation to a few float epsilons; the tolerance, 1e-5 relative, is about 80 of them, for the
// rounding the series and the Newton iteration accumulate in single precision.
TEST(ChiSquared, ComputesInFloat)
{
    static_assert(std::is_same_v<decltype(chiSquaredCdf<float>(1.0f, 2.0f)), float>);
    static_assert(std::is_same_v<decltype(chiSquaredQuantile<float>(0.5f, 2.0f)), float>);
    for (float const dof : {0.5f, 1.0f, 3.0f, 7.0f, 50.0f})
    {
        for (float const p : {0.01f, 0.5f, 0.95f, 0.997f})
        {
            float const x = chiSquaredQuantile<float>(p, dof);
            double const reference = chiSquaredQuantile<double>(p, dof);
            EXPECT_NEAR(x, reference, 1e-5 * reference) << "dof " << dof << ", p " << p;
            EXPECT_NEAR(chiSquaredCdf<float>(x, dof), p, 1e-5f) << "dof " << dof << ", p " << p;
        }
    }
}

// P(a, x) against references computed with mpmath by tools/chi_squared_reference.py
// [reference-values], by its incomplete gamma function to a = 20000 and by quadrature of the gamma
// density beyond, neither the method of the code: at a = 100,
// where Temme's expansion begins, on both sides of |x - a| = 0.4 a, where it hands over to the
// series and the continued fraction; at a = 20000, which a cumulative monitor reaches; and at
// a = 1e12, 1e30, and 1e300, where the series near x = a took a million terms, never returned, or
// lost every digit to cancellation. The tolerance is 1e-12 relative, plus 4e-16 absolute, the
// precision of a P near 1, whose complement it cannot carry.
TEST(ChiSquared, IncompleteGammaMatchesReferences)
{
    struct Case
    {
        double a;
        double x;
        double p;
    };

    for (auto const & c : {
             Case{1.00000000000000000e+02, 5.50000000000000000e+01, 3.2807973159552133085384626e-8},
             Case{1.00000000000000000e+02, 6.00000000000000000e+01, 1.4815276326460467889180847e-6},
             Case{1.00000000000000000e+02, 8.00000000000000000e+01, 1.7108313035133114165877308e-2},
             Case{1.00000000000000000e+02, 9.50000000000000000e+01, 3.1735681116979999988020676e-1},
             Case{1.00000000000000000e+02, 1.00000000000000000e+02, 5.1329879827914866485731426e-1},
             Case{1.00000000000000000e+02, 1.01000000000000000e+02, 5.5289629343451124578668667e-1},
             Case{1.00000000000000000e+02, 1.05000000000000000e+02, 7.002453423911562675579079e-1},
             Case{1.00000000000000000e+02, 1.20000000000000000e+02, 9.7213626010947933851581483e-1},
             Case{1.00000000000000000e+02, 1.40000000000000000e+02, 9.9983894282528744414171307e-1},
             Case{1.00000000000000000e+02, 1.45000000000000000e+02, 9.9996737275736458468017766e-1},
             Case{2.00000000000000000e+04, 1.60000000000000000e+04, 1.3384359963055840298712885e-203},
             Case{2.00000000000000000e+04, 1.90000000000000000e+04, 3.2368746436185901831330759e-13},
             Case{2.00000000000000000e+04, 2.00000000000000000e+04, 5.0094031623374932319384597e-1},
             Case{2.00000000000000000e+04, 2.02000000000000000e+04, 9.2100763001109949984023286e-1},
             Case{2.00000000000000000e+04, 2.10000000000000000e+04, 9.999999999982851333914246e-1},
             Case{2.00000000000000000e+04, 2.40000000000000000e+04, 1.0},
             Case{2.00000000000000000e+04, 2.80000000000000000e+04, 1.0},
             Case{2.00000000000000000e+04, 2.90000000000000000e+04, 1.0},
             Case{1.00000000000000000e+12, 9.99997000000000000e+11, 1.3498862133920378812115962e-3},
             Case{1.00000000000000000e+12, 9.99999000000000000e+11, 1.586552539314167229320029e-1},
             Case{1.00000000000000000e+12, 1.00000000000000000e+12, 5.0000013298076013381163143e-1},
             Case{1.00000000000000000e+12, 1.00000050000000000e+12, 6.9146254929034296103846234e-1},
             Case{1.00000000000000000e+12, 1.00000200000000000e+12, 9.7724981406088127511541852e-1},
             Case{1.00000000000000002e+30, 9.99999999999997064e+29, 1.5608779714119041136906374e-3},
             Case{1.00000000000000002e+30, 9.99999999999999035e+29, 1.6227214869029362549433061e-1},
             Case{1.00000000000000002e+30, 1.00000000000000002e+30, 5.0000000000000013298076013e-1},
             Case{1.00000000000000002e+30, 1.00000000000000058e+30, 7.1326551834197964641964532e-1},
             Case{1.00000000000000002e+30, 1.00000000000000199e+30, 9.7559942315420327843005132e-1},
             Case{1.00000000000000005e+300, 1.00000000000000005e+300, 5.0e-1},
         })
    {
        EXPECT_NEAR(Emrys::internal::regularizedGammaP<double>(c.a, c.x), c.p, 1e-12 * c.p + 4e-16)
            << "a " << c.a << ", x " << c.x;
    }
}

// The degrees of freedom have no bound, and every call returns: the CDF at its median is a half,
// with the 1 / (3 sqrt(2 pi a)) of P(a, a) gone below rounding, up to the largest double; a
// quantile past the largest double is infinity, and one just below it finite; and infinite
// degrees of freedom put every finite value at probability 0 and every quantile at infinity.
// Before Temme's expansion, x near the degrees of freedom took some sqrt(dof) iterations, and
// from about 1e30 never stopped.
TEST(ChiSquared, ReturnsAtEveryDegreeOfFreedom)
{
    double const largest = std::numeric_limits<double>::max();
    double const infinity = std::numeric_limits<double>::infinity();
    EXPECT_NEAR(chiSquaredCdf<double>(largest, largest), 0.5, 1e-15);
    EXPECT_NEAR(chiSquaredCdf<double>(1e30, 1e30), 0.5, 1e-15);
    EXPECT_EQ(chiSquaredQuantile<double>(0.99, largest), infinity);
    double const nearLargest = largest / 1.5;
    EXPECT_NEAR(chiSquaredQuantile<double>(0.99, nearLargest) / nearLargest, 1.0, 1e-15);
    // The median of chi-squared with k degrees of freedom is k - 2/3 + O(1 / k).
    EXPECT_NEAR(chiSquaredQuantile<double>(0.5, 1e12), 1e12 - 2.0 / 3.0, 1e-3);
    EXPECT_NEAR(chiSquaredQuantile<double>(0.5, 1e20) / 1e20, 1.0, 1e-15);
    EXPECT_EQ(chiSquaredCdf<double>(1e300, infinity), 0.0);
    EXPECT_EQ(chiSquaredQuantile<double>(0.5, infinity), infinity);
    float const largestFloat = std::numeric_limits<float>::max();
    EXPECT_NEAR(chiSquaredCdf<float>(largestFloat, largestFloat), 0.5f, 1e-6f);
    EXPECT_EQ(chiSquaredQuantile<float>(0.99f, largestFloat), std::numeric_limits<float>::infinity());
}

// In an AutoDiffScalar the CDF has the double evaluation's value and, as its derivative in x, the
// chi-squared density, on the series (x < k + 2), on the continued fraction (x >= k + 2), and
// at 300 degrees of freedom on Temme's expansion, x = k included, where its eta has a square
// root of zero; x is the one variable. The tolerance allows for each expansion stopping at the
// value's epsilon, not the derivative's.
TEST(ChiSquared, CdfOfAnAutoDiffScalarHasTheDensityAsItsDerivative)
{
    using Dual = Eigen::AutoDiffScalar<Eigen::Matrix<double, 1, 1>>;
    for (auto const & [dof, x] :
         {std::pair{3.0, 1.0},
          std::pair{3.0, 9.0},
          std::pair{3.0, 30.0},
          std::pair{300.0, 260.0},
          std::pair{300.0, 300.0},
          std::pair{300.0, 330.0}})
    {
        double const a = dof / 2;
        Dual const cdf = chiSquaredCdf<Dual>(Dual{x, 1, 0}, Dual{dof});
        double const density = std::exp((a - 1) * std::log(x) - x / 2 - a * std::numbers::ln2 - std::lgamma(a));
        EXPECT_NEAR(cdf.value(), chiSquaredCdf<double>(x, dof), 1e-15) << dof << ", " << x;
        EXPECT_NEAR(cdf.derivatives()(0), density, 1e-12) << dof << ", " << x;
    }
}
