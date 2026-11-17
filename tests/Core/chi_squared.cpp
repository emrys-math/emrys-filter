// The chi-squared CDF and quantile of Core/ChiSquared.h (step 2b): against closed forms, tabulated
// values, and each other, at the edges of their domains, in float, and in Eigen's AutoDiffScalar
// on both expansions of the regularized incomplete gamma function.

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
// matches values computed to 40 digits with mpmath, at the tails a 0.999 test reads and at the
// median, to 1e-12 relative.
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

// In an AutoDiffScalar the CDF has the double evaluation's value and, as its derivative in x, the
// chi-squared density, on the series (x < k + 2) and on the continued fraction (x >= k + 2),
// with x the one variable. The tolerance allows for each expansion stopping at the value's
// epsilon, not the derivative's.
TEST(ChiSquared, CdfOfAnAutoDiffScalarHasTheDensityAsItsDerivative)
{
    using Dual = Eigen::AutoDiffScalar<Eigen::Matrix<double, 1, 1>>;
    double const dof = 3.0;
    double const a = dof / 2;
    for (double const x : {1.0, 9.0, 30.0})
    {
        Dual const cdf = chiSquaredCdf<Dual>(Dual{x, 1, 0}, Dual{dof});
        double const density = std::exp((a - 1) * std::log(x) - x / 2 - a * std::numbers::ln2 - std::lgamma(a));
        EXPECT_NEAR(cdf.value(), chiSquaredCdf<double>(x, dof), 1e-15) << x;
        EXPECT_NEAR(cdf.derivatives()(0), density, 1e-12) << x;
    }
}
