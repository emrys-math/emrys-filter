// NisMonitor, nees(), NeesMonitor, and WhitenessMonitor of Models/Consistency.h (the Agent-friendly use section of the
// roadmap): the monitors' sliding window and bounds, the NEES against a plain-Eigen Mahalanobis distance, across a
// periodic seam, and for every form of the Gaussian, and the autocorrelation of whitened innovations against plain
// Eigen. The whiteness test's rate over Monte Carlo runs is in tests/Filters/kalman_filter.cpp. The chi-squared CDF and
// quantile they read are tested in tests/Core/chi_squared.cpp.

#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Models/Consistency.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <limits>
#include <memory_resource>
#include <numbers>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::chiSquaredCdf;
using Emrys::chiSquaredQuantile;
using Emrys::NisMonitor;

// A monitor in float computes its bounds in float, as chiSquaredQuantile<float>() does.
TEST(NisMonitor, BoundsInFloat)
{
    auto monitor = NisMonitor<2, 2, float>{};
    monitor.add(1.5f, 2);
    static_assert(
        std::is_same_v<decltype(monitor.bounds(0.9f)), std::expected<std::pair<float, float>, Emrys::NumericError>>
    );
    EXPECT_NEAR(monitor.bounds(0.9f)->second, chiSquaredQuantile<double>(0.95, 2), 1e-5);
}

// A monitor of window three keeps the last three NIS values and their degrees of freedom, its
// bounds are the chi-squared quantiles of the summed degrees of freedom, its confidence is the
// chi-squared CDF of them at the sum, verdict() compares the sum against the bounds, and reset()
// empties it, whether the window is fixed, bounded, or unbounded.
TEST(NisMonitor, KeepsTheMostRecentWindow)
{
    auto const check = [](auto monitor) {
        EXPECT_EQ(monitor.window(), 3);
        monitor.add(1.0, 2);
        monitor.add(2.0, 2);
        monitor.add(3.0, 1);
        EXPECT_EQ(monitor.count(), 3);
        EXPECT_EQ(monitor.sum(), 6.0);
        monitor.add(4.0, 2);  // replaces the first
        EXPECT_EQ(monitor.count(), 3);
        EXPECT_EQ(monitor.sum(), 9.0);
        EXPECT_EQ(monitor.degreesOfFreedom(), 5);
        EXPECT_NEAR(monitor.average().value(), 1.8, 1e-15);
        EXPECT_EQ(monitor.confidence(), chiSquaredCdf<double>(9.0, 5));

        auto const [lower, upper] = monitor.bounds(0.9).value();
        EXPECT_NEAR(lower, chiSquaredQuantile<double>(0.05, 5), 1e-15);
        EXPECT_NEAR(upper, chiSquaredQuantile<double>(0.95, 5), 1e-15);
        EXPECT_EQ(monitor.verdict(0.9), Emrys::Consistency::Consistent);  // 9 is within [1.15, 11.07]
        monitor.add(40.0, 2);
        EXPECT_EQ(monitor.verdict(0.9), Emrys::Consistency::Overconfident);

        monitor.reset();
        EXPECT_EQ(monitor.count(), 0);
    };
    auto const dynamic = NisMonitor{3};
    static_assert(std::is_same_v<decltype(dynamic), NisMonitor<> const>);
    check(dynamic);
    check(NisMonitor<3>{});
    check(NisMonitor<Eigen::Dynamic, 8>{3});
}

// A monitor whose window has no bound copies into a window from another allocator with its
// values, the NIS and the NEES monitor alike.
TEST(NisMonitor, CopiesIntoAnotherAllocator)
{
    using Pmr = std::pmr::polymorphic_allocator<>;
    auto first = std::pmr::monotonic_buffer_resource{};
    auto second = std::pmr::monotonic_buffer_resource{};
    auto const check = [&](auto monitor) {
        monitor.add(1.0, 2);
        monitor.add(2.0, 1);
        auto const copy = decltype(monitor){monitor, Pmr{&second}};
        EXPECT_EQ(copy.window(), 3);
        EXPECT_EQ(copy.count(), 2);
        EXPECT_EQ(copy.sum(), 3.0);
        EXPECT_EQ(copy.degreesOfFreedom(), 3);
    };
    check(NisMonitor<Eigen::Dynamic, Eigen::Dynamic, double, Pmr>{3, Pmr{&first}});
    check(Emrys::NeesMonitor<Eigen::Dynamic, Eigen::Dynamic, double, Pmr>{3, Pmr{&first}});
}

// A Cumulative monitor drops nothing: its sum and degrees of freedom run over every value since
// construction or reset(), its bounds are those of the total, and a NaN stays until reset(), so
// that average(), confidence(), and verdict() fail with NonFinite while bounds(), which reads no
// sum, does not.
TEST(NisMonitor, CumulativeKeepsEveryUpdate)
{
    auto monitor = NisMonitor<Emrys::Cumulative>{};
    for (int k = 0; k < 1000; ++k)
    {
        monitor.add(2.0, 2);
    }
    EXPECT_EQ(monitor.count(), 1000);
    EXPECT_EQ(monitor.sum(), 2000.0);
    EXPECT_EQ(monitor.degreesOfFreedom(), 2000);
    EXPECT_EQ(monitor.average(), 1.0);
    auto const [lower, upper] = monitor.bounds(0.99).value();
    EXPECT_NEAR(lower, chiSquaredQuantile<double>(0.005, 2000), 1e-9);
    EXPECT_NEAR(upper, chiSquaredQuantile<double>(0.995, 2000), 1e-9);
    EXPECT_EQ(monitor.verdict(0.99), Emrys::Consistency::Consistent);
    EXPECT_EQ(monitor.confidence(), chiSquaredCdf<double>(2000.0, 2000));

    monitor.add(std::numeric_limits<double>::quiet_NaN(), 2);
    for (int k = 0; k < 1000; ++k)
    {
        monitor.add(2.0, 2);
    }
    EXPECT_EQ(monitor.average().error(), Emrys::NumericError::NonFinite);
    EXPECT_EQ(monitor.confidence().error(), Emrys::NumericError::NonFinite);
    EXPECT_EQ(monitor.verdict(0.99).error(), Emrys::NumericError::NonFinite);
    EXPECT_TRUE(monitor.bounds(0.99));
    monitor.reset();
    EXPECT_EQ(monitor.count(), 0);
    monitor.add(2.0, 2);
    EXPECT_EQ(monitor.verdict(0.99), Emrys::Consistency::Consistent);
}

// An empty monitor has no average, confidence, bounds, or verdict, and says so with Empty, whatever its
// window: a monitor fed only the runs a test trusts is empty when the test trusts none.
TEST(NisMonitor, EmptyHasNoVerdict)
{
    auto const check = [](auto monitor) {
        EXPECT_EQ(monitor.average().error(), Emrys::NumericError::Empty);
        EXPECT_EQ(monitor.confidence().error(), Emrys::NumericError::Empty);
        EXPECT_EQ(monitor.bounds(0.99).error(), Emrys::NumericError::Empty);
        EXPECT_EQ(monitor.verdict(0.99).error(), Emrys::NumericError::Empty);
        monitor.add(2.0, 2);
        monitor.reset();
        EXPECT_EQ(monitor.confidence().error(), Emrys::NumericError::Empty);
        EXPECT_EQ(monitor.verdict(0.99).error(), Emrys::NumericError::Empty);
    };
    check(NisMonitor{3});
    check(NisMonitor<3>{});
    check(NisMonitor<Emrys::Cumulative>{});
    check(Emrys::NeesMonitor<Emrys::Cumulative>{});
}

// The verdict says which side of the bounds the sum is on: below the lower an underconfident
// filter's, above the upper an overconfident one's, and each tail holds (1 - p) / 2. The
// confidence says the same: below (1 - p) / 2 where the verdict is Underconfident, and above
// (1 + p) / 2 where it is Overconfident.
TEST(NisMonitor, VerdictNamesTheSide)
{
    auto monitor = NisMonitor<Emrys::Cumulative>{};
    double const lower = chiSquaredQuantile<double>(0.005, 10);
    double const upper = chiSquaredQuantile<double>(0.995, 10);
    monitor.add(0.99 * lower, 10);
    EXPECT_EQ(monitor.verdict(0.99), Emrys::Consistency::Underconfident);
    EXPECT_LT(monitor.confidence().value(), 0.005);
    monitor.reset();
    monitor.add(1.01 * lower, 10);
    EXPECT_EQ(monitor.verdict(0.99), Emrys::Consistency::Consistent);
    EXPECT_GT(monitor.confidence().value(), 0.005);
    monitor.reset();
    monitor.add(0.99 * upper, 10);
    EXPECT_EQ(monitor.verdict(0.99), Emrys::Consistency::Consistent);
    EXPECT_LT(monitor.confidence().value(), 0.995);
    monitor.reset();
    monitor.add(1.01 * upper, 10);
    EXPECT_EQ(monitor.verdict(0.99), Emrys::Consistency::Overconfident);
    EXPECT_GT(monitor.confidence().value(), 0.995);
}

// An unbounded window takes its ring from the allocator once, at construction, so a monitor
// over an arena with no upstream keeps adding past its window; its copy keeps the allocator.
TEST(NisMonitor, UnboundedWindowUsesItsAllocator)
{
    auto buffer = std::array<std::byte, 1024>{};
    auto arena = std::pmr::monotonic_buffer_resource{buffer.data(), buffer.size(), std::pmr::null_memory_resource()};
    using Allocator = std::pmr::polymorphic_allocator<double>;
    auto monitor = NisMonitor<Eigen::Dynamic, Eigen::Dynamic, double, Allocator>{4, Allocator{&arena}};
    for (int k = 0; k < 10; ++k)
    {
        monitor.add(1.0, 1);
    }
    EXPECT_EQ(monitor.sum(), 4.0);
    EXPECT_EQ(monitor.get_allocator().resource(), &arena);
    auto const copy = monitor;
    EXPECT_EQ(copy.get_allocator().resource(), &arena);
    EXPECT_EQ(copy.sum(), 4.0);
}

namespace
{

struct Bearing : Emrys::RadiansPi<1>
{};

struct Range : Emrys::Linear<1>
{};

using Polar = Emrys::Composite<Range, Bearing>;

struct Rate : Emrys::Linear<2>
{};

using Track = Emrys::Composite<Range, Rate>;

Emrys::GaussianParams<Emrys::Linear<3>>
makeEstimate()
{
    auto const cov = Eigen::Matrix3d{{2, 0.3, 0.1}, {0.3, 1, 0.2}, {0.1, 0.2, 0.5}};
    return {Eigen::Vector3d{1, -2, 0.5}, cov};
}

}  // namespace

// nees() is the squared Mahalanobis distance of the truth from the estimate, d^T P^-1 d in plain
// Eigen, and every form of the Gaussian gives it to rounding.
TEST(Nees, IsTheMahalanobisDistanceOfTheTruth)
{
    auto const estimate = makeEstimate();
    auto const truth = Eigen::Vector3d{1.5, -1, 0.3};
    Eigen::Vector3d const d = truth - estimate.mean();
    double const expected = d.dot(estimate.covarianceLower().ldlt().solve(d));
    auto const value = Emrys::nees(truth, estimate);
    ASSERT_TRUE(value);
    EXPECT_NEAR(*value, expected, 1e-13);
    EXPECT_NEAR(Emrys::nees(truth, Emrys::toSqrt(estimate).value()).value(), expected, 1e-12);
    EXPECT_NEAR(Emrys::nees(truth, Emrys::toInfo(estimate).value()).value(), expected, 1e-12);
    EXPECT_NEAR(Emrys::nees(truth, Emrys::toSqrtInfo(estimate).value()).value(), expected, 1e-12);
}

// The error is taken by minus() in the estimate's space: a bearing of 3.1 against an estimate of
// -3.1 is 0.083 rad across the seam, not 6.2 rad, so the NEES is that error squared over the
// bearing's variance.
TEST(Nees, TakesTheErrorInTheSpace)
{
    auto const estimate = Emrys::GaussianParams<Polar>{
        Polar{},
        Eigen::Vector2d{10, -3.1},
        Eigen::Vector2d{1, 0.01}.asDiagonal().toDenseMatrix()
    };
    double const across = 2 * std::numbers::pi - 6.2;
    EXPECT_NEAR(Emrys::nees(Eigen::Vector2d{10, 3.1}, estimate).value(), across * across / 0.01, 1e-10);
}

// nees<Path>(truth, estimate, repetitions) is the Mahalanobis distance over the repetitions selected
// of a repeated block ([repetition-selections]): one, or a list in its order,
// read from the truth and the estimate by the same path, here against d^T P_ss^-1 d over the rows
// counted by hand, and through a square-root form's marginal too.
TEST(Nees, OfSelectedRepetitionsReadsTheTruthByThePath)
{
    struct Tracks : Emrys::Repeated<Rate, 4>
    {
        using Repeated::Repeated;
    };

    using Scene = Emrys::Composite<Range, Tracks>;
    Eigen::MatrixXd a(7, 7);
    for (Eigen::Index i = 0; i < 7; ++i)
    {
        for (Eigen::Index j = 0; j < 7; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 2.0 * double(i) + 5.0 * double(j));
        }
    }
    Eigen::MatrixXd const cov = a * a.transpose() + Eigen::MatrixXd::Identity(7, 7);
    Eigen::VectorXd const mean = Eigen::VectorXd::LinSpaced(7, 1.0, 7.0);
    auto const estimate = Emrys::GaussianParams<Scene>{Scene{Range{}, Tracks{Rate{}, 3}}, mean, cov};
    Eigen::VectorXd const truth = mean + Eigen::VectorXd::LinSpaced(7, 0.5, -0.4);

    // Track 1 is at rows 3 and 4; the list names track 2, at rows 5 and 6, and then track 0, at rows 1 and 2.
    auto const one = std::array<Eigen::Index, 2>{3, 4};
    auto const listed = std::array<Eigen::Index, 4>{5, 6, 1, 2};
    auto const byHand = [&](auto const & rows) {
        Eigen::VectorXd const d = (truth - mean)(rows);
        return d.dot(Eigen::MatrixXd{cov(rows, rows)}.ldlt().solve(d));
    };
    EXPECT_NEAR(Emrys::nees<Tracks>(truth, estimate, 1).value(), byHand(one), 1e-12);
    auto const lastAndFirst = std::array{2, 0};
    EXPECT_NEAR(Emrys::nees<Tracks>(truth, estimate, lastAndFirst).value(), byHand(listed), 1e-12);
    EXPECT_NEAR(
        Emrys::nees<Tracks>(truth, Emrys::toSqrt(estimate).value(), lastAndFirst).value(),
        byHand(listed),
        1e-11
    );

    // A monitor adds the selection's NEES with its difference dimension as the degrees of freedom.
    auto monitor = Emrys::NeesMonitor<10>{};
    monitor.add<Tracks>(truth, estimate, lastAndFirst);
    monitor.add<Tracks>(truth, estimate, 1);
    EXPECT_EQ(monitor.count(), 2);
    EXPECT_EQ(monitor.degreesOfFreedom(), 6);
    EXPECT_NEAR(monitor.sum(), byHand(listed) + byHand(one), 1e-11);
}

// nees<Path>() of a block is the Mahalanobis distance over that block's entries alone, d^T P_bb^-1 d,
// read from the truth and the estimate by the same path; the block here starts at entry 1, not 0.
// It agrees with nees() of the block's marginal view, which has no density of its own, and with
// every form's marginal, the information forms' a Schur complement.
TEST(Nees, OfABlockReadsTheTruthByThePath)
{
    auto const cov = Eigen::Matrix3d{{2, 0.3, 0.1}, {0.3, 1, 0.2}, {0.1, 0.2, 0.5}};
    auto const estimate = Emrys::GaussianParams<Track>{Track{}, Eigen::Vector3d{1, -2, 0.5}, cov};
    auto const truth = Eigen::Vector3d{1.5, -1, 0.3};
    Eigen::Vector2d const d = truth.tail<2>() - estimate.mean().tail<2>();
    double const expected = d.dot(cov.bottomRightCorner<2, 2>().ldlt().solve(d));

    auto const value = Emrys::nees<Rate>(truth, estimate);
    ASSERT_TRUE(value);
    EXPECT_NEAR(*value, expected, 1e-13);
    EXPECT_NEAR(Emrys::nees(truth.tail<2>(), estimate.marginal<Rate>()).value(), expected, 1e-13);
    EXPECT_NEAR(Emrys::nees<Rate>(truth, Emrys::toSqrt(estimate).value()).value(), expected, 1e-12);
    EXPECT_NEAR(Emrys::nees<Rate>(truth, Emrys::toInfo(estimate).value()).value(), expected, 1e-12);
    EXPECT_NEAR(Emrys::nees<Rate>(truth, Emrys::toSqrtInfo(estimate).value()).value(), expected, 1e-12);

    auto monitor = Emrys::NeesMonitor<2>{};
    monitor.add<Rate>(truth, estimate);
    EXPECT_EQ(monitor.degreesOfFreedom(), 2);
    EXPECT_EQ(monitor.sum(), value.value());
}

// A block of one coordinate is a vector of one entry, whose index alone is a scalar: nees<Path>()
// and add<Path>() read it as the block of two above, with one degree of freedom.
TEST(Nees, OfABlockOfOneCoordinate)
{
    auto const cov = Eigen::Matrix3d{{2, 0.3, 0.1}, {0.3, 1, 0.2}, {0.1, 0.2, 0.5}};
    auto const estimate = Emrys::GaussianParams<Track>{Track{}, Eigen::Vector3d{1, -2, 0.5}, cov};
    auto const truth = Eigen::Vector3d{1.5, -1, 0.3};
    double const expected = 0.5 * 0.5 / 2;

    auto const value = Emrys::nees<Range>(truth, estimate);
    ASSERT_TRUE(value);
    EXPECT_NEAR(*value, expected, 1e-13);

    auto monitor = Emrys::NeesMonitor<1>{};
    monitor.add<Range>(truth, estimate);
    EXPECT_EQ(monitor.degreesOfFreedom(), 1);
    EXPECT_EQ(monitor.sum(), value.value());
}

// A covariance that isn't positive definite has no NEES, and says why.
TEST(Nees, NeedsAPositiveDefiniteCovariance)
{
    auto const broken =
        Emrys::GaussianParams<Emrys::Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d{{1, 2}, {2, 1}}};
    auto const value = Emrys::nees(Eigen::Vector2d{1, 0}, broken);
    ASSERT_FALSE(value);
    EXPECT_EQ(value.error(), Emrys::GaussianError::NotPositiveDefinite);
}

// A block whose marginal fails has no NEES: an information form of zero precision has no Schur
// complement to give, and a covariance of a negative definite selection no Cholesky factor. The
// monitor adds NaN for either, as it does for a whole estimate without one.
TEST(Nees, OfABlockNeedsItsMarginal)
{
    auto const truth = Eigen::Vector3d{1.5, -1, 0.3};
    auto const flat =
        Emrys::InfoGaussianParams<Track>{Eigen::Vector3d::Zero(), Eigen::Matrix3d::Zero(), Eigen::Vector3d::Zero()};
    EXPECT_FALSE(Emrys::nees<Rate>(truth, flat));
    auto monitor = Emrys::NeesMonitor<2>{};
    monitor.add<Rate>(truth, flat);
    EXPECT_EQ(monitor.verdict(0.99).error(), Emrys::NumericError::NonFinite);

    struct Tracks : Emrys::Repeated<Rate, 4>
    {
        using Repeated::Repeated;
    };

    using Scene = Emrys::Composite<Range, Tracks>;
    auto const broken = Emrys::GaussianParams<Scene>{
        Scene{Range{}, Tracks{Rate{}, 2}},
        Eigen::VectorXd::Zero(5),
        -Eigen::MatrixXd::Identity(5, 5)
    };
    Eigen::VectorXd const at = Eigen::VectorXd::Ones(5);
    EXPECT_EQ(Emrys::nees<Tracks>(at, broken, 1).error(), Emrys::GaussianError::NotPositiveDefinite);
    auto selected = Emrys::NeesMonitor<2>{};
    selected.add<Tracks>(at, broken, 1);
    EXPECT_EQ(selected.count(), 1);
    EXPECT_EQ(selected.verdict(0.99).error(), Emrys::NumericError::NonFinite);
}

// The NEES monitor shares the NIS monitor's window, adds each estimate's NEES with its difference
// dimension as the degrees of freedom, and adds NaN for an estimate without one, which leaves
// the monitor with no verdict until it leaves the window.
TEST(NeesMonitor, AddsEachEstimateWithItsDimension)
{
    auto const estimate = makeEstimate();
    auto const truth = Eigen::Vector3d{1.5, -1, 0.3};
    auto monitor = Emrys::NeesMonitor<2>{};
    monitor.add(truth, estimate);
    EXPECT_EQ(monitor.count(), 1);
    EXPECT_EQ(monitor.degreesOfFreedom(), 3);
    EXPECT_EQ(monitor.sum(), Emrys::nees(truth, estimate).value());
    EXPECT_EQ(monitor.verdict(0.99), Emrys::Consistency::Consistent);
    EXPECT_EQ(monitor.confidence(), chiSquaredCdf<double>(monitor.sum(), 3));

    auto const broken = Emrys::GaussianParams<Emrys::Linear<3>>{Eigen::Vector3d::Zero(), -Eigen::Matrix3d::Identity()};
    monitor.add(truth, broken);
    EXPECT_EQ(monitor.confidence().error(), Emrys::NumericError::NonFinite);
    EXPECT_EQ(monitor.verdict(0.99).error(), Emrys::NumericError::NonFinite);
    monitor.add(truth, estimate);
    monitor.add(truth, estimate);
    EXPECT_EQ(monitor.verdict(0.99), Emrys::Consistency::Consistent);
    EXPECT_EQ(monitor.degreesOfFreedom(), 6);
}

namespace
{

/** Six innovations in two coordinates, each with its own covariance. */
std::vector<Emrys::Innovation<Emrys::Linear<2>>>
makeInnovations()
{
    auto innovations = std::vector<Emrys::Innovation<Emrys::Linear<2>>>{};
    for (int k = 0; k < 6; ++k)
    {
        double const t = double(k);
        auto const residual = Eigen::Vector2d{std::sin(1.0 + 2.0 * t), std::cos(0.5 + 3.0 * t)};
        auto const cov = Eigen::Matrix2d{{1.0 + 0.2 * t, 0.3}, {0.3, 2.0 - 0.1 * t}};
        innovations.emplace_back(residual, cov);
    }
    return innovations;
}

}  // namespace

// The monitor's autocorrelation at each lag is that of the innovations whitened by the Cholesky
// factors of their covariances, computed here in plain Eigen; the per-lag bound is z / sqrt(N_l)
// with z^2 the chi-squared quantile of one degree of freedom; the statistic is the sum of
// N_l rho_l^2 and its bound the chi-squared quantile with a degree of freedom per lag; and reset()
// forgets every innovation.
TEST(WhitenessMonitor, IsTheAutocorrelationOfTheWhitenedInnovations)
{
    auto const innovations = makeInnovations();
    auto whitened = std::vector<Eigen::Vector2d>{};
    for (auto const & innovation : innovations)
    {
        Eigen::Matrix2d const lower = innovation.covarianceLower().llt().matrixL();
        whitened.push_back(lower.triangularView<Eigen::Lower>().solve(innovation.residual()));
    }
    auto const byHand = [&](std::size_t lag) {
        double products = 0;
        double earlier = 0;
        double later = 0;
        for (std::size_t k = lag; k < whitened.size(); ++k)
        {
            products += whitened[k - lag].dot(whitened[k]);
            earlier += whitened[k - lag].squaredNorm();
            later += whitened[k].squaredNorm();
        }
        return products / std::sqrt(earlier * later);
    };

    auto monitor = Emrys::WhitenessMonitor<Emrys::Linear<2>, 3>{};
    EXPECT_EQ(monitor.autocorrelation(1).error(), Emrys::NumericError::Empty);
    EXPECT_EQ(monitor.verdict(0.99).error(), Emrys::NumericError::Empty);
    for (std::size_t k = 0; k < 3; ++k)
    {
        monitor.add(innovations[k]);
    }
    // Three innovations give pairs at lags 1 and 2 but none at lag 3.
    EXPECT_TRUE(monitor.autocorrelation(2));
    EXPECT_EQ(monitor.autocorrelation(3).error(), Emrys::NumericError::Empty);
    EXPECT_EQ(monitor.statistic().error(), Emrys::NumericError::Empty);
    EXPECT_EQ(monitor.autocorrelationBound(3, 0.95).error(), Emrys::NumericError::Empty);
    for (std::size_t k = 3; k < innovations.size(); ++k)
    {
        monitor.add(innovations[k]);
    }
    EXPECT_EQ(monitor.count(), 6);

    double statistic = 0;
    for (Eigen::Index lag = 1; lag <= 3; ++lag)
    {
        double const rho = byHand(std::size_t(lag));
        double const pairs = double((6 - lag) * 2);
        EXPECT_NEAR(monitor.autocorrelation(lag).value(), rho, 1e-14);
        EXPECT_NEAR(
            monitor.autocorrelationBound(lag, 0.95).value(),
            std::sqrt(chiSquaredQuantile<double>(0.95, 1) / pairs),
            1e-14
        );
        statistic += pairs * rho * rho;
    }
    EXPECT_NEAR(monitor.statistic().value(), statistic, 1e-13);
    EXPECT_NEAR(monitor.bound(0.99), chiSquaredQuantile<double>(0.99, 3), 1e-14);
    auto const expected = statistic > monitor.bound(0.99) ? Emrys::Whiteness::Correlated : Emrys::Whiteness::White;
    EXPECT_EQ(monitor.verdict(0.99), expected);

    monitor.reset();
    EXPECT_EQ(monitor.count(), 0);
    EXPECT_EQ(monitor.autocorrelation(1).error(), Emrys::NumericError::Empty);
}

// A sequence that repeats its innovation is perfectly correlated, rho = 1 at every lag, and one that
// alternates its sign has rho = -1 at lag 1: both are Correlated. In one coordinate, whose ring of
// innovations is a single row.
TEST(WhitenessMonitor, FindsARepeatedInnovationCorrelated)
{
    auto const check = [](double sign) {
        auto monitor = Emrys::WhitenessMonitor<Emrys::Linear<1>, 2>{};
        for (int k = 0; k < 20; ++k)
        {
            double const value = k % 2 == 0 ? 1.0 : sign;
            monitor.add(
                Emrys::Innovation<Emrys::Linear<1>>{
                    Eigen::Matrix<double, 1, 1>{value},
                    Eigen::Matrix<double, 1, 1>{4.0}
                }
            );
        }
        EXPECT_NEAR(monitor.autocorrelation(1).value(), sign, 1e-15);
        EXPECT_NEAR(monitor.autocorrelation(2).value(), 1.0, 1e-15);
        EXPECT_EQ(monitor.verdict(0.999), Emrys::Whiteness::Correlated);
    };
    check(1.0);
    check(-1.0);
}

// An innovation whose covariance doesn't factorize is added as NaN, which leaves the monitor with
// no autocorrelation or verdict until reset(), while the bounds, which read no innovation, remain.
TEST(WhitenessMonitor, NonFiniteUntilReset)
{
    auto monitor = Emrys::WhitenessMonitor<Emrys::Linear<2>, 1>{};
    for (auto const & innovation : makeInnovations())
    {
        monitor.add(innovation);
    }
    EXPECT_TRUE(monitor.verdict(0.99));
    monitor.add(Emrys::Innovation<Emrys::Linear<2>>{Eigen::Vector2d{1, 0}, Eigen::Matrix2d{{1, 2}, {2, 1}}});
    for (auto const & innovation : makeInnovations())
    {
        monitor.add(innovation);
    }
    EXPECT_EQ(monitor.autocorrelation(1).error(), Emrys::NumericError::NonFinite);
    EXPECT_EQ(monitor.verdict(0.99).error(), Emrys::NumericError::NonFinite);
    EXPECT_TRUE(monitor.autocorrelationBound(1, 0.99));
    monitor.reset();
    for (auto const & innovation : makeInnovations())
    {
        monitor.add(innovation);
    }
    EXPECT_TRUE(monitor.verdict(0.99));
}

// A monitor in float computes in float, and one over a resizable space sizes its innovations by the
// space it is given.
TEST(WhitenessMonitor, InFloatAndOverAResizableSpace)
{
    auto monitor = Emrys::WhitenessMonitor<Emrys::Linear<1>, 1, float>{};
    static_assert(std::is_same_v<decltype(monitor.statistic()), std::expected<float, Emrys::NumericError>>);
    monitor.add(
        Emrys::Innovation<Emrys::Linear<1>, float>{Eigen::Matrix<float, 1, 1>{1.0f}, Eigen::Matrix<float, 1, 1>{1.0f}}
    );
    monitor.add(
        Emrys::Innovation<Emrys::Linear<1>, float>{Eigen::Matrix<float, 1, 1>{-2.0f}, Eigen::Matrix<float, 1, 1>{4.0f}}
    );
    EXPECT_NEAR(monitor.autocorrelation(1).value(), -1.0f, 1e-6f);

    struct Ranges : Emrys::Repeated<Emrys::Linear<1>, 4>
    {
        using Repeated::Repeated;
    };

    auto const space = Ranges{Emrys::Linear<1>{}, 3};
    auto resizable = Emrys::WhitenessMonitor<Ranges, 1>{space};
    Eigen::VectorXd const residual = Eigen::VectorXd::LinSpaced(3, 1.0, 2.0);
    Eigen::MatrixXd const cov = Eigen::MatrixXd::Identity(3, 3);
    resizable.add(Emrys::Innovation<Ranges>{residual, cov});
    resizable.add(Emrys::Innovation<Ranges>{residual, cov});
    EXPECT_NEAR(resizable.autocorrelation(1).value(), 1.0, 1e-15);
    EXPECT_NEAR(
        resizable.autocorrelationBound(1, 0.95).value(),
        std::sqrt(chiSquaredQuantile<double>(0.95, 1) / 3.0),
        1e-14
    );
}
