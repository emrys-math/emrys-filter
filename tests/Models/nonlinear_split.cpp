// splitCounts(), chooseSplit(), and upkeep::splitByNonlinearity() of Models/NonlinearSplit.h ([splitting-hooks]),
// the binomial Gaussian mixture filter of Raitoharju, Ali-Löytty, and Piché (2015): Algorithm 1's counts on chosen
// curvatures, within the nonlinearity limit and, when that costs too many, within the component budget; the split a
// range measurement calls for runs across the line of sight, by the Hessian at the mean and by the sigma points; the
// action shares the budget by weight and leaves the mixture as it was on an error; and on the paper's 2D range case
// (Appendix 4) the split mixture's posterior mean comes closer to the true one, from a grid, as the limit tightens,
// and at the paper's limit is under half as far as the UKF's; and after a precise range and a coarse bearing the
// extended Kalman filter, inconsistent whole, is consistent split. The refusals are cases in compile_errors.cpp.

#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/NonlinearSplit.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <utility>

namespace methods = Emrys::methods;

using Emrys::GaussianParams;
using Emrys::Linear;

namespace
{

using Plane = Linear<2>;
using Counts = Eigen::Matrix<Eigen::Index, 2, 1>;

// The nonlinearity left after splitting along directions of the given curvatures into the given counts.
[[nodiscard]] double
remaining(Eigen::Vector2d const & curvatures, Counts const & counts)
{
    return (curvatures.array() / counts.cast<double>().array()).square().sum();
}

// The range from the origin, with unit noise variance, as the paper's 2D range case measures it.
[[nodiscard]] auto
makeRange()
{
    auto const range = []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(x.squaredNorm())};
    };
    return Emrys::measurementModel(range, Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{1.0}));
}

// The paper's 2D range prior: mean (5, 0), covariance diag(10, 1) rotated by theta.
[[nodiscard]] GaussianParams<Plane>
makeRangePrior(double theta)
{
    auto rotation = Eigen::Matrix2d{};
    rotation << std::cos(theta), std::sin(theta), -std::sin(theta), std::cos(theta);
    Eigen::Matrix2d const covariance = rotation * Eigen::Vector2d{10.0, 1.0}.asDiagonal() * rotation.transpose();
    return {Eigen::Vector2d{5.0, 0.0}, covariance};
}

}  // namespace

TEST(NonlinearSplit, CountsFollowAlgorithm1)
{
    // A flat direction takes one child, and the curved one takes the count that brings it to the limit.
    EXPECT_EQ(Emrys::splitCounts(Eigen::Vector2d{0.0, 2.0}, 1.0, 100), (Counts{1, 2}));
    // From the flattest: 1 takes ceil(sqrt(2)) = 2, leaving 0.75 of the limit, and 3 takes ceil(3 / sqrt(0.75)) = 4.
    Eigen::Vector2d const curvatures{1.0, 3.0};
    Counts const counts = Emrys::splitCounts(curvatures, 1.0, 100);
    EXPECT_EQ(counts, (Counts{2, 4}));
    EXPECT_LE(remaining(curvatures, counts), 1.0);
    // The order of the curvatures is theirs, and the sign of a curvature doesn't matter.
    EXPECT_EQ(Emrys::splitCounts(Eigen::Vector2d{-3.0, 1.0}, 1.0, 100), (Counts{4, 2}));
    // Within a budget of 4, the counts are proportional to the curvatures: 1 * sqrt(4/3) rounds down to 1, and the
    // other takes what is left.
    EXPECT_EQ(Emrys::splitCounts(curvatures, 1.0, 4), (Counts{1, 4}));
    EXPECT_EQ(Emrys::splitCounts(curvatures, 1.0, 1), (Counts{1, 1}));
    // A looser limit asks for fewer children.
    EXPECT_EQ(Emrys::splitCounts(curvatures, 4.0, 100), (Counts{1, 2}));
    // Equal curvatures keep their order: 2 takes ceil(2 sqrt(2)) = 3, leaving 5/9 of the limit, and so does the other.
    EXPECT_EQ(Emrys::splitCounts(Eigen::Vector2d{2.0, 2.0}, 1.0, 100), (Counts{3, 3}));
    // Within a budget, a flat direction keeps one child and the curved ones share the budget as above.
    EXPECT_EQ(Emrys::splitCounts(Eigen::Vector3d{0.0, 1.0, 3.0}, 1.0, 4), (Eigen::Matrix<Eigen::Index, 3, 1>{1, 1, 4}));
}

TEST(NonlinearSplit, CountsStayWithinTheBudget)
{
    std::mt19937_64 rng{3};
    std::normal_distribution<double> normal;
    for (int trial = 0; trial < 200; ++trial)
    {
        Eigen::Matrix<double, 4, 1> const curvatures{5 * normal(rng), 5 * normal(rng), normal(rng), 0.1 * normal(rng)};
        for (Eigen::Index limit : {1, 2, 9, 81})
        {
            auto const counts = Emrys::splitCounts(curvatures, 0.25, limit);
            EXPECT_GE(counts.minCoeff(), 1);
            EXPECT_LE(counts.prod(), limit) << trial;
        }
        auto const unbounded = Emrys::splitCounts(curvatures, 0.25, 1'000'000'000);
        EXPECT_LE((curvatures.array() / unbounded.cast<double>().array()).square().sum(), 0.25 * (1 + 1e-12));
    }
}

TEST(NonlinearSplit, ARangeIsSplitAcrossTheLineOfSight)
{
    // At (5, 0) the range's Hessian is diag(0, 1/5): curved across the line of sight alone. With the prior wide
    // across it, L^T H L = diag(0, 2), a nonlinearity of 4, and two children across it bring it to 1.
    auto const range = makeRange();
    auto const across = makeRangePrior(std::numbers::pi / 2);
    auto const exact = Emrys::chooseSplit(across, range, 1.0, 16, Emrys::hessiansAtMean()).value();
    EXPECT_NEAR(exact.nonlinearity, 4.0, 1e-9);
    EXPECT_EQ(exact.size(), 2);
    Eigen::Index const split = exact.counts(0) > 1 ? 0 : 1;
    EXPECT_EQ(exact.counts(split), 2);
    EXPECT_NEAR(std::abs(exact.root.col(split).normalized()(1)), 1.0, 1e-9);
    // The root is a root of the covariance.
    EXPECT_LT((exact.root * exact.root.transpose() - across.covariance().value()).norm(), 1e-9);

    // The differences at the sigma points take in the function a standard deviation out, where the range bends less,
    // and choose the same split.
    auto const sigma = Emrys::chooseSplit(across, range, 1.0, 16).value();
    EXPECT_EQ(sigma.size(), 2);
    EXPECT_NEAR(sigma.nonlinearity, 4.0, 1.0);

    // Along the line of sight the prior is wide where the range is straight: no split.
    auto const along = makeRangePrior(0.0);
    auto const straight = Emrys::chooseSplit(along, range, 1.0, 16, Emrys::hessiansAtMean()).value();
    EXPECT_NEAR(straight.nonlinearity, 0.04, 1e-9);
    EXPECT_EQ(straight.size(), 1);
}

TEST(NonlinearSplit, TheActionSharesTheBudgetByWeight)
{
    auto const range = makeRange();
    auto const prior = makeRangePrior(std::numbers::pi / 2);
    auto mixture = Emrys::GaussianMixtureParams<Plane>{};
    mixture.add(std::log(0.75), prior);
    mixture.add(std::log(0.2), prior);
    mixture.add(std::log(0.05), prior);
    // Shares of 8: 6, 1.6, and 0.4. The first splits as it would alone, the second's limit of one leaves it, and so
    // does the third's.
    auto const split = Emrys::upkeep::splitByNonlinearity(range, 0.1, 8);
    static_assert(Emrys::UpkeepOperation<decltype(split), Emrys::GaussianMixtureParams<Plane>>);
    auto const before = mixture.toDensity().value().moments();
    ASSERT_TRUE(split(mixture).value());
    auto const alone = Emrys::chooseSplit(prior, range, 0.1, 6).value();
    EXPECT_EQ(mixture.size(), alone.size() + 2);
    EXPECT_LE(alone.size(), 6);
    auto const after = mixture.toDensity().value().moments();
    EXPECT_LT((after.mean() - before.mean()).norm(), 1e-9);
    EXPECT_LT((after.covarianceLower() - before.covarianceLower()).norm(), 1e-9);

    // A component without a Cholesky factor stops the action before it splits anything.
    auto broken = Emrys::GaussianMixtureParams<Plane>{};
    broken.add(std::log(0.5), prior);
    broken.add(std::log(0.5), Eigen::Vector2d{5.0, 0.0}, Eigen::Matrix2d::Zero());
    auto const result = split(broken);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error(), Emrys::NumericError::NotPositiveDefinite);
    EXPECT_EQ(broken.size(), 2);

    // A mixture whose weights are all zero has no shares to give.
    auto weightless = Emrys::GaussianMixtureParams<Plane>{};
    weightless.add(-std::numeric_limits<double>::infinity(), prior);
    EXPECT_EQ(split(weightless).error(), Emrys::NumericError::ZeroSum);

    // chooseSplit() of a component without a Cholesky factor says so.
    auto const flat = GaussianParams<Plane>{Eigen::Vector2d{5.0, 0.0}, Eigen::Matrix2d::Zero()};
    EXPECT_EQ(
        Emrys::chooseSplit(flat, range, 0.1, 8, Emrys::hessiansAtMean()).error(),
        Emrys::NumericError::NotPositiveDefinite
    );
}

namespace
{

// The posterior mean of the range case on a grid: the prior times the likelihood, over 6 standard deviations of the
// prior on each axis of its root.
[[nodiscard]] Eigen::Vector2d
gridPosteriorMean(GaussianParams<Plane> const & prior, double z)
{
    Eigen::Matrix2d const covariance = prior.covariance().value();
    Eigen::Matrix2d const root = covariance.llt().matrixL();
    int const half = 150;
    double const step = 6.0 / half;
    double total = 0;
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    for (int i = -half; i <= half; ++i)
    {
        for (int j = -half; j <= half; ++j)
        {
            Eigen::Vector2d const u{i * step, j * step};
            Eigen::Vector2d const x = prior.mean() + root * u;
            double const residual = z - x.norm();
            double const weight = std::exp(-0.5 * u.squaredNorm() - 0.5 * residual * residual);
            total += weight;
            mean += weight * x;
        }
    }
    return mean / total;
}

}  // namespace

TEST(NonlinearSplit, TheSplitMixturesPosteriorMeanConvergesOnThePapersRangeCase)
{
    // Appendix 4, 2D range: the prior's long axis at a random angle, a truth drawn from it, and its range measured
    // with unit noise. The UKF (alpha = 0.5, beta = 2, kappa = 0) updates the prior whole; the BinoGMF splits it
    // first, into at most 81 components with each of a sequence of nonlinearity limits, among them the paper's
    // BinoGMF64's 0.25, then updates each child by the same UKF. The mean residual, from the grid's posterior mean, is
    // summed over the cases.
    auto const range = makeRange();
    auto const motion = Emrys::fixedStep(
        Emrys::processModel(
            Emrys::affine(Eigen::Matrix2d{Eigen::Matrix2d::Identity()}),
            Emrys::additiveNoise(Eigen::Matrix2d{Eigen::Matrix2d::Identity()})
        ),
        1.0
    );
    double const limits[] = {4.0, 1.0, 0.25, 0.0625, 0.01};
    int const cases = 40;
    double ukfResidual = 0;
    double splitResidual[5] = {};
    double splitSize[5] = {};
    std::mt19937_64 rng{2015};
    std::uniform_real_distribution<double> angle{0, 2 * std::numbers::pi};
    std::normal_distribution<double> normal;
    for (int c = 0; c < cases; ++c)
    {
        auto const prior = makeRangePrior(angle(rng));
        Eigen::Matrix2d const root = prior.covariance().value().llt().matrixL();
        Eigen::Vector2d const truth = prior.mean() + root * Eigen::Vector2d{normal(rng), normal(rng)};
        double const z = truth.norm() + normal(rng);
        Eigen::Vector2d const posterior = gridPosteriorMean(prior, z);
        auto const fix = Emrys::observe(methods::unscented<0.5>(), range, Eigen::Matrix<double, 1, 1>{z});

        auto mixture = Emrys::GaussianMixtureParams<Plane>{};
        mixture.add(0.0, prior);
        auto ukf = Emrys::GaussianMixtureFilter{motion, mixture};
        ASSERT_TRUE(ukf.update(fix));
        ukfResidual += (ukf.state().toDensity().value().moments().mean() - posterior).norm();

        for (int l = 0; l < 5; ++l)
        {
            auto const split = Emrys::upkeep::splitByNonlinearity(range, limits[l], 81);
            auto binomial = Emrys::GaussianMixtureFilter{motion, mixture};
            ASSERT_TRUE(split(binomial.state()));
            EXPECT_LE(binomial.state().size(), 81);
            splitSize[l] += double(binomial.state().size());
            ASSERT_TRUE(binomial.update(fix));
            splitResidual[l] += (binomial.state().toDensity().value().moments().mean() - posterior).norm();
        }
    }
    // A limit above every case's nonlinearity splits nothing and is the UKF; each tighter one splits into more
    // components and comes closer, and at the paper's 0.25 the residual is under half the UKF's.
    EXPECT_NEAR(splitResidual[0], ukfResidual, 1e-12);
    for (int l = 1; l < 5; ++l)
    {
        EXPECT_LT(splitResidual[l], splitResidual[l - 1]) << limits[l];
        EXPECT_GT(splitSize[l], splitSize[l - 1]) << limits[l];
    }
    EXPECT_LT(splitResidual[2], 0.5 * ukfResidual) << splitResidual[2] / cases << " against " << ukfResidual / cases;
}

namespace
{

// The NEES per dimension of the collapsed posterior after a precise range and then a coarse bearing, each a scalar
// model with its own noise and updated after the other (section 4.2), by method, averaged over independent runs from
// a prior wide across the line of sight: first without splitting, then splitting before each update.
template <typename Method>
[[nodiscard]] std::pair<double, double>
rangeBearingNees(Method const & method)
{
    auto const range = []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(x.squaredNorm())};
    };
    auto const bearing = []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 1, 1>{Eigen::numext::atan2(x(1), x(0))};
    };
    double const rangeSd = 0.1;
    double const bearingSd = 0.5;
    auto const ranged =
        Emrys::measurementModel(range, Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{rangeSd * rangeSd}));
    auto const beared =
        Emrys::measurementModel(bearing, Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{bearingSd * bearingSd}));
    auto const motion = Emrys::fixedStep(
        Emrys::processModel(
            Emrys::affine(Eigen::Matrix2d{Eigen::Matrix2d::Identity()}),
            Emrys::additiveNoise(Eigen::Matrix2d{Eigen::Matrix2d::Identity()})
        ),
        1.0
    );
    auto const prior = GaussianParams<Plane>{Eigen::Vector2d{10.0, 0.0}, Eigen::Vector2d{1.0, 25.0}.asDiagonal()};
    Eigen::Matrix2d const root = prior.covariance().value().llt().matrixL();
    auto const splitForRange = Emrys::upkeep::splitByNonlinearity(ranged, 0.25, 64);
    auto const splitForBearing = Emrys::upkeep::splitByNonlinearity(beared, 0.25, 64);
    auto const nees = [](auto const & state, Eigen::Vector2d const & truth) {
        auto const moments = state.toDensity().value().moments();
        Eigen::Matrix2d const covariance = moments.covarianceLower().template selfadjointView<Eigen::Lower>();
        Eigen::Vector2d const error = truth - moments.mean();
        return error.dot(covariance.llt().solve(error));
    };
    std::mt19937_64 rng{36};
    std::normal_distribution<double> normal;
    int const runs = 400;
    double plain = 0;
    double split = 0;
    for (int run = 0; run < runs; ++run)
    {
        Eigen::Vector2d const truth = prior.mean() + root * Eigen::Vector2d{normal(rng), normal(rng)};
        auto const rangeFix =
            Emrys::observe(method, ranged, Eigen::Matrix<double, 1, 1>{truth.norm() + rangeSd * normal(rng)});
        auto const bearingFix = Emrys::observe(
            method,
            beared,
            Eigen::Matrix<double, 1, 1>{std::atan2(truth(1), truth(0)) + bearingSd * normal(rng)}
        );
        auto mixture = Emrys::GaussianMixtureParams<Plane>{};
        mixture.add(0.0, prior);

        auto whole = Emrys::GaussianMixtureFilter{motion, mixture};
        EXPECT_TRUE(whole.update(rangeFix) && whole.update(bearingFix));
        plain += nees(whole.state(), truth);

        auto binomial = Emrys::GaussianMixtureFilter{motion, mixture};
        EXPECT_TRUE(splitForRange(binomial.state()) && binomial.update(rangeFix));
        EXPECT_TRUE(splitForBearing(binomial.state()) && binomial.update(bearingFix));
        split += nees(binomial.state(), truth);
    }
    return {plain / (2 * runs), split / (2 * runs)};
}

}  // namespace

TEST(NonlinearSplit, RangeAndBearingAreConsistentWhenSplit)
{
    // The extended Kalman filter's posterior is far too confident: the precise range bends the posterior into an arc
    // that its linearization at the mean, across ten standard deviations of the range, cannot follow. Split first,
    // into children over which the range is nearly linear, its collapsed posterior is consistent: the collapse of a
    // mixture is not chi-squared, so its average is asked to be within a factor of 1.5 of 1, as in
    // examples/gaussian_mixture.cpp. The UKF's spread of points follows the arc well enough to be consistent here
    // whole, and stays so split.
    auto const [ekf, splitEkf] = rangeBearingNees(methods::linearized());
    EXPECT_GT(ekf, 10.0);
    EXPECT_GT(splitEkf, 1 / 1.5);
    EXPECT_LT(splitEkf, 1.5);
    auto const [ukf, splitUkf] = rangeBearingNees(methods::unscented<0.5>());
    EXPECT_LT(ukf, 1.5);
    EXPECT_GT(splitUkf, 1 / 1.5);
    EXPECT_LT(splitUkf, 1.5);
}