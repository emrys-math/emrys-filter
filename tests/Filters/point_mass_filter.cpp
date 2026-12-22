// PointMassFilter, the grid over the whole state ([rb-point-mass], [likelihood-measurements]): it matches the Bayes
// posterior with a shared and a per-point covariance, deduces its defaults without a covariance form, covers periodic
// and linear coordinates, and takes a measurement known only by its likelihood.

#include "Filters/rb_point_mass_problem.h"

using namespace EmrysTest::RbPointMass;

// A range to a beacon from a position alone, for a grid over the whole state.
auto
makePositionRange(double z, Eigen::Vector2d const & beacon)
{
    auto const range = Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).eval();
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(T(d.squaredNorm()))};
        },
        Emrys::reads(Emrys::path<Position>),
        additiveNoise(rangeNoise())
    );
    return observe(methods::linearized(), range, Vector1{z});
}

template <typename Covariance>
void
checkPointMassMatchesBayes()
{
    // With nothing left Gaussian, each cell's probability is the normalized product of the range
    // likelihoods at its center, and propagate changes nothing.
    using Whole = Composite<Position>;
    auto const grid = regularGrid<Whole, Position>(Eigen::Vector2d{-50, -50}, Eigen::Vector2d{5, 5}, {21, 21});
    auto filter = PointMassFilter{grid, Covariance{}};
    static_assert(std::is_same_v<
                  typename decltype(filter)::Base,
                  RbPointMassFilter<
                      std::remove_const_t<decltype(grid)>,
                      Emrys::NoProcessModel,
                      Covariance,
                      methods::Linearized>>);
    static_assert(decltype(filter)::StateType::ConditionalType::SpaceType::FixedValueDimension == 0);

    auto const truth = Eigen::Vector2d{17.3, -8.6};
    auto const errors = std::array<double, 4>{0.3, -0.5, 0.1, 0.7};
    Eigen::ArrayXd expected = Eigen::ArrayXd::Zero(grid.size());
    for (std::size_t b = 0; b < beacons.size(); ++b)
    {
        double const z = (truth - beacons[b]).norm() + errors[b];
        filter.propagate(timeStep);
        auto const result = filter.update(makePositionRange(z, beacons[b]));
        ASSERT_TRUE(result);
        EXPECT_TRUE(result->accepted);
        EXPECT_EQ(result->innovationSize(), 1);
        for (Eigen::Index c = 0; c < grid.size(); ++c)
        {
            double const r = z - (grid.center(c) - beacons[b]).norm();
            expected(c) += -0.5 * r * r / rangeVariance;
        }
    }
    expected -= expected.maxCoeff();
    expected = expected.exp() / expected.exp().sum();

    auto const & state = filter.state();
    ASSERT_EQ(state.size(), grid.size());
    for (Eigen::Index i = 0; i < state.size(); ++i)
    {
        EXPECT_NEAR(std::exp(state.logWeights()(i)), expected(state.cell(i)), 1e-12);
    }
    auto const estimate = state.toDensity()->collapsed();
    static_assert(std::is_same_v<typename decltype(estimate)::SpaceType, Whole>);
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    for (Eigen::Index c = 0; c < grid.size(); ++c)
    {
        mean += expected(c) * grid.center(c);
    }
    EXPECT_TRUE(estimate.mean().isApprox(mean, 1e-12));
    EXPECT_LT((estimate.mean() - truth).norm(), 5.0);
    EXPECT_TRUE(upkeep::pruneBelow(1e-9)(filter.state()).has_value());
    EXPECT_LT(state.size(), grid.size());
}

// With the grid covering the whole state, each cell's probability is the normalized product of the
// range likelihoods at its center, propagate() changes nothing, the collapsed mean is the
// probability-weighted center, and PruneBelow reduces the cell count.
TEST(PointMassFilter, MatchesTheBayesPosteriorWithSharedCovariance)
{
    checkPointMassMatchesBayes<SharedCovariance>();
}

// The same check as the shared-covariance test with a covariance per cell.
TEST(PointMassFilter, MatchesTheBayesPosteriorWithPerPointCovariance)
{
    checkPointMassMatchesBayes<PerPointCovariance>();
}

// PointMassFilter{grid} deduces the default model, covariance form, and method, is the filter that
// RbPointMassFilter{grid} deduces, and starts uniform.
TEST(PointMassFilter, DeducesTheDefaultsWithoutACovarianceForm)
{
    auto const grid =
        regularGrid<Composite<Position>, Position>(Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {2, 2});
    auto const filter = PointMassFilter{grid};
    static_assert(std::is_same_v<decltype(filter), PointMassFilter<std::remove_const_t<decltype(grid)>> const>);
    auto const full = RbPointMassFilter{grid};
    static_assert(std::is_same_v<std::remove_const_t<decltype(full)>, decltype(filter)::Base>);
    EXPECT_NEAR(filter.state().logWeights().exp().sum(), 1.0, 1e-15);
    auto copy = full;
    EXPECT_EQ(&copy.model(), &std::as_const(copy).model());
}

// On a grid over a heading and a speed, a heading fix near the wrap gathers the probability
// on both ends of the axis and the collapsed heading is their circular mean.
TEST(PointMassFilter, CoversPeriodicAndLinearCoordinates)
{
    // A heading and a speed, gridded over the full circle and [0, 10): a heading fix near the wrap
    // gathers the probability on both sides of it, and the estimate's heading is their circular
    // mean rather than the average of the grid's ends.
    struct Heading : RadiansPi<>
    {};

    struct Speed : Linear<1>
    {};

    struct Motion : Composite<Heading, Speed>
    {};

    double const step = 2 * pi / 72;
    auto const grid =
        regularGrid<Composite<Motion>, Motion>(Eigen::Vector2d{-pi, 0.25}, Eigen::Vector2d{step, 0.5}, {72, 20});
    auto filter = PointMassFilter{grid, PerPointCovariance{}};
    double const heading = pi - 0.02;
    // The heading is measured in a periodic space, which wraps the residual.
    auto const motion = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 2, 1>{Emrys::block<Heading>(inSpace, x)(0), Emrys::block<Speed>(inSpace, x)(0)};
        },
        Emrys::reads(Emrys::path<Heading>, Emrys::path<Speed>),
        Emrys::outputSpace(Motion{}),
        additiveNoise(
            GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Vector2d{0.01, 0.04}.asDiagonal().toDenseMatrix()}
        )
    );
    auto const fix = observe(methods::linearized(), motion, Eigen::Vector2d{heading, 3.1});
    ASSERT_TRUE(filter.update(fix));
    ASSERT_TRUE(filter.update(fix));

    auto const & state = filter.state();
    auto const hWeights = state.marginal<GridAxis<Heading>>();
    auto const h = hWeights.toDensity().value();
    EXPECT_TRUE(h.mostProbable() == 0 || h.mostProbable() == 71);
    EXPECT_GT(h.probabilities()(0) + h.probabilities()(71), 0.5);
    auto const estimate = state.toDensity()->collapsed();
    EXPECT_NEAR(std::abs(estimate.mean()(0)), pi, 0.05);
    EXPECT_NEAR(estimate.mean()(1), 3.1, 0.2);
    EXPECT_LT(estimate.covarianceLower()(0, 0), 0.05);
}

// A range known only by its likelihood, a quantization triangle convolved with Gaussian noise,
// takes a PointMassFilter to the Bayes posterior over the grid: each cell's probability is the
// normalized product of the likelihoods at its center, by quadrature of the convolution, and the
// evidence the sum of the updates'. The cells far from every range, where the likelihood
// underflows to zero, are removed. The result has NIS NaN and no innovation, and both covariance
// forms give the same weights to rounding.
TEST(PointMassFilter, TakesAMeasurementKnownOnlyByItsLikelihood)
{
    auto const grid =
        regularGrid<Composite<Position>, Position>(Eigen::Vector2d{-50, -50}, Eigen::Vector2d{5, 5}, {21, 21});
    Eigen::ArrayXd logPosterior = Eigen::ArrayXd::Constant(grid.size(), -std::log(double(grid.size())));
    for (auto const & range : quantizedRanges(Eigen::Vector2d{17.3, -8.6}))
    {
        for (Eigen::Index c = 0; c < grid.size(); ++c)
        {
            logPosterior(c) +=
                std::log(triangleGaussianDensityByQuadrature(range.z - (grid.center(c) - range.beacon).norm()));
        }
    }
    double const evidence = std::log(logPosterior.exp().sum());
    Eigen::ArrayXd const expected = (logPosterior - evidence).exp();
    auto const shared = checkPointMassTakesALikelihood<SharedCovariance>(expected, evidence);
    auto const perPoint = checkPointMassTakesALikelihood<PerPointCovariance>(expected, evidence);
    EXPECT_LT((shared - perPoint).abs().maxCoeff(), 1e-14);
}
