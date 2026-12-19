// RbPointMassFilter with a hybrid per cell ([rb-point-mass], [switching-models], [imm]): an IMM update given a block
// matches the update with the block known, hybrid cells match an IMM filter per cell, a GridGaussian holds a hybrid
// per cell, and setState() replaces the state with one over another grid, after which the steps equal those of a
// filter made on that grid.

#include "Filters/rb_point_mass_problem.h"

using namespace EmrysTest::RbPointMass;

namespace
{

struct Steady
{};

struct Wander
{};

// The clock either holds its drift or wanders, and leaves either at the rate 0.1 per unit of time.
struct Clock : Emrys::Named<Steady, Wander>
{};

auto
makeChain()
{
    return ContinuousTimeMarkovChain<Clock>::persistent(0.1);
}

auto
makeMotion()
{
    return Emrys::byMode<Clock>(
        Emrys::when<Steady>(ConstantVelocity<Bias, Drift>{biasDensity}),
        Emrys::when<Wander>(ConstantVelocity<Bias, Drift>{1.0})
    );
}

auto
makeSwitching()
{
    return Emrys::SwitchingModel{makeChain(), makeMotion()};
}

Emrys::HybridGaussianParams<Rest, Clock>
initialHybrid()
{
    return {Emrys::CategoricalParams<Clock>::fromWeights(Clock{}, Eigen::Vector2d{0.7, 0.3}), initialRest()};
}

// A range clear of obstruction, or delayed by 2 m with variance 4, one component per value of Clock,
// for the noise by mode axis.
auto
delayedNoise()
{
    return additiveNoise(
        Emrys::byMode<Clock>(
            Emrys::when<Steady>(rangeNoise()),
            Emrys::when<Wander>(GaussianParams<Linear<1>>{Vector1{2.0}, Vector1{4.0}})
        )
    );
}

// makeRange() and makeRangeAt() with the delayed noise, by the mode axis Clock.
auto
makeDelayedRange(double z, Eigen::Vector2d const & beacon)
{
    auto const range = Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).eval();
            return Eigen::Matrix<T, 1, 1>{Eigen::numext::sqrt(T(d.squaredNorm())) + Emrys::block<Bias>(inSpace, x)(0)};
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Bias>),
        delayedNoise()
    );
    return observe(methods::linearized(), range, Vector1{z});
}

auto
makeDelayedRangeAt(double z, Eigen::Vector2d const & beacon, Eigen::Vector2d const & p)
{
    auto const range = Emrys::measurementModel(
        [r = (p - beacon).norm()]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{T(r) + Emrys::block<Bias>(inSpace, x)(0)};
        },
        Emrys::reads(Emrys::path<Bias>),
        delayedNoise()
    );
    return observe(methods::linearized(), range, Vector1{z});
}

// Whether two hybrids have the same normalized mode probabilities and the same Gaussian per mode.
void
expectSameHybrid(
    Emrys::HybridGaussianParams<Rest, Clock> const & actual,
    Emrys::HybridGaussianParams<Rest, Clock> const & expected,
    double tolerance
)
{
    auto const probabilities = [](auto const & hybrid) {
        Eigen::ArrayXd const logP = hybrid.modes().logWeights() - hybrid.modes().logTotalWeight().value();
        return Eigen::ArrayXd{logP.exp()};
    };
    EXPECT_LE((probabilities(actual) - probabilities(expected)).matrix().norm(), tolerance);
    for (Eigen::Index m = 0; m < actual.size(); ++m)
    {
        EXPECT_LE((actual.conditional(m).mean() - expected.conditional(m).mean()).norm(), tolerance) << m;
        EXPECT_LE(
            (actual.conditional(m).covarianceLower() - expected.conditional(m).covarianceLower()).norm(),
            tolerance
        ) << m;
    }
}

}  // namespace

// ImmRecursion's update given a block is the IMM update of the hybrid over the rest with the block
// built into the measurement, plainly and by mode axis.
TEST(RbPointMassFilter, AnImmUpdateGivenABlockMatchesTheUpdateWithTheBlockKnown)
{
    auto recursion = Emrys::ImmRecursion<Gaussian<Rest>, decltype(makeSwitching())>{makeSwitching()};
    auto const p = Eigen::Vector2d{12, -7};
    double const z = 55.0;

    auto viaGiven = initialHybrid();
    auto viaKnown = initialHybrid();
    auto const givenResult = recursion.update(viaGiven, makeRange(z, beacons[0]), given<Position>(State{}, p));
    auto const knownResult = recursion.update(viaKnown, makeRangeAt(z, beacons[0], p));
    ASSERT_TRUE(givenResult && knownResult);
    EXPECT_TRUE(givenResult->accepted);
    EXPECT_NEAR(givenResult->logLikelihood(), knownResult->logLikelihood(), 1e-12);
    expectSameHybrid(viaGiven, viaKnown, 1e-12);

    auto axisGiven = initialHybrid();
    auto axisKnown = initialHybrid();
    auto const axisGivenResult = recursion.update(
        axisGiven,
        makeDelayedRange(z + 1.5, beacons[0]),
        given<Position>(State{}, p),
        reductions::collapse()
    );
    auto const axisKnownResult = recursion.update(axisKnown, makeDelayedRangeAt(z + 1.5, beacons[0], p));
    ASSERT_TRUE(axisGivenResult && axisKnownResult);
    EXPECT_NEAR(axisGivenResult->logLikelihood(), axisKnownResult->logLikelihood(), 1e-12);
    ASSERT_EQ(axisGivenResult->modes.size(), 2u);
    EXPECT_EQ(axisGivenResult->modes[1].branches[0].component, 1);
    expectSameHybrid(axisGiven, axisKnown, 1e-12);
}

// With a switching model, every cell holds a hybrid and is an IMM filter given its center: over six
// steps of ranges, alternately plain and delayed by mode axis, each cell's hybrid, log-likelihood, and
// NIS match an ImmFilter on the rest alone with the cell's position built into the measurement, and
// the cell probabilities match the sums of those filters' log-likelihoods.
TEST(RbPointMassFilter, HybridCellsMatchAnImmFilterPerCell)
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5});
    auto filter = RbPointMassFilter{makeChain(), makeMotion(), grid, initialHybrid()};
    static_assert(std::is_same_v<decltype(filter)::StateType::CovarianceType, PerPointCovariance>);
    static_assert(std::is_same_v<decltype(filter)::ConditionalType, Emrys::HybridGaussianParams<Rest, Clock>>);
    auto imm = std::vector<decltype(Emrys::ImmFilter{makeChain(), makeMotion(), initialHybrid()})>{};
    for (Eigen::Index c = 0; c < grid.size(); ++c)
    {
        imm.emplace_back(makeChain(), makeMotion(), initialHybrid());
    }
    Eigen::ArrayXd logLikelihoods = Eigen::ArrayXd::Zero(grid.size());

    auto const truth = Eigen::Vector2d{1.5, -2.0};
    for (int k = 0; k < 6; ++k)
    {
        std::size_t const b = std::size_t(k) % beacons.size();
        double const z = rangeFrom(truth, b, 1.0 + 0.1 * k) + 0.3 * std::sin(k) + (k == 3 ? 2.5 : 0.0);
        bool const byAxis = k % 2 == 1;
        filter.propagate(timeStep);
        auto const result =
            byAxis ? filter.update(makeDelayedRange(z, beacons[b])) : filter.update(makeRange(z, beacons[b]));
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->accepted);
        EXPECT_EQ(result->innovationSize(), 1);
        for (Eigen::Index c = 0; c < grid.size(); ++c)
        {
            auto & cellFilter = imm[std::size_t(c)];
            cellFilter.propagate(timeStep);
            auto const cell = byAxis ? cellFilter.update(makeDelayedRangeAt(z, beacons[b], grid.center(c)))
                                     : cellFilter.update(makeRangeAt(z, beacons[b], grid.center(c)));
            ASSERT_TRUE(cell) << c;
            EXPECT_NEAR(result->logLikelihoods()(c), cell->logLikelihood(), 1e-9) << c;
            Eigen::Index mode = 0;
            cellFilter.state().modes().logWeights().maxCoeff(&mode);
            EXPECT_NEAR(result->nis()(c), cell->modes[std::size_t(mode)].branches[0].nis(), 1e-9) << c;
            logLikelihoods(c) += cell->logLikelihood();
        }
    }
    Eigen::ArrayXd const expected =
        (logLikelihoods - logLikelihoods.maxCoeff()).exp() / (logLikelihoods - logLikelihoods.maxCoeff()).exp().sum();
    EXPECT_TRUE(filter.state().toCategorical().logWeights().exp().isApprox(expected, 1e-9));
    for (Eigen::Index c = 0; c < grid.size(); ++c)
    {
        expectSameHybrid(filter.state().conditional(c), imm[std::size_t(c)].state(), 1e-9);
    }
}

// A grid of hybrids sums its cells' modes in modes(), collapses each cell's hybrid in collapsed(),
// deduces PerPointCovariance from a hybrid conditional, and subdivides with each child holding its
// parent's hybrid.
TEST(GridGaussian, HoldsAHybridPerCell)
{
    auto const grid = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5});
    auto filter = RbPointMassFilter{makeChain(), makeMotion(), grid, initialHybrid()};
    filter.propagate(timeStep);
    ASSERT_TRUE(filter.update(makeRange(30.0, beacons[0])));
    filter.propagate(timeStep);
    ASSERT_TRUE(filter.update(makeDelayedRange(64.0, beacons[1])));
    auto const & state = filter.state();

    Eigen::Array2d expectedModes = Eigen::Array2d::Zero();
    Eigen::Vector2d restMean = Eigen::Vector2d::Zero();
    for (Eigen::Index i = 0; i < state.size(); ++i)
    {
        auto const & cell = state.conditional(i);
        double const weight = std::exp(state.logWeight(i));
        expectedModes += weight * (cell.modes().logWeights() - cell.modes().logTotalWeight().value()).exp();
        restMean += weight * cell.toDensity()->collapsed().mean();
    }
    auto const modes = state.modes();
    EXPECT_TRUE((modes.logWeights() - modes.logTotalWeight().value()).exp().isApprox(expectedModes, 1e-12));
    EXPECT_NEAR(expectedModes.sum(), 1.0, 1e-12);
    auto const collapsed = state.toDensity()->collapsed();
    EXPECT_TRUE(collapsed.mean().tail<2>().isApprox(restMean, 1e-12));

    auto const fromHybrid = GridGaussianParams{grid, initialHybrid()};
    static_assert(std::is_same_v<decltype(fromHybrid)::CovarianceType, PerPointCovariance>);
    static_assert(std::is_same_v<decltype(fromHybrid)::ConditionalType, Emrys::HybridGaussianParams<Rest, Clock>>);

    auto refined = state;
    EXPECT_TRUE(upkeep::subdivide(2)(refined));
    ASSERT_EQ(refined.size(), 4 * state.size());
    for (Eigen::Index i = 0; i < refined.size(); ++i)
    {
        auto const parent = state.find(state.grid().cells().value([&] {
            auto const child = refined.grid().cells().coordinates(refined.cell(i));
            return std::array<Eigen::Index, 2>{child[0] / 2, child[1] / 2};
        }()));
        ASSERT_TRUE(parent) << i;
        expectSameHybrid(refined.conditional(i), state.conditional(*parent), 0.0);
    }
    EXPECT_TRUE(refined.toDensity()->collapsed().mean().tail<2>().isApprox(restMean, 1e-12));
}

// setState() replaces the state with one over another grid: the steps that follow equal those of a
// filter made on that grid.
template <typename Model, typename Conditional, typename... Covariance>
void
expectSetStateReplacesTheState(Model const & model, Conditional const & conditional, Covariance const &... covariance)
{
    auto const coarse = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{6, 8}, {2, 3});
    auto const fine = regularGrid<State, Position>(Eigen::Vector2d{-4, -6}, Eigen::Vector2d{3, 4}, {4, 5});
    auto filter = RbPointMassFilter{model, coarse, conditional, covariance...};
    auto reference = RbPointMassFilter{model, fine, conditional, covariance...};
    auto const range = makeRange(rangeFrom(Eigen::Vector2d{1.5, -2.0}, 0, 1.0), beacons[0]);
    filter.propagate(timeStep);
    ASSERT_TRUE(filter.update(range));

    filter.setState(typename decltype(filter)::StateType{fine, conditional});
    ASSERT_EQ(filter.state().size(), fine.size());
    for (auto * const each : {&filter, &reference})
    {
        each->propagate(timeStep);
        ASSERT_TRUE(each->update(range));
    }
    EXPECT_TRUE((filter.state().logWeights() == reference.state().logWeights()).all());
    auto const replaced = filter.state().toDensity()->collapsed();
    auto const expected = reference.state().toDensity()->collapsed();
    EXPECT_EQ(replaced.mean(), expected.mean());
    EXPECT_EQ(replaced.covarianceLower(), expected.covarianceLower());
}

// Under both covariance forms and with a hybrid per cell, and on a grid that covers the whole
// state, which has no process model to check.
TEST(RbPointMassFilter, SetStateReplacesTheState)
{
    expectSetStateReplacesTheState(makeModel(), initialRest(), SharedCovariance{});
    expectSetStateReplacesTheState(makeModel(), initialRest(), PerPointCovariance{});
    expectSetStateReplacesTheState(makeSwitching(), initialHybrid());

    using Whole = Composite<Position>;
    auto whole =
        PointMassFilter{regularGrid<Whole, Position>(Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {2, 2})};
    auto const larger = regularGrid<Whole, Position>(Eigen::Vector2d::Zero(), Eigen::Vector2d::Ones(), {3, 3});
    whole.setState(decltype(whole)::StateType{larger, decltype(whole)::ConditionalType{}});
    EXPECT_EQ(whole.state().size(), 9);
    EXPECT_NEAR(whole.state().logWeights().exp().sum(), 1.0, 1e-15);
}
