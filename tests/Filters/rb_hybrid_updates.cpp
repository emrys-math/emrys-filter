// The updates of the Rao-Blackwellized filters with a hybrid per particle or per cell
// (internal::updateHybridsGiven() in Filters/RbUpdate.h, RbParticleFilter::update(),
// RbPointMassFilter::update(); [update-outcomes], [imm]). An update that fails at one point leaves the
// points before it updated, the others as they were, and the weights as they were; a gate that rejects
// every mode of a point gives it log-likelihood -inf and leaves its hybrid. A byMode<Mode>() of
// measurements updates each mode by its own, as the same noise by mode does. Memoryless mixture noise
// reports the NIS of the most probable branch of the most probable mode, as an IMM filter given the
// point does. Headers under test: Filters/RbUpdate.h, Filters/RbParticleFilter.h,
// Filters/RbPointMassFilter.h, Distributions/ParticleGaussian.h, Distributions/GridGaussian.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/SwitchingModel.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

using Emrys::additiveNoise;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::ContinuousTimeMarkovChain;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::ParticleGaussianParams;
using Emrys::ParticleSet;
using Emrys::RbParticleFilter;
using Emrys::RbPointMassFilter;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;
using Rest = ParticleGaussianParams<State, Position>::RestSpace;
using Vector1 = Eigen::Matrix<double, 1, 1>;

constexpr double inf = std::numeric_limits<double>::infinity();

struct Steady
{};

struct Maneuvering
{};

struct Mode : Emrys::Named<Steady, Maneuvering>
{};

auto
makeChain()
{
    return ContinuousTimeMarkovChain<Mode>::persistent(0.1);
}

auto
makeMotion()
{
    return Emrys::byMode<Mode>(
        Emrys::when<Steady>(ConstantVelocity<Position, Velocity>{0.01}),
        Emrys::when<Maneuvering>(ConstantVelocity<Position, Velocity>{2.0})
    );
}

auto
makeSwitching()
{
    return Emrys::SwitchingModel{makeChain(), makeMotion()};
}

// The modes' models over the rest alone, for the cells, whose grid holds the position.
auto
makeCellMotion()
{
    return Emrys::byMode<Mode>(
        Emrys::when<Steady>(Emrys::RandomWalk<Velocity>{0.01}),
        Emrys::when<Maneuvering>(Emrys::RandomWalk<Velocity>{2.0})
    );
}

auto
makeCellSwitching()
{
    return Emrys::SwitchingModel{makeChain(), makeCellMotion()};
}

// The modes start with different velocities and weights.
Emrys::HybridGaussianParams<Rest, Mode>
initialHybrid()
{
    auto hybrid = Emrys::HybridGaussianParams<Rest, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.7, 0.3}),
        GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}}
    };
    hybrid.setConditional(
        1,
        GaussianParams<Rest>{Rest{}, Eigen::Vector2d{-0.5, 1.5}, 3.0 * Eigen::Matrix2d::Identity()}
    );
    return hybrid;
}

Eigen::Matrix<double, 2, 6>
particlePositions()
{
    return Eigen::Matrix<double, 2, 6>{{-3, 0, 2, 5, -1, 4}, {1, -2, 0, 3, 4, -4}};
}

auto
makeParticleFilter()
{
    return RbParticleFilter{
        makeChain(),
        makeMotion(),
        Emrys::particleGaussian<Position>(State{}, ParticleSet<Position>{particlePositions()}, initialHybrid())
    };
}

auto
makeGrid()
{
    return Emrys::regularGrid<State, Position>(Eigen::Vector2d{-1.0, -1.0}, Eigen::Vector2d{1.0, 1.0}, {3, 3});
}

auto
makeCellFilter()
{
    return RbPointMassFilter{makeChain(), makeCellMotion(), Emrys::GridGaussianParams{makeGrid(), initialHybrid()}};
}

auto
gaussianNoise(double variance)
{
    return additiveNoise(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{variance}});
}

// The range rate to a beacon, with the noise policy \a noise: nonlinear in position, linear in
// velocity with a Jacobian that depends on the position.
template <typename Noise>
auto
makeRateFix(double z, Eigen::Vector2d const & beacon, Noise noise)
{
    auto const rate = Emrys::measurementModel(
        [beacon]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).eval();
            return Eigen::Matrix<T, 1, 1>{
                d.dot(Emrys::block<Velocity>(inSpace, x)) / Eigen::numext::sqrt(T(d.squaredNorm()))
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        std::move(noise)
    );
    return observe(methods::linearized(), rate, Vector1{z});
}

// makeRateFix() with a model of another type, whose function adds \a offset: the same likelihood as
// noise of that mean.
template <typename Noise>
auto
makeShiftedRateFix(double z, Eigen::Vector2d const & beacon, double offset, Noise noise)
{
    auto const rate = Emrys::measurementModel(
        [beacon, offset]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const d = (Emrys::block<Position>(inSpace, x) - beacon.cast<T>()).eval();
            return Eigen::Matrix<T, 1, 1>{
                d.dot(Emrys::block<Velocity>(inSpace, x)) / Eigen::numext::sqrt(T(d.squaredNorm())) + T(offset)
            };
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        std::move(noise)
    );
    return observe(methods::linearized(), rate, Vector1{z});
}

// The range rate clear of obstruction, or biased by 0.5 with variance 0.25: the noise by the mode axis.
auto
biasedNoise()
{
    return additiveNoise(
        Emrys::byMode<Mode>(
            Emrys::when<Steady>(GaussianParams<Linear<1>>{Vector1::Zero(), Vector1{0.01}}),
            Emrys::when<Maneuvering>(GaussianParams<Linear<1>>{Vector1{0.5}, Vector1{0.25}})
        )
    );
}

// Noise of two components, the second wide: 0.9 of variance 0.01 and 0.1 of variance 1.
auto
mixtureNoise()
{
    auto noise = Emrys::GaussianMixtureParams<Linear<1>>{Linear<1>{}};
    noise.add(std::log(0.9), Vector1::Zero(), Vector1{0.01});
    noise.add(std::log(0.1), Vector1::Zero(), Vector1{1.0});
    return additiveNoise(std::move(noise));
}

// The range rate with the position known as \a p, a measurement of the rest alone.
template <typename Noise>
auto
makeRateAt(double z, Eigen::Vector2d const & beacon, Eigen::Vector2d const & p, Noise noise)
{
    auto const rate = Emrys::measurementModel(
        [u = ((p - beacon) / (p - beacon).norm())
                 .eval()]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{u.cast<T>().dot(Emrys::block<Velocity>(inSpace, x))};
        },
        Emrys::reads(Emrys::path<Velocity>),
        std::move(noise)
    );
    return observe(methods::linearized(), rate, Vector1{z});
}

// The velocity, as `gain * velocity + shift` at the position \a where and plainly everywhere else,
// with noise of variance \a variance.
auto
makeVelocityFixAt(Eigen::Vector2d const & where, double gain, double shift, double variance, Eigen::Vector2d const & z)
{
    return observe(
        methods::linearized(),
        Emrys::measurementModel(
            [where, gain, shift]<typename T>(auto const & inSpace, auto const &, auto const & x) {
                Eigen::Matrix<T, 2, 1> const position = Emrys::block<Position>(inSpace, x);
                Eigen::Matrix<T, 2, 1> const velocity = Emrys::block<Velocity>(inSpace, x);
                bool const here = position(0) == where(0) && position(1) == where(1);
                Eigen::Matrix<T, 2, 1> result = (here ? T(gain) : T(1)) * velocity;
                result.array() += here ? T(shift) : T(0);
                return result;
            },
            Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), variance * Eigen::Matrix2d::Identity()})
        ),
        z
    );
}

// The largest difference between the mode probabilities and the Gaussians of two hybrids.
template <typename Hybrid>
double
distance(Hybrid const & a, Hybrid const & b)
{
    auto const probabilities = [](auto const & hybrid) {
        Eigen::ArrayXd const logP = hybrid.modes().logWeights() - hybrid.modes().logTotalWeight().value();
        return Eigen::ArrayXd{logP.exp()};
    };
    double result = (probabilities(a) - probabilities(b)).matrix().cwiseAbs().maxCoeff();
    for (Eigen::Index m = 0; m < a.size(); ++m)
    {
        result = std::max(result, (a.conditional(m).mean() - b.conditional(m).mean()).cwiseAbs().maxCoeff());
        result = std::max(
            result,
            (a.conditional(m).covarianceLower() - b.conditional(m).covarianceLower()).cwiseAbs().maxCoeff()
        );
    }
    return result;
}

// Expects that two filter states hold the same weights and the same hybrid at every point, to
// within \a tolerance.
template <typename S>
void
expectSameState(S const & a, S const & b, double tolerance)
{
    ASSERT_EQ(a.size(), b.size());
    EXPECT_TRUE(a.logWeights().isApprox(b.logWeights(), tolerance));
    for (Eigen::Index i = 0; i < a.size(); ++i)
    {
        EXPECT_LE(distance(a.conditional(i), b.conditional(i)), tolerance) << i;
    }
}

// The index of the most probable mode of \a hybrid, as an update reports its NIS for.
template <typename Hybrid>
Eigen::Index
mostProbableMode(Hybrid const & hybrid)
{
    Eigen::Index mode = 0;
    hybrid.modes().logWeights().maxCoeff(&mode);
    return mode;
}

}  // namespace

// A fix that is not positive definite at the third particle fails the update there, with
// NotPositiveDefinite: the hybrids of the two particles before it are updated, the others are as they were,
// and no weight changes ([update-outcomes]). A noiseless fix of the velocity through a gain of zero at
// that particle has an innovation covariance of zero at it alone.
TEST(RbHybridUpdates, AParticleFilterStopsAtTheParticleWhoseUpdateFails)
{
    auto filter = makeParticleFilter();
    auto const before = filter.state();
    Eigen::Vector2d const where = before.particle(2);
    auto const failed = filter.update(makeVelocityFixAt(where, 0.0, 0.0, 0.0, Eigen::Vector2d{0.4, -0.3}));
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error(), Emrys::NumericError::NotPositiveDefinite);
    EXPECT_TRUE((filter.state().logWeights() == before.logWeights()).all());
    EXPECT_EQ(filter.state().particles().states(), before.particles().states());
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        double const moved = distance(filter.state().conditional(i), before.conditional(i));
        if (i < 2)
        {
            EXPECT_GT(moved, 1e-3) << i;
        }
        else
        {
            EXPECT_EQ(moved, 0.0) << i;
        }
    }
}

// The same for the cells of a point-mass filter: the update fails at the fourth cell, the three before it
// are updated, and the probabilities are as they were.
TEST(RbHybridUpdates, APointMassFilterStopsAtTheCellWhoseUpdateFails)
{
    auto filter = makeCellFilter();
    auto const before = filter.state();
    Eigen::Vector2d const where = before.center(3);
    auto const failed = filter.update(makeVelocityFixAt(where, 0.0, 0.0, 0.0, Eigen::Vector2d{0.4, -0.3}));
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error(), Emrys::NumericError::NotPositiveDefinite);
    ASSERT_EQ(filter.state().size(), before.size());
    EXPECT_TRUE((filter.state().logWeights() == before.logWeights()).all());
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        double const moved = distance(filter.state().conditional(i), before.conditional(i));
        if (i < 3)
        {
            EXPECT_GT(moved, 1e-3) << i;
        }
        else
        {
            EXPECT_EQ(moved, 0.0) << i;
        }
    }
}

// A gate that no mode of the third particle passes, since the fix is far from every mode's propagation
// there alone, gives that particle log-likelihood -inf and weight zero and leaves its hybrid as it
// was; the other particles are updated and the update is accepted.
TEST(RbHybridUpdates, AGateThatRejectsEveryModeOfAParticleLeavesItsHybrid)
{
    auto filter = makeParticleFilter();
    auto const before = filter.state();
    Eigen::Vector2d const where = before.particle(2);
    auto const result =
        filter.update(makeVelocityFixAt(where, 1.0, 1e3, 1.0, Eigen::Vector2d{1.0, 0.5}), reductions::gate(0.99));
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->accepted);
    EXPECT_EQ(result->logLikelihoods()(2), -inf);
    EXPECT_EQ(filter.state().logWeight(2), -inf);
    EXPECT_TRUE(result->nis().isNaN()(2));
    for (Eigen::Index i = 0; i < before.size(); ++i)
    {
        double const moved = distance(filter.state().conditional(i), before.conditional(i));
        if (i == 2)
        {
            EXPECT_EQ(moved, 0.0);
        }
        else
        {
            EXPECT_GT(moved, 1e-3) << i;
            EXPECT_TRUE(std::isfinite(result->logLikelihoods()(i))) << i;
        }
    }
}

// The same for the cells: the fourth cell has probability zero, so it is removed, and the others are updated.
TEST(RbHybridUpdates, AGateThatRejectsEveryModeOfACellRemovesTheCell)
{
    auto filter = makeCellFilter();
    auto const before = filter.state();
    Eigen::Vector2d const where = before.center(3);
    auto const result =
        filter.update(makeVelocityFixAt(where, 1.0, 1e3, 1.0, Eigen::Vector2d{1.0, 0.5}), reductions::gate(0.99));
    ASSERT_TRUE(result);
    EXPECT_TRUE(result->accepted);
    EXPECT_EQ(result->logLikelihoods()(3), -inf);
    EXPECT_EQ(filter.state().size(), before.size() - 1);
    for (Eigen::Index i = 0; i < filter.state().size(); ++i)
    {
        Eigen::Index const original = i < 3 ? i : i + 1;
        EXPECT_GT(distance(filter.state().conditional(i), before.conditional(original)), 1e-3) << original;
    }
}

// A byMode<Mode>() of measurements of two model types updates each mode by its own: the Steady
// mode by the clear range rate, the Maneuvering mode by one whose function adds 0.5, with noise of variance
// 0.25, which has the likelihood that noise of that mean has, so the update matches the one by the noise by
// mode axis in the hybrids, the weights, the log-likelihoods, and the NIS.
TEST(RbHybridUpdates, AByModeOfMeasurementsMatchesTheNoiseByMode)
{
    Eigen::Vector2d const beacon{-40, -30};
    auto const byAxis = makeRateFix(0.7, beacon, biasedNoise());
    auto const byFix = Emrys::byMode<Mode>(
        Emrys::when<Steady>(makeRateFix(0.7, beacon, gaussianNoise(0.01))),
        Emrys::when<Maneuvering>(makeShiftedRateFix(0.7, beacon, 0.5, gaussianNoise(0.25)))
    );

    auto expected = makeParticleFilter();
    auto actual = makeParticleFilter();
    auto const expectedResult = expected.update(byAxis);
    auto const actualResult = actual.update(byFix);
    ASSERT_TRUE(expectedResult && actualResult);
    EXPECT_TRUE(actualResult->accepted);
    EXPECT_EQ(actualResult->innovationSize(), 1);
    EXPECT_TRUE(actualResult->logLikelihoods().isApprox(expectedResult->logLikelihoods(), 1e-9));
    EXPECT_TRUE(actualResult->nis().isApprox(expectedResult->nis(), 1e-9));
    EXPECT_NEAR(actualResult->logLikelihood(), expectedResult->logLikelihood(), 1e-9);
    expectSameState(actual.state(), expected.state(), 1e-9);

    auto expectedCells = makeCellFilter();
    auto actualCells = makeCellFilter();
    auto const expectedCellResult = expectedCells.update(byAxis);
    auto const actualCellResult = actualCells.update(byFix);
    ASSERT_TRUE(expectedCellResult && actualCellResult);
    EXPECT_TRUE(actualCellResult->accepted);
    EXPECT_TRUE(actualCellResult->logLikelihoods().isApprox(expectedCellResult->logLikelihoods(), 1e-9));
    EXPECT_TRUE(actualCellResult->nis().isApprox(expectedCellResult->nis(), 1e-9));
    EXPECT_NEAR(actualCellResult->logLikelihood(), expectedCellResult->logLikelihood(), 1e-9);
    expectSameState(actualCells.state(), expectedCells.state(), 1e-9);
}

namespace
{

// Expects that the update of \a filter by \a fix under \a policy gives, at each of \a count points whose
// position is \a position(i), the hybrid, log-likelihood, and NIS of an IMM update given the point, and that
// the NIS is that of the most probable branch of the most probable mode, the second of the noise's two
// branches when \a secondHeavier.
template <typename Filter, typename Policy, typename Position_>
void
expectMemorylessMixtureNoise(
    Filter filter,
    auto const & switching,
    double z,
    Eigen::Vector2d const & beacon,
    Policy const & policy,
    Eigen::Index count,
    Position_ const & position,
    bool secondHeavier
)
{
    auto recursion = Emrys::ImmRecursion<Emrys::Gaussian<Rest>, std::remove_cvref_t<decltype(switching)>>{switching};
    auto const prior = filter.state();
    auto const result = filter.update(makeRateFix(z, beacon, mixtureNoise()), policy);
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->accepted);
    ASSERT_EQ(result->logLikelihoods().size(), count);
    for (Eigen::Index i = 0; i < count; ++i)
    {
        auto hybrid = prior.conditional(i);
        auto const known = recursion.update(hybrid, makeRateAt(z, beacon, position(i), mixtureNoise()), policy);
        ASSERT_TRUE(known) << i;
        EXPECT_NEAR(result->logLikelihoods()(i), known->logLikelihood(), 1e-9) << i;
        EXPECT_LE(distance(filter.state().conditional(i), hybrid), 1e-9) << i;
        auto const & branches = known->modes[std::size_t(mostProbableMode(hybrid))].branches;
        std::size_t best = 0;
        for (std::size_t k = 1; k < branches.size(); ++k)
        {
            if (branches[k].logWeight > branches[best].logWeight)
            {
                best = k;
            }
        }
        if (secondHeavier && branches.size() == 2)
        {
            EXPECT_EQ(best, 1u) << i;
        }
        EXPECT_NEAR(result->nis()(i), branches[best].nis(), 1e-9) << i;
    }
}

}  // namespace

// Under noise of two components that every mode shares, a point's update by the filter is the IMM update
// given the point, and its NIS is that of the most probable branch of the most probable mode: the wide
// second branch for a fix far from the propagation, the narrow first for one near it, under Collapse and
// under Select.
TEST(RbHybridUpdates, MemorylessMixtureNoiseReportsTheMostProbableBranchsNis)
{
    Eigen::Vector2d const beacon{-40, -30};
    auto const particleFilter = makeParticleFilter();
    auto const cellFilter = makeCellFilter();
    auto const particleAt = [&](Eigen::Index i) {
        return Eigen::Vector2d{particleFilter.state().particle(i)};
    };
    auto const cellAt = [&](Eigen::Index i) {
        return Eigen::Vector2d{cellFilter.state().center(i)};
    };
    for (double const z : {0.7, 30.0})
    {
        bool const far = z > 1.0;
        expectMemorylessMixtureNoise(
            particleFilter,
            makeSwitching(),
            z,
            beacon,
            reductions::collapse(),
            6,
            particleAt,
            far
        );
        expectMemorylessMixtureNoise(
            particleFilter,
            makeSwitching(),
            z,
            beacon,
            reductions::select(),
            6,
            particleAt,
            far
        );
        expectMemorylessMixtureNoise(
            cellFilter,
            makeCellSwitching(),
            z,
            beacon,
            reductions::collapse(),
            9,
            cellAt,
            far
        );
        expectMemorylessMixtureNoise(cellFilter, makeCellSwitching(), z, beacon, reductions::select(), 9, cellAt, far);
    }
}
