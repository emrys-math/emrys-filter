// An update whose noise has one component is one branch, which a filter conditions in place rather than make a branch
// to reduce ([borrowed-intermediates]): each particle of an RbParticleFilter with its own covariance, each mode of an
// ImmFilter, and each component of a GaussianMixtureFilter under Keep. Each is compared with the same filter under a
// policy of the user's own, which is given the branches, through Collapse and a Gate that rejects some of the parts.
// And the Jacobian of a measurement given a particle: the function is asked for no block within the one given, and the
// update is the one by automatic differentiation, in each covariance form, with an uncertain input, and where a block
// read holds the given one. Headers under test: Filters/RbUpdate.h, Filters/ImmFilter.h, Filters/MixtureFilter.h,
// Models/Measurement.h, Models/MeasurementReads.h, Models/Reduction.h.

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::block;
using Emrys::Composite;
using Emrys::ConstantVelocity;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::path;

namespace methods = Emrys::methods;
namespace reductions = Emrys::reductions;
namespace updates = Emrys::updates;

namespace
{

struct Position : Linear<1>
{};

struct Velocity : Linear<1>
{};

struct Receiver : Composite<Position, Velocity>
{};

struct Offset : Linear<1>
{};

struct Drift : Linear<1>
{};

struct Bias : Linear<1>
{};

struct Pair : Linear<2>
{};

// The sampled block between the rest's two, so that a column of the rest moves when the block's are left out.
using State = Composite<Offset, Receiver, Drift>;
using Rest = Emrys::RestSpaceOf<State, Receiver>;
using Vector4 = Eigen::Vector4d;

// Policies of the user's own, which see the branches: one keeps the first, and one adds each to the filter's output.
struct KeepFirst
{
    template <typename Branches>
    auto
    operator()(Branches && branches) const
    {
        return std::optional{(*std::ranges::begin(branches)).posterior};
    }
};

struct AddEach
{
    template <typename Branches, typename Out>
        requires Emrys::internal::holdsSeveral<Out>
    void
    operator()(Branches && branches, Out & out) const
    {
        for (auto const & branch : branches)
        {
            out.add(branch.logWeight, branch.posterior);
        }
    }
};

static_assert(!Emrys::internal::isOneBranchInPlacePolicy<KeepFirst>);

GaussianParams<State>
makePrior()
{
    Eigen::Matrix4d cov = Vector4{1.0, 4.0, 1.0, 0.5}.asDiagonal();
    cov(0, 1) = cov(1, 0) = 0.6;
    cov(0, 3) = cov(3, 0) = 0.2;
    return {State{}, Vector4{0.5, 3.0, -0.5, 0.1}, cov};
}

auto
makeModel(double density = 0.2)
{
    return Emrys::blockwise(ConstantVelocity<Position, Velocity>{density}, ConstantVelocity<Offset, Drift>{density});
}

Eigen::Matrix2d
pairNoise()
{
    return Eigen::Matrix2d{{0.3, 0.1}, {0.1, 0.4}};
}

// Two functions of the position and of the clock's offset and drift, by automatic differentiation.
template <typename Update = updates::Standard>
auto
observeByDuals(Eigen::Vector2d const & z, Update update = {})
{
    auto const model = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            T const p = block<Position>(inSpace, x)(0);
            return Eigen::Matrix<T, 2, 1>{
                p * p / T(4) + block<Offset>(inSpace, x)(0),
                p * block<Drift>(inSpace, x)(0) + T(2) * block<Offset>(inSpace, x)(0)
            };
        },
        Emrys::reads(path<Drift>, path<Receiver, Position>, path<Offset>),
        Emrys::outputSpace(Pair{}),
        Emrys::additiveNoise(pairNoise())
    );
    return observe(methods::linearized(), model, z, update);
}

void
expectSame(GaussianParams<Rest> const & a, GaussianParams<Rest> const & b)
{
    EXPECT_TRUE(a.mean().isApprox(b.mean(), 1e-11));
    EXPECT_TRUE(a.covarianceLower().isApprox(b.covarianceLower(), 1e-11));
}

// The median of \a values: a threshold that passes some of them and rejects others.
double
median(std::vector<double> values)
{
    std::ranges::sort(values);
    return (values[values.size() / 2 - 1] + values[values.size() / 2]) / 2;
}

}  // namespace

// Each particle's Gaussian conditioned where its posterior is kept is the one kept of its branch, and a particle a gate
// rejects keeps its Gaussian with weight zero.
TEST(OneBranchUpdates, EachParticlesGaussian)
{
    constexpr Eigen::Index count = 40;
    auto rng = std::mt19937_64{5};
    auto const before = Emrys::drawParticleGaussian<Receiver>(makePrior(), count, rng, Emrys::PerPointCovariance{});
    auto const z = observeByDuals(Eigen::Vector2d{2.0, 1.0});

    auto distances = std::vector<double>{};
    for (Eigen::Index i = 0; i < count; ++i)
    {
        Eigen::Vector2d const particle = before.particle(i);
        auto const alone = Emrys::update(before.conditional(i), z, Emrys::given<Receiver>(State{}, particle));
        ASSERT_TRUE(alone);
        distances.push_back(alone->branches.front().nis());
    }
    auto const threshold = Emrys::NisThreshold{median(distances)};

    auto const compare = [&](auto const & inPlace, auto const & byBranches, Eigen::Index rejected) {
        auto filter = Emrys::RbParticleFilter{makeModel(), before};
        auto reference = filter;
        auto const updated = filter.update(z, inPlace);
        auto const expected = reference.update(z, byBranches);
        ASSERT_TRUE(updated && expected);
        EXPECT_NEAR(updated->logLikelihood(), expected->logLikelihood(), 1e-11);
        Eigen::Index dead = 0;
        for (Eigen::Index i = 0; i < count; ++i)
        {
            expectSame(filter.state().conditional(i), reference.state().conditional(i));
            double const logWeight = filter.state().particles().logWeights()(i);
            double const expectedWeight = reference.state().particles().logWeights()(i);
            if (std::isinf(expectedWeight))
            {
                EXPECT_EQ(logWeight, expectedWeight);
                expectSame(filter.state().conditional(i), before.conditional(i));
                ++dead;
            }
            else
            {
                EXPECT_NEAR(logWeight, expectedWeight, 1e-11);
            }
        }
        EXPECT_EQ(dead, rejected);
    };
    compare(reductions::collapse(), KeepFirst{}, 0);
    compare(reductions::select(), KeepFirst{}, 0);
    compare(reductions::gate(threshold), reductions::gate(threshold, KeepFirst{}), count / 2);
}

// Each mode's Gaussian likewise, and a mode a gate rejects keeps its Gaussian at probability zero.
TEST(OneBranchUpdates, EachModesGaussian)
{
    struct Steady
    {};

    struct Turning
    {};

    using Mode = Emrys::Named<Steady, Turning>;
    auto hybrid = Emrys::HybridGaussianParams<State, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Vector2d{0.7, 0.3}),
        makePrior()
    };
    hybrid.setConditional(
        1,
        GaussianParams<State>{State{}, Vector4{0.0, 6.0, 1.0, 0.4}, makePrior().covarianceLower()}
    );
    auto const z = observeByDuals(Eigen::Vector2d{2.5, 1.0});
    auto const makeFilter = [&] {
        return Emrys::ImmFilter{
            Emrys::ContinuousTimeMarkovChain<Mode>::persistent(0.1),
            Emrys::byMode<Mode>(Emrys::when<Steady>(makeModel(0.1)), Emrys::when<Turning>(makeModel(2.0))),
            hybrid
        };
    };

    auto const compare = [&](auto const & inPlace, auto const & byBranches, bool rejects) {
        auto filter = makeFilter();
        auto reference = makeFilter();
        auto const updated = filter.update(z, inPlace);
        auto const expected = reference.update(z, byBranches);
        ASSERT_TRUE(updated && expected);
        EXPECT_TRUE(updated->accepted);
        EXPECT_NEAR(updated->logLikelihood(), expected->logLikelihood(), 1e-11);
        for (Eigen::Index m = 0; m < 2; ++m)
        {
            auto const & mode = updated->modes[std::size_t(m)];
            auto const & expectedMode = expected->modes[std::size_t(m)];
            EXPECT_EQ(mode.accepted, expectedMode.accepted);
            EXPECT_EQ(mode.accepted, m == 0 || !rejects);
            EXPECT_EQ(mode.branches.front().mode, m);
            EXPECT_NEAR(mode.branches.front().nis(), expectedMode.branches.front().nis(), 1e-11);
            EXPECT_TRUE(filter.state().conditional(m).mean().isApprox(reference.state().conditional(m).mean(), 1e-11));
            EXPECT_TRUE(filter.state().conditional(m).covarianceLower().isApprox(
                reference.state().conditional(m).covarianceLower(),
                1e-11
            ));
            EXPECT_NEAR(
                std::exp(filter.state().modes().logWeight(m)),
                std::exp(reference.state().modes().logWeight(m)),
                1e-11
            );
        }
        if (rejects)
        {
            EXPECT_EQ(filter.state().conditional(1).mean(), hybrid.conditional(1).mean());
            EXPECT_EQ(std::exp(filter.state().modes().logWeight(1)), 0.0);
        }
    };
    compare(reductions::collapse(), KeepFirst{}, false);

    auto probe = makeFilter();
    auto const measured = probe.update(z);
    ASSERT_TRUE(measured);
    double const near = measured->modes[0].branches.front().nis();
    double const far = measured->modes[1].branches.front().nis();
    ASSERT_LT(near, far);
    auto const threshold = Emrys::NisThreshold{(near + far) / 2};
    compare(reductions::gate(threshold), reductions::gate(threshold, KeepFirst{}), true);
}

// Keeping the one branch of each component's update is conditioning the component, with a gate that drops a component
// or without one.
TEST(OneBranchUpdates, EachComponentUnderKeep)
{
    auto mixture = Emrys::GaussianMixtureParams<State>{State{}};
    mixture.add(std::log(0.6), makePrior().mean(), makePrior().covarianceLower());
    mixture.add(std::log(0.4), Vector4{0.0, 6.0, 1.0, 0.4}, makePrior().covarianceLower());
    auto const z = observeByDuals(Eigen::Vector2d{2.5, 1.0});

    auto const compare = [&](auto const & keeping, auto const & byBranches, Eigen::Index size) {
        auto filter = Emrys::GaussianMixtureFilter{makeModel(), mixture};
        auto reference = filter;
        auto const updated = filter.update(z, keeping);
        auto const expected = reference.update(z, byBranches);
        ASSERT_TRUE(updated && expected);
        EXPECT_NEAR(updated->logLikelihood(), expected->logLikelihood(), 1e-11);
        ASSERT_EQ(filter.state().size(), size);
        ASSERT_EQ(reference.state().size(), size);
        for (Eigen::Index i = 0; i < 2; ++i)
        {
            auto const indices = updated->posteriorIndices(i);
            auto const expectedIndices = expected->posteriorIndices(i);
            EXPECT_TRUE(std::ranges::equal(indices, expectedIndices));
        }
        for (Eigen::Index i = 0; i < size; ++i)
        {
            auto const & kept = filter.state()[i];
            auto const & other = reference.state()[i];
            EXPECT_NEAR(kept.logWeight, other.logWeight, 1e-11);
            EXPECT_TRUE(kept.component.mean().isApprox(other.component.mean(), 1e-11));
            EXPECT_TRUE(kept.component.covarianceLower().isApprox(other.component.covarianceLower(), 1e-11));
        }
    };
    compare(reductions::keep(), AddEach{}, 2);

    auto probe = Emrys::GaussianMixtureFilter{makeModel(), mixture};
    auto const measured = probe.update(z);
    ASSERT_TRUE(measured);
    double const near = measured->components[0].branches.front().nis();
    double const far = measured->components[1].branches.front().nis();
    ASSERT_LT(near, far);
    auto const threshold = Emrys::NisThreshold{(near + far) / 2};
    compare(reductions::gate(threshold, reductions::keep()), reductions::gate(threshold, AddEach{}), 1);

    // A gate given a probability computes the same threshold.
    double const probability = 0.5;
    compare(
        reductions::gate(probability, reductions::keep()),
        reductions::gate(probability, AddEach{}),
        Eigen::Index(near <= Emrys::chiSquaredQuantile<double>(probability, 2))
            + Eigen::Index(far <= Emrys::chiSquaredQuantile<double>(probability, 2))
    );
}

// A function that writes its Jacobians is asked for those of the rest's blocks alone, and the update they give is the
// one by automatic differentiation, in every form of the covariance update.
TEST(OneBranchUpdates, JacobiansGivenAParticle)
{
    int calls = 0;
    int sampledWanted = 0;
    auto const model = Emrys::measurementModel(
        [&](auto const & inSpace, auto const &, auto const & x, auto & y) {
            ++calls;
            double const p = block<Position>(inSpace, x)(0);
            double const drift = block<Drift>(inSpace, x)(0);
            double const offset = block<Offset>(inSpace, x)(0);
            Emrys::value(y) = Eigen::Vector2d{p * p / 4 + offset, p * drift + 2 * offset};
            if (Emrys::wantsJacobian<Position>(y))
            {
                ++sampledWanted;
                Emrys::jacobian<Position>(y) = Eigen::Vector2d{p / 2, drift};
            }
            if (Emrys::wantsJacobian<Drift>(y))
            {
                Emrys::jacobian<Drift>(y) = Eigen::Vector2d{0.0, p};
            }
            if (Emrys::wantsJacobian<Offset>(y))
            {
                Emrys::jacobian<Offset>(y) = Eigen::Vector2d{1.0, 2.0};
            }
        },
        Emrys::writesJacobians(),
        Emrys::reads(path<Drift>, path<Receiver, Position>, path<Offset>),
        Emrys::outputSpace(Pair{}),
        Emrys::additiveNoise(pairNoise())
    );
    auto const z = Eigen::Vector2d{2.0, 1.0};
    auto const rest = GaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.5, 0.1}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.5}}};
    auto const particle = Eigen::Vector2d{3.0, -0.5};
    auto const compare = [&](auto update) {
        auto const written = Emrys::update(
            rest,
            observe(methods::linearized(), model, z, update),
            Emrys::given<Receiver>(State{}, particle)
        );
        auto const byDuals = Emrys::update(rest, observeByDuals(z, update), Emrys::given<Receiver>(State{}, particle));
        ASSERT_TRUE(written && byDuals);
        expectSame(written->branches.front().posterior, byDuals->branches.front().posterior);
        EXPECT_NEAR(written->logLikelihood(), byDuals->logLikelihood(), 1e-11);
    };
    compare(updates::Standard{});
    compare(updates::Symmetric{});
    compare(updates::Joseph{});
    EXPECT_EQ(calls, 3);
    EXPECT_EQ(sampledWanted, 0);

    // A given block that is uncertain widens the prediction, so its Jacobian is read.
    auto const uncertain = GaussianParams<Receiver>{Receiver{}, particle, Eigen::Matrix2d{{0.4, 0.1}, {0.1, 0.3}}};
    auto const written =
        Emrys::update(rest, observe(methods::linearized(), model, z), Emrys::given<Receiver>(State{}, uncertain));
    auto const byDuals = Emrys::update(rest, observeByDuals(z), Emrys::given<Receiver>(State{}, uncertain));
    ASSERT_TRUE(written && byDuals);
    EXPECT_EQ(sampledWanted, 1);
    expectSame(written->branches.front().posterior, byDuals->branches.front().posterior);
}

// The same with an uncertain input of the call, whose Jacobian is a block beside the rest's, and with a read that holds
// the given block and a coordinate of the rest, whose Jacobian is split.
TEST(OneBranchUpdates, JacobiansWithAnInputAndOfABlockThatHoldsTheGivenOne)
{
    auto const z = Eigen::Vector2d{2.0, 1.0};
    auto const rest = GaussianParams<Rest>{Rest{}, Eigen::Vector2d{0.5, 0.1}, Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.5}}};
    auto const particle = Eigen::Vector2d{3.0, -0.5};
    // z = [p + offset + b, p drift + 3 b]: H over (offset, drift) is [1, 0; 0, p], and over the input [1; 3].
    auto const expectGain = [&](auto const & updated, Eigen::Vector2d const & inputColumn, double inputVariance) {
        ASSERT_TRUE(updated);
        Eigen::Matrix2d const h{{1.0, 0.0}, {0.0, particle(0)}};
        Eigen::Matrix2d const prior = rest.covarianceLower();
        Eigen::Matrix2d const s =
            h * prior * h.transpose() + inputColumn * inputVariance * inputColumn.transpose() + pairNoise();
        Eigen::Matrix2d const gain = prior * h.transpose() * s.inverse();
        Eigen::Vector2d const predicted{particle(0) + 0.5, particle(0) * 0.1};
        auto const & posterior = updated->branches.front().posterior;
        EXPECT_TRUE(posterior.mean().isApprox(rest.mean() + gain * (z - predicted), 1e-11));
        Eigen::Matrix2d const cov = posterior.covarianceLower().template selfadjointView<Eigen::Lower>();
        EXPECT_TRUE(cov.isApprox(prior - gain * h * prior, 1e-11));
    };

    auto const biased = Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            double const p = block<Position>(inSpace, x)(0);
            double const b = block<Bias>(inSpace, x)(0);
            Emrys::value(y) =
                Eigen::Vector2d{p + block<Offset>(inSpace, x)(0) + b, p * block<Drift>(inSpace, x)(0) + 3 * b};
            if (Emrys::wantsJacobian<Bias>(y))
            {
                Emrys::jacobian<Bias>(y) = Eigen::Vector2d{1.0, 3.0};
            }
            if (Emrys::wantsJacobian<Drift>(y))
            {
                Emrys::jacobian<Drift>(y) = Eigen::Vector2d{0.0, p};
            }
            if (Emrys::wantsJacobian<Offset>(y))
            {
                Emrys::jacobian<Offset>(y) = Eigen::Vector2d{1.0, 0.0};
            }
        },
        Emrys::writesJacobians(),
        Emrys::reads(path<Bias>, path<Drift>, path<Receiver, Position>, path<Offset>),
        Emrys::outputSpace(Pair{}),
        Emrys::additiveNoise(pairNoise())
    );
    auto const bias = GaussianParams<Bias>{Bias{}, Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{0.2}};
    expectGain(
        Emrys::update(rest, observe(methods::linearized(), biased, z, bias), Emrys::given<Receiver>(State{}, particle)),
        Eigen::Vector2d{1.0, 3.0},
        0.2
    );

    // The whole state read at once.
    auto const whole = Emrys::measurementModel(
        [](auto const &, auto const &, auto const & x, auto & y) {
            Emrys::value(y) = Eigen::Vector2d{x(1) + x(0), x(1) * x(3)};
            if (Emrys::wantsJacobians(y))
            {
                Emrys::jacobian(y) = Eigen::Matrix<double, 2, 4>{{1.0, 1.0, 0.0, 0.0}, {0.0, x(3), 0.0, x(1)}};
            }
        },
        Emrys::writesJacobians(),
        Emrys::outputSpace(Pair{}),
        Emrys::additiveNoise(pairNoise())
    );
    expectGain(
        Emrys::update(rest, observe(methods::linearized(), whole, z), Emrys::given<Receiver>(State{}, particle)),
        Eigen::Vector2d::Zero(),
        0.0
    );
}
