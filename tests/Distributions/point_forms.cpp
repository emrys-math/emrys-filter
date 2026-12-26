// What each form of the Gaussian gives a Rao-Blackwellized state ([rao-blackwellized-core], [gaussian-forms]): the
// conditioning of the rest on the sampled block, the rest's marginal, and the merge of several Gaussians, in the
// square-root and U-D forms against the covariance form, with the sampled block first, between the others, and last,
// and with a block that is known exactly; and a state whose shared covariance is held as factors gives the marginals,
// the collapse, and the constrained state of the one that holds the covariance. Headers under test:
// Distributions/PointForms.h, Distributions/Conditionals.h, Distributions/Component.h, Distributions/UdGaussian.h,
// Models/Constraint.h.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/PointForms.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Models/Constraint.h>

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <string>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::internal::PointForm;

namespace
{

using Index = Eigen::Index;
using Matrix5 = Eigen::Matrix<double, 5, 5>;
using Vector5 = Eigen::Matrix<double, 5, 1>;

struct First : Linear<1>
{};

struct Middle : Linear<2>
{};

struct Last : Linear<2>
{};

using State = Composite<First, Middle, Last>;

// A covariance with every pair of coordinates correlated, a positive definite A A^T of an arbitrary A.
Matrix5
makeCovariance()
{
    Matrix5 a;
    a << 1.0, 0.2, 0.0, 0.3, 0.1,  //
        0.4, 1.2, 0.1, 0.0, 0.2,   //
        -0.3, 0.5, 0.9, 0.2, 0.0,  //
        0.2, -0.1, 0.4, 1.1, 0.3,  //
        0.1, 0.3, -0.2, 0.5, 0.8;
    return a * a.transpose();
}

GaussianParams<State>
makeJoint()
{
    return {State{}, Vector5{1.0, 2.0, 3.0, 4.0, 5.0}, makeCovariance()};
}

template <typename Matrix>
Eigen::MatrixXd
full(Matrix const & lower)
{
    return lower.template selfadjointView<Eigen::Lower>();
}

// The conditioning and the marginal of `joint`, split at the block `Path`, against the covariance form's.
template <typename Path, typename Form>
void
expectConditions(Form const & joint, GaussianParams<State> const & covariance, std::string const & name)
{
    using Whole = PointForm<Form>;
    using Reference = PointForm<GaussianParams<State>>;
    auto const split = Emrys::internal::BlockSplit<State, Path>{State{}};
    using RestSpace = typename decltype(split)::RestSpace;
    using Rest = PointForm<Emrys::internal::FormOver<Form, RestSpace>>;
    auto const actual = Whole::condition(split, Whole::spreadOf(joint));
    auto const expected = Reference::condition(split, Reference::spreadOf(covariance));
    EXPECT_LT((actual.gain - expected.gain).cwiseAbs().maxCoeff(), 1e-10) << name;
    EXPECT_LT(
        (actual.factor * actual.factor.transpose() - expected.factor * expected.factor.transpose())
            .cwiseAbs()
            .maxCoeff(),
        1e-12
    ) << name;
    EXPECT_LT((full(Rest::covarianceOf(actual.spread)) - full(expected.spread)).cwiseAbs().maxCoeff(), 1e-10) << name;
    auto const rest = Whole::restOf(split, Whole::spreadOf(joint));
    auto const expectedRest = Reference::restOf(split, Reference::spreadOf(covariance));
    EXPECT_LT((full(Rest::covarianceOf(rest.spread)) - full(expectedRest.spread)).cwiseAbs().maxCoeff(), 1e-12) << name;
}

template <typename Form>
void
expectConditionsAnywhere(Form const & joint, GaussianParams<State> const & covariance, std::string const & name)
{
    expectConditions<First>(joint, covariance, name + ", first");
    expectConditions<Middle>(joint, covariance, name + ", middle");
    expectConditions<Last>(joint, covariance, name + ", last");
}

// Three Gaussians of unequal weights, means, and covariances, merged in the form against the covariance form.
template <typename Convert>
void
expectMerges(Convert const & convert, std::string const & name)
{
    using Form = decltype(convert(makeJoint()));
    double const weights[]{0.2, 0.5, 0.3};
    auto const partAt = [](Index i) {
        auto part = makeJoint();
        part.setMean(Vector5{part.mean().array() + double(i) * Vector5{0.5, -1.0, 0.3, 0.0, 2.0}.array()});
        part.setCovariance(Matrix5{(1.0 + double(i)) * makeCovariance()});
        return part;
    };
    double const logScale = 0.7;
    Form const merged = PointForm<Form>::merge(
        State{},
        3,
        [&](Index i) {
            return Vector5{partAt(i).mean()};
        },
        [&](Index i) {
            return typename PointForm<Form>::Spread{PointForm<Form>::spreadOf(convert(partAt(i)))};
        },
        [&](Index i) {
            return std::log(weights[i]) + logScale;
        },
        logScale
    );
    Vector5 mean = Vector5::Zero();
    for (Index i = 0; i < 3; ++i)
    {
        mean += weights[i] * partAt(i).mean();
    }
    Matrix5 covariance = Matrix5::Zero();
    for (Index i = 0; i < 3; ++i)
    {
        Vector5 const offset = partAt(i).mean() - mean;
        covariance += weights[i] * ((1.0 + double(i)) * makeCovariance() + offset * offset.transpose());
    }
    EXPECT_LT((merged.mean() - mean).cwiseAbs().maxCoeff(), 1e-12) << name;
    auto const formed = PointForm<Form>::covarianceOf(PointForm<Form>::spreadOf(merged));
    EXPECT_LT((full(formed) - covariance).cwiseAbs().maxCoeff(), 1e-11) << name;
}

}  // namespace

TEST(PointForms, ConditionTheRestOnTheBlockWhereverItLies)
{
    auto const joint = makeJoint();
    expectConditionsAnywhere(toSqrt(joint).value(), joint, "root");
    expectConditionsAnywhere(toUd(joint).value(), joint, "U-D");
}

// A block known exactly has a zero covariance: its gain is zero, and the rest keeps its covariance.
TEST(PointForms, ConditionOnABlockKnownExactly)
{
    Matrix5 covariance = makeCovariance();
    covariance.middleRows<2>(1).setZero();
    covariance.middleCols<2>(1).setZero();
    auto const joint = GaussianParams<State>{State{}, Vector5{1.0, 2.0, 3.0, 4.0, 5.0}, covariance};
    expectConditions<Middle>(toUd(joint).value(), joint, "U-D");
    // The Cholesky factorization of toSqrt() may refuse a singular covariance, so the root is of its nonzero part.
    Matrix5 root = Matrix5::Zero();
    Eigen::Matrix3d const rest = covariance(Eigen::Vector3i{0, 3, 4}, Eigen::Vector3i{0, 3, 4});
    Eigen::Matrix3d const restRoot = rest.llt().matrixL();
    root(Eigen::Vector3i{0, 3, 4}, Eigen::Vector3i{0, 3, 4}) = restRoot;
    expectConditions<Middle>(
        Emrys::SqrtGaussianParams<State>{State{}, Vector5{1.0, 2.0, 3.0, 4.0, 5.0}, root},
        joint,
        "root"
    );
}

TEST(PointForms, MergeByTheirMoments)
{
    expectMerges(
        [](auto const & gaussian) {
            return toSqrt(gaussian).value();
        },
        "root"
    );
    expectMerges(
        [](auto const & gaussian) {
            return toUd(gaussian).value();
        },
        "U-D"
    );
}

// Particles that share a covariance, held as factors and as itself, drawn from the same values: the covariance the
// state gives, its collapse, a marginal of the rest, and the state after an equality on the rest are the same.
template <typename Joint>
void
expectSharedStateMatches(Joint const & joint, std::string const & name)
{
    auto const covariance = makeJoint();
    auto rng = std::mt19937_64{3};
    auto expectedRng = std::mt19937_64{3};
    // One coordinate is sampled, whose root is the same number in every form.
    auto state = Emrys::drawParticleGaussian<First>(joint, 20, rng);
    auto expected = Emrys::drawParticleGaussian<First>(covariance, 20, expectedRng);
    auto const expectSameParticles = [&](char const * when) {
        EXPECT_LT((full(state.sharedCovariance()) - full(expected.sharedCovariance())).cwiseAbs().maxCoeff(), 1e-11)
            << name << when;
        for (Eigen::Index i = 0; i < state.size(); ++i)
        {
            EXPECT_LT((state.conditional(i).mean() - expected.conditional(i).mean()).cwiseAbs().maxCoeff(), 1e-11)
                << name << when << ", particle " << i;
        }
    };
    auto const expectSameDensity = [&] {
        auto const density = state.toDensity();
        auto const expectedDensity = expected.toDensity();
        ASSERT_TRUE(density) << name;
        ASSERT_TRUE(expectedDensity) << name;
        auto const collapsed = density->collapsed();
        auto const expectedCollapsed = expectedDensity->collapsed();
        EXPECT_LT((collapsed.mean() - expectedCollapsed.mean()).cwiseAbs().maxCoeff(), 1e-11) << name;
        EXPECT_LT(
            (full(collapsed.covarianceLower()) - full(expectedCollapsed.covarianceLower())).cwiseAbs().maxCoeff(),
            1e-11
        ) << name;
        Eigen::Vector2d const at{4.2, 4.8};
        auto const last = state.template marginal<Last>().copy();
        auto const expectedLast = expected.template marginal<Last>().copy();
        auto const lastDensity = last.toDensity();
        auto const expectedLastDensity = expectedLast.toDensity();
        ASSERT_TRUE(lastDensity) << name;
        ASSERT_TRUE(expectedLastDensity) << name;
        EXPECT_NEAR(lastDensity->logDensity(at), expectedLastDensity->logDensity(at), 1e-10) << name;
    };
    expectSameParticles(", drawn");
    expectSameDensity();
    auto const equality = Emrys::equality<Last>(Eigen::RowVector2d{1.0, 1.0}, Eigen::Matrix<double, 1, 1>{9.5});
    ASSERT_TRUE(constrain(state, equality)) << name;
    ASSERT_TRUE(constrain(expected, equality)) << name;
    // The equality leaves the covariance singular, so the state has no density to compare.
    expectSameParticles(", constrained");
}

TEST(PointForms, AStateThatSharesFactorsMatchesTheOneThatSharesACovariance)
{
    expectSharedStateMatches(toSqrt(makeJoint()).value(), "root");
    expectSharedStateMatches(toUd(makeJoint()).value(), "U-D");
}
