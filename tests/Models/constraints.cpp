// Linear constraints on a filter's state, constrain() of Models/Constraint.h (decisions.md [state-constraints]), on
// the Gaussian forms, a mixture, and a hybrid: an equality is the projection of Simon and Chia (2002) in the
// metric of the covariance, which each form folds in as a measurement with no noise; an inequality is the truncation
// of Simon and Simon (2010), one row at a time; the truncated normal's moments against their values to 80 digits; a
// row the state is certain of; the errors, which leave the state unchanged; and a block with a reset. The particle
// sets and the Rao-Blackwellized and grid states are in constraints_particles.cpp.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Models/Constraint.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <type_traits>

using Emrys::Composite;
using Emrys::constrain;
using Emrys::equality;
using Emrys::GaussianParams;
using Emrys::inequality;
using Emrys::Linear;

namespace
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Bias : Linear<1>
{};

using State = Composite<Position, Velocity, Bias>;

using Vector1 = Eigen::Matrix<double, 1, 1>;
using Vector5 = Eigen::Matrix<double, 5, 1>;
using Matrix5 = Eigen::Matrix<double, 5, 5>;

constexpr double inf = std::numeric_limits<double>::infinity();

// A covariance with every coordinate correlated with every other: A A^T + I / 2 for a fixed full A.
Matrix5
priorCovariance()
{
    Matrix5 a;
    for (Eigen::Index i = 0; i < 5; ++i)
    {
        for (Eigen::Index j = 0; j < 5; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return a * a.transpose() + 0.5 * Matrix5::Identity();
}

Vector5
priorMean()
{
    return Vector5{1.0, -2.0, 0.5, 0.25, 0.3};
}

GaussianParams<State>
makePrior()
{
    return {State{}, priorMean(), priorCovariance()};
}

// The mean and the full covariance of a Gaussian in any of the forms constrain() takes.
struct Moments
{
    Vector5 mean;
    Matrix5 covariance;
};

template <typename Form>
Moments
momentsOf(Form const & form)
{
    if constexpr (std::is_same_v<Form, GaussianParams<State>>)
    {
        return {form.mean(), Matrix5{form.covarianceLower().template selfadjointView<Eigen::Lower>()}};
    }
    else
    {
        return momentsOf(Emrys::toGaussian(form).value());
    }
}

// The projection of Gupta and Hauser (2007), Eqs. (3.5) and (3.9), with W = P^{-1}, over the whole state: the
// reference the forms must give for D x = d.
Moments
projected(Moments const & prior, Eigen::MatrixXd const & d, Eigen::VectorXd const & values)
{
    Eigen::MatrixXd const crossed = prior.covariance * d.transpose();
    Eigen::MatrixXd const gain = crossed * (d * crossed).inverse();
    return {
        Vector5{prior.mean - gain * (d * prior.mean - values)},
        Matrix5{prior.covariance - gain * d * prior.covariance}
    };
}

// The moments of a standard normal truncated to [a, b] from Phi by erfc, accurate for the moderate bounds the
// tests give: Simon and Simon (2010), Eqs. (10) to (13), written with Phi and phi.
struct Truncated
{
    double mean;
    double variance;
    double logMass;
};

Truncated
truncatedByErfc(double a, double b)
{
    auto const cdf = [](double x) {
        return 0.5 * std::erfc(-x / std::numbers::sqrt2);
    };
    auto const pdf = [](double x) {
        return std::isfinite(x) ? std::exp(-x * x / 2.0) / std::sqrt(2.0 * std::numbers::pi) : 0.0;
    };
    auto const edge = [&](double x) {
        return std::isfinite(x) ? x * pdf(x) : 0.0;
    };
    double const mass = cdf(b) - cdf(a);
    double const mean = (pdf(a) - pdf(b)) / mass;
    return {mean, 1.0 + (edge(a) - edge(b)) / mass - mean * mean, std::log(mass)};
}

// The truncation of Simon and Simon (2010) by one row h of D over the whole state, in its closed form: the reference
// the forms must give for a <= h x <= b.
Moments
truncated(Moments const & prior, Eigen::RowVectorXd const & h, double a, double b)
{
    double const variance = h * prior.covariance * h.transpose();
    double const deviation = std::sqrt(variance);
    double const value = h * prior.mean;
    Eigen::VectorXd const u = prior.covariance * h.transpose();
    Truncated const t = truncatedByErfc((a - value) / deviation, (b - value) / deviation);
    return {
        Vector5{prior.mean + u * t.mean / deviation},
        Matrix5{prior.covariance - u * u.transpose() * (1.0 - t.variance) / variance}
    };
}

void
expectMoments(Moments const & got, Moments const & expected, double tolerance)
{
    EXPECT_LE((got.mean - expected.mean).cwiseAbs().maxCoeff(), tolerance) << got.mean.transpose() << "\n"
                                                                           << expected.mean.transpose();
    EXPECT_LE((got.covariance - expected.covariance).cwiseAbs().maxCoeff(), tolerance) << got.covariance << "\n\n"
                                                                                       << expected.covariance;
}

// D over Bias and Position, in that order: its first column is the bias's, so a constraint's blocks need not be in
// the state's order. Spread over the whole state, it is fullRows().
Eigen::Matrix<double, 2, 3>
coefficients()
{
    return Eigen::Matrix<double, 2, 3>{{1.0, 0.5, -1.0}, {0.0, 1.0, 1.0}};
}

Eigen::MatrixXd
fullRows()
{
    // The state's coordinates are the position's two, the velocity's two, and the bias.
    return Eigen::MatrixXd{{0.5, -1.0, 0.0, 0.0, 1.0}, {1.0, 1.0, 0.0, 0.0, 0.0}};
}

Eigen::Vector2d
values()
{
    return Eigen::Vector2d{0.75, -1.5};
}

}  // namespace

// An equality projects the estimate in the metric of its covariance, Gupta and Hauser's Eqs. (3.5) and (3.9): the
// constrained mean meets D x = d, the covariance has D in its null space, and both are the projection's. D names the
// bias before the position, against the state's order.
TEST(Constraint, AnEqualityProjectsInTheMetricOfTheCovariance)
{
    auto state = makePrior();
    ASSERT_TRUE(constrain(state, equality<Bias, Position>(coefficients(), values())));
    Moments const got = momentsOf(state);
    expectMoments(got, projected(momentsOf(makePrior()), fullRows(), values()), 1e-12);
    EXPECT_LT((fullRows() * got.mean - values()).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((fullRows() * got.covariance).cwiseAbs().maxCoeff(), 1e-12);
}

// The square-root and U-D forms fold the same rows as measurements with no noise and the same truncations, so each
// gives the covariance form's result to rounding.
TEST(Constraint, EachFormGivesTheCovarianceFormsResult)
{
    auto const equal = equality<Bias, Position>(coefficients(), values());
    auto const bounded =
        inequality<Bias, Position>(coefficients(), Eigen::Vector2d{-inf, -2.0}, Eigen::Vector2d{0.5, -1.0});
    auto const check = [&](auto const & constraint) {
        auto reference = makePrior();
        ASSERT_TRUE(constrain(reference, constraint));
        auto root = Emrys::toSqrt(makePrior()).value();
        auto factors = Emrys::toUd(makePrior()).value();
        ASSERT_TRUE(constrain(root, constraint));
        ASSERT_TRUE(constrain(factors, constraint));
        expectMoments(momentsOf(root), momentsOf(reference), 1e-12);
        expectMoments(momentsOf(factors), momentsOf(reference), 1e-12);
    };
    check(equal);
    check(bounded);
}

// An inequality truncates one row at a time in order, each by the closed form of Simon and Simon's transformation and
// its inverse: the reference applies the rows in turn to the whole state. A row with one bound gives the other as an
// infinity.
TEST(Constraint, AnInequalityTruncatesEachRowInTurn)
{
    auto state = makePrior();
    Eigen::Vector2d const lower{-inf, -2.0};
    Eigen::Vector2d const upper{0.5, -1.0};
    ASSERT_TRUE(constrain(state, inequality<Bias, Position>(coefficients(), lower, upper)));
    Moments expected = momentsOf(makePrior());
    for (Eigen::Index r = 0; r < 2; ++r)
    {
        expected = truncated(expected, fullRows().row(r), lower(r), upper(r));
    }
    expectMoments(momentsOf(state), expected, 1e-12);
}

// The truncation moves an estimate that meets the bounds toward their inside, as the truncated density's mean does,
// and shrinks the variance along the row; bounds far outside the density change nothing.
TEST(Constraint, AnInequalityMovesTheMeanInsideAndShrinksTheRowsVariance)
{
    auto state = makePrior();
    double const before = priorMean()(4);
    ASSERT_TRUE(constrain(state, inequality<Bias>(Vector1{1.0}, Vector1{0.0}, Vector1{inf})));
    EXPECT_GT(state.mean()(4), before);
    EXPECT_LT(state.covarianceLower()(4, 4), priorCovariance()(4, 4));
    auto wide = makePrior();
    ASSERT_TRUE(constrain(wide, inequality<Bias>(Vector1{1.0}, Vector1{-100.0}, Vector1{100.0})));
    expectMoments(momentsOf(wide), momentsOf(makePrior()), 1e-15);
}

// A constraint applied again finds every row certain and met, and changes nothing, bit for bit: a constraint
// applied at every step is free once the dynamics preserve it.
TEST(Constraint, AnEqualityAppliedAgainChangesNothing)
{
    auto state = makePrior();
    auto const constraint = equality<Bias, Position>(coefficients(), values());
    ASSERT_TRUE(constrain(state, constraint));
    auto const once = state;
    ASSERT_TRUE(constrain(state, constraint));
    EXPECT_EQ(state.mean(), once.mean());
    EXPECT_EQ(Matrix5{state.covarianceLower()}, Matrix5{once.covarianceLower()});
}

// A row the state is certain of changes nothing if the state meets it, and is an error otherwise: an equality's
// NotPositiveDefinite, an inequality's ZeroSum. The error leaves the state as it was, though the rows before it had
// been applied: the bias is certain, the first row of the equality constrains the position, and its second
// contradicts the bias.
TEST(Constraint, ARowTheStateIsCertainOfIsMetOrAnError)
{
    Matrix5 covariance = priorCovariance();
    covariance.row(4).setZero();
    covariance.col(4).setZero();
    auto const prior = GaussianParams<State>{State{}, priorMean(), covariance};
    double const bias = priorMean()(4);

    auto met = prior;
    ASSERT_TRUE(constrain(met, equality<Bias>(Vector1{1.0}, Vector1{bias})));
    ASSERT_TRUE(constrain(met, inequality<Bias>(Vector1{1.0}, Vector1{bias - 1.0}, Vector1{bias + 1.0})));
    expectMoments(momentsOf(met), momentsOf(prior), 0.0);

    auto contradicted = prior;
    auto const both = equality<Position, Bias>(
        Eigen::Matrix<double, 2, 3>{{1.0, 1.0, 0.0}, {0.0, 0.0, 1.0}},
        Eigen::Vector2d{0.0, bias + 1.0}
    );
    auto const refused = constrain(contradicted, both);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error(), Emrys::NumericError::NotPositiveDefinite);
    expectMoments(momentsOf(contradicted), momentsOf(prior), 0.0);

    auto outside = prior;
    auto const excluded = constrain(outside, inequality<Bias>(Vector1{1.0}, Vector1{bias + 1.0}, Vector1{inf}));
    ASSERT_FALSE(excluded);
    EXPECT_EQ(excluded.error(), Emrys::NumericError::ZeroSum);
    expectMoments(momentsOf(outside), momentsOf(prior), 0.0);
}

// The moments of a standard normal truncated to [c, d], in each branch of truncatedStandardNormal() and on either
// side of each switch between them, against their values to 80 digits (mpmath): the mean and log Z to a relative
// 1e-14, and the variance to a relative 1e-11, whose rounding grows with c^2 out to 40 standard deviations.
TEST(Constraint, TheTruncatedNormalsMomentsAreAccurateInEachBranch)
{
    struct Case
    {
        double lower;
        double upper;
        double mean;
        double variance;
        double logMass;
    };

    std::array const cases{
        // About zero, from erf.
        Case{-1.0, 2.0, 0.2296371790913289686, 0.5197625392115339359, -0.2001662943244625799},
        Case{-0.5, 0.25, -0.1192505589641005616, 0.04598252093268899541, -1.237292501322450236},
        Case{-inf, inf, 0.0, 1.0, 0.0},
        Case{-2.5, inf, 0.01763782548691673479, 0.9555943433948012335, -0.006229025485860002381},
        Case{-inf, 0.75, -0.3893820567359270243, 0.5563450713401540397, -0.2569942668383652367},
        // In the upper tail below 4, from erfc.
        Case{0.0, 1.5, 0.6219509777741192031, 0.1647013970073683951, -0.836572387421122409},
        Case{0.3, 1.7, 0.851315732965250099, 0.1405534543066554575, -1.086121281970362806},
        Case{1.0, inf, 1.525135276160981209, 0.1990976655703487916, -1.841021645009263506},
        Case{3.999, inf, 4.224653826257622944, 0.0466906994910608294, -10.35587635604340617},
        Case{3.999, 5.0, 4.215906131855721243, 0.03832747924046920925, -10.36492990290363851},
        // From 4, by the continued fraction.
        Case{4.0, inf, 4.225607144489471073, 0.04667283839742263117, -10.36010148652729083},
        Case{4.0, 5.0, 4.216830780601024702, 0.03829028732911924285, -10.36919354152165225},
        Case{8.0, inf, 8.121368112236112681, 0.01432488344334091018, -35.0134371599145499},
        Case{8.0, 8.5, 8.113735989496523234, 0.01052574035836485483, -35.02879250857974781},
        Case{20.0, inf, 20.04975306852785054, 0.0024632616150521636, -203.9171553710972639},
        Case{40.0, inf, 40.02496884720726372, 0.0006226683785913887735, -804.6084420137537882},
        Case{40.0, 40.06, 40.01900809176074453, 0.0002298993974723539494, -804.703213621095123},
        Case{12.0, 12.17, 12.05777973906033057, 0.001972930330827777097, -75.5458017564677921},
        Case{10.0, 10.21, 10.07042719927009316, 0.00297236985696611374, -53.35613167189583928},
        // Narrow against the distance from zero, by the expansion about the midpoint.
        Case{12.0, 12.16, 12.05572189034116699, 0.00178600283430336561, -75.56483043883360974},
        Case{10.0, 10.19, 10.06637450441937873, 0.002524372600601503572, -53.38700959157172891},
        Case{0.4995, 0.5005, 0.4999999583333348681, 8.333332951387992767e-8, -7.951693843436864077},
        Case{3.0, 3.000001, 3.00000049999975007, 8.333333335658938337e-14, -19.23445059102896076},
        Case{-0.9, 1.1, 0.07090243942123693022, 0.2906768532771811457, -0.3852598946447042635},
        Case{-1.0, 1.0, 0.0, 0.2911250947727932112, -0.3817151463021260723},
        Case{0.2, 2.1, 0.861454169485708642, 0.2227568263369446633, -0.9091267793748849858},
        // Below zero, reflected.
        Case{-inf, -12.0, -12.08221417525428433, 0.006670726335845864326, -75.41067300156879594},
        Case{-6.0, -5.5, -5.644718086141907286, 0.01436056654610960693, -17.83272882488046778},
        Case{-40.06, -40.0, -40.01900809176074453, 0.0002298993974723539494, -804.703213621095123},
    };
    for (Case const & c : cases)
    {
        auto const got = Emrys::internal::truncatedStandardNormal(c.lower, c.upper);
        EXPECT_NEAR(got.mean, c.mean, 1e-14 * std::max(1.0, std::abs(c.mean))) << c.lower << ", " << c.upper;
        EXPECT_NEAR(got.variance, c.variance, 1e-11 * c.variance) << c.lower << ", " << c.upper;
        EXPECT_NEAR(got.logMass, c.logMass, 1e-14 * std::max(1.0, std::abs(c.logMass))) << c.lower << ", " << c.upper;
    }
}

// A mixture's components are each constrained, and reweighted by what the constraint says of each: an equality by
// the density of its values, N(d; D mu_k, D P_k D^T), the exact conditioning of the mixture on D x = d, and an
// inequality by the mass each gives the bounds.
TEST(Constraint, AMixtureReweightsItsComponents)
{
    Vector5 const shifted = priorMean() + Vector5{1.0, 0.5, 0.0, 0.0, -0.75};
    Matrix5 const wider = 1.5 * priorCovariance();
    auto const makeMixture = [&] {
        auto mixture = Emrys::GaussianMixtureParams<State>{State{}};
        mixture.add(std::log(0.3), priorMean(), priorCovariance());
        mixture.add(std::log(0.7), shifted, wider);
        return mixture;
    };
    std::array<Moments, 2> const priors{Moments{priorMean(), priorCovariance()}, Moments{shifted, wider}};
    std::array<double, 2> const weights{0.3, 0.7};

    auto mixture = makeMixture();
    ASSERT_TRUE(constrain(mixture, equality<Bias, Position>(coefficients(), values())));
    ASSERT_EQ(mixture.size(), 2);
    std::array<double, 2> expected{};
    for (std::size_t k = 0; k < 2; ++k)
    {
        Eigen::Matrix2d const innovation = fullRows() * priors[k].covariance * fullRows().transpose();
        Eigen::Vector2d const residual = values() - fullRows() * priors[k].mean;
        expected[k] = weights[k] * std::exp(-0.5 * residual.dot(innovation.ldlt().solve(residual)))
                    / (2.0 * std::numbers::pi * std::sqrt(innovation.determinant()));
        expectMoments(momentsOf(mixture[Eigen::Index(k)].component), projected(priors[k], fullRows(), values()), 1e-12);
    }
    double const total = expected[0] + expected[1];
    for (std::size_t k = 0; k < 2; ++k)
    {
        EXPECT_NEAR(std::exp(mixture[Eigen::Index(k)].logWeight), expected[k] / total, 1e-12) << k;
    }

    auto bounded = makeMixture();
    Eigen::RowVectorXd const h = fullRows().row(0);
    ASSERT_TRUE(
        constrain(bounded, inequality<Bias, Position>(coefficients().topRows<1>(), Vector1{-0.5}, Vector1{0.5}))
    );
    for (std::size_t k = 0; k < 2; ++k)
    {
        double const deviation = std::sqrt(double(h * priors[k].covariance * h.transpose()));
        double const value = h * priors[k].mean;
        expected[k] =
            weights[k] * std::exp(truncatedByErfc((-0.5 - value) / deviation, (0.5 - value) / deviation).logMass);
        expectMoments(momentsOf(bounded[Eigen::Index(k)].component), truncated(priors[k], h, -0.5, 0.5), 1e-12);
    }
    double const kept = expected[0] + expected[1];
    for (std::size_t k = 0; k < 2; ++k)
    {
        EXPECT_NEAR(std::exp(bounded[Eigen::Index(k)].logWeight), expected[k] / kept, 1e-12) << k;
    }
}

// A component that cannot meet the constraint, certain of a bias it contradicts, is removed; if none can, the
// mixture is unchanged and the result is ZeroSum.
TEST(Constraint, AMixtureRemovesTheComponentsThatCannotMeetIt)
{
    Matrix5 certain = priorCovariance();
    certain.row(4).setZero();
    certain.col(4).setZero();
    double const bias = priorMean()(4);
    auto const outside = inequality<Bias>(Vector1{1.0}, Vector1{bias + 1.0}, Vector1{bias + 2.0});
    Eigen::RowVectorXd h = Eigen::RowVectorXd::Zero(5);
    h(4) = 1.0;

    auto mixture = Emrys::GaussianMixtureParams<State>{State{}};
    mixture.add(std::log(0.5), priorMean(), certain);
    mixture.add(std::log(0.5), priorMean(), priorCovariance());
    ASSERT_TRUE(constrain(mixture, outside));
    ASSERT_EQ(mixture.size(), 1);
    EXPECT_NEAR(mixture[0].logWeight, 0.0, 1e-15);
    expectMoments(
        momentsOf(mixture[0].component),
        truncated(Moments{priorMean(), priorCovariance()}, h, bias + 1.0, bias + 2.0),
        1e-12
    );

    auto certainOnly = Emrys::GaussianMixtureParams<State>{State{}};
    certainOnly.add(std::log(0.25), priorMean(), certain);
    certainOnly.add(std::log(0.75), Vector5{priorMean() + Vector5::Constant(0.1)}, certain);
    auto const before = certainOnly;
    auto const refused = constrain(certainOnly, outside);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error(), Emrys::NumericError::ZeroSum);
    ASSERT_EQ(certainOnly.size(), 2);
    for (Eigen::Index k = 0; k < 2; ++k)
    {
        EXPECT_EQ(certainOnly[k].logWeight, before[k].logWeight);
        expectMoments(momentsOf(certainOnly[k].component), momentsOf(before[k].component), 0.0);
    }
}

// A hybrid's modes are reweighted as a mixture's components are, and each mode keeps its component, constrained;
// modes that all fail it leave the hybrid as it was.
TEST(Constraint, AHybridReweightsItsModes)
{
    struct Slow
    {};

    struct Fast
    {};

    struct Mode : Emrys::Named<Slow, Fast>
    {};

    Vector5 const shifted = priorMean() + Vector5{1.0, 0.5, 0.0, 0.0, -0.75};
    auto hybrid = Emrys::HybridGaussianParams<State, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Array2d{0.3, 0.7}),
        makePrior()
    };
    hybrid.setConditional(1, GaussianParams<State>{State{}, shifted, priorCovariance()});
    ASSERT_TRUE(constrain(hybrid, equality<Bias, Position>(coefficients(), values())));

    std::array<Moments, 2> const priors{Moments{priorMean(), priorCovariance()}, Moments{shifted, priorCovariance()}};
    Eigen::Matrix2d const innovation = fullRows() * priorCovariance() * fullRows().transpose();
    std::array<double, 2> expected{};
    for (std::size_t k = 0; k < 2; ++k)
    {
        Eigen::Vector2d const residual = values() - fullRows() * priors[k].mean;
        expected[k] = (k == 0 ? 0.3 : 0.7) * std::exp(-0.5 * residual.dot(innovation.ldlt().solve(residual)));
        expectMoments(
            momentsOf(hybrid.conditional(Eigen::Index(k))),
            projected(priors[k], fullRows(), values()),
            1e-12
        );
    }
    double const total = expected[0] + expected[1];
    double const normalizer = std::exp(hybrid.modes().logWeight(0)) + std::exp(hybrid.modes().logWeight(1));
    for (Eigen::Index k = 0; k < 2; ++k)
    {
        EXPECT_NEAR(std::exp(hybrid.modes().logWeight(k)) / normalizer, expected[std::size_t(k)] / total, 1e-12) << k;
    }

    // Modes that are all certain of a bias outside the bounds cannot meet them, and leave the hybrid as it was.
    Matrix5 certain = priorCovariance();
    certain.row(4).setZero();
    certain.col(4).setZero();
    auto excluded = Emrys::HybridGaussianParams<State, Mode>{
        Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Array2d{0.3, 0.7}),
        GaussianParams<State>{State{}, priorMean(), certain}
    };
    double const bias = priorMean()(4);
    auto const refused = constrain(excluded, inequality<Bias>(Vector1{1.0}, Vector1{bias + 1.0}, Vector1{inf}));
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error(), Emrys::NumericError::ZeroSum);
    EXPECT_NEAR(std::exp(excluded.modes().logWeight(0)), 0.3, 1e-15);
    expectMoments(momentsOf(excluded.conditional(1)), Moments{priorMean(), certain}, 0.0);
}

// On a state with a unit quaternion, a constraint on the position moves the attitude too, through their
// correlation, and the reset carries the covariance as an update's does: the attitude stays a unit quaternion, the
// position meets the constraint, and D P D^T is zero.
TEST(Constraint, AStateWithAResetKeepsItsGroupAndMeetsTheConstraint)
{
    struct Attitude : Emrys::UnitQuaternion<>
    {};

    using Pose = Composite<Attitude, Position>;
    Eigen::Matrix<double, 6, 1> mean;
    mean << 0.5, 0.5, 0.5, 0.5, 1.0, -2.0;
    Matrix5 const covariance = 0.1 * priorCovariance();
    auto state = GaussianParams<Pose>{Pose{}, mean, covariance};
    ASSERT_TRUE(constrain(state, equality<Position>(Eigen::RowVector2d{1.0, 1.0}, Vector1{0.5})));
    EXPECT_NEAR(state.mean().head<4>().norm(), 1.0, 1e-14);
    EXPECT_NEAR(state.mean()(4) + state.mean()(5), 0.5, 1e-12);
    EXPECT_GT((state.mean().head<4>() - mean.head<4>()).norm(), 1e-3);
    Eigen::RowVectorXd h = Eigen::RowVectorXd::Zero(5);
    h(3) = 1.0;
    h(4) = 1.0;
    Matrix5 const constrained = state.covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((h * constrained).cwiseAbs().maxCoeff(), 1e-12);
}
