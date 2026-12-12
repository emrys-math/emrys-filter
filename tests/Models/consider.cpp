// The consider, or Schmidt-Kalman, update: consider() of Models/NamedArguments.h, an argument of observe()
// (Models/MeasurementModel.h), carried out by kalmanConditionInPlace() of Models/Condition.h and by the
// iterated update of Models/IteratedUpdate.h (decisions.md [consider-states]). The
// considered block keeps the prior's mean and covariance block, and every other row of the posterior,
// its cross-covariance with the considered block included, is the full update's; the innovation, so
// the NIS and the log-likelihood, is unchanged. That holds under Linearized, Unscented, and
// Iterated<Linearized>, in each covariance update form, with mixture noise, for a considered block the
// model doesn't read, on a unit quaternion, whose reset leaves the considered block alone, and in each
// mode of an ImmFilter (Filters/ImmFilter.h). With the considered block unread and uncorrelated, the
// update is the update of the rest alone. Selected repetitions of a repeated block are considered as
// the tagged blocks with their coordinates are, and an update given selected repetitions, as a
// Rao-Blackwellized filter's, is the update given the tagged block ([placed-selected-values]). The
// square-root form (Models/FormSteps.h), by the Joseph form's root, and the U-D form (Models/UdSteps.h), by
// the Joseph form's factors, give the covariance form's consider update to rounding under the same methods,
// spread from the U-D form's upper axes where it is the U-D form [sigma-point-axes], for a block they don't read, for a
// measurement of two correlated readings, in a mixture, and, the square-root form, on a unit quaternion.

#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "unequal_dimensions.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::additiveNoise;
using Emrys::block;
using Emrys::Composite;
using Emrys::consider;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::measurementModel;
using Emrys::observe;
using Emrys::path;
using Emrys::reads;
using Emrys::ScalarOf;

using EmrysTest::FormFilters::spreadAsIn;

namespace methods = Emrys::methods;
namespace updates = Emrys::updates;

namespace
{

struct Position : Linear<2>
{};

struct Bias : Linear<1>
{};

struct Drift : Linear<1>
{};

using State = Composite<Position, Bias, Drift>;

using Vector1 = Eigen::Matrix<double, 1, 1>;
using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

// The difference rows of each block of State.
constexpr Eigen::Index biasRow = 2;
constexpr Eigen::Index driftRow = 3;

// A prior whose blocks are all correlated, so that every block of the posterior moves under the
// full update.
GaussianParams<State>
makePrior()
{
    auto const cov =
        Matrix4{{1.0, 0.2, 0.3, 0.1}, {0.2, 2.0, -0.2, 0.25}, {0.3, -0.2, 0.5, 0.05}, {0.1, 0.25, 0.05, 0.8}};
    return {State{}, Vector4{3.0, 4.0, 0.2, -0.1}, cov};
}

// A range from the origin read with an additive bias, h(p, b) = |p| + b: nonlinear in the position
// and linear in the bias, so that an Iterated update's iterates of the position are the same whether
// the bias moves or not.
template <typename Noise>
auto
makeRangeModel(Noise noise)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{
                Eigen::numext::sqrt(T(block<Position>(inSpace, x).squaredNorm())) + block<Bias>(inSpace, x)(0)
            };
        },
        reads(path<Position>, path<Bias>),
        additiveNoise(std::move(noise))
    );
}

auto const rangeNoise = GaussianParams<Linear<1>>{Vector1{0.0}, Vector1{0.04}};

// A range read with a scale error, h(p, b) = e^b |p|: nonlinear in the bias too, so that an Iterated
// update's iterates of the position depend on where the bias is at each iterate, and a sigma-point
// method's fit on the bias's variance.
template <typename Noise>
auto
makeScaledRangeModel(Noise noise)
{
    return measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 1, 1>{
                Eigen::numext::exp(T(block<Bias>(inSpace, x)(0)))
                * Eigen::numext::sqrt(T(block<Position>(inSpace, x).squaredNorm()))
            };
        },
        reads(path<Position>, path<Bias>),
        additiveNoise(std::move(noise))
    );
}

// The rows of a 4-vector or the rows and columns of a 4 by 4 matrix outside the considered row c.
Eigen::Matrix<double, 3, 1>
rest(Vector4 const & v, Eigen::Index c)
{
    auto result = Eigen::Matrix<double, 3, 1>{};
    for (Eigen::Index i = 0, k = 0; i < 4; ++i)
    {
        if (i != c)
        {
            result(k++) = v(i);
        }
    }
    return result;
}

// The posterior of a consider update must equal the full update's outside the considered row c,
// cross-covariance included, and the prior's at c: its mean and variance exactly.
template <typename Considered, typename Full>
void
expectConsiderPosterior(
    Considered const & considered,
    Full const & full,
    GaussianParams<State> const & prior,
    Eigen::Index c,
    double tolerance
)
{
    Vector4 const mean = considered.mean();
    Matrix4 const cov = considered.covarianceLower();
    Matrix4 const fullCov = full.covarianceLower();
    EXPECT_LT((rest(mean, c) - rest(Vector4{full.mean()}, c)).norm(), tolerance);
    EXPECT_EQ(mean(c), prior.mean()(c));
    EXPECT_EQ(cov(c, c), prior.covarianceLower()(c, c));
    for (Eigen::Index i = 0; i < 4; ++i)
    {
        for (Eigen::Index j = 0; j <= i; ++j)
        {
            if (i != c || j != c)
            {
                EXPECT_NEAR(cov(i, j), fullCov(i, j), tolerance) << i << ", " << j;
            }
        }
    }
    EXPECT_TRUE(cov.isApprox(cov.transpose(), 1e-14));
}

}  // namespace

// consider() is an argument of observe(): the measurement names its blocks by type, and one that
// considers none is the full update.
TEST(Consider, IsAnArgumentOfObserve)
{
    using Model = decltype(makeRangeModel(rangeNoise));
    using Full =
        std::remove_cvref_t<decltype(observe(methods::linearized(), std::declval<Model const &>(), Vector1{5.1}))>;
    using Considered = std::remove_cvref_t<
        decltype(observe(methods::linearized(), std::declval<Model const &>(), Vector1{5.1}, consider(path<Bias>)))>;
    using Both = std::remove_cvref_t<decltype(observe(
        methods::linearized(),
        std::declval<Model const &>(),
        Vector1{5.1},
        updates::joseph(),
        consider(path<Bias>, Drift{})
    ))>;
    static_assert(std::is_same_v<Full::ConsiderType, Emrys::Consider<>>);
    static_assert(std::is_same_v<Considered::ConsiderType, Emrys::Consider<Emrys::TagPath<Bias>>>);
    static_assert(std::is_same_v<Both::ConsiderType, Emrys::Consider<Emrys::TagPath<Bias>, Emrys::TagPath<Drift>>>);
    static_assert(std::is_same_v<Both::FormType, updates::Joseph>);
    static_assert(!Emrys::internal::hasConsider<Full>);
    static_assert(Emrys::internal::hasConsider<Considered>);
}

// Under each method and each covariance update form, considering the bias the model reads keeps the
// bias's mean and variance exactly, and gives every other entry of the posterior and the NIS and
// log-likelihood of the full update. The full update is the reference: [consider-states] shows the
// two agree there in exact arithmetic, so the tolerance is rounding, larger for Iterated, whose last
// linearization differs from the full update's in the last digits of the iterate.
TEST(Consider, KeepsTheConsideredBlockAndMatchesTheFullUpdateElsewhere)
{
    GaussianParams<State> const prior = makePrior();
    auto const model = makeRangeModel(rangeNoise);
    auto const z = Vector1{5.6};
    auto const check = [&](auto const & method, auto const & form, double tolerance) {
        auto const full = Emrys::update(prior, observe(method, model, z, form));
        auto const considered = Emrys::update(prior, observe(method, model, z, form, consider(path<Bias>)));
        ASSERT_TRUE(full && considered);
        expectConsiderPosterior(
            considered->branches[0].posterior,
            full->branches[0].posterior,
            prior,
            biasRow,
            tolerance
        );
        EXPECT_NEAR(considered->logLikelihood(), full->logLikelihood(), 1e-14);
        EXPECT_NEAR(considered->branches[0].nis(), full->branches[0].nis(), 1e-14);
        // The full update does move the bias, so the test sees a difference.
        EXPECT_GT(std::abs(full->branches[0].posterior.mean()(biasRow) - prior.mean()(biasRow)), 1e-3);
    };
    auto const iterated = methods::iterated(methods::linearized(), {.tolerance = 1e-12, .maxIterations = 20});
    auto const forms = [&](auto const & method, double tolerance) {
        check(method, updates::standard(), tolerance);
        check(method, updates::symmetric(), tolerance);
        check(method, updates::joseph(), tolerance);
    };
    forms(methods::linearized(), 1e-14);
    forms(methods::unscented(), 1e-13);
    forms(iterated, 1e-10);
}

// Through a KalmanFilter, the update in place gives the posterior that update() returns.
TEST(Consider, AKalmanFilterUpdatesInPlaceAsUpdateDoes)
{
    GaussianParams<State> const prior = makePrior();
    auto const measurement =
        observe(methods::unscented(), makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Bias>));
    auto const model =
        Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Bias>{0.1}, Emrys::RandomWalk<Drift>{0.1});
    auto filter = Emrys::KalmanFilter{model, prior};
    auto const updated = filter.update(measurement);
    auto const reference = Emrys::update(prior, measurement);
    ASSERT_TRUE(updated && reference);
    EXPECT_EQ(Vector4{filter.state().mean()}, Vector4{reference->branches[0].posterior.mean()});
    EXPECT_LT((filter.state().covarianceLower() - reference->branches[0].posterior.covarianceLower()).norm(), 1e-15);
    EXPECT_EQ(filter.state().mean()(biasRow), prior.mean()(biasRow));
}

// With mixture noise every branch is the full update's branch outside the bias and keeps the
// bias's prior, so the branches share the bias's mean and variance, and the branch weights and the
// mixture's log-likelihood are the full update's.
TEST(Consider, EveryBranchOfMixtureNoiseKeepsTheConsideredBlock)
{
    GaussianParams<State> const prior = makePrior();
    auto noise = GaussianMixtureParams<Linear<1>>{1};
    noise.add(std::log(0.9), Vector1{0.0}, Vector1{0.04});
    noise.add(std::log(0.1), Vector1{0.5}, Vector1{2.0});
    auto const model = makeRangeModel(noise);
    auto const z = Vector1{5.6};
    auto const check = [&](auto const & form) {
        auto const full = Emrys::update(prior, observe(methods::unscented(), model, z, form));
        auto const considered =
            Emrys::update(prior, observe(methods::unscented(), model, z, form, consider(path<Bias>)));
        ASSERT_TRUE(full && considered);
        ASSERT_EQ(considered->branches.size(), 2u);
        for (std::size_t i = 0; i < 2; ++i)
        {
            expectConsiderPosterior(
                considered->branches[i].posterior,
                full->branches[i].posterior,
                prior,
                biasRow,
                1e-13
            );
            EXPECT_NEAR(considered->branches[i].logWeight, full->branches[i].logWeight, 1e-13) << i;
        }
        EXPECT_NEAR(considered->logLikelihood(), full->logLikelihood(), 1e-13);
    };
    check(updates::standard());
    check(updates::symmetric());
    check(updates::joseph());
}

// A considered block the model doesn't read is reached through its covariance with the blocks read:
// the drift's mean and variance stay, and its covariance with the position and the bias, which the
// full update changes, is the full update's.
TEST(Consider, AConsideredBlockTheModelDoesNotRead)
{
    GaussianParams<State> const prior = makePrior();
    auto const model = makeRangeModel(rangeNoise);
    auto const z = Vector1{5.6};
    auto const check = [&](auto const & form) {
        auto const full = Emrys::update(prior, observe(methods::linearized(), model, z, form));
        auto const considered =
            Emrys::update(prior, observe(methods::linearized(), model, z, form, consider(path<Drift>)));
        ASSERT_TRUE(full && considered);
        auto const & posterior = considered->branches[0].posterior;
        expectConsiderPosterior(posterior, full->branches[0].posterior, prior, driftRow, 1e-14);
        // The drift's covariance with the position did change.
        EXPECT_GT(std::abs(posterior.covarianceLower()(driftRow, 0) - prior.covarianceLower()(driftRow, 0)), 1e-3);
    };
    check(updates::standard());
    check(updates::symmetric());
    check(updates::joseph());
}

// With the considered block neither read nor correlated with the rest, H_c = 0 and P_xc = 0, the
// update of the rest is the update of a filter over the rest alone.
TEST(Consider, AnUnreadUncorrelatedBlockLeavesTheUpdateOfTheRest)
{
    using Rest = Composite<Position, Bias>;
    Matrix4 cov = makePrior().covarianceLower();
    cov.row(driftRow).head<3>().setZero();
    cov.col(driftRow).head<3>().setZero();
    auto const prior = GaussianParams<State>{State{}, makePrior().mean(), cov};
    auto const restPrior = GaussianParams<Rest>{
        Rest{},
        Eigen::Vector3d{prior.mean().head<3>()},
        Eigen::Matrix3d{cov.topLeftCorner<3, 3>()}
    };
    auto const z = Vector1{5.6};
    auto const considered =
        Emrys::update(prior, observe(methods::linearized(), makeRangeModel(rangeNoise), z, consider(path<Drift>)));
    auto const alone = Emrys::update(restPrior, observe(methods::linearized(), makeRangeModel(rangeNoise), z));
    ASSERT_TRUE(considered && alone);
    auto const & posterior = considered->branches[0].posterior;
    EXPECT_LT((posterior.mean().head<3>() - alone->branches[0].posterior.mean()).norm(), 1e-14);
    EXPECT_LT(
        (Matrix4{posterior.covarianceLower()}.topLeftCorner<3, 3>() - alone->branches[0].posterior.covarianceLower())
            .norm(),
        1e-14
    );
    EXPECT_EQ(Matrix4{posterior.covarianceLower()}.row(driftRow), cov.row(driftRow));
    EXPECT_EQ(posterior.mean()(driftRow), prior.mean()(driftRow));
}

// On a pose, a unit quaternion and a position, a measured body direction moves the attitude, whose
// reset carries the covariance to the posterior's tangent space. Considering the position, which
// the model doesn't read, the attitude's mean and covariance and its covariance with the position are
// the full update's, reset included, and the position keeps its mean and covariance exactly.
TEST(Consider, TheResetOfAUnitQuaternionLeavesTheConsideredBlock)
{
    namespace ud = EmrysTest::UnequalDimensions;
    GaussianParams<ud::Pose> const prior = ud::pose();
    Eigen::Vector3d const body = Eigen::Vector3d::UnitX();
    auto const model = measurementModel(
        [body]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return EmrysTest::rotate(Eigen::Matrix<T, 4, 1>{block<ud::Orientation>(inSpace, x)}, body).eval();
        },
        reads(path<ud::Orientation>),
        additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), 0.001 * Eigen::Matrix3d::Identity()})
    );
    Eigen::Vector3d const observed = EmrysTest::rotate(
        EmrysTest::multiply(ud::turned, EmrysTest::exponential(Eigen::Vector3d{0.2, -0.1, 0.15})),
        body
    );
    auto const check = [&](auto const & form) {
        auto const full = Emrys::update(prior, observe(methods::linearized(), model, observed, form));
        auto const considered =
            Emrys::update(prior, observe(methods::linearized(), model, observed, form, consider(path<ud::Position>)));
        ASSERT_TRUE(full && considered);
        auto const & a = considered->branches[0].posterior;
        auto const & b = full->branches[0].posterior;
        using Matrix5 = Eigen::Matrix<double, 5, 5>;
        Matrix5 const cov = a.covarianceLower();
        Matrix5 const fullCov = b.covarianceLower();
        EXPECT_LT((a.mean().template head<4>() - b.mean().template head<4>()).norm(), 1e-14);
        EXPECT_EQ(Eigen::Vector2d{a.mean().template tail<2>()}, Eigen::Vector2d{prior.mean().tail<2>()});
        EXPECT_LT((cov.leftCols<3>() - fullCov.leftCols<3>()).norm(), 1e-14);
        Eigen::Matrix2d const position = cov.bottomRightCorner<2, 2>();
        Eigen::Matrix2d const priorPosition = Matrix5{prior.covarianceLower()}.bottomRightCorner<2, 2>();
        EXPECT_EQ(position, priorPosition);
        // The attitude moved enough for the reset to matter, and the full update moved the position.
        EXPECT_GT(Emrys::minus(prior.space(), b.mean(), prior.mean()).template head<3>().norm(), 0.05);
        EXPECT_GT((b.mean().template tail<2>() - prior.mean().tail<2>()).norm(), 1e-3);
    };
    check(updates::standard());
    check(updates::symmetric());
    check(updates::joseph());
}

// An ImmFilter's update conditions each mode's Gaussian, so each keeps the bias the measurement
// considers, while its position moves.
TEST(Consider, EachModeOfAnImmFilterKeepsTheConsideredBlock)
{
    struct Slow
    {};

    struct Fast
    {};

    struct Mode : Emrys::Named<Slow, Fast>
    {};

    auto const walk = [](double density) {
        return Emrys::blockwise(
            Emrys::RandomWalk<Position>{density},
            Emrys::RandomWalk<Bias>{0.01},
            Emrys::RandomWalk<Drift>{0.01}
        );
    };
    GaussianParams<State> const prior = makePrior();
    auto filter = Emrys::ImmFilter{
        Emrys::ContinuousTimeMarkovChain<Mode>::persistent(0.1),
        Emrys::byMode<Mode>(Emrys::when<Slow>(walk(0.1)), Emrys::when<Fast>(walk(1.0))),
        Emrys::HybridParams{
            Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Array2d{0.5, 0.5}),
            std::vector<GaussianParams<State>>{prior, prior}
        }
    };
    ASSERT_TRUE(
        filter.update(observe(methods::linearized(), makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Bias>)))
    );
    for (Eigen::Index m = 0; m < 2; ++m)
    {
        auto const & mode = filter.state().conditional(m);
        EXPECT_EQ(mode.mean()(biasRow), prior.mean()(biasRow)) << m;
        EXPECT_EQ(mode.covarianceLower()(biasRow, biasRow), prior.covarianceLower()(biasRow, biasRow)) << m;
        EXPECT_GT(std::abs(mode.mean()(0) - prior.mean()(0)), 1e-3) << m;
    }
}

namespace
{

struct Landmark : Linear<2>
{};

struct Landmarks : Emrys::Repeated<Landmark, 6>
{
    using Repeated::Repeated;
};

/// a vehicle and three landmarks, and the same coordinates with a tag per landmark
using Map = Composite<Position, Landmarks>;

struct First : Linear<2>
{};

struct Second : Linear<2>
{};

struct Third : Linear<2>
{};

using TaggedMap = Composite<Position, First, Second, Third>;

using Vector8 = Eigen::Matrix<double, 8, 1>;
using Matrix8 = Eigen::Matrix<double, 8, 8>;

Vector8
mapMean()
{
    Vector8 mean;
    mean << 1.0, 2.0, 10.0, 4.0, -3.0, 8.0, 6.0, -7.0;
    return mean;
}

// A covariance with every block correlated with every other: A A^T + I / 2 for a fixed full A.
Matrix8
mapCovariance()
{
    Matrix8 a;
    for (Eigen::Index i = 0; i < 8; ++i)
    {
        for (Eigen::Index j = 0; j < 8; ++j)
        {
            a(i, j) = 0.3 * std::sin(1.0 + 3.0 * double(i) + 7.0 * double(j));
        }
    }
    return a * a.transpose() + 0.5 * Matrix8::Identity();
}

// The ranges from the vehicle, the input's first block, to the three landmarks after it, whatever the
// blocks they are read as.
template <typename... Items>
auto
makeRanges(Items const &... items)
{
    return measurementModel(
        []<typename T>(auto const & x) {
            Eigen::Matrix<T, 3, 1> z;
            for (Eigen::Index i = 0; i < 3; ++i)
            {
                z(i) = Eigen::numext::sqrt(T((x.template segment<2>(2 + 2 * i) - x.template head<2>()).squaredNorm()));
            }
            return z;
        },
        reads(path<Position>, items...),
        additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), 0.04 * Eigen::Matrix3d::Identity()})
    );
}

}  // namespace

// Considering one landmark, a list of them in any order, or a sequence, keeps those landmarks as
// considering their tagged blocks does, under each method.
TEST(Consider, SelectedRepetitionsAreConsideredAsTheirTaggedBlocks)
{
    auto const prior = GaussianParams<Map>{Map{Position{}, Landmarks{Landmark{}, 3}}, mapMean(), mapCovariance()};
    auto const tagged = GaussianParams<TaggedMap>{mapMean(), mapCovariance()};
    auto const model = makeRanges(path<Landmarks>);
    auto const taggedModel = makeRanges(path<First>, path<Second>, path<Third>);
    Eigen::Vector3d const z{9.5, 7.0, 9.6};
    auto const check = [&](auto const & method, auto const & selected, auto const & byTag, double tolerance) {
        auto const a = Emrys::update(prior, observe(method, model, z, selected));
        auto const b = Emrys::update(tagged, observe(method, taggedModel, z, byTag));
        ASSERT_TRUE(a && b);
        auto const & posterior = a->branches[0].posterior;
        EXPECT_LT((posterior.mean() - b->branches[0].posterior.mean()).norm(), tolerance);
        Eigen::MatrixXd const lowerA = posterior.covarianceLower().template triangularView<Eigen::Lower>();
        Eigen::MatrixXd const lowerB =
            b->branches[0].posterior.covarianceLower().template triangularView<Eigen::Lower>();
        EXPECT_LT((lowerA - lowerB).norm(), tolerance);
        EXPECT_GT((posterior.mean() - mapMean()).norm(), 1e-3);
    };
    auto const iterated = methods::iterated(methods::linearized(), {.tolerance = 1e-12, .maxIterations = 20});
    auto const methodsOf = [&](auto const & selected, auto const & byTag) {
        check(methods::linearized(), selected, byTag, 1e-12);
        check(methods::unscented(), selected, byTag, 1e-12);
        check(iterated, selected, byTag, 1e-10);
    };
    methodsOf(consider(path<Landmarks>[1]), consider(path<Second>));
    methodsOf(consider(path<Landmarks>[std::array{2, 0}]), consider(path<Third>, path<First>));
    methodsOf(
        consider(path<Landmarks>[Eigen::seqN(1, 2)], path<Position>),
        consider(path<Second>, path<Third>, path<Position>)
    );
}

namespace
{

/// the two landmarks at either end, given together, with the third first
struct Ends : Composite<Third, First>
{};

using EndsMap = Composite<Position, Second, Ends>;

// The prior over the rest of a map, the blocks not given, at the rows \a rows of the map's moments.
template <typename Rest>
GaussianParams<Rest>
restPrior(std::vector<Eigen::Index> const & rows)
{
    auto const n = Eigen::Index(rows.size());
    Eigen::VectorXd mean(n);
    Eigen::MatrixXd covariance(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        mean(i) = mapMean()(rows[std::size_t(i)]);
        for (Eigen::Index j = 0; j < n; ++j)
        {
            covariance(i, j) = mapCovariance()(rows[std::size_t(i)], rows[std::size_t(j)]);
        }
    }
    return {mean, covariance};
}

// Two posteriors agree, and the update moved the prior.
template <typename A, typename B, typename Prior>
void
expectSamePosterior(A const & a, B const & b, Prior const & prior)
{
    ASSERT_TRUE(a && b);
    auto const & posterior = a->branches[0].posterior;
    EXPECT_LT((posterior.mean() - b->branches[0].posterior.mean()).norm(), 1e-12);
    Eigen::MatrixXd const lowerA = posterior.covarianceLower().template triangularView<Eigen::Lower>();
    Eigen::MatrixXd const lowerB = b->branches[0].posterior.covarianceLower().template triangularView<Eigen::Lower>();
    EXPECT_LT((lowerA - lowerB).norm(), 1e-12);
    EXPECT_GT((posterior.mean() - prior.mean()).norm(), 1e-3);
}

}  // namespace

// An update given one landmark, or a list of them as one block in the list's order, is the update
// given the tagged block with the same coordinates, the landmark known exactly or uncertain.
TEST(Consider, AnUpdateGivenSelectedRepetitionsIsGivenTheirTaggedBlock)
{
    auto const space = Map{Position{}, Landmarks{Landmark{}, 3}};
    Eigen::Vector3d const z{9.5, 7.0, 9.6};
    auto const model = makeRanges(path<Landmarks>);
    {
        using Rest = Composite<Position, First, Third>;
        auto const prior = restPrior<Rest>({0, 1, 2, 3, 6, 7});
        Eigen::Vector2d const landmark{-2.8, 8.3};
        auto const uncertain = GaussianParams<Landmark>{landmark, 0.2 * Eigen::Matrix2d::Identity()};
        auto const taggedModel = makeRanges(path<First>, path<Second>, path<Third>);
        for (auto const & method : {methods::linearized()})
        {
            expectSamePosterior(
                Emrys::update(prior, observe(method, model, z), Emrys::given<Landmarks>(space, landmark, 1)),
                Emrys::update(prior, observe(method, taggedModel, z), Emrys::given<Second>(TaggedMap{}, landmark)),
                prior
            );
        }
        expectSamePosterior(
            Emrys::update(prior, observe(methods::unscented(), model, z), Emrys::given<Landmarks>(space, uncertain, 1)),
            Emrys::update(
                prior,
                observe(methods::unscented(), taggedModel, z),
                Emrys::given<Second>(TaggedMap{}, uncertain)
            ),
            prior
        );
    }
    {
        using Rest = Composite<Position, Second>;
        auto const prior = restPrior<Rest>({0, 1, 4, 5});
        Eigen::Vector4d const ends{6.2, -6.8, 10.1, 3.9};
        auto const endsModel = makeRanges(path<Ends, First>, path<Second>, path<Ends, Third>);
        auto const list = std::array{2, 0};
        expectSamePosterior(
            Emrys::update(prior, observe(methods::unscented(), model, z), Emrys::given<Landmarks>(space, ends, list)),
            Emrys::update(prior, observe(methods::unscented(), endsModel, z), Emrys::given<Ends>(EndsMap{}, ends)),
            prior
        );
    }
}

// The square-root form's consider update against the covariance form's, under each method: every
// entry of the posterior is the covariance form's to rounding, the considered row's mean is the
// prior's exactly, since the step there is zero, and its variance the prior's to rounding, since the
// Joseph form's root keeps S's rows there; the NIS and log-likelihood are the covariance form's. Through
// a SqrtKalmanFilter, so that the filter's update in place takes it. The scaled range is nonlinear in
// the bias, so an Iterated update agrees only if its iterates keep the bias at the prior, and
// Iterated<Unscented> only if the posterior of the blocks read it spreads its points by keeps the
// bias's variance.
TEST(Consider, TheSquareRootFormGivesTheCovarianceFormsUpdate)
{
    GaussianParams<State> const prior = makePrior();
    auto const process =
        Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Bias>{0.1}, Emrys::RandomWalk<Drift>{0.1});
    auto const z = Vector1{5.6};
    auto const check = [&](auto const & method, auto const & model, double tolerance) {
        auto const full = Emrys::update(prior, observe(method, model, z));
        auto const reference = Emrys::update(prior, observe(method, model, z, consider(path<Bias>)));
        auto filter = Emrys::SqrtKalmanFilter{process, Emrys::toSqrt(prior).value()};
        auto const updated = filter.update(observe(method, model, z, consider(path<Bias>)));
        ASSERT_TRUE(full && reference && updated);
        auto const & expected = reference->branches[0].posterior;
        Vector4 const mean = filter.state().mean();
        Matrix4 const cov = *filter.state().covariance();
        EXPECT_LT((mean - Vector4{expected.mean()}).norm(), tolerance);
        EXPECT_EQ(mean(biasRow), prior.mean()(biasRow));
        EXPECT_LT((cov - Matrix4{expected.covarianceLower()}).norm(), tolerance);
        EXPECT_NEAR(cov(biasRow, biasRow), prior.covarianceLower()(biasRow, biasRow), 1e-15);
        EXPECT_NEAR(updated->branches[0].nis(), reference->branches[0].nis(), 1e-13);
        EXPECT_NEAR(updated->logLikelihood(), reference->logLikelihood(), 1e-13);
        // The full update does move the bias, so the test sees a difference.
        EXPECT_GT(std::abs(full->branches[0].posterior.mean()(biasRow) - prior.mean()(biasRow)), 1e-3);
    };
    auto const iterate = Emrys::IteratedOptions<>{.tolerance = 1e-12, .maxIterations = 20};
    auto const range = makeRangeModel(rangeNoise);
    check(methods::linearized(), range, 1e-14);
    check(methods::unscented(), range, 1e-13);
    auto const scaled = makeScaledRangeModel(rangeNoise);
    check(methods::linearized(), scaled, 1e-14);
    check(methods::unscented(), scaled, 1e-13);
    check(methods::iterated(methods::linearized(), iterate), scaled, 1e-10);
    check(methods::iterated(methods::unscented(), iterate), scaled, 1e-10);
}

// The square-root form reaches a considered block the model doesn't read through its rows of the root:
// the drift keeps its mean exactly and its variance to rounding, and its covariance with the rest is
// the covariance form's.
TEST(Consider, TheSquareRootFormConsidersABlockTheModelDoesNotRead)
{
    GaussianParams<State> const prior = makePrior();
    auto const measurement =
        observe(methods::linearized(), makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Drift>));
    auto const reference = Emrys::update(prior, measurement);
    auto root = Emrys::toSqrt(prior).value();
    ASSERT_TRUE(reference && Emrys::internal::updateInPlace<false>(root, measurement));
    auto const & expected = reference->branches[0].posterior;
    Matrix4 const cov = *root.covariance();
    EXPECT_LT((Vector4{root.mean()} - Vector4{expected.mean()}).norm(), 1e-14);
    EXPECT_EQ(root.mean()(driftRow), prior.mean()(driftRow));
    EXPECT_LT((cov - Matrix4{expected.covarianceLower()}).norm(), 1e-14);
    EXPECT_NEAR(cov(driftRow, driftRow), prior.covarianceLower()(driftRow, driftRow), 1e-15);
    // The drift's covariance with the position did change.
    EXPECT_GT(std::abs(cov(driftRow, 0) - prior.covarianceLower()(driftRow, 0)), 1e-3);
}

// A mixture of square-root components updates each component in its own form, so each keeps the
// considered bias as the covariance form's mixture does, and the weights and evidence are that
// mixture's.
TEST(Consider, AMixtureOfSquareRootComponentsKeepsTheConsideredBlock)
{
    GaussianParams<State> const first = makePrior();
    auto const second = GaussianParams<State>{State{}, Vector4{2.5, 4.5, -0.1, 0.2}, Matrix4{first.covarianceLower()}};
    auto covariance = GaussianMixtureParams<State>{State{}};
    auto squareRoot = Emrys::MixtureParams<Emrys::SqrtGaussian<State>>{State{}};
    for (auto const & [weight, gaussian] : {std::pair{0.7, first}, std::pair{0.3, second}})
    {
        covariance.add(std::log(weight), gaussian);
        squareRoot.add(std::log(weight), Emrys::toSqrt(gaussian).value());
    }
    auto const process =
        Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Bias>{0.1}, Emrys::RandomWalk<Drift>{0.1});
    auto expected = Emrys::MixtureFilter{process, covariance};
    auto filter = Emrys::MixtureFilter{process, squareRoot};
    auto const measurement =
        observe(methods::unscented(), makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Bias>));
    auto const reference = expected.update(measurement);
    auto const updated = filter.update(measurement);
    ASSERT_TRUE(reference && updated);
    EXPECT_NEAR(updated->logLikelihood(), reference->logLikelihood(), 1e-13);
    ASSERT_EQ(filter.state().size(), 2);
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        auto const & component = filter.state()[i].component;
        auto const & other = expected.state()[i].component;
        EXPECT_NEAR(filter.state()[i].logWeight, expected.state()[i].logWeight, 1e-13) << i;
        EXPECT_LT((Vector4{component.mean()} - Vector4{other.mean()}).norm(), 1e-13) << i;
        EXPECT_LT((*component.covariance() - Matrix4{other.covarianceLower()}).norm(), 1e-13) << i;
        EXPECT_EQ(component.mean()(biasRow), (i == 0 ? first : second).mean()(biasRow)) << i;
    }
}

// The U-D form's consider update against the covariance form's, as the square-root form's is above:
// every entry of the posterior to rounding, the considered mean exactly, its variance to rounding, and
// the NIS and log-likelihood the covariance form's. The measurement is one scalar, so the whole gain is
// the scalar's.
TEST(Consider, TheUdFormGivesTheCovarianceFormsUpdate)
{
    GaussianParams<State> const prior = makePrior();
    auto const process =
        Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Bias>{0.1}, Emrys::RandomWalk<Drift>{0.1});
    auto const z = Vector1{5.6};
    auto const check = [&](auto const & method, auto const & model, double tolerance) {
        auto const upper = spreadAsIn<Emrys::UdGaussianParams<State>>(method);
        auto const reference = Emrys::update(prior, observe(upper, model, z, consider(path<Bias>)));
        auto filter = Emrys::UdKalmanFilter{process, Emrys::toUd(prior).value()};
        auto const updated = filter.update(observe(method, model, z, consider(path<Bias>)));
        ASSERT_TRUE(reference && updated);
        auto const & expected = reference->branches[0].posterior;
        Vector4 const mean = filter.state().mean();
        Matrix4 const cov = *filter.state().covariance();
        EXPECT_LT((mean - Vector4{expected.mean()}).norm(), tolerance);
        EXPECT_EQ(mean(biasRow), prior.mean()(biasRow));
        EXPECT_LT((cov - Matrix4{expected.covarianceLower()}).norm(), tolerance);
        EXPECT_NEAR(cov(biasRow, biasRow), prior.covarianceLower()(biasRow, biasRow), 1e-15);
        EXPECT_NEAR(updated->branches[0].nis(), reference->branches[0].nis(), 1e-13);
        EXPECT_NEAR(updated->logLikelihood(), reference->logLikelihood(), 1e-13);
    };
    auto const iterate = Emrys::IteratedOptions<>{.tolerance = 1e-12, .maxIterations = 20};
    auto const range = makeRangeModel(rangeNoise);
    check(methods::linearized(), range, 1e-14);
    check(methods::unscented(), range, 1e-13);
    auto const scaled = makeScaledRangeModel(rangeNoise);
    check(methods::linearized(), scaled, 1e-14);
    check(methods::unscented(), scaled, 1e-13);
    check(methods::iterated(methods::linearized(), iterate), scaled, 1e-10);
    check(methods::iterated(methods::unscented(), iterate), scaled, 1e-10);
}

// Two readings with correlated noise, considering the bias, which both read, and the drift, which
// neither does. The U-D form decorrelates the readings and folds them one at a time, so it gives the
// consider update of the whole measurement only by zeroing rows of the whole measurement's gain: a
// second reading folded after the first had kept the prior's P_cc would see a different covariance.
// The square-root and U-D forms both give the covariance form's posterior.
TEST(Consider, TwoCorrelatedReadingsAreConsideredAsOneMeasurement)
{
    GaussianParams<State> const prior = makePrior();
    auto const model = measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            auto const p = block<Position>(inSpace, x);
            T const b = block<Bias>(inSpace, x)(0);
            return Eigen::Matrix<T, 2, 1>{Eigen::numext::sqrt(T(p.squaredNorm())) + b, p(0) - p(1) + T(2) * b};
        },
        reads(path<Position>, path<Bias>),
        additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d{{0.04, 0.012}, {0.012, 0.09}}})
    );
    auto const measurement =
        observe(methods::linearized(), model, Eigen::Vector2d{5.6, -0.7}, consider(path<Bias>, path<Drift>));
    auto const reference = Emrys::update(prior, measurement);
    auto root = Emrys::toSqrt(prior).value();
    auto ud = Emrys::toUd(prior).value();
    ASSERT_TRUE(reference);
    ASSERT_TRUE(Emrys::internal::updateInPlace<false>(root, measurement));
    ASSERT_TRUE(Emrys::internal::updateInPlace<false>(ud, measurement));
    auto const & expected = reference->branches[0].posterior;
    auto const check = [&](auto const & state) {
        Vector4 const mean = state.mean();
        Matrix4 const cov = *state.covariance();
        EXPECT_LT((mean - Vector4{expected.mean()}).norm(), 1e-14);
        EXPECT_LT((cov - Matrix4{expected.covarianceLower()}).norm(), 1e-14);
        for (Eigen::Index const c : {biasRow, driftRow})
        {
            EXPECT_EQ(mean(c), prior.mean()(c)) << c;
        }
        Eigen::Matrix2d const considered{
            {cov(biasRow, biasRow), cov(biasRow, driftRow)},
            {cov(driftRow, biasRow), cov(driftRow, driftRow)}
        };
        Matrix4 const priorCov = prior.covarianceLower();
        Eigen::Matrix2d const priorConsidered{
            {priorCov(biasRow, biasRow), priorCov(biasRow, driftRow)},
            {priorCov(driftRow, biasRow), priorCov(driftRow, driftRow)}
        };
        EXPECT_LT((considered - priorConsidered).norm(), 1e-15);
    };
    check(root);
    check(ud);
}

// A mixture of U-D components updates each in its own form, so each keeps the considered bias as the
// covariance form's mixture does, and the weights and evidence are that mixture's.
TEST(Consider, AMixtureOfUdComponentsKeepsTheConsideredBlock)
{
    GaussianParams<State> const first = makePrior();
    auto const second = GaussianParams<State>{State{}, Vector4{2.5, 4.5, -0.1, 0.2}, Matrix4{first.covarianceLower()}};
    auto covariance = GaussianMixtureParams<State>{State{}};
    auto factored = Emrys::MixtureParams<Emrys::UdGaussian<State>>{State{}};
    for (auto const & [weight, gaussian] : {std::pair{0.7, first}, std::pair{0.3, second}})
    {
        covariance.add(std::log(weight), gaussian);
        factored.add(std::log(weight), Emrys::toUd(gaussian).value());
    }
    auto const process =
        Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Bias>{0.1}, Emrys::RandomWalk<Drift>{0.1});
    auto expected = Emrys::MixtureFilter{process, covariance};
    auto filter = Emrys::MixtureFilter{process, factored};
    auto const upper = spreadAsIn<Emrys::UdGaussianParams<State>>(methods::unscented());
    auto const reference =
        expected.update(observe(upper, makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Bias>)));
    auto const updated =
        filter.update(observe(methods::unscented(), makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Bias>)));
    ASSERT_TRUE(reference && updated);
    EXPECT_NEAR(updated->logLikelihood(), reference->logLikelihood(), 1e-13);
    ASSERT_EQ(filter.state().size(), 2);
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        auto const & component = filter.state()[i].component;
        auto const & other = expected.state()[i].component;
        EXPECT_NEAR(filter.state()[i].logWeight, expected.state()[i].logWeight, 1e-13) << i;
        EXPECT_LT((Vector4{component.mean()} - Vector4{other.mean()}).norm(), 1e-13) << i;
        EXPECT_LT((*component.covariance() - Matrix4{other.covarianceLower()}).norm(), 1e-13) << i;
        EXPECT_EQ(component.mean()(biasRow), (i == 0 ? first : second).mean()(biasRow)) << i;
    }
}

// On a pose, the square-root form's consider update of the position, which the model doesn't read, is
// the covariance form's, the attitude's reset included, and the position keeps its mean exactly.
TEST(Consider, TheSquareRootFormsResetLeavesTheConsideredBlock)
{
    namespace ud = EmrysTest::UnequalDimensions;
    GaussianParams<ud::Pose> const prior = ud::pose();
    Eigen::Vector3d const body = Eigen::Vector3d::UnitX();
    auto const model = measurementModel(
        [body]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return EmrysTest::rotate(Eigen::Matrix<T, 4, 1>{block<ud::Orientation>(inSpace, x)}, body).eval();
        },
        reads(path<ud::Orientation>),
        additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), 0.001 * Eigen::Matrix3d::Identity()})
    );
    Eigen::Vector3d const observed = EmrysTest::rotate(
        EmrysTest::multiply(ud::turned, EmrysTest::exponential(Eigen::Vector3d{0.2, -0.1, 0.15})),
        body
    );
    auto const measurement = observe(methods::linearized(), model, observed, consider(path<ud::Position>));
    auto const reference = Emrys::update(prior, measurement);
    auto root = Emrys::toSqrt(prior).value();
    ASSERT_TRUE(reference && Emrys::internal::updateInPlace<false>(root, measurement));
    auto const & expected = reference->branches[0].posterior;
    using Matrix5 = Eigen::Matrix<double, 5, 5>;
    Matrix5 const cov = *root.covariance();
    EXPECT_LT((root.mean().template head<4>() - expected.mean().template head<4>()).norm(), 1e-14);
    EXPECT_EQ(Eigen::Vector2d{root.mean().template tail<2>()}, Eigen::Vector2d{prior.mean().tail<2>()});
    EXPECT_LT((cov - Matrix5{expected.covarianceLower()}).norm(), 1e-13);
    // The attitude moved enough for the reset to matter.
    EXPECT_GT(Emrys::minus(prior.space(), root.mean(), prior.mean()).template head<3>().norm(), 0.05);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// Two selections that name one landmark consider a coordinate twice.
TEST(ConsiderDeathTest, ASelectionNamesNoCoordinateTwice)
{
    auto const prior = GaussianParams<Map>{Map{Position{}, Landmarks{Landmark{}, 3}}, mapMean(), mapCovariance()};
    auto const model = makeRanges(path<Landmarks>);
    EXPECT_DEATH(
        (void)Emrys::update(
            prior,
            observe(
                methods::linearized(),
                model,
                Eigen::Vector3d{9.5, 7.0, 9.6},
                consider(path<Landmarks>[1], path<Landmarks>[Eigen::seqN(0, 2)])
            )
        ),
        "twice"
    );
}
#endif
