// The code that docs/first-filter.md, docs/patterns.md, docs/filters.md,
// docs/filter-structure.md, docs/linearizing-about.md, docs/considering.md,
// docs/constraints.md, and docs/adaptive-noise.md show: tools/page_snippets.py
// copies each region into its page.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

namespace {

TEST(PagesFilters, AFirstFilterIsGivenByItsMatrices) {
    double const dt = 0.5;
    Eigen::Matrix4d const F{
        {1, 0, dt, 0},
        {0, 1, 0, dt},
        {0, 0, 1, 0},
        {0, 0, 0, 1}};
    Eigen::Matrix4d const Q = 0.1 * Eigen::Matrix4d::Identity();
    Eigen::Matrix<double, 2, 4> const H{{1, 0, 0, 0}, {0, 1, 0, 0}};
    Eigen::Matrix2d const R = Eigen::Matrix2d::Identity();
    Eigen::Vector4d const mean{0.0, 0.0, 1.0, 0.5};
    Eigen::Matrix4d const cov =
        Eigen::Vector4d{10.0, 10.0, 1.0, 1.0}.asDiagonal();
    Eigen::Vector2d const z{0.6, 0.2};

    // snippet: first-filter
    using State = Emrys::Linear<4>;  // x, y, and their rates
    auto const motion = Emrys::fixedStep(
        Emrys::processModel(Emrys::affine(F), Emrys::additiveNoise(Q)),
        dt);
    auto const fix =
        Emrys::measurementModel(Emrys::affine(H), Emrys::additiveNoise(R));
    auto const prior = Emrys::GaussianParams<State>{mean, cov};
    auto filter = Emrys::KalmanFilter{motion, prior};
    filter.propagate();
    auto const updated = filter.update(Emrys::observe(fix, z));
    // end snippet: first-filter

    ASSERT_TRUE(updated);
    EXPECT_TRUE(updated->accepted);
    EXPECT_LT(filter.state().covarianceLower()(0, 0), 10.0);
}

namespace apart {

struct Velocity : Emrys::Linear<2> {};

// snippet: one-measurement-tags
struct Position : Emrys::Linear<2> {};
struct Range : Emrys::Linear<1> {};

// end snippet: one-measurement-tags

int oneMeasurement(Emrys::ValueVector<Range> const & z) {
    using State = Emrys::Composite<Position, Velocity>;
    auto const motion =
        Emrys::fixedStep(Emrys::ConstantVelocity<Position, Velocity>{0.1}, 0.5);
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{3.0, 4.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
    Eigen::Matrix<double, 1, 1> const rangeNoise{{0.25}};

    // snippet: one-measurement
    auto filter = Emrys::KalmanFilter{motion, prior};

    auto const range = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            return T{Emrys::block<Position>(inSpace, x).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(Emrys::on<Range>(rangeNoise)));

    auto const updated =
        filter.update(Emrys::observe(Emrys::methods::unscented(), range, z));
    if (!updated) {
        return 1;  // the innovation covariance was not positive definite
    }
    // end snippet: one-measurement
    return updated->accepted ? 0 : 2;
}

}  // namespace apart

TEST(PagesFilters, OneMeasurementUpdatesTheFilter) {
    EXPECT_EQ(apart::oneMeasurement(Emrys::ValueVector<apart::Range>{5.2}), 0);
}

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;
struct Inlier {};
struct Outlier {};
struct Sensor : Emrys::Named<Inlier, Outlier> {};

Emrys::GaussianParams<State> makePrior() {
    return Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
}

// What the gated update of docs/filters.md leaves: 0 when it was accepted, 1
// when the update failed, and 2 when the gate rejected it.
int updatePolicies(Eigen::Vector2d const & z) {
    double const dt = 0.5;
    auto const initial = makePrior();
    Eigen::Matrix2d const R = Eigen::Matrix2d::Identity();
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(R));
    auto mixture = Emrys::GaussianMixtureParams<Emrys::Linear<2>>{2};
    mixture.add(std::log(0.9), Eigen::Vector2d::Zero(), R);
    mixture.add(std::log(0.1), Eigen::Vector2d::Zero(), 100.0 * R);
    auto const robustGps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(mixture));
    auto const fix = Emrys::observe(gps, z);
    auto const robustFix = Emrys::observe(robustGps, z);

    // snippet: update-policies
    auto filter = Emrys::KalmanFilter{
        Emrys::ConstantVelocity<Position, Velocity>{0.1},
        initial};
    filter.propagate(dt);
    // Gaussian noise: one branch.
    auto const updated = filter.update(fix);
    // Mixture noise: a branch per component, collapsed into one Gaussian.
    auto const robust = filter.update(robustFix);
    // Mixture noise, the most probable branch kept.
    auto const selected = filter.update(robustFix, Emrys::reductions::select());
    // Rejected when its NIS is improbable.
    auto const gated = filter.update(fix, Emrys::reductions::gate(0.997));
    if (!gated) {
        // The innovation covariance was not positive definite.
        return 1;
    }
    if (!gated->accepted) {
        // The gate rejected the measurement, and the state is the prior.
        return 2;
    }
    // end snippet: update-policies
    return updated && robust && selected ? 0 : 1;
}

TEST(PagesFilters, AnUpdateTakesAReductionPolicy) {
    EXPECT_EQ(updatePolicies(Eigen::Vector2d{0.6, 0.2}), 0);
    EXPECT_EQ(updatePolicies(Eigen::Vector2d{60.0, -40.0}), 2);
}

TEST(PagesFilters, NoiseByModeIsAMixtureToAFilterWithoutTheAxis) {
    auto const inlier = Emrys::GaussianParams<Emrys::Linear<2>>{
        Eigen::Vector2d::Zero(),
        Eigen::Matrix2d::Identity()};
    auto const outlier = Emrys::GaussianParams<Emrys::Linear<2>>{
        Eigen::Vector2d::Zero(),
        100.0 * Eigen::Matrix2d::Identity()};

    // snippet: noise-by-mode
    auto const noise = Emrys::additiveNoise(
        Emrys::byMode<Sensor>(
            Emrys::when<Inlier>(inlier).weight(0.9),
            Emrys::when<Outlier>(outlier).weight(0.1)));
    // end snippet: noise-by-mode

    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        noise);
    auto filter = Emrys::KalmanFilter{
        Emrys::ConstantVelocity<Position, Velocity>{0.1},
        makePrior()};
    auto const updated =
        filter.update(Emrys::observe(gps, Eigen::Vector2d{0.6, 0.2}));
    ASSERT_TRUE(updated);
    EXPECT_EQ(updated->branches.size(), 2u);
}

TEST(PagesFilters, AShadowFilterIsLinearizedAboutItsTracker) {
    struct Range : Emrys::Linear<1> {};

    double const dt = 0.5;
    auto const motion = Emrys::ConstantVelocity<Position, Velocity>{0.1};
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{3.0, 4.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
    auto const range = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            return T{Emrys::block<Position>(inSpace, x).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(Eigen::Matrix<double, 1, 1>{{0.25}}));
    auto const measurement = Emrys::observe(
        Emrys::methods::linearized(),
        range,
        Emrys::ValueVector<Range>{5.6});

    // snippet: shadow-filter
    auto tracker = Emrys::KalmanFilter{motion, prior};
    auto shadow = Emrys::KalmanFilter{motion, prior};

    // A copy, for the reference to refer to.
    Emrys::GaussianParams<State> const filtered = tracker.state();
    // A named argument, before or after the inputs, if there are any.
    shadow.propagate(dt, Emrys::linearizedAbout(filtered));
    tracker.propagate(dt);

    Emrys::GaussianParams<State> const propagated = tracker.state();
    auto const fromShadow =
        shadow.update(measurement, Emrys::linearizedAbout(propagated));
    auto const fromTracker = tracker.update(measurement);
    if (!fromShadow || !fromTracker) {
        // An innovation covariance was not positive definite, and that
        // filter's state is unchanged.
        return;
    }
    // end snippet: shadow-filter

    // Both started from one prior, so the shadow's reference is its own state.
    EXPECT_LE((shadow.state().mean() - tracker.state().mean()).norm(), 1e-12);
}

namespace considering {

struct Heading : Emrys::RadiansPi<1> {};

// snippet: consider-tags
struct Bias : Emrys::Linear<1> {};
using State = Emrys::Composite<Heading, Bias>;

// end snippet: consider-tags

TEST(PagesFilters, AConsideredBlockKeepsItsMeanAndVariance) {
    auto const motion = Emrys::blockwise(
        Emrys::RandomWalk<Heading>{1e-4},
        Emrys::Constant<Bias>{});
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0},
        Emrys::DifferenceMatrix<State>{{0.0025, 1e-5}, {1e-5, 2.5e-5}}};
    auto const compass = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            return Emrys::ValueVector<Heading, T>{
                Emrys::block<Heading>(inSpace, x)};
        },
        Emrys::reads(Emrys::path<Heading>),
        Emrys::writes(Emrys::path<Heading>),
        Emrys::additiveNoise(Emrys::DifferenceMatrix<Heading>{{0.0025}}));
    auto const method = Emrys::methods::linearized();
    auto const z = Emrys::ValueVector<Heading>{0.04};
    auto filter = Emrys::KalmanFilter{motion, prior};

    // snippet: consider
    auto const fix =
        Emrys::observe(method, compass, z, Emrys::consider(Emrys::path<Bias>));
    // The bias's mean and variance are the prior's.
    auto const updated = filter.update(fix);
    // end snippet: consider

    ASSERT_TRUE(updated);
    EXPECT_EQ(filter.state().mean()(1), 0.0);
    EXPECT_EQ(filter.state().covarianceLower()(1, 1), 2.5e-5);
    EXPECT_LT(filter.state().covarianceLower()(0, 0), 0.0025);
}

}  // namespace considering

namespace constraining {

// snippet: constrain-tags
struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;

// end snippet: constrain-tags

TEST(PagesFilters, AConstraintHoldsAfterItIsApplied) {
    auto const motion =
        Emrys::fixedStep(Emrys::ConstantVelocity<Position, Velocity>{0.1}, 0.5);
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{2.0, 1.5, 1.0, 0.25},
        Emrys::DifferenceMatrix<State>{
            {4.0, 1.0, 0.5, 0.0},
            {1.0, 3.0, 0.0, 0.5},
            {0.5, 0.0, 1.0, 0.2},
            {0.0, 0.5, 0.2, 1.0}}};
    auto filter = Emrys::KalmanFilter{motion, prior};
    filter.propagate();

    // snippet: constrain-equality
    // The car is on the road y = x / 2.
    auto const onRoad = Emrys::equality<Position>(
        Eigen::RowVector2d{0.5, -1.0},
        Eigen::Matrix<double, 1, 1>{0.0});
    auto const projected = Emrys::constrain(filter.state(), onRoad);
    // end snippet: constrain-equality

    ASSERT_TRUE(projected);
    Eigen::Vector2d const p = filter.state().mean().head<2>();
    EXPECT_NEAR(0.5 * p(0) - p(1), 0.0, 1e-12);

    // snippet: constrain-inequality
    // It never drives backward along the road, (2, 1).
    double const inf = std::numeric_limits<double>::infinity();
    auto const forward = Emrys::inequality<Velocity>(
        Eigen::RowVector2d{2.0, 1.0},
        Eigen::Matrix<double, 1, 1>{0.0},
        Eigen::Matrix<double, 1, 1>{inf});
    auto const truncated = Emrys::constrain(filter.state(), forward);
    // end snippet: constrain-inequality

    ASSERT_TRUE(truncated);
    Eigen::Vector2d const v = filter.state().mean().tail<2>();
    EXPECT_GT(2.0 * v(0) + v(1), 0.0);
    // The equality still holds: the rows the state is certain of are met.
    ASSERT_TRUE(Emrys::constrain(filter.state(), onRoad));

    // snippet: constrain-across
    // Half a second ahead, p + v / 2, it is on the road too.
    auto const ahead = Emrys::equality<Position, Velocity>(
        Eigen::RowVector4d{0.5, -1.0, 0.25, -0.5},
        Eigen::Matrix<double, 1, 1>{0.0});
    // end snippet: constrain-across

    ASSERT_TRUE(Emrys::constrain(filter.state(), ahead));
    Eigen::Vector4d const x = filter.state().mean();
    EXPECT_NEAR(0.5 * (x(0) + 0.5 * x(2)) - (x(1) + 0.5 * x(3)), 0.0, 1e-12);
}

}  // namespace constraining

namespace adapting {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
using State = Emrys::Composite<Position, Velocity>;

auto makeFilter() {
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{0.0, 0.0, 1.0, 0.5},
        Emrys::DifferenceMatrix<State>{
            {4.0, 0.0, 0.0, 0.0},
            {0.0, 4.0, 0.0, 0.0},
            {0.0, 0.0, 1.0, 0.0},
            {0.0, 0.0, 0.0, 1.0}}};
    return Emrys::KalmanFilter{
        Emrys::ConstantVelocity<Position, Velocity>{0.1},
        prior};
}

auto const readPosition = []<typename T>(auto const & inSpace, auto const & x) {
    return Emrys::ValueVector<Position, T>{Emrys::block<Position>(inSpace, x)};
};

TEST(PagesFilters, AnAdaptedNoiseCarriesItsPosterior) {
    auto filter = makeFilter();
    auto const z = Emrys::ValueVector<Position>{1.2, 0.4};

    // snippet: adapt-noise
    // The fix's noise is unknown: its model gives none.
    auto const gps = Emrys::measurementModel(
        readPosition,
        Emrys::reads(Emrys::path<Position>),
        Emrys::outputSpace(Position{}));
    // About 1 m^2 per axis, worth 10 fixes, unknown off the diagonal too.
    auto noise = Emrys::InverseWishart<Position>::fromMeanAndDegreesOfFreedom(
                     Eigen::Matrix2d::Identity(),
                     10.0)
                     .value();
    filter.propagate(1.0);
    // The update writes the noise's posterior into noise.
    auto const updated = filter.update(
        Emrys::observe(
            Emrys::methods::variationalBayes(),
            gps,
            z,
            Emrys::measurementNoise(noise, Emrys::forgetting(0.98))));
    // end snippet: adapt-noise

    ASSERT_TRUE(updated);
    EXPECT_GT(noise.degreesOfFreedom(), 10.0);
}

TEST(PagesFilters, StudentTNoiseIsUpdatedByVariationalBayes) {
    auto filter = makeFilter();
    filter.propagate(1.0);

    // snippet: student-t
    // An occasional fix is far off: a Student-t of 4 degrees of freedom.
    auto const noise = Emrys::StudentT<Position>::create(
                           Eigen::Vector2d::Zero(),
                           Eigen::Matrix2d::Identity(),
                           4.0)
                           .value();
    auto const gps = Emrys::measurementModel(
        readPosition,
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(noise));
    // Variational Bayes by default; a particle filter weighs its density.
    auto const far = Emrys::ValueVector<Position>{25.0, 0.4};
    auto const updated =
        filter.update(Emrys::observe(Emrys::methods::linearized(), gps, far));
    // end snippet: student-t

    ASSERT_TRUE(updated);
    // The outlier moves the estimate less than a Gaussian's update would.
    EXPECT_LT(filter.state().mean()(0), 20.0);
}

TEST(PagesFilters, AnMEstimatorReweightsAnOutlier) {
    auto filter = makeFilter();
    filter.propagate(1.0);
    auto const gps = Emrys::measurementModel(
        readPosition,
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(Emrys::Variance{1.0}));
    auto const z = Emrys::ValueVector<Position>{25.0, 0.4};

    // snippet: m-estimator
    // Huber's loss, 95% as efficient as least squares at Gaussian noise.
    auto const robust = Emrys::methods::mEstimator(Emrys::losses::huber());
    auto const updated = filter.update(Emrys::observe(robust, gps, z));
    // Or set by its threshold, as a paper gives it, or its efficiency.
    constexpr auto paper = Emrys::losses::Huber::fromThreshold(1.5);
    auto const tighter = Emrys::losses::Huber::fromEfficiency(0.9);
    // end snippet: m-estimator

    ASSERT_TRUE(updated);
    EXPECT_EQ(paper.threshold(), 1.5);
    EXPECT_LT(tighter.threshold(), Emrys::losses::huber().threshold());
}

TEST(PagesFilters, SageHusaEstimatesBothNoises) {
    auto filter = makeFilter();
    auto const gps = Emrys::measurementModel(
        readPosition,
        Emrys::reads(Emrys::path<Position>),
        Emrys::outputSpace(Position{}));
    Eigen::Matrix4d const q0 =
        Eigen::Vector4d{0.01, 0.01, 0.1, 0.1}.asDiagonal();
    Eigen::Matrix2d const r0 = Eigen::Matrix2d::Identity();
    auto const z = Emrys::ValueVector<Position>{1.2, 0.4};

    // snippet: sage-husa
    auto adaptive = Emrys::SageHusa<State, Position>{q0, r0, 0.97};
    // Each step takes the estimates, and each update refines them.
    filter.propagate(1.0, Emrys::processNoise(adaptive.processNoise()));
    auto const updated =
        adaptive.update(filter, Emrys::methods::linearized(), gps, z);
    // end snippet: sage-husa

    ASSERT_TRUE(updated);
    EXPECT_EQ(adaptive.updates(), 1U);
}

}  // namespace adapting

}  // namespace
