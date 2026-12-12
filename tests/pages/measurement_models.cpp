// The code that docs/measurement-models.md, docs/transforms.md, and
// docs/batched-functions.md show: tools/page_snippets.py copies each region
// into its page.

#include <EmrysFilter/EmrysFilter.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>

namespace {

namespace vehicle {

struct Position : Emrys::Linear<2> {};
struct Heading : Emrys::RadiansPi<1> {};
struct Landmark : Emrys::Linear<2> {};

struct Landmarks : Emrys::Repeated<Landmark, 8> {
    using Repeated::Repeated;
};

using State = Emrys::Composite<Position, Heading, Landmarks>;
struct Range : Emrys::Linear<1> {};
struct Bearing : Emrys::RadiansPi<1> {};
using RangeBearing = Emrys::Composite<Range, Bearing>;

// A vehicle at the position given, heading along x, and three landmarks.
auto makeFilter(double x = 0.0, double y = 0.0) {
    Eigen::Index const count = 3;
    auto const space =
        State{Position{}, Heading{}, Landmarks{Landmark{}, count}};
    Eigen::VectorXd mean(3 + 2 * count);
    mean << x, y, 0.0, 30.0, 0.0, 20.0, 25.0, -15.0, 25.0;
    Eigen::VectorXd variances(3 + 2 * count);
    variances << 1.0, 1.0, 0.01, Eigen::VectorXd::Constant(2 * count, 9.0);
    auto const prior = Emrys::GaussianParams<State>{
        space,
        mean,
        Eigen::MatrixXd{variances.asDiagonal()}};
    auto const motion = Emrys::blockwise(
        Emrys::RandomWalk<Position>{0.1},
        Emrys::RandomWalk<Heading>{0.001},
        Emrys::Constant<Landmarks>{});
    return Emrys::KalmanFilter{motion, prior};
}

TEST(PagesMeasurementModels, ALinearMeasurementIsGivenByItsMatrix) {
    auto filter = makeFilter();
    Eigen::Matrix2d const noise = Eigen::Matrix2d::Identity();
    Eigen::Vector2d const z{0.4, -0.3};

    // snippet: linear
    auto const gps = Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(noise));
    auto const updated = filter.update(Emrys::observe(gps, z));
    // end snippet: linear

    ASSERT_TRUE(updated);
    EXPECT_NEAR(filter.state().mean()(0), 0.2, 1e-12);
}

TEST(PagesMeasurementModels, AMatrixRepeatsWithARepeatedBlock) {
    auto filter = makeFilter();
    Eigen::Matrix2d const offsetNoise = 0.25 * Eigen::Matrix2d::Identity();

    // snippet: linear-repeated
    // Each landmark's position relative to the vehicle's, z_i = l_i - p.
    auto const relative = Emrys::measurementModel(
        Emrys::affine(
            Emrys::onEach<Landmarks>(Eigen::Matrix2d::Identity()),
            Emrys::on<Position>(-Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(Emrys::onEach<>(offsetNoise)));
    // end snippet: linear-repeated

    // One offset per landmark the state holds.
    Eigen::VectorXd z(6);
    z << 30.0, 0.0, 20.0, 25.0, -15.0, 25.0;
    auto const updated = filter.update(Emrys::observe(relative, z));
    ASSERT_TRUE(updated);
    EXPECT_LT(filter.state().covarianceLower()(3, 3), 9.0);
}

TEST(PagesMeasurementModels, AFunctionReadsTheBlocksItNames) {
    auto filter = makeFilter(3.0, 4.0);
    Eigen::Matrix<double, 1, 1> const rangeNoise{{0.25}};
    auto const z = Emrys::ValueVector<Range>{5.5};

    // snippet: function
    auto const range = Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            // a scalar, in the input's scalar
            return T{Emrys::block<Position>(inSpace, x).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),  // optional for a model used alone
        Emrys::additiveNoise(rangeNoise));
    auto const updated =
        filter.update(Emrys::observe(Emrys::methods::unscented(), range, z));
    // end snippet: function

    ASSERT_TRUE(updated);
    EXPECT_GT(filter.state().mean().head<2>().norm(), 5.0);
}

Emrys::DifferenceMatrix<RangeBearing> const noise =
    Emrys::DifferenceVector<RangeBearing>{0.25, 3e-4}.asDiagonal();

// snippet: sighting
auto sighting(Eigen::Index k) {
    auto const rangeBearing =
        []<typename T>(auto const & inSpace, auto const & x) {
            using Emrys::block;
            // The one landmark that reads() selects.
            Emrys::DifferenceVector<Position, T> const offset =
                block<Landmark>(inSpace, x) - block<Position>(inSpace, x);
            auto const direction = Emrys::ValueVector<Heading, T>{
                Eigen::numext::atan2(offset(1), offset(0))};
            Emrys::DifferenceVector<Heading, T> const bearing =
                Emrys::minus<Heading>(direction, block<Heading>(inSpace, x));
            return Emrys::ValueVector<RangeBearing, T>{
                T(offset.norm()),
                bearing(0)};
        };
    return Emrys::measurementModel(
        rangeBearing,
        Emrys::reads(
            Emrys::path<Position>,
            Emrys::path<Heading>,
            Emrys::path<Landmarks>[k]),
        Emrys::outputSpace(RangeBearing{}),
        Emrys::additiveNoise(noise));
}

// end snippet: sighting

TEST(PagesMeasurementModels, AModelSelectsOneRepetition) {
    auto filter = makeFilter();
    Eigen::Index const k = 1;
    auto const z = Emrys::ValueVector<RangeBearing>{32.5, 0.9};

    // snippet: sighting-update
    auto const updated = filter.update(
        Emrys::observe(Emrys::methods::unscented(), sighting(k), z));
    // end snippet: sighting-update

    ASSERT_TRUE(updated);
    // The sighted landmark is corrected, and one never sighted keeps its
    // variance.
    EXPECT_LT(filter.state().covarianceLower()(5, 5), 9.0);
    EXPECT_EQ(filter.state().covarianceLower()(7, 7), 9.0);
}

}  // namespace vehicle

namespace receivers {

struct Position : Emrys::Linear<3> {};
using State = Emrys::Composite<Position>;

Eigen::Matrix<double, 1, 1> const noise{{0.01}};

// snippet: tdoa
auto tdoa(Eigen::Vector3d const & a1, Eigen::Vector3d const & a2) {
    // The difference of the ranges to two receivers, which the function
    // captures.
    auto const difference = [a1, a2](auto const & inSpace, auto const & x) {
        auto const position = Emrys::block<Position>(inSpace, x);
        return (position - a1).norm() - (position - a2).norm();
    };
    return Emrys::measurementModel(
        difference,
        Emrys::reads(Emrys::path<Position>),
        Emrys::additiveNoise(noise));
}

// end snippet: tdoa

TEST(PagesMeasurementModels, AModelIsBuiltForEachGeometry) {
    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{10.0, 5.0, 0.0},
        4.0 * Emrys::DifferenceMatrix<State>::Identity()};
    auto filter = Emrys::KalmanFilter{Emrys::RandomWalk<Position>{0.1}, prior};
    Eigen::Vector3d const a1{0.0, 0.0, 0.0};
    Eigen::Vector3d const a2{20.0, 0.0, 0.0};
    Eigen::Matrix<double, 1, 1> const z{{0.4}};

    // snippet: tdoa-update
    auto const updated = filter.update(
        Emrys::observe(Emrys::methods::unscented(), tdoa(a1, a2), z));
    // end snippet: tdoa-update

    ASSERT_TRUE(updated);
    EXPECT_GT(filter.state().mean()(0), 10.0);
}

}  // namespace receivers

namespace dwells {

struct Target : Emrys::Linear<2> {};
struct Receiver : Emrys::Linear<2> {};

struct Receivers : Emrys::Repeated<Receiver, 8> {
    using Repeated::Repeated;
};

using Scene = Emrys::Composite<Target, Receivers>;
struct RoundTrip : Emrys::Linear<1> {};
struct Tdoa : Emrys::Linear<1> {};

struct Tdoas : Emrys::Repeated<Tdoa, 8> {
    using Repeated::Repeated;
};

using Reading = Emrys::Composite<RoundTrip, Tdoas>;

// A dwell: the receivers that heard it, the round trip from the pivot and
// the time differences observed, and the variance of each timing error, the
// pivot's first.
struct Dwell {
    std::array<Eigen::Index, 3> heard;
    Eigen::Vector4d z;
    Eigen::Vector4d variances;
};

// The round trip to the target from the pivot, at the origin, then the
// difference of each hearing receiver's range and the pivot's.
auto dwellFunction(Dwell const & dwell) {
    return [heard = dwell.heard]<typename T>(
               auto const & inSpace,
               auto const &,
               auto const & x) {
        auto const target = Emrys::block<Target>(inSpace, x);
        auto const receivers = Emrys::block<Receivers>(inSpace, x);
        T const fromPivot = Eigen::numext::sqrt(T(target.squaredNorm()));
        Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, 9, 1> result(
            1 + Eigen::Index(heard.size()));
        result(0) = T(2.0) * fromPivot;
        for (std::size_t j = 0; j < heard.size(); ++j) {
            auto const receiver = receivers.template segment<2>(2 * heard[j]);
            result(Eigen::Index(j) + 1) =
                Eigen::numext::sqrt(T((target - receiver).squaredNorm()))
                - fromPivot;
        }
        return result;
    };
}

TEST(PagesMeasurementModels, AModelIsSizedByItsMeasurement) {
    Eigen::Matrix<double, 10, 1> mean;
    mean << 30.0, 40.0, 50.0, 0.0, 0.0, 50.0, -40.0, 10.0, 20.0, -60.0;
    Eigen::Matrix<double, 10, 10> cov =
        Eigen::Matrix<double, 10, 10>::Identity();
    cov.topLeftCorner<2, 2>() << 25.0, 5.0, 5.0, 16.0;
    auto const prior = Emrys::GaussianParams<Scene>{
        Scene{Target{}, Receivers{Receiver{}, 4}},
        mean,
        cov};
    auto filter = Emrys::KalmanFilter{
        Emrys::blockwise(
            Emrys::RandomWalk<Target>{0.1},
            Emrys::Constant<Receivers>{}),
        prior};
    auto const dwell = Dwell{
        {0, 2, 3},
        Eigen::Vector4d{100.5, 12.0, 25.0, 48.0},
        Eigen::Vector4d{0.1, 0.4, 0.16, 1.0}};
    // v = D e for the independent timing errors e: the round trip sees the
    // pivot's error twice, and each difference minus it once.
    Eigen::Index const n = Eigen::Index(dwell.heard.size());
    Eigen::MatrixXd d = Eigen::MatrixXd::Zero(n + 1, n + 1);
    d(0, 0) = 2.0;
    d.col(0).tail(n).setConstant(-1.0);
    d.bottomRightCorner(n, n).setIdentity();
    Eigen::VectorXd const sigma = dwell.variances;

    // snippet: per-measurement
    auto const ranging = Emrys::measurementModel(
        dwellFunction(dwell),  // reads the receivers that heard it
        Emrys::reads(Emrys::path<Target>, Emrys::path<Receivers>),
        // Composite<RoundTrip, Tdoas>, sized for the dwell
        Emrys::outputSpace(Reading{RoundTrip{}, Tdoas{Tdoa{}, n}}),
        Emrys::additiveNoise(
            Eigen::MatrixXd{d * sigma.asDiagonal() * d.transpose()}));
    auto const updated = filter.update(
        Emrys::observe(Emrys::methods::linearized(), ranging, dwell.z));
    // end snippet: per-measurement

    ASSERT_TRUE(updated);
    EXPECT_LT(filter.state().covarianceLower()(0, 0), 25.0);
}

}  // namespace dwells

namespace transforms {

struct Range : Emrys::Linear<1> {};
struct Bearing : Emrys::RadiansPi<1> {};
using RangeBearing = Emrys::Composite<Range, Bearing>;

TEST(PagesTransforms, ATransformGivesWhatAnUpdateConditionsOn) {
    auto const state = Emrys::GaussianParams<Emrys::Linear<4>>{
        Eigen::Vector4d{30.0, 40.0, 1.0, 0.0},
        Eigen::Matrix4d::Identity()};
    Eigen::Matrix2d const noise{{0.25, 0.0}, {0.0, 1e-4}};
    auto const z = Emrys::ValueVector<RangeBearing>{51.0, 0.93};

    // snippet: transform
    auto const rangeBearing = []<typename T>(auto const & x) {
        return Eigen::Matrix<T, 2, 1>{
            Eigen::numext::sqrt(x.template head<2>().squaredNorm()),
            Eigen::numext::atan2(x(1), x(0))};
    };
    auto const predicted = Emrys::transform(
        Emrys::methods::linearized(),
        rangeBearing,
        Emrys::outputSpace(RangeBearing{}),
        Emrys::additiveNoise(noise),
        Emrys::withCross(state));
    auto const updated = Emrys::condition(state, predicted, z);
    // updated->posterior; updated->logLikelihood() and
    // updated->innovation.nis() when wanted, or updated.error() when the
    // predicted measurement's covariance is not positive definite
    // end snippet: transform

    ASSERT_TRUE(updated);
    EXPECT_GT(updated->posterior.mean().head<2>().norm(), 50.0);
    EXPECT_GT(updated->innovation.nis(), 0.0);
}

}  // namespace transforms

namespace batches {

struct Position : Emrys::Linear<2> {};
using State = Emrys::Composite<Position>;
struct Elevation : Emrys::Linear<1> {};

// A plane that rises along x.
struct Terrain {
    [[nodiscard]] double height(Eigen::Vector2d const & position) const {
        return 0.5 * position(0);
    }
};

TEST(PagesBatchedFunctions, ABatchedFunctionTakesEveryPointInOneCall) {
    auto const terrain = Terrain{};
    Eigen::Matrix<double, 1, 1> const elevationNoise{{1.0}};
    int calls = 0;

    // snippet: batched
    // The terrain's height below the aircraft, looked up for every point in
    // one call.
    auto const elevation = Emrys::measurementModel(
        [&](auto const & inSpace, auto const &, auto const & X, auto & Y) {
            ++calls;  // hide
            auto const position = Emrys::block<Position>(inSpace, X);
            for (Eigen::Index j = 0; j < X.cols(); ++j) {
                Emrys::values(Y)(0, j) = terrain.height(position.col(j));
            }
        },
        Emrys::batched(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::outputSpace(Elevation{}),
        Emrys::additiveNoise(elevationNoise));
    // end snippet: batched

    auto const prior = Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{40.0, 60.0},
        25.0 * Emrys::DifferenceMatrix<State>::Identity()};
    auto filter = Emrys::KalmanFilter{Emrys::RandomWalk<Position>{0.1}, prior};
    auto const updated = filter.update(
        Emrys::observe(
            Emrys::methods::unscented(),
            elevation,
            Eigen::Matrix<double, 1, 1>{{21.0}}));
    ASSERT_TRUE(updated);
    EXPECT_EQ(calls, 1);
    EXPECT_GT(filter.state().mean()(0), 40.0);
}

}  // namespace batches

}  // namespace
