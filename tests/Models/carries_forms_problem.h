#pragma once

// What the tests of the carries in the square-root and U-D forms share (tests/Models/carries_forms.cpp,
// tests/Models/carries_sigma_points.cpp, tests/Models/carries_iterated*.cpp, [covariance-carries]).

#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/GroupModels.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <Eigen/Geometry>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::PoseGroup;
using Emrys::UnitQuaternion;

namespace EmrysTest::CarriesForms
{

struct Attitude : UnitQuaternion<>
{};

struct Position : Linear<3>
{};

struct Pose : PoseGroup<Attitude, Position>
{};

struct Lead : Linear<2>
{};

struct SightingBias : Linear<6>
{};

struct State : Composite<Lead, Pose, SightingBias>
{};

struct Sightings : Linear<6>
{};

using Vector6 = Eigen::Matrix<double, 6, 1>;
using Vector7 = Eigen::Matrix<double, 7, 1>;
using Vector15 = Eigen::Matrix<double, 15, 1>;
using Matrix14 = Eigen::Matrix<double, 14, 14>;

Eigen::Vector3d const landmarkA{4.0, 1.0, -2.0};
Eigen::Vector3d const landmarkB{-3.0, 5.0, 1.0};

inline Vector7
poseMean()
{
    Vector7 x;
    x << UnitQuaternion<>::exp(Eigen::Vector3d{0.4, -0.7, 0.9}).coeffs(), 1.5, -2.0, 0.5;
    return x;
}

inline GaussianParams<State>
prior()
{
    Vector15 mean;
    mean << 0.3, -0.2, poseMean(), Vector6::Constant(0.01);
    Matrix14 a = Matrix14::Zero();
    for (Eigen::Index i = 0; i < 14; ++i)
    {
        for (Eigen::Index j = 0; j <= i; ++j)
        {
            a(i, j) = i == j ? 0.6 + 0.05 * double(i) : 0.04 * double((i * 7 + j * 3) % 5) - 0.08;
        }
    }
    return GaussianParams<State>{mean, Matrix14{a * a.transpose()}};
}

// Two landmarks seen from the body, y_i = R^T (l_i - p) plus a bias: the form y = X^-1 b, whose carry is parent().
inline auto
sightings()
{
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const &, auto const & x) {
            Eigen::Matrix<T, 7, 1> const pose = Emrys::block<Pose>(inSpace, x);
            Eigen::Quaternion<T> const q{pose(3), pose(0), pose(1), pose(2)};
            Eigen::Matrix<T, 3, 1> const p = pose.template tail<3>();
            Eigen::Matrix<T, 6, 1> y;
            y.template head<3>() = q.conjugate() * (landmarkA - p).eval();
            y.template tail<3>() = q.conjugate() * (landmarkB - p).eval();
            return (y + Emrys::block<SightingBias>(inSpace, x)).eval();
        },
        Emrys::reads(Emrys::path<Pose>, Emrys::path<SightingBias>),
        Emrys::outputSpace(Sightings{}),
        Emrys::additiveNoise(Eigen::Matrix<double, 6, 6>{Vector6{0.04, 0.09, 0.02, 0.05, 0.03, 0.08}.asDiagonal()})
    );
}

inline Vector6
observed()
{
    // The sightings from a pose well away from the prior mean, so that the step is large.
    Vector7 const truth = Emrys::plus<Pose>(poseMean(), Vector6{0.5, -0.4, 0.6, 1.0, 0.8, -1.2});
    Eigen::Quaterniond const q{truth(3), truth(0), truth(1), truth(2)};
    Vector6 z;
    z << q.conjugate() * (landmarkA - truth.tail<3>()), q.conjugate() * (landmarkB - truth.tail<3>());
    return z;
}

inline auto
hold()
{
    return Emrys::processModel(
        [](auto const & x, double) {
            return x.eval();
        },
        Emrys::additiveNoise(Matrix14{Matrix14::Identity()})
    );
}

struct ToSqrt
{
    static constexpr Eigen::UpLoType RootTriangle = Eigen::Lower;

    static auto
    filter()
    {
        return Emrys::SqrtKalmanFilter{hold(), *Emrys::toSqrt(prior())};
    }
};

struct ToUd
{
    static constexpr Eigen::UpLoType RootTriangle = Eigen::Upper;

    static auto
    filter()
    {
        return Emrys::UdKalmanFilter{hold(), *Emrys::toUd(prior())};
    }
};

// The form's update by \a measurement agrees with the covariance form's by \a expectedMeasurement, in the mean by the
// space's minus() and in the covariance relative to its norm.
template <typename To, typename ExpectedMeasurement, typename Measurement>
void
expectSamePosterior(ExpectedMeasurement const & expectedMeasurement, Measurement const & measurement)
{
    auto expected = Emrys::KalmanFilter{hold(), prior()};
    ASSERT_TRUE(expected.update(expectedMeasurement).has_value());
    auto form = To::filter();
    ASSERT_TRUE(form.update(measurement).has_value());
    auto const actual = Emrys::toGaussian(form.state());
    ASSERT_TRUE(actual.has_value());
    State const space{};
    EXPECT_LT(Emrys::minus(space, actual->mean(), expected.state().mean()).norm(), 1e-10);
    Matrix14 const actualCov = actual->covarianceLower().template selfadjointView<Eigen::Lower>();
    Matrix14 const expectedCov = expected.state().covarianceLower().template selfadjointView<Eigen::Lower>();
    EXPECT_LT((actualCov - expectedCov).norm(), 1e-10 * expectedCov.norm());
}

// The form's update of sightings() by \a method and \a carry agrees with the covariance form's by \a expectedMethod.
template <typename To, typename ExpectedMethod, typename Method, typename Carry>
void
expectAgrees(ExpectedMethod const & expectedMethod, Method const & method, Carry const & carry)
{
    expectSamePosterior<To>(
        Emrys::observe(expectedMethod, sightings(), observed(), carry),
        Emrys::observe(method, sightings(), observed(), carry)
    );
}

template <typename To>
class CarriesForms : public testing::Test
{};

using Forms = testing::Types<ToSqrt, ToUd>;

}  // namespace EmrysTest::CarriesForms
