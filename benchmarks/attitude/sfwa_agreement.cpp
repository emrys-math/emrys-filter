// The preconditions of the attitude UKF pair [benchmarks]: EmrysFilter's UKF of emrys_attitude_ukf.h
// and sfwa/ukf's of sfwa_attitude.h compute the same propagation to rounding, and their updates
// differ by sfwa/ukf's alone: its update does not carry the covariance to the moved mean, where
// EmrysFilter's does [covariance-carries]. sfwa/ukf's own reset Jacobian, applied to its
// covariance after an update, takes it to EmrysFilter's to rounding.

#include "emrys_attitude_ukf.h"
#include "scenario.h"
#include "sfwa_attitude.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>

namespace
{

using Orientation::Scenario;
using Orientation::Sfwa::SfwaAttitude;
using Orientation::Unscented::EmrysAttitudeUkf;

/// The angle between the attitude of EmrysFilter's estimate and \a attitude.
[[nodiscard]] double
angleBetween(EmrysAttitudeUkf const & emrys, Eigen::Quaterniond const & attitude)
{
    auto const q = Eigen::Quaterniond{Eigen::Vector4d{emrys.state().mean().head<4>()}};
    return Emrys::UnitQuaternion<>::log(attitude.conjugate() * q).norm();
}

/// The distance of \a covariance from EmrysFilter's, on the lower triangle, relative to EmrysFilter's.
[[nodiscard]] double
covarianceDistance(EmrysAttitudeUkf const & emrys, Scenario::DifferenceMatrix const & covariance)
{
    Scenario::DifferenceMatrix const lower = emrys.state().covarianceLower();
    Scenario::DifferenceMatrix const difference = (lower - covariance).triangularView<Eigen::Lower>();
    return difference.norm() / lower.norm();
}

// Through 1000 propagations without an update, the two filters agree to rounding: they spread the
// same sigma points, by the Cholesky factor of the same covariance in the same chart, the Gibbs
// vector's, with the same weights, move them by the same step, and take their mean in the chart about
// the central point. 1e-9, in radians and relative to the bias and the covariance, leaves room for
// the rounding of 1000 steps and nothing more.
TEST(SfwaAttitude, PropagationsAgree)
{
    auto const scenario = Orientation::makeScenario();
    auto const run = Orientation::simulate(scenario, 1000, 1);
    auto emrys = EmrysAttitudeUkf{scenario};
    auto sfwa = SfwaAttitude{scenario};
    for (std::size_t k = 0; k < run.gyro.size(); ++k)
    {
        emrys.propagate(run.gyro[k]);
        sfwa.propagate(run.gyro[k]);
        ASSERT_LT(angleBetween(emrys, sfwa.attitude()), 1e-9) << "at step " << k;
        ASSERT_LT((emrys.state().mean().tail<3>() - sfwa.bias()).norm(), 1e-9 * (1.0 + sfwa.bias().norm()))
            << "at step " << k;
        ASSERT_LT(covarianceDistance(emrys, sfwa.covariance()), 1e-9) << "at step " << k;
    }
}

// After one update, from the same prediction, the two means agree to rounding, and the covariances
// differ by the reset alone: sfwa/ukf's covariance, carried to the moved mean by its own
// quaternion_reset_jacobian() at the update's rotation, is EmrysFilter's to rounding, while
// without the carry it is not.
TEST(SfwaAttitude, UpdatesDifferByTheReset)
{
    auto const scenario = Orientation::makeScenario();
    auto const run = Orientation::simulate(scenario, 1, 1);
    auto emrys = EmrysAttitudeUkf{scenario};
    auto sfwa = SfwaAttitude{scenario};
    emrys.propagate(run.gyro[0]);
    sfwa.propagate(run.gyro[0]);
    UKF::Quaternion const prior = sfwa.filter().state.get_field<Orientation::Sfwa::AttitudeKey>();
    emrys.update(run.gravity[0], run.magneticField[0]);
    sfwa.update(run.gravity[0], run.magneticField[0]);

    EXPECT_LT(angleBetween(emrys, sfwa.attitude()), 1e-9);
    EXPECT_LT((emrys.state().mean().tail<3>() - sfwa.bias()).norm(), 1e-9 * (1.0 + sfwa.bias().norm()));

    // The update's rotation in sfwa/ukf's chart, the Gibbs vector of the posterior over the prior,
    // and the carry of its covariance by that rotation.
    UKF::Quaternion const step = sfwa.filter().state.get_field<Orientation::Sfwa::AttitudeKey>() * prior.conjugate();
    UKF::Vector<3> const rotation = 2.0 * step.vec() / step.w();
    Scenario::DifferenceMatrix carry = Scenario::DifferenceMatrix::Identity();
    carry.topLeftCorner<3, 3>() = UKF::Detail::quaternion_reset_jacobian<Orientation::Sfwa::State>(rotation);
    Scenario::DifferenceMatrix carried = carry * sfwa.filter().covariance * carry.transpose();
    carried.topRightCorner<3, 3>() *= -1.0;
    carried.bottomLeftCorner<3, 3>() *= -1.0;

    double const withoutCarry = covarianceDistance(emrys, sfwa.covariance());
    double const withCarry = covarianceDistance(emrys, carried);
    std::printf(
        "one update: the covariances differ by %.3g without the carry and %.3g with it\n",
        withoutCarry,
        withCarry
    );
    EXPECT_LT(withCarry, 1e-9);
    EXPECT_GT(withoutCarry, 1e3 * std::max(withCarry, 1e-16));
}

// Over 1000 steps the two filters stay close: each update's difference is the reset's, second order
// in that update's rotation, so it is largest over the first steps, while the prior is wide, and
// the next prediction carries it on. The means stay within a quarter of the library's standard
// deviation in the attitude and a tenth in the bias, and after the first 100 steps the covariances
// within 1% of each other. The test prints the largest distances, in all and after step 100.
TEST(SfwaAttitude, RunsStayClose)
{
    auto const scenario = Orientation::makeScenario();
    auto const run = Orientation::simulate(scenario, 1000, 1);
    auto emrys = EmrysAttitudeUkf{scenario};
    auto sfwa = SfwaAttitude{scenario};
    double attitude = 0.0;
    double bias = 0.0;
    double covariance = 0.0;
    double attitudeLate = 0.0;
    double biasLate = 0.0;
    double covarianceLate = 0.0;
    double attitudeSigmas = 0.0;
    double biasSigmas = 0.0;
    std::size_t worstStep = 0;
    for (std::size_t k = 0; k < run.gyro.size(); ++k)
    {
        emrys.propagate(run.gyro[k]);
        sfwa.propagate(run.gyro[k]);
        emrys.update(run.gravity[k], run.magneticField[k]);
        sfwa.update(run.gravity[k], run.magneticField[k]);
        double const a = angleBetween(emrys, sfwa.attitude());
        double const b = (emrys.state().mean().tail<3>() - sfwa.bias()).norm();
        double const c = covarianceDistance(emrys, sfwa.covariance());
        Scenario::DifferenceMatrix const p = emrys.state().covarianceLower();
        double const as = a / std::sqrt(p.topLeftCorner<3, 3>().trace());
        double const bs = b / std::sqrt(p.bottomRightCorner<3, 3>().trace());
        if (a > attitude)
        {
            worstStep = k;
        }
        attitude = std::max(attitude, a);
        bias = std::max(bias, b);
        covariance = std::max(covariance, c);
        attitudeSigmas = std::max(attitudeSigmas, as);
        biasSigmas = std::max(biasSigmas, bs);
        if (k >= 100)
        {
            attitudeLate = std::max(attitudeLate, a);
            biasLate = std::max(biasLate, b);
            covarianceLate = std::max(covarianceLate, c);
        }
    }
    std::printf(
        "over 1000 steps: attitude %.3g rad (worst at step %zu), bias %.3g rad/s, covariance %.3g relative\n"
        "after step 100: attitude %.3g rad, bias %.3g rad/s, covariance %.3g relative\n"
        "in the library's standard deviations: attitude %.3g, bias %.3g\n",
        attitude,
        worstStep,
        bias,
        covariance,
        attitudeLate,
        biasLate,
        covarianceLate,
        attitudeSigmas,
        biasSigmas
    );
    EXPECT_LT(attitudeSigmas, 0.25);
    EXPECT_LT(biasSigmas, 0.1);
    EXPECT_LT(covarianceLate, 1e-2);
}

}  // namespace
