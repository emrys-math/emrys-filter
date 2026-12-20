#pragma once

// What the tests of the carries in the square-root and U-D forms' iterated updates share
// (tests/Models/carries_iterated.cpp, tests/Models/carries_iterated_ud.cpp, [covariance-carries]).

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

#include "Models/carries_forms_problem.h"

#include <Eigen/Geometry>

namespace EmrysTest::CarriesIterated
{

using namespace EmrysTest::CarriesForms;

struct Seen : Emrys::Linear<3>
{};

// Under iterated(linearized()) a measurement whose form matches its carry, observedInLocal() under parent() and
// observedInParent() under local(), takes the covariance of the linearization at the prior, carried once over the
// whole step, while the mean iterates: the iterated invariant EKF of Goffin et al. (2024). Any other carry takes the
// last iterate's. The form To agrees with the covariance form under every carry, and with none named, which is the
// model's. The noise is not isotropic, so the last iterate's linearization would give another covariance than the
// prior's.
template <typename To>
void
expectIteratedAgreesUnderEachCarry()
{
    using Matrix3 = Eigen::Matrix3d;
    Matrix3 const noise = Eigen::Vector3d{0.04, 0.09, 0.02}.asDiagonal();
    auto const sight = Emrys::observedInLocal<Pose>(
        landmarkA,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Seen{}),
        Emrys::additiveNoise(noise)
    );
    Eigen::Vector3d const lever{0.3, -0.1, 0.2};
    auto const fix = Emrys::observedInParent<Pose>(
        lever,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Seen{}),
        Emrys::additiveNoise(noise)
    );
    // Both from a pose well away from the prior mean, so that the iterates move.
    Vector7 const truth = Emrys::plus<Pose>(poseMean(), Vector6{0.5, -0.4, 0.6, 1.0, 0.8, -1.2});
    Eigen::Quaterniond const q{truth(3), truth(0), truth(1), truth(2)};
    Eigen::Vector3d const seen = q.conjugate() * (landmarkA - truth.tail<3>());
    Eigen::Vector3d const fixed = q * lever + truth.tail<3>();
    namespace carries = Emrys::carries;
    namespace methods = Emrys::methods;
    auto const iterated = methods::iterated(methods::linearized());
    auto const expectEach = [&](auto const & model, Eigen::Vector3d const & z) {
        expectSamePosterior<To>(Emrys::observe(iterated, model, z), Emrys::observe(iterated, model, z));
        expectSamePosterior<To>(
            Emrys::observe(iterated, model, z, carries::local()),
            Emrys::observe(iterated, model, z, carries::local())
        );
        expectSamePosterior<To>(
            Emrys::observe(iterated, model, z, carries::parent()),
            Emrys::observe(iterated, model, z, carries::parent())
        );
        expectSamePosterior<To>(
            Emrys::observe(iterated, model, z, carries::reset()),
            Emrys::observe(iterated, model, z, carries::reset())
        );
    };
    expectEach(sight, seen);
    expectEach(fix, fixed);
    // A plain model states no carry, so the iterated update under each takes the last iterate's linearization.
    expectAgrees<To>(iterated, iterated, carries::local());
    expectAgrees<To>(iterated, iterated, carries::parent());
}

}  // namespace EmrysTest::CarriesIterated
