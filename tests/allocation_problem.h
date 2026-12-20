#pragma once

// What the allocation tests of the Kalman filter, its smoothers, and the numerics share (tests/allocation*.cpp,
// [allocation]).

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Divergence.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Filters/HiddenMarkovFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Smoothers/CategoricalHistory.h>
#include <EmrysFilter/Smoothers/FixedPointSmoother.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Emission.h>
#include <EmrysFilter/Models/Hessians.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/NonlinearSplit.h>
#include <EmrysFilter/Models/Transform.h>

#include <gtest/gtest.h>

#include "Spaces/unit_quaternion.h"
#include "allocation.h"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <random>
#include <type_traits>

using namespace EmrysTest::Allocation;

namespace methods = Emrys::methods;

namespace EmrysTest::AllocationCases
{

struct Attitude : EmrysTest::AutoDiffQuaternion
{};

struct ClosedFormAttitude : EmrysTest::UnitQuaternion<>
{};

// Random-walk noise on the rotation vector of the quaternion at Path, which does not move: a
// model of the user's own, differentiated automatically.
template <typename Path>
auto
attitudeWalk(double spectralDensity)
{
    return Emrys::processModel(
        [](auto const &, auto const &, auto const & x, auto) {
            return x;
        },
        Emrys::reads(Emrys::path<Path>),
        Emrys::writes(Emrys::path<Path>),
        Emrys::continuousNoise(Emrys::on<Path>(spectralDensity))
    );
}

// A direction in the body frame seen from a slowly turning attitude at step k.
template <typename A, typename Method = methods::Linearized>
auto
makeDirection(int k, Method const & method = {})
{
    Eigen::Vector3d const body = k % 2 == 0 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitZ();
    Eigen::Vector3d const observed =
        EmrysTest::rotate(EmrysTest::exponential(Eigen::Vector3d{0.01 * k, 0.3, -0.2}), body);
    auto const direction = Emrys::measurementModel(
        [body]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 3, 1>{EmrysTest::rotate(Eigen::Matrix<T, 4, 1>{Emrys::block<A>(inSpace, x)}, body)};
        },
        Emrys::reads(Emrys::path<A>),
        additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), 0.01 * Eigen::Matrix3d::Identity()})
    );
    return observe(method, direction, observed);
}

}  // namespace EmrysTest::AllocationCases
