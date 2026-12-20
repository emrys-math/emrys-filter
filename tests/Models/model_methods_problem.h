#pragma once

// What the tests of each method's propagation of a ProcessModel share (tests/Models/model_methods.cpp,
// tests/Models/model_methods_unscented.cpp).

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <Eigen/LU>

#include <gtest/gtest.h>

#include "Models/models_problem.h"

#include <cmath>
#include <functional>
#include <memory_resource>
#include <numbers>
#include <span>
#include <type_traits>

using Emrys::block;
using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::OrnsteinUhlenbeck;
using Emrys::path;
using Emrys::reads;
using Emrys::RevertingTo;
using Emrys::StationaryVariance;
using Emrys::TimeConstant;
using namespace EmrysTest::Models;

namespace EmrysTest::ModelMethods
{

// The specific force an accelerometer reads, an uncertain input of the call, and gravity, a sure one.
struct SpecificForce : Linear<2>
{};

struct Gravity : Linear<2>
{};

// A model written for a vehicle: velocity is driven by a measured acceleration plus known gravity,
// rather than modeled. The accelerometer's noise is the uncertainty, so the model adds none.
template <typename P, typename V>
auto
accelerometerDriven()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Eigen::Matrix<T, 2, 1> const a =
                Emrys::block<SpecificForce>(inSpace, x) + Emrys::block<Gravity>(inSpace, x).template cast<T>();
            Emrys::block<P>(outSpace, y) =
                Emrys::block<P>(inSpace, x) + T(dt) * Emrys::block<V>(inSpace, x) + T(dt * dt / 2) * a;
            Emrys::block<V>(outSpace, y) = Emrys::block<V>(inSpace, x) + T(dt) * a;
            return y;
        },
        Emrys::reads(Emrys::path<P>, Emrys::path<V>, Emrys::path<SpecificForce>, Emrys::path<Gravity>),
        Emrys::writes(Emrys::path<P>, Emrys::path<V>)
    );
}

constexpr double driftTau = 4.0;  // the drift's time constant, short beside the step so that the mean matters
constexpr double driftVar = 0.3;  // its stationary variance about the offset

inline auto
driftAboutOffset()
{
    return OrnsteinUhlenbeck<Drift, RevertingTo<DriftOffset>>{TimeConstant{driftTau}, StationaryVariance{driftVar}};
}

using DriftState = Composite<Drift>;

inline GaussianParams<DriftState>
makeDrift()
{
    return {DriftState{}, Eigen::Vector2d{1.5, -0.4}, Eigen::Matrix2d{{0.5, 0.1}, {0.1, 0.3}}};
}

// A sensor whose drift reverts to an offset that the sensor's block does not hold.
struct Sensor : Composite<Drift>
{};

}  // namespace EmrysTest::ModelMethods
