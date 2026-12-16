#pragma once

// The attitude problem solved with sfwa/ukf's unscented Kalman filter, UKF::Core, as its users
// write it (docs/design/benchmarks.md, section 2); emrys_attitude_ukf.h is EmrysFilter's
// counterpart. Its state is a quaternion field and the gyroscope's bias. The quaternion is the
// world-to-body rotation, as sfwa/ukf's own attitude example keeps it, so that the error rotation
// sfwa/ukf composes on the quaternion's left is in the body frame: it is the inverse of the
// error EmrysFilter composes on the right of the body-to-world rotation, and the attitude's
// differences of the two filters are opposite. The core applies the step through its direct
// process model, so no integrator enters, and it takes one measurement per prediction, so the
// two reference vectors are one measurement of two fields. Its scalar is double, which
// UKF_DOUBLE_PRECISION selects for the whole target.

#include "scenario.h"

#include <cstdlib>
#include <UKF/Core.h>
#include <UKF/MeasurementVector.h>
#include <UKF/StateVector.h>
#include <UKF/Types.h>

namespace Orientation::Sfwa
{

/// The keys of the state's and the measurement's fields.
enum Key : int
{
    AttitudeKey = 1,
    BiasKey = 2,
    GravityKey = 3,
    MagneticKey = 4
};

/// The world-to-body rotation, then the gyroscope's bias.
using State = UKF::StateVector<UKF::Field<AttitudeKey, UKF::Quaternion>, UKF::Field<BiasKey, UKF::Vector<3>>>;

/// The accelerometer's and the magnetometer's readings, each a unit vector in the body frame.
using Measurement =
    UKF::FixedMeasurementVector<UKF::Field<GravityKey, UKF::Vector<3>>, UKF::Field<MagneticKey, UKF::Vector<3>>>;

/// The filter: sfwa/ukf's core with its direct process model and its default parameters, which are
/// alpha squared 1, beta 0, kappa 3, and the Gibbs vector as the attitude's chart.
using Filter = UKF::Core<State, Measurement>;

}  // namespace Orientation::Sfwa

namespace UKF
{

/// The step of the world-to-body rotation by the gyroscope's reading \a gyro less the bias over
/// \a dt, the inverse of the body-to-world step \f$ q \otimes \mathrm{Exp}((\omega - b) \Delta t) \f$.
template <>
template <>
inline Orientation::Sfwa::State
Orientation::Sfwa::State::process_model<>(real_t dt, Vector<3> const & gyro) const
{
    Orientation::Sfwa::State next = *this;
    Vector<3> const turn = (gyro - get_field<Orientation::Sfwa::BiasKey>()) * dt;
    next.set_field<Orientation::Sfwa::AttitudeKey>(
        Quaternion{Orientation::exponential(-turn) * get_field<Orientation::Sfwa::AttitudeKey>()}.normalized()
    );
    return next;
}

/// The accelerometer's predicted reading, the world-frame \a gravity in the body frame.
template <>
template <>
inline Vector<3>
Orientation::Sfwa::Measurement::
    expected_measurement<Orientation::Sfwa::State, Orientation::Sfwa::GravityKey, Vector<3>, Vector<3>>(
        Orientation::Sfwa::State const & state,
        Vector<3> const & gravity,
        Vector<3> const &
    )
{
    return state.get_field<Orientation::Sfwa::AttitudeKey>() * gravity;
}

/// The magnetometer's predicted reading, the world-frame \a magneticField in the body frame.
template <>
template <>
inline Vector<3>
Orientation::Sfwa::Measurement::
    expected_measurement<Orientation::Sfwa::State, Orientation::Sfwa::MagneticKey, Vector<3>, Vector<3>>(
        Orientation::Sfwa::State const & state,
        Vector<3> const &,
        Vector<3> const & magneticField
    )
{
    return state.get_field<Orientation::Sfwa::AttitudeKey>() * magneticField;
}

}  // namespace UKF

namespace Orientation::Sfwa
{

/// The attitude UKF with sfwa/ukf.
class SfwaAttitude
{
public:

    explicit SfwaAttitude(Scenario const & scenario)
        : m_gravity{scenario.gravity}
        , m_magneticField{scenario.magneticField}
        , m_timeStep{scenario.timeStep}
    {
        Eigen::Quaterniond const attitude{Eigen::Vector4d{scenario.initialMean.head<4>()}};
        m_filter.state.set_field<AttitudeKey>(attitude.conjugate());
        m_filter.state.set_field<BiasKey>(UKF::Vector<3>{scenario.initialMean.tail<3>()});
        // The scenario's initial covariance and noise are equal on each axis of the attitude, so
        // they are the same over sfwa/ukf's differences as over EmrysFilter's.
        m_filter.covariance = scenario.initialCov;
        m_filter.process_noise_covariance.setZero();
        m_filter.process_noise_covariance.diagonal()
            << UKF::Vector<3>::Constant(scenario.gyroNoiseDensity * scenario.timeStep),
            UKF::Vector<3>::Constant(scenario.biasDensity * scenario.timeStep);
        m_filter.measurement_covariance << UKF::Vector<3>::Constant(scenario.gravityStdDev * scenario.gravityStdDev),
            UKF::Vector<3>::Constant(scenario.magneticStdDev * scenario.magneticStdDev);
    }

    /// Moves the estimate forward by the scenario's time step through the gyroscope's reading
    /// \a gyro over the step, and stops the program if the prediction fails.
    void
    propagate(Eigen::Vector3d const & gyro)
    {
        if (!m_filter.a_priori_step(m_timeStep, UKF::Vector<3>{gyro}))
        {
            std::abort();
        }
    }

    /// Conditions the estimate on the accelerometer's reading \a gravity and the magnetometer's
    /// reading \a magneticField together, and stops the program if the update fails.
    void
    update(Eigen::Vector3d const & gravity, Eigen::Vector3d const & magneticField)
    {
        auto z = Measurement{};
        z.set_field<GravityKey>(UKF::Vector<3>{gravity});
        z.set_field<MagneticKey>(UKF::Vector<3>{magneticField});
        if (!m_filter.innovation_step(z, m_gravity, m_magneticField) || !m_filter.a_posteriori_step())
        {
            std::abort();
        }
    }

    /// The body-to-world rotation of the estimate.
    [[nodiscard]] Eigen::Quaterniond
    attitude() const
    {
        return m_filter.state.get_field<AttitudeKey>().conjugate();
    }

    /// The estimate of the gyroscope's bias.
    [[nodiscard]] Eigen::Vector3d
    bias() const
    {
        return m_filter.state.get_field<BiasKey>();
    }

    /// The covariance over EmrysFilter's differences: sfwa/ukf's with the attitude's rows and
    /// columns negated, since its error rotation is the inverse of EmrysFilter's.
    [[nodiscard]] Scenario::DifferenceMatrix
    covariance() const
    {
        Scenario::DifferenceMatrix p = m_filter.covariance;
        p.topRightCorner<3, 3>() *= -1.0;
        p.bottomLeftCorner<3, 3>() *= -1.0;
        return p;
    }

    /// The filter, for a test that reads it.
    [[nodiscard]] Filter const &
    filter() const
    {
        return m_filter;
    }

private:

    UKF::Vector<3> m_gravity;        ///< the accelerometer's reference in the world frame
    UKF::Vector<3> m_magneticField;  ///< the magnetometer's reference in the world frame
    double m_timeStep;               ///< the scenario's time step
    Filter m_filter;                 ///< the filter
};

}  // namespace Orientation::Sfwa
