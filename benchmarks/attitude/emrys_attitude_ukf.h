#pragma once

// The attitude problem solved with EmrysFilter's unscented Kalman filter, the counterpart of
// sfwa_attitude.h, sfwa/ukf's (docs/design/benchmarks.md, section 2). It differs from
// emrys_attitude.h's EKF where sfwa/ukf's filter does: the attitude's differences are in the Gibbs
// vector's chart, charts::Cayley<1>, which is sfwa/ukf's by default; the sigma points are spread
// with its default parameters, alpha squared 1, beta 0, and kappa 3; the two reference vectors
// update the estimate together, as one six-vector, since sfwa/ukf's core takes one measurement per
// prediction; and that measurement reads the bias as well as the attitude, so that its sigma
// points spread over the whole state as sfwa/ukf's do.

#include "scenario.h"

#include <cstdlib>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/RotationCharts.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

namespace Orientation::Unscented
{

/// The attitude, which takes body-frame vectors to the world frame, with its differences in the
/// body frame and in the Gibbs vector's chart.
struct Attitude : Emrys::UnitQuaternion<Emrys::frames::Local, Emrys::charts::Cayley<1>>
{};

/// The gyroscope's bias.
struct Bias : Emrys::Linear<3>
{};

/// The gyroscope's reading, in radians per second, a sure input of each propagation.
struct Gyro : Emrys::Linear<3>
{};

/// The accelerometer's reading of the gravity direction in the body frame.
struct GravityReading : Emrys::Linear<3>
{};

/// The magnetometer's reading of the magnetic field in the body frame.
struct MagneticReading : Emrys::Linear<3>
{};

/// The process model that turns the attitude by the gyroscope's reading less the bias over the
/// step, \f$ q \otimes \mathrm{Exp}((\omega - b) \Delta t) \f$, with the reading's white noise of
/// spectral density \a noiseDensity, rad²/s, integrated into the attitude. The unscented
/// propagation differentiates nothing, so it gives no Jacobian.
[[nodiscard]] inline auto
gyroIntegration(double noiseDensity)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const &, auto const & x, double dt) {
            Eigen::Vector3d const turn = (Emrys::block<Gyro>(inSpace, x) - Emrys::block<Bias>(inSpace, x)) * dt;
            Eigen::Vector4d next;
            Emrys::UnitQuaternion<>::map(next) =
                Emrys::UnitQuaternion<>::map(Emrys::block<Attitude>(inSpace, x)) * Emrys::UnitQuaternion<>::exp(turn);
            return next;
        },
        Emrys::reads(Emrys::path<Attitude>, Emrys::path<Bias>, Emrys::path<Gyro>),
        Emrys::writes(Emrys::path<Attitude>),
        Emrys::continuousNoise(Emrys::on<Attitude>(noiseDensity))
    );
}

/// The process model of \a scenario: the gyroscope's integration beside a random walk of the bias.
[[nodiscard]] inline auto
makeModel(Scenario const & scenario)
{
    return Emrys::blockwise(gyroIntegration(scenario.gyroNoiseDensity), Emrys::RandomWalk<Bias>{scenario.biasDensity});
}

/// sfwa/ukf's default parameters: alpha squared 1, beta 0, and kappa 3.
using Method = Emrys::methods::Unscented<1.0, 0.0, 3.0>;

/// The attitude UKF with EmrysFilter.
class EmrysAttitudeUkf
{
public:

    using State = Emrys::Composite<Attitude, Bias>;

    explicit EmrysAttitudeUkf(Scenario const & scenario)
        : m_gravity{scenario.gravity}
        , m_magneticField{scenario.magneticField}
        , m_gravityNoise{scenario.gravityStdDev * scenario.gravityStdDev}
        , m_magneticNoise{scenario.magneticStdDev * scenario.magneticStdDev}
        , m_filter{
              Model{makeModel(scenario), State{}, scenario.timeStep},
              Emrys::GaussianParams<State>{State{}, scenario.initialMean, scenario.initialCov}
          }
    {}

    /// Moves the estimate forward by the scenario's time step through the gyroscope's reading
    /// \a gyro over the step, a sure input.
    void
    propagate(Eigen::Vector3d const & gyro)
    {
        m_filter.propagate(Emrys::sure<Gyro>(gyro));
    }

    /// Conditions the estimate on the accelerometer's reading \a gravity and the magnetometer's
    /// reading \a magneticField together, and stops the program if the innovation covariance is not
    /// positive definite.
    void
    update(Eigen::Vector3d const & gravity, Eigen::Vector3d const & magneticField);

    /// The current estimate, attitude then bias.
    [[nodiscard]] Emrys::GaussianParams<State> const &
    state() const
    {
        return m_filter.state();
    }

private:

    using Model = Emrys::FixedStepModel<
        State,
        decltype(makeModel(std::declval<Scenario const &>())),
        Method,
        double,
        Emrys::StepCaches::Noise>;
    using Filter = Emrys::KalmanFilter<Emrys::Gaussian<State>, Model>;
    /// Both sensors' readings, one measurement.
    using Readings = Emrys::Composite<GravityReading, MagneticReading>;

    /// The measurement of the attitude by the readings \a z of the two world-frame unit vectors in
    /// the body frame, \f$ (R(q)^T g, R(q)^T m) \f$. It reads the bias, which it does not depend on,
    /// so that the sigma points spread over the whole state. Each sensor's noise is one variance on its
    /// block of the readings.
    [[nodiscard]] auto
    measure(Eigen::Matrix<double, 6, 1> const & z) const
    {
        auto const readings = [&](auto const & inSpace, auto const &, auto const & x) {
            Eigen::Vector4d const q = Emrys::block<Attitude>(inSpace, x);
            Eigen::Quaterniond const toBody = Emrys::UnitQuaternion<>::map(q).conjugate();
            Eigen::Matrix<double, 6, 1> v;
            v << toBody * m_gravity, toBody * m_magneticField;
            return v;
        };
        return observe(
            Method{},
            Emrys::measurementModel(
                readings,
                Emrys::reads(Emrys::path<Attitude>, Emrys::path<Bias>),
                Emrys::outputSpace(Readings{}),
                Emrys::additiveNoise(
                    Emrys::on<GravityReading>(m_gravityNoise),
                    Emrys::on<MagneticReading>(m_magneticNoise)
                )
            ),
            z
        );
    }

    Eigen::Vector3d m_gravity;                ///< the accelerometer's reference in the world frame
    Eigen::Vector3d m_magneticField;          ///< the magnetometer's reference in the world frame
    Emrys::Variance<double> m_gravityNoise;   ///< the accelerometer's noise on each coordinate
    Emrys::Variance<double> m_magneticNoise;  ///< the magnetometer's noise on each coordinate
    Filter m_filter;                          ///< the filter
};

inline void
EmrysAttitudeUkf::update(Eigen::Vector3d const & gravity, Eigen::Vector3d const & magneticField)
{
    auto z = Eigen::Matrix<double, 6, 1>{};
    z << gravity, magneticField;
    if (!m_filter.update(measure(z)))
    {
        std::abort();
    }
}

}  // namespace Orientation::Unscented
