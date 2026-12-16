#pragma once

// The attitude problem solved with EmrysFilter: an extended Kalman filter over a unit quaternion
// and a gyroscope bias, propagating through a process model that integrates the gyroscope's reading,
// and updating by each reference vector in turn. The update moves the quaternion by its own plus()
// and carries the covariance to the new mean by the reset of [covariance-reset]. Compare eigen_attitude.h, the
// same filter written from scratch.

#include "scenario.h"

#include <cstdlib>

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

namespace Orientation
{

/// The state's blocks: the attitude, which takes body-frame vectors to the world frame, and the
/// gyroscope's bias.
struct Attitude : Emrys::UnitQuaternion<>
{};

struct Bias : Emrys::Linear<3>
{};

/// The gyroscope's reading, in radians per second, a sure input of each propagation.
struct Gyro : Emrys::Linear<3>
{};

/// The process model that turns the attitude by the gyroscope's reading less the bias over the
/// step, with the reading's white noise integrated into the attitude. It is what a user writes for
/// a gyroscope: the library has none built in. Its function reads the attitude, the bias, and the
/// reading, and writes the attitude, \f$ q \otimes \mathrm{Exp}((\omega - b) \Delta t) \f$. It is
/// affine in neither the state nor its input, so a fixed step caches no transition, but it returns
/// its Jacobian at the state with its step, from one exponential of the turn, so the Linearized
/// propagation needs no differentiation [returned-jacobians]: for the turn
/// \f$ u = (\omega - b) \Delta t \f$, \f$ R(u)^T \f$ in the attitude, \f$ -J_r(u) \Delta t \f$ in
/// the bias, as Solà (2017) gives them, and zero in the reading, which is sure. \a noiseDensity is
/// the spectral density of the gyroscope's white noise, rad²/s, integrated as
/// \f$ N \Delta t \f$ on each axis of the attitude.
[[nodiscard]] inline auto
gyroIntegration(double noiseDensity)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & output) {
            Eigen::Vector3d const turn = (Emrys::block<Gyro>(inSpace, x) - Emrys::block<Bias>(inSpace, x)) * dt;
            auto const step = Emrys::UnitQuaternion<>::exp(turn);
            Emrys::UnitQuaternion<>::map(Emrys::block<Attitude>(outSpace, Emrys::value(output))) =
                Emrys::UnitQuaternion<>::map(Emrys::block<Attitude>(inSpace, x)) * step;
            if (Emrys::wantsJacobians(output))
            {
                // Over the attitude, the bias, and the gyroscope's reading, whose columns are zero.
                auto jacobian = Emrys::jacobian(output);
                jacobian.template leftCols<3>() = step.toRotationMatrix().transpose();
                jacobian.template middleCols<3>(3) = -dt * Emrys::UnitQuaternion<>::rightJacobian(turn);
                jacobian.template rightCols<3>().setZero();
            }
        },
        Emrys::writesJacobians(),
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

/// The attitude EKF with EmrysFilter, linearizing the reference vectors as \a Kind says.
template <Jacobian Kind>
class EmrysAttitude
{
public:

    using State = Emrys::Composite<Attitude, Bias>;

    explicit EmrysAttitude(Scenario const & scenario)
        : m_gravity{scenario.gravity}
        , m_magneticField{scenario.magneticField}
        , m_gravityNoise{noiseOf(scenario.gravityStdDev)}
        , m_magneticNoise{noiseOf(scenario.magneticStdDev)}
        , m_filter{
              Model{makeModel(scenario), State{}, scenario.timeStep},
              Emrys::GaussianParams<State>{State{}, scenario.initialMean, scenario.initialCov}
          }
    {}

    /// Moves the estimate forward by the scenario's time step through the gyroscope's reading
    /// \a gyro over the step, a sure input. The step is fixed, so the model holds the process noise
    /// from construction; the transition depends on the state and the reading, so it is not cached.
    void
    propagate(Eigen::Vector3d const & gyro)
    {
        m_filter.propagate(Emrys::sure<Gyro>(gyro));
    }

    /// Conditions the estimate on the accelerometer's reading \a gravity, then on the
    /// magnetometer's reading \a magneticField, and stops the program if either innovation
    /// covariance is not positive definite.
    void
    update(Eigen::Vector3d const & gravity, Eigen::Vector3d const & magneticField)
    {
        if (!m_filter.update(measure(gravity, m_gravity, m_gravityNoise))
            || !m_filter.update(measure(magneticField, m_magneticField, m_magneticNoise)))
        {
            std::abort();
        }
    }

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
        Emrys::methods::Linearized,
        double,
        Emrys::StepCaches::Noise | Emrys::StepCaches::Transition>;
    using Filter = Emrys::KalmanFilter<Emrys::Gaussian<State>, Model>;
    using Noise = Eigen::DiagonalMatrix<double, 3>;

    /// Independent noise of standard deviation \a stdDev on each coordinate of a reading, given by
    /// its variances, which the library keeps diagonal (decisions.md [diagonal-noise]).
    [[nodiscard]] static Noise
    noiseOf(double stdDev)
    {
        return Noise{Eigen::Vector3d::Constant(stdDev * stdDev)};
    }

    /// The measurement of the attitude by the reading \a z of the world-frame unit vector \a
    /// reference in the body frame. Variances alone name no space, so the measurement names its
    /// output space.
    [[nodiscard]] auto
    measure(Eigen::Vector3d const & z, Eigen::Vector3d const & reference, Noise const & noise) const
    {
        if constexpr (Kind == Jacobian::Analytic)
        {
            // The predicted reading R(q)^T r with its Jacobian in the attitude's differences:
            // turning the body by a small rotation vector d moves v = R(q)^T r by v × d, so the
            // Jacobian is [v]×.
            auto const withJacobian =
                [&](auto const & inSpace, auto const &, Eigen::Vector4d const & x, auto & output) {
                    Eigen::Vector4d const q = Emrys::block<Attitude>(inSpace, x);
                    Eigen::Vector3d const v = Emrys::UnitQuaternion<>::map(q).conjugate() * reference;
                    Emrys::value(output) = v;
                    if (Emrys::wantsJacobians(output))
                    {
                        Emrys::jacobian(output) << 0.0, -v(2), v(1), v(2), 0.0, -v(0), -v(1), v(0), 0.0;
                    }
                };
            return observe(
                Emrys::methods::linearized(),
                Emrys::measurementModel(
                    withJacobian,
                    Emrys::writesJacobians(),
                    Emrys::reads(Emrys::path<Attitude>),
                    Emrys::outputSpace(Emrys::Linear<3>{}),
                    Emrys::additiveNoise(noise)
                ),
                z
            );
        }
        else
        {
            // The predicted reading R(q)^T r, generic in its scalar so that it can be differentiated.
            auto const reading = [&]<typename T>(auto const & inSpace, auto const &, auto const & x) {
                Eigen::Matrix<T, 4, 1> const q = Emrys::block<Attitude>(inSpace, x);
                Eigen::Matrix<T, 3, 1> v = Emrys::UnitQuaternion<>::map(q).conjugate() * reference.cast<T>();
                return v;
            };
            return observe(
                Emrys::methods::linearized(),
                Emrys::measurementModel(
                    reading,
                    Emrys::reads(Emrys::path<Attitude>),
                    Emrys::outputSpace(Emrys::Linear<3>{}),
                    Emrys::additiveNoise(noise)
                ),
                z
            );
        }
    }

    Eigen::Vector3d m_gravity;        ///< the accelerometer's reference in the world frame
    Eigen::Vector3d m_magneticField;  ///< the magnetometer's reference in the world frame
    Noise m_gravityNoise;             ///< the accelerometer's noise
    Noise m_magneticNoise;            ///< the magnetometer's noise
    Filter m_filter;                  ///< the filter
};

}  // namespace Orientation
