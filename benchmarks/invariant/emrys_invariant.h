#pragma once

// The invariant filter's problem solved with EmrysFilter: an extended Kalman filter over a PoseGroup, SE(3), whose
// differences are in the parent frame, the world, propagated by the library's localVelocity() and updated by its
// observedInLocal() for each landmark in turn. Both models return their Jacobians in closed form, so neither step
// differentiates anything, and the sighting's default carry is carries::parent(), the identity in the parent frame,
// so the update is the right-invariant extended Kalman filter's. The process noise is given in the body frame,
// localFrame(s), and turned to the world frame at each step. Compare eigen_invariant.h, the same filter written from
// scratch over the same differences.

#include "scenario.h"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <utility>

#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/GroupModels.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

namespace Invariant
{

/// The pose's parts: the attitude, which takes body-frame vectors to the world frame, and the position in the
/// world, each with its differences in the world frame.
struct Attitude : Emrys::UnitQuaternion<Emrys::frames::Parent>
{};

struct Position : Emrys::Linear<3>
{};

/// The pose, SE(3): a rotation and a vector that turns with it, with its differences in the world frame.
struct Body : Emrys::PoseGroup<Attitude, Position, Emrys::frames::Parent>
{};

/// The known twist in the body frame, the rate then the velocity, a sure input of each propagation.
struct Twist : Emrys::Linear<6>
{};

/// A landmark seen from the body.
struct Sighting : Emrys::Linear<3>
{};

/// The process model of \a scenario: the pose moved by the twist over each step, with white noise in the body
/// frame on its rotation and its translation, equal on every axis, as the hand code takes it: a scalar, which on the
/// translation means the same in either frame.
[[nodiscard]] inline auto
makeModel(Scenario const & scenario)
{
    return Emrys::localVelocity<Body, Twist>(Emrys::continuousNoise(
        Emrys::on<Attitude>(Emrys::localFrame(scenario.turnDensity)),
        Emrys::on<Position>(scenario.translationDensity)
    ));
}

/// The measurement model of the landmark at \a landmark seen from the body, with independent noise of the variance
/// \a noise on each coordinate, which the library holds as a diagonal (decisions.md [zero-mean-gaussians]).
[[nodiscard]] inline auto
sightingOf(Eigen::Vector3d const & landmark, Emrys::Variance<double> const & noise)
{
    return Emrys::observedInLocal<Body>(
        landmark,
        Emrys::on<Position>(1.0),
        Emrys::outputSpace(Sighting{}),
        Emrys::additiveNoise(noise)
    );
}

/// The invariant EKF with EmrysFilter.
class EmrysInvariant
{
public:

    using State = Emrys::Composite<Body>;

    explicit EmrysInvariant(Scenario const & scenario)
        : m_sightings{sightingsOf(scenario)}
        , m_filter{
              Model{makeModel(scenario), State{}, scenario.timeStep},
              Emrys::GaussianParams<State>{State{}, scenario.initialMean, worldCovariance(scenario)}
          }
    {}

    /// Moves the estimate forward by the scenario's time step through the twist \a twist, a sure input. The step
    /// is fixed, so the model holds the process noise from construction and turns it to the world frame at the new
    /// pose; the transition depends on the twist, so it is not cached.
    void
    propagate(Scenario::DifferenceVector const & twist)
    {
        m_filter.propagate(Emrys::sure<Twist>(twist));
    }

    /// Conditions the estimate on each landmark's sighting in \a sightings in turn, and stops the program if an
    /// innovation covariance is not positive definite.
    void
    update(std::array<Eigen::Vector3d, LandmarkCount> const & sightings)
    {
        for (std::size_t i = 0; i < LandmarkCount; ++i)
        {
            if (!m_filter.update(Emrys::observe(m_sightings[i], sightings[i])))
            {
                std::abort();
            }
        }
    }

    /// The current estimate.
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
        Emrys::StepCaches::Noise>;
    using Filter = Emrys::KalmanFilter<Emrys::Gaussian<State>, Model>;
    using SightingModel =
        decltype(sightingOf(std::declval<Eigen::Vector3d>(), std::declval<Emrys::Variance<double>>()));

    /// \a scenario's initial covariance, given over differences in the body frame, over the world frame's: turned by
    /// the adjoint of the initial pose.
    [[nodiscard]] static Scenario::DifferenceMatrix
    worldCovariance(Scenario const & scenario)
    {
        Scenario::DifferenceMatrix const toWorld = Emrys::adjoint<Body>(scenario.initialMean);
        return toWorld * scenario.initialCov * toWorld.transpose();
    }

    /// The measurement model of each of \a scenario's landmarks.
    [[nodiscard]] static std::array<SightingModel, LandmarkCount>
    sightingsOf(Scenario const & scenario)
    {
        Emrys::Variance const noise{scenario.sightingStdDev * scenario.sightingStdDev};
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return std::array<SightingModel, LandmarkCount>{sightingOf(scenario.landmarks[I], noise)...};
        }(std::make_index_sequence<LandmarkCount>{});
    }

    std::array<SightingModel, LandmarkCount> m_sightings;  ///< the measurement model of each landmark
    Filter m_filter;                                       ///< the filter
};

}  // namespace Invariant
