#pragma once

// The invariant filter's problem solved with kalmanif's right-invariant EKF over manif's SE(3), as its users write
// it (docs/design/benchmarks.md, section 2b); emrys_invariant.h is EmrysFilter's counterpart and eigen_invariant.h the
// hand code. kalmanif's filter holds its covariance over the right-invariant error, as both of them do, with manif's
// tangent of SE(3), the translation before the rotation, and the error's sign opposite theirs, which leaves a
// covariance of one pose unchanged. Its landmark model is the one it ships, which turns each residual to the world
// frame. Its LieSystemModel adds the twist's noise before the step, in the old body frame, where this problem's
// noise comes after it, in the new one, so the system model here is one of the user's own: the same step, with the
// noise carried by the adjoint of the new pose.

#include "scenario.h"

#include <array>
#include <cstddef>
#include <kalmanif/kalmanif.h>
#include <manif/SE3.h>
#include <vector>

namespace Invariant::Kalmanif
{

template <typename StateType>
struct BodyNoiseModel;

}  // namespace Invariant::Kalmanif

namespace kalmanif::internal
{

template <typename StateType>
struct traits<Invariant::Kalmanif::BodyNoiseModel<StateType>>
{
    using State = StateType;
    using Control = typename State::Tangent;
};

}  // namespace kalmanif::internal

namespace Invariant::Kalmanif
{

/// The pose's step by the twist over it, \f$ X \otimes \mathrm{Exp}(u) \f$, with white noise in the body frame after
/// the step. Over the right-invariant error the transition is the identity and the noise is carried by the adjoint
/// of the new pose.
template <typename StateType>
struct BodyNoiseModel final
    : kalmanif::SystemModelBase<BodyNoiseModel<StateType>>
    , kalmanif::LinearizedInvariant<kalmanif::SystemModelBase<BodyNoiseModel<StateType>>>
{
    using Base = kalmanif::SystemModelBase<BodyNoiseModel<StateType>>;
    using Base::getCovariance;
    using typename Base::Control;
    using typename Base::Scalar;
    using typename Base::State;

    BodyNoiseModel() = default;

    /// The step, for a caller that does not filter.
    [[nodiscard]] State
    run(State const & x, Control const & u) const
    {
        return x + u;
    }

    /// The step, with the transition \a F and the noise's Jacobian \a W over the right-invariant error.
    template <kalmanif::Invariance Iv = kalmanif::Invariance::Right>
    State
    run_linearized_invariant(
        State const & x,
        Control const & u,
        Eigen::Ref<kalmanif::Jacobian<State, State>> F,
        Eigen::Ref<kalmanif::Jacobian<State, Control>> W,
        Scalar
    ) const
    {
        static_assert(Iv == kalmanif::Invariance::Right, "the pair's filter is right-invariant");
        State const next = x + u;
        F.setIdentity();
        W = -next.adj();
        return next;
    }
};

/// The right-invariant EKF with kalmanif.
class KalmanifInvariant
{
public:

    using State = manif::SE3d;

    explicit KalmanifInvariant(Scenario const & scenario)
        : m_timeStep{scenario.timeStep}
        , m_filter{initialPose(scenario), initialCovariance(scenario)}
    {
        Eigen::Matrix3d noise = Eigen::Matrix3d::Identity() * (scenario.sightingStdDev * scenario.sightingStdDev);
        m_landmarks.reserve(LandmarkCount);
        for (std::size_t i = 0; i < LandmarkCount; ++i)
        {
            m_landmarks.emplace_back(scenario.landmarks[i], noise);
        }
        Eigen::Matrix<double, 6, 1> perStep;
        perStep << Eigen::Vector3d::Constant(scenario.translationDensity * scenario.timeStep),
            Eigen::Vector3d::Constant(scenario.turnDensity * scenario.timeStep);
        m_system.setCovariance(Eigen::Matrix<double, 6, 6>{perStep.asDiagonal()});
    }

    /// Moves the estimate forward by the scenario's time step through the twist \a twist, its rate then its velocity.
    void
    propagate(Scenario::DifferenceVector const & twist)
    {
        State::Tangent u;
        u << m_timeStep * twist.tail<3>(), m_timeStep * twist.head<3>();
        m_filter.propagate(m_system, u, m_timeStep);
    }

    /// Conditions the estimate on each landmark's sighting in \a sightings in turn.
    void
    update(std::array<Eigen::Vector3d, LandmarkCount> const & sightings)
    {
        for (std::size_t i = 0; i < LandmarkCount; ++i)
        {
            m_filter.update(m_landmarks[i], sightings[i]);
        }
    }

    /// The current pose, a quaternion then a position, as the scenario gives a pose.
    [[nodiscard]] Scenario::StateVector
    mean() const
    {
        State const & pose = m_filter.getState();
        return (Scenario::StateVector{} << pose.quat().coeffs(), pose.translation()).finished();
    }

    /// The current covariance over the right-invariant error, the rotation first, as the other two give it.
    [[nodiscard]] Scenario::DifferenceMatrix
    covariance() const
    {
        return swapped(m_filter.getCovariance());
    }

private:

    using Filter = kalmanif::InvariantExtendedKalmanFilter<State>;
    using Landmark = kalmanif::Landmark3DMeasurementModel<State>;

    /// The scenario's initial pose.
    [[nodiscard]] static State
    initialPose(Scenario const & scenario)
    {
        Eigen::Quaterniond const attitude{Eigen::Vector4d{scenario.initialMean.head<4>()}};
        return State{scenario.initialMean.tail<3>(), attitude};
    }

    /// The scenario's initial covariance, which is over right-side differences, the rotation first, over the
    /// right-invariant error, the translation first.
    [[nodiscard]] static kalmanif::Covariance<State>
    initialCovariance(Scenario const & scenario)
    {
        auto const adjoint = initialPose(scenario).adj();
        return adjoint * swapped(scenario.initialCov) * adjoint.transpose();
    }

    /// \a p with its two 3×3 blocks of rows and of columns swapped, between the rotation first and the
    /// translation first.
    [[nodiscard]] static Scenario::DifferenceMatrix
    swapped(Scenario::DifferenceMatrix const & p)
    {
        Scenario::DifferenceMatrix result;
        result << p.bottomRightCorner<3, 3>(), p.bottomLeftCorner<3, 3>(), p.topRightCorner<3, 3>(),
            p.topLeftCorner<3, 3>();
        return result;
    }

    double m_timeStep;                  ///< the scenario's time step
    Filter m_filter;                    ///< the filter
    BodyNoiseModel<State> m_system;     ///< the step
    std::vector<Landmark> m_landmarks;  ///< a sighting's model for each landmark
};

}  // namespace Invariant::Kalmanif
