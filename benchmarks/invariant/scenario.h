#pragma once

// The invariant filter's problem of [benchmarks], shared by both implementations: a rigid body, a pose in SE(3),
// moves by a known twist in its own frame, perturbed by white noise in that frame, and sights landmarks at known
// places in the world from its own frame. Its motion is group-affine and its sightings are the right-invariant
// observations of Barrau and Bonnabel (2017), so the right-invariant extended Kalman filter's transition is the
// identity and its Jacobians do not depend on the estimate. This header holds the problem's parameters and a
// simulator of the true pose and the sightings, in plain Eigen, so neither filter's code is involved in producing
// its own test data.

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace Invariant
{

/// How the plain-Eigen filter factorizes the innovation covariance and solves for the gain: written out as the
/// library does it, without square roots, so that the pair measures the library's overhead alone, or by Eigen's
/// LLT and its solve(), as a user of Eigen writes it, so that the pair measures what the library gives that user.
enum class Factorization
{
    WrittenOut,
    EigenLlt
};

/// The number of landmarks the body sights at each step.
inline constexpr std::size_t LandmarkCount = 4;

/// The problem's landmarks, noise levels, and initial estimate. The state is the pose, a unit quaternion
/// (x, y, z, w) that takes body-frame vectors to the world frame, then the body's position in the world; its
/// differences are a body-frame rotation vector, then a body-frame translation, the right side of SE(3).
struct Scenario
{
    using StateVector = Eigen::Matrix<double, 7, 1>;
    using DifferenceVector = Eigen::Matrix<double, 6, 1>;
    using DifferenceMatrix = Eigen::Matrix<double, 6, 6>;

    std::array<Eigen::Vector3d, LandmarkCount> landmarks;  ///< the landmarks' places in the world
    double sightingStdDev;                                 ///< standard deviation of each sighting's coordinate
    double turnDensity;           ///< spectral density of the rotation's white noise in the body frame, rad²/s
    double translationDensity;    ///< spectral density of the translation's white noise in the body frame, m²/s
    double timeStep;              ///< time between steps, in seconds
    StateVector initialMean;      ///< the true initial pose's mean, and the filters' first estimate
    DifferenceMatrix initialCov;  ///< its covariance, over right-side differences
};

/// The unit quaternion of the rotation vector \a d, by its series below a small angle.
[[nodiscard]] inline Eigen::Quaterniond
exponential(Eigen::Vector3d const & d)
{
    double const angle = d.norm();
    if (angle < 1e-8)
    {
        return Eigen::Quaterniond{1.0, d(0) / 2, d(1) / 2, d(2) / 2}.normalized();
    }
    return Eigen::Quaterniond{Eigen::AngleAxisd{angle, d / angle}};
}

/// The skew-symmetric matrix of \a v, which takes \a u to v × u.
[[nodiscard]] inline Eigen::Matrix3d
skew(Eigen::Vector3d const & v)
{
    auto result = Eigen::Matrix3d{};
    result << 0.0, -v(2), v(1), v(2), 0.0, -v(0), -v(1), v(0), 0.0;
    return result;
}

/// The left Jacobian of SO(3) at the rotation vector \a d, by its series below a small angle: the matrix that
/// takes a translation's body-frame coordinates in SE(3)'s exponential to the translation it moves by.
[[nodiscard]] inline Eigen::Matrix3d
leftJacobian(Eigen::Vector3d const & d)
{
    Eigen::Matrix3d const s = skew(d);
    double const angle2 = d.squaredNorm();
    if (angle2 < 1e-8)
    {
        return Eigen::Matrix3d::Identity() + 0.5 * s + (s * s) / 6.0;
    }
    double const angle = std::sqrt(angle2);
    return Eigen::Matrix3d::Identity() + (1 - std::cos(angle)) / angle2 * s
         + (angle - std::sin(angle)) / (angle2 * angle) * (s * s);
}

/// Four landmarks around the body's path, sighted to 5 cm, a body whose motion wanders by 0.01 rad and 2 cm per
/// root second in its own frame, steps of 10 ms, and an initial estimate 0.1 rad and 0.5 m uncertain in each axis.
[[nodiscard]] inline Scenario
makeScenario()
{
    auto mean = Scenario::StateVector{};
    mean << exponential(Eigen::Vector3d{0.2, -0.1, 0.7}).coeffs(), Eigen::Vector3d{1.0, -2.0, 0.5};
    auto variances = Scenario::DifferenceVector{};
    variances << Eigen::Vector3d::Constant(0.01), Eigen::Vector3d::Constant(0.25);
    return Scenario{
        {Eigen::Vector3d{10.0, 0.0, 2.0},
         Eigen::Vector3d{0.0, 10.0, -1.0},
         Eigen::Vector3d{-8.0, -6.0, 3.0},
         Eigen::Vector3d{5.0, -9.0, 0.0}},
        0.05,
        1e-4,
        4e-4,
        0.01,
        mean,
        Scenario::DifferenceMatrix{variances.asDiagonal()}
    };
}

/// A simulated run: at each step the twist over the step, then the true pose and the landmarks' sightings at its
/// end.
struct Trajectory
{
    std::vector<Scenario::DifferenceVector> twist;                      ///< the known twist over each step
    std::vector<Scenario::StateVector> truth;                           ///< the true pose at the end of each step
    std::vector<std::array<Eigen::Vector3d, LandmarkCount>> sightings;  ///< each landmark seen from the body there
};

/// The body's twist at time \a t in its own frame: its rate in radians per second, then its velocity in metres per
/// second.
[[nodiscard]] inline Scenario::DifferenceVector
twistAt(double t)
{
    auto twist = Scenario::DifferenceVector{};
    twist << 0.3 * std::sin(0.7 * t), 0.2 * std::cos(0.5 * t), 0.4 + 0.2 * std::sin(0.3 * t), 1.0,
        0.2 * std::sin(0.4 * t), 0.1 * std::cos(0.6 * t);
    return twist;
}

/// The pose \a pose, a quaternion then a position, moved on its right by SE(3)'s exponential of \a d, a rotation
/// vector then a translation, both in the body frame.
[[nodiscard]] inline Scenario::StateVector
moved(Scenario::StateVector const & pose, Scenario::DifferenceVector const & d)
{
    Eigen::Quaterniond const attitude{Eigen::Vector4d{pose.head<4>()}};
    Eigen::Quaterniond const turned = (attitude * exponential(d.head<3>())).normalized();
    Eigen::Vector3d const position = pose.tail<3>() + attitude * (leftJacobian(d.head<3>()) * d.tail<3>());
    return (Scenario::StateVector{} << turned.coeffs(), position).finished();
}

/// Simulates \a steps steps of \a scenario from a true initial pose drawn from its initial estimate. The body moves
/// by the known twist over each step, then by white noise in its own frame, which is the filters' model.
[[nodiscard]] inline Trajectory
simulate(Scenario const & scenario, int steps, unsigned seed)
{
    auto engine = std::mt19937{seed};
    auto normal = std::normal_distribution<double>{};
    auto const draw = [&] {
        return Eigen::Vector3d{normal(engine), normal(engine), normal(engine)};
    };

    double const dt = scenario.timeStep;
    double const turnStdDev = std::sqrt(scenario.turnDensity * dt);
    double const translationStdDev = std::sqrt(scenario.translationDensity * dt);
    Scenario::DifferenceMatrix const initialFactor = scenario.initialCov.llt().matrixL();
    Scenario::DifferenceVector const initialError =
        initialFactor * (Scenario::DifferenceVector{} << draw(), draw()).finished();

    auto result = Trajectory{};
    result.twist.reserve(std::size_t(steps));
    result.truth.reserve(std::size_t(steps));
    result.sightings.reserve(std::size_t(steps));
    Scenario::StateVector pose = moved(scenario.initialMean, initialError);
    for (int k = 0; k < steps; ++k)
    {
        Scenario::DifferenceVector const twist = twistAt(k * dt);
        Scenario::DifferenceVector const noise =
            (Scenario::DifferenceVector{} << turnStdDev * draw(), translationStdDev * draw()).finished();
        pose = moved(moved(pose, dt * twist), noise);
        Eigen::Quaterniond const toBody = Eigen::Quaterniond{Eigen::Vector4d{pose.head<4>()}}.conjugate();
        auto seen = std::array<Eigen::Vector3d, LandmarkCount>{};
        for (std::size_t i = 0; i < LandmarkCount; ++i)
        {
            seen[i] = toBody * (scenario.landmarks[i] - pose.tail<3>()) + scenario.sightingStdDev * draw();
        }
        result.twist.push_back(twist);
        result.truth.push_back(pose);
        result.sightings.push_back(seen);
    }
    return result;
}

}  // namespace Invariant
