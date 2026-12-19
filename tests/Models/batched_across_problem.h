#pragma once

// What the tests of a batched function called across components, points, and repetitions share
// (tests/Models/batched_across*.cpp, #66, decisions.md [batched-functions]): the states, the batched and per-point
// process and measurement models that count their calls, the priors of the mixture and the Rao-Blackwellized filters,
// and the comparisons of two results.

#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include "standard_policies.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <execution>
#include <random>
#include <type_traits>
#include <vector>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
namespace methods = Emrys::methods;

namespace EmrysTest::BatchedAcross
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

struct Range : Linear<1>
{};

using State = Composite<Position, Velocity>;

// One craft's position and velocity, repeated as a fleet of escorts.
struct Craft : Composite<Position, Velocity>
{};

struct Escorts : Emrys::Repeated<Craft, 4>
{
    using Repeated::Repeated;
};

// A drag coefficient, an input with a value per escort.
struct Drag : Linear<1>
{};

struct Drags : Emrys::Repeated<Drag, 4>
{
    using Repeated::Repeated;
};

using Vector4 = Eigen::Matrix<double, 4, 1>;
using Matrix4 = Eigen::Matrix<double, 4, 4>;

// The calls of the batched functions below and the columns they were given.
inline int calls = 0;
inline int calledColumns = 0;

inline void
resetCalls()
{
    calls = 0;
    calledColumns = 0;
}

inline GaussianParams<Linear<1>>
rangeNoise()
{
    return {Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}};
}

// The rate of the range from the origin, the velocity along the position, batched, so that an update by it moves
// the velocity's Gaussian.
inline auto
rangeRateModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = p.col(j).dot(v.col(j)) / Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// A velocity turning at a rate proportional to the speed, batched, with any further named arguments, such as
// affine(path<Position>): the step is linear in the position.
template <typename... NamedArguments>
auto
turnModel(Emrys::Batched batched, NamedArguments... namedArguments)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            Emrys::block<Position>(outSpace, values) = Emrys::block<Position>(inSpace, x) + T(dt) * v;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.col(j).squaredNorm()));
                T const c = Eigen::numext::cos(angle);
                T const s = Eigen::numext::sin(angle);
                Emrys::block<Velocity>(outSpace, values)(0, j) = c * v(0, j) - s * v(1, j);
                Emrys::block<Velocity>(outSpace, values)(1, j) = s * v(0, j) + c * v(1, j);
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        namedArguments...
    );
}

// A sight of the position along a fixed line plus a term in the speed, batched, with the position, in which it is
// linear, in affine().
inline auto
affineSightModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const v = Emrys::block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = p(0, j) - T(0.5) * p(1, j) + T(0.1) * T(v.col(j).squaredNorm());
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise()),
        Emrys::affine(Emrys::path<Position>)
    );
}

// A velocity slowed by quadratic drag, v' = (1 - k dt |v|) v, batched, writing each point's Jacobian.
inline auto
quadraticDragModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            ++calls;
            calledColumns += int(x.cols());
            constexpr double k = 0.2;
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            Emrys::block<Position>(outSpace, values) = Emrys::block<Position>(inSpace, x) + dt * v;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Eigen::Vector2d const vj = v.col(j);
                double const speed = vj.norm();
                Emrys::block<Velocity>(outSpace, values).col(j) = (1.0 - k * dt * speed) * vj;
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Eigen::Matrix<double, 4, 2> position = Eigen::Matrix<double, 4, 2>::Zero();
                    position.topRows<2>().setIdentity();
                    Emrys::jacobian<Position>(y, j) = position;
                }
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Eigen::Matrix<double, 4, 2> velocity = Eigen::Matrix<double, 4, 2>::Zero();
                    velocity.topRows<2>() = dt * Eigen::Matrix2d::Identity();
                    velocity.bottomRows<2>() =
                        (1.0 - k * dt * speed) * Eigen::Matrix2d::Identity() - (k * dt / speed) * vj * vj.transpose();
                    Emrys::jacobian<Velocity>(y, j) = velocity;
                }
            }
        },
        batched,
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// The range from the origin, batched, writing each point's Jacobian.
inline auto
rangeModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            ++calls;
            calledColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                double const range = p.col(j).norm();
                Emrys::values(y)(0, j) = range;
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Emrys::jacobian<Position>(y, j) = (p.col(j) / range).transpose();
                }
            }
        },
        batched,
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// The velocity alone turning at a rate proportional to the speed, batched: a model of a point-mass filter's rest.
inline auto
velocityTurnModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto values = Emrys::values(y);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.col(j).squaredNorm()));
                T const c = Eigen::numext::cos(angle);
                T const s = Eigen::numext::sin(angle);
                Emrys::block<Velocity>(outSpace, values)(0, j) = c * v(0, j) - s * v(1, j);
                Emrys::block<Velocity>(outSpace, values)(1, j) = s * v(0, j) + c * v(1, j);
            }
        },
        batched,
        Emrys::reads(Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// The velocity alone slowed by quadratic drag, v' = (1 - k dt |v|) v, batched, writing each point's Jacobian: a model
// of a point-mass filter's rest.
inline auto
velocityDragModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            ++calls;
            calledColumns += int(x.cols());
            constexpr double k = 0.2;
            auto const v = Emrys::block<Velocity>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Eigen::Vector2d const vj = v.col(j);
                double const speed = vj.norm();
                Emrys::block<Velocity>(outSpace, Emrys::values(y)).col(j) = (1.0 - k * dt * speed) * vj;
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Emrys::jacobian<Velocity>(y, j) =
                        (1.0 - k * dt * speed) * Eigen::Matrix2d::Identity() - (k * dt / speed) * vj * vj.transpose();
                }
            }
        },
        batched,
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// Constant velocity, batched, writing its one Jacobian once where given writesJacobians(): its affine() names both
// blocks shared(path<Name>).
template <typename... Extra>
auto
velocityModel(Emrys::Batched batched, Extra... extra)
{
    constexpr bool Writes = (std::is_same_v<Extra, Emrys::WritesJacobians> || ...);
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) = Emrys::block<Velocity>(inSpace, x);
            if constexpr (Writes)
            {
                Eigen::Matrix<double, 4, 2> position = Eigen::Matrix<double, 4, 2>::Zero();
                position.topRows<2>().setIdentity();
                Eigen::Matrix<double, 4, 2> velocity = Eigen::Matrix<double, 4, 2>::Zero();
                velocity.topRows<2>() = dt * Eigen::Matrix2d::Identity();
                velocity.bottomRows<2>().setIdentity();
                if (Emrys::wantsJacobian<Position>(y))
                {
                    Emrys::jacobian<Position>(y) = position.cast<T>();
                }
                if (Emrys::wantsJacobian<Velocity>(y))
                {
                    Emrys::jacobian<Velocity>(y) = velocity.cast<T>();
                }
            }
        },
        batched,
        extra...,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        [] {
            if constexpr (Writes)
            {
                return Emrys::affine(Emrys::shared(Emrys::path<Position>), Emrys::shared(Emrys::path<Velocity>));
            }
            else
            {
                return Emrys::affine();
            }
        }()
    );
}

// The velocity slowed by a drag, a sure input, batched, writing its Jacobian once: its affine() names both blocks
// shared(path<Name>), and the Jacobian in the velocity depends on the drag, which onEach() gives a value per escort.
inline auto
dragModel()
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            T const drag = Emrys::block<Drag>(inSpace, x)(0, 0);
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) =
                (T(1) - drag * T(dt)) * Emrys::block<Velocity>(inSpace, x);
            Eigen::Matrix<T, 4, 2> position = Eigen::Matrix<T, 4, 2>::Zero();
            position.template topRows<2>().setIdentity();
            Eigen::Matrix<T, 4, 2> velocity = Eigen::Matrix<T, 4, 2>::Zero();
            velocity.template topRows<2>() = T(dt) * Eigen::Matrix<T, 2, 2>::Identity();
            velocity.template bottomRows<2>() = (T(1) - drag * T(dt)) * Eigen::Matrix<T, 2, 2>::Identity();
            if (Emrys::wantsJacobian<Position>(y))
            {
                Emrys::jacobian<Position>(y) = position;
            }
            if (Emrys::wantsJacobian<Velocity>(y))
            {
                Emrys::jacobian<Velocity>(y) = velocity;
            }
        },
        Emrys::batched(),
        Emrys::writesJacobians(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Drag>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05)),
        Emrys::affine(Emrys::shared(Emrys::path<Position>), Emrys::shared(Emrys::path<Velocity>))
    );
}

// The same drag per point.
inline auto
pointDragModel()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            T const drag = Emrys::block<Drag>(inSpace, x)(0);
            Emrys::block<Position>(outSpace, y) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, y) = (T(1) - drag * T(dt)) * Emrys::block<Velocity>(inSpace, x);
            return y;
        },
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Drag>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// A wind, an uncertain input that the velocity drifts by.
struct Wind : Linear<2>
{};

// A range's scale error, an uncertain input that multiplies it.
struct Scale : Linear<1>
{};

inline GaussianParams<Wind>
windInput()
{
    return {Wind{}, Eigen::Vector2d{0.2, -0.1}, Eigen::Matrix2d{{0.3, 0.05}, {0.05, 0.2}}};
}

inline GaussianParams<Scale>
scaleInput()
{
    return {Scale{}, Eigen::Matrix<double, 1, 1>{0.01}, Eigen::Matrix<double, 1, 1>{0.04}};
}

// turnModel() with the wind added to the velocity, batched.
inline auto
windTurnModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto const v = Emrys::block<Velocity>(inSpace, x);
            auto const w = Emrys::block<Wind>(inSpace, x);
            auto values = Emrys::values(y);
            Emrys::block<Position>(outSpace, values) = Emrys::block<Position>(inSpace, x) + T(dt) * v;
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const angle = T(0.1 * dt) * Eigen::numext::sqrt(T(v.col(j).squaredNorm()));
                T const c = Eigen::numext::cos(angle);
                T const s = Eigen::numext::sin(angle);
                Emrys::block<Velocity>(outSpace, values)(0, j) = c * v(0, j) - s * v(1, j) + T(dt) * w(0, j);
                Emrys::block<Velocity>(outSpace, values)(1, j) = s * v(0, j) + c * v(1, j) + T(dt) * w(1, j);
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>, Emrys::path<Wind>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// The range from the origin times one plus a scale error, batched.
inline auto
scaledRangeModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const & inSpace, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto const p = Emrys::block<Position>(inSpace, x);
            auto const scale = Emrys::block<Scale>(inSpace, x);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                Emrys::values(y)(0, j) = (T(1) + scale(0, j)) * Eigen::numext::sqrt(T(p.col(j).squaredNorm()));
            }
        },
        batched,
        Emrys::reads(Emrys::path<Position>, Emrys::path<Scale>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(rangeNoise())
    );
}

// A state of four coordinates, a position and a velocity, whose size is given at run time.
using Resizable = Linear<Eigen::Dynamic>;

// turnModel() over a Resizable state, batched, with the additive noise of one step of timeStep, so that it is
// given to a filter by FixedStepModel{model, Resizable{4}, timeStep, stepCaches<...>}.
inline auto
resizableTurnModel(Emrys::Batched batched)
{
    return Emrys::processModel(
        [](auto const &, auto const &, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            auto values = Emrys::values(y);
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const angle = T(0.1 * dt) * Eigen::numext::sqrt(x(2, j) * x(2, j) + x(3, j) * x(3, j));
                T const c = Eigen::numext::cos(angle);
                T const s = Eigen::numext::sin(angle);
                values(0, j) = x(0, j) + T(dt) * x(2, j);
                values(1, j) = x(1, j) + T(dt) * x(3, j);
                values(2, j) = c * x(2, j) - s * x(3, j);
                values(3, j) = s * x(2, j) + c * x(3, j);
            }
        },
        batched,
        Emrys::additiveNoise(
            GaussianParams<Resizable>{Resizable{4}, Eigen::VectorXd::Zero(4), 0.01 * Eigen::MatrixXd::Identity(4, 4)}
        )
    );
}

// The range and the range rate from the origin of a Resizable state, batched, into a Resizable measurement space that
// the model's function sizes.
inline auto
resizableRangeModel(Emrys::Batched batched)
{
    return Emrys::measurementModel(
        [](auto const &, auto const &, auto const & x, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            ++calls;
            calledColumns += int(x.cols());
            for (Eigen::Index j = 0; j < x.cols(); ++j)
            {
                T const range = Eigen::numext::sqrt(x(0, j) * x(0, j) + x(1, j) * x(1, j));
                Emrys::values(y)(0, j) = range;
                Emrys::values(y)(1, j) = (x(0, j) * x(2, j) + x(1, j) * x(3, j)) / range;
            }
        },
        batched,
        Emrys::outputSpace(Resizable{2}),
        Emrys::additiveNoise(
            GaussianParams<Resizable>{Resizable{2}, Eigen::VectorXd::Zero(2), 0.25 * Eigen::MatrixXd::Identity(2, 2)}
        )
    );
}

// A Gaussian over the four escorts, sixteen coordinates, with neighbouring coordinates correlated.
inline GaussianParams<Escorts>
escortsPrior()
{
    auto const space = Escorts{Craft{}, 4};
    Eigen::Index const n = Emrys::valueDimension(space);
    Eigen::VectorXd const mean = Eigen::VectorXd::LinSpaced(n, -1.0, 2.0);
    Eigen::MatrixXd cov = 0.5 * Eigen::MatrixXd::Identity(n, n);
    for (Eigen::Index i = 0; i + 1 < n; ++i)
    {
        cov(i, i + 1) = cov(i + 1, i) = 0.1;
    }
    return GaussianParams<Escorts>{space, mean, cov};
}

inline GaussianParams<State>
makeInitial()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.8;
    return {State{}, Vector4{3.0, 1.0, 1.0, 0.5}, cov};
}

// Three Gaussians over the state, each moving, with makeInitial()'s covariance.
inline Emrys::GaussianMixtureParams<State>
makeMixture()
{
    auto mixture = Emrys::GaussianMixtureParams<State>{State{}};
    auto const covariance = makeInitial().covarianceLower();
    mixture.add(std::log(0.2), Vector4{3.0, 1.0, 1.0, 0.5}, covariance);
    mixture.add(std::log(0.3), Vector4{-2.0, 4.0, 0.0, 1.5}, covariance);
    mixture.add(std::log(0.5), Vector4{1.0, -3.0, -2.0, 0.5}, covariance);
    return mixture;
}

// makeMixture() over a Resizable state.
inline Emrys::GaussianMixtureParams<Resizable>
makeResizableMixture()
{
    auto mixture = Emrys::GaussianMixtureParams<Resizable>{Resizable{4}};
    for (auto const & entry : makeMixture())
    {
        mixture.add(
            entry.logWeight,
            Eigen::VectorXd{entry.component.mean()},
            Eigen::MatrixXd{entry.component.covarianceLower()}
        );
    }
    return mixture;
}

constexpr Eigen::Index particleCount = 40;
constexpr double timeStep = 0.5;

}  // namespace EmrysTest::BatchedAcross
