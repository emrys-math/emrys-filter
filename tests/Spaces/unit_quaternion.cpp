// The unit quaternion space of Spaces/UnitQuaternion.h (decisions.md [unit-quaternion]): its
// storage order, which is Eigen's (x, y, z, w); its body-frame plus() and minus(), their inverse
// relation, and the double cover; the exponential, logarithm, and right Jacobian; and map(), which
// views a block as an Eigen::Quaternion without copying it, by itself, by tag path, and by
// repetition, writable or const, and inside a process model and a measurement run by the Kalman
// filter under each method. Expected values come from Eigen's own AngleAxis and quaternion product,
// an implementation independent of the space's. The block a path names is found with block()
// (TagPath.h), which the step's accessor tests cover; here it feeds map().

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/TagPath.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>

#include <gtest/gtest.h>

#include <Eigen/Geometry>

#include <array>
#include <cmath>
#include <numbers>
#include <type_traits>
#include <utility>

#include "Spaces/unit_quaternion.h"

using Emrys::block;
using Emrys::blockwise;
using Emrys::Composite;
using Emrys::DifferenceSpace;
using Emrys::GaussianParams;
using Emrys::hasIdentityReset;
using Emrys::KalmanFilter;
using Emrys::Linear;
using Emrys::minus;
using Emrys::plus;
using Emrys::Repeated;
using Emrys::Space;
using Emrys::TagPath;
using Emrys::UnitQuaternion;

namespace methods = Emrys::methods;

namespace
{

struct Attitude : UnitQuaternion<>
{};

struct Position : Linear<3>
{};

struct Velocity : Linear<3>
{};

using Body = Composite<Position, Attitude, Velocity>;

struct Vehicle : Composite<Position, Attitude>
{};

struct Fleet : Repeated<Vehicle, 4>
{
    using Repeated::Repeated;
};

struct Attitudes : Repeated<Attitude, 4>
{
    using Repeated::Repeated;
};

static_assert(Space<UnitQuaternion<>>);
static_assert(Space<Body>);
static_assert(std::is_same_v<DifferenceSpace<UnitQuaternion<>>, Linear<3>>);
static_assert(!hasIdentityReset<UnitQuaternion<>>);
static_assert(
    Emrys::valueDimensionAtCompileTime<Body> == 10 && Emrys::valueDimensionAtCompileTime<DifferenceSpace<Body>> == 9
);

Eigen::Vector3d const axis = Eigen::Vector3d{1.0, 2.0, -1.0}.normalized();
Eigen::Quaterniond const turned{Eigen::AngleAxisd{0.9, axis}};

// The steps the inverse tests take: zero, below the series threshold, moderate, large, and 0.04 rad
// short of π, where the logarithm is least well conditioned.
std::array<Eigen::Vector3d, 5> const steps{
    Eigen::Vector3d::Zero(),
    Eigen::Vector3d{1e-7, -2e-7, 0.5e-7},
    Eigen::Vector3d{0.1, -0.2, 0.3},
    Eigen::Vector3d{1.0, 0.5, -0.7},
    (std::numbers::pi - 0.04) * Eigen::Vector3d{0.0, 0.6, 0.8}
};

// The coordinates are Eigen's coeffs(), (x, y, z, w): the exponential of a rotation vector is
// Eigen's AngleAxis quaternion coefficient for coefficient, and rotating through map() of the
// coordinates is Eigen's rotation matrix. 1e-15 is rounding in sin and cos.
TEST(UnitQuaternion, StoresEigensCoefficientOrder)
{
    Eigen::Vector4d const q = UnitQuaternion<>::exp(0.9 * axis).coeffs();
    EXPECT_LT((q - turned.coeffs()).norm(), 1e-15);
    EXPECT_GT(q(3), 0.0);
    EXPECT_DOUBLE_EQ(q(3), std::cos(0.45));
    auto const u = Eigen::Vector3d{0.3, -1.0, 2.0};
    EXPECT_LT((UnitQuaternion<>::map(q) * u - turned.toRotationMatrix() * u).norm(), 1e-15);
    EXPECT_EQ(Eigen::Quaterniond::FromCoeffsScalarFirst(q(3), q(0), q(1), q(2)).coeffs(), q);
}

// identity() and coefficientsOf() write a mean in the space's order without counting where w goes:
// the identity is w = 1 last, and a quaternion's coefficients are its coeffs().
TEST(UnitQuaternion, BuildsValuesInItsOwnOrder)
{
    EXPECT_EQ(UnitQuaternion<>::identity(), Eigen::Vector4d(0.0, 0.0, 0.0, 1.0));
    EXPECT_EQ(UnitQuaternion<>::identity<float>(), Eigen::Vector4f(0.0f, 0.0f, 0.0f, 1.0f));
    EXPECT_EQ(UnitQuaternion<>::coefficientsOf(turned), turned.coeffs());
    Eigen::Vector4d const identity = UnitQuaternion<>::identity();
    EXPECT_EQ(UnitQuaternion<>::map(identity).coeffs(), Eigen::Quaterniond::Identity().coeffs());
}

// normalize() scales to unit norm and picks w > 0, so q and -q give one value (the half turn, with
// w = 0, is HalfTurnHasOneValueAndOneRotationVector); minus() agrees on either sign of either
// argument, since they are the same rotation.
TEST(UnitQuaternion, NormalizesOntoOneHemisphere)
{
    Eigen::Vector4d q = -3.0 * turned.coeffs();
    Emrys::normalizeValues(UnitQuaternion<>{}, q);
    EXPECT_LT((q - turned.coeffs()).norm(), 1e-15);

    Eigen::Vector4d const p = Eigen::Quaterniond{Eigen::AngleAxisd{0.4, Eigen::Vector3d::UnitZ()}}.coeffs();
    Eigen::Vector3d const d = minus(UnitQuaternion<>{}, q, p);
    EXPECT_LT((minus(UnitQuaternion<>{}, Eigen::Vector4d{-q}, p) - d).norm(), 1e-15);
    EXPECT_LT((minus(UnitQuaternion<>{}, q, Eigen::Vector4d{-p}) - d).norm(), 1e-15);
}

// plus() applies a step in the body frame, x ⊗ Exp(d), which is Eigen's product with the AngleAxis
// of the step on the right; minus() inverts it at every step, near π included, where 1e-12 is the
// conditioning of atan2 there.
TEST(UnitQuaternion, PlusIsBodyFrameAndMinusInvertsIt)
{
    for (auto const & d : steps)
    {
        Eigen::Vector4d const moved = plus(UnitQuaternion<>{}, turned.coeffs(), d);
        Eigen::Quaterniond step = Eigen::Quaterniond::Identity();
        if (d.norm() > 0)
        {
            step = Eigen::AngleAxisd{d.norm(), d.normalized()};
        }
        Eigen::Quaterniond const expected = turned * step;
        EXPECT_LT(std::abs(std::abs(expected.coeffs().dot(moved)) - 1.0), 1e-15) << d.transpose();
        EXPECT_NEAR(moved.norm(), 1.0, 1e-15);
        EXPECT_GE(moved(3), 0.0);
        EXPECT_LT((minus(UnitQuaternion<>{}, moved, turned.coeffs()) - d).norm(), 1e-12) << d.transpose();
    }
}

// The logarithm takes the short way round: a rotation of 3π/2 about an axis comes back as π/2
// about the opposite one.
TEST(UnitQuaternion, LogarithmTakesTheShortWay)
{
    auto const far = Eigen::Quaterniond{Eigen::AngleAxisd{1.5 * std::numbers::pi, Eigen::Vector3d::UnitX()}};
    Eigen::Vector3d const d = UnitQuaternion<>::log(far);
    EXPECT_LT((d - Eigen::Vector3d{-0.5 * std::numbers::pi, 0.0, 0.0}).norm(), 1e-15);
    EXPECT_LT((UnitQuaternion<>::log(UnitQuaternion<>::exp(d)) - d).norm(), 1e-15);
}

// On either side of the angle where each switches to its series, and at a milliradian, the right
// Jacobian and the logarithm match their closed forms in 60 digits, computed with mpmath by
// tools/unit_quaternion_reference.py [reference-values], to a few ulp. Computed as 1 - cos, the
// Jacobian was 2.6e-13 off just above its switch, and its series to first order 4e-14 just below;
// the logarithm's series without its cubic term was 3.3e-13 off, relative, just below its switch.
TEST(UnitQuaternion, AccurateOnEitherSideOfEachSeries)
{
    struct JacobianCase
    {
        Eigen::Vector3d step;
        Eigen::Matrix3d expected;
    };

    for (auto const & c : {
             JacobianCase{
                 Eigen::Vector3d{6e-5, -7e-5, 4e-5},
                 Eigen::Matrix3d{
                     {9.999999989166666672137501e-1, 1.999929998316702180843847e-5, 3.500039997054146161050347e-5},
                     {-2.000069998316631480835146e-5, 9.999999991333333337709999e-1, 2.999953330808356976852921e-5},
                     {-3.499959997054186561041766e-5, -3.000046664141643176852391e-5, 9.999999985833333340487501e-1}
                 }
             },
             JacobianCase{
                 Eigen::Vector3d{6e-5, -7e-5, 3.8e-5},
                 Eigen::Matrix3d{
                     {9.999999989426666671923729e-1, 1.899929998425568242463393e-5, 3.500037997099647467418716e-5},
                     {-1.900069998425498634454692e-5, 9.999999991593333337513127e-1, 2.999955664180688786028036e-5},
                     {-3.499961997099685254612597e-5, -3.000044330847311367625161e-5, 9.999999985833333340377001e-1}
                 }
             },
             JacobianCase{
                 Eigen::Vector3d{6e-4, -7e-4, 4e-4},
                 Eigen::Matrix3d{
                     {9.999998916666721374998675e-1, 1.999299831702022428950612e-4, 3.500399705396476549213454e-4},
                     {-2.000699831631322430513909e-4, 9.999999133333377099999027e-1, 2.999533080856908237438266e-4},
                     {-3.499599705436876548273676e-4, -3.000466414143108238606954e-4, 9.999998583333404874998401e-1}
                 }
             },
         })
    {
        EXPECT_LT((UnitQuaternion<>::rightJacobian(c.step) - c.expected).cwiseAbs().maxCoeff(), 4e-16)
            << c.step.transpose();
    }

    struct LogarithmCase
    {
        Eigen::Vector3d v;
        Eigen::Vector3d expected;
    };

    for (auto const & c : {
             LogarithmCase{
                 Eigen::Vector3d{6e-7, -7e-7, 4e-7},
                 Eigen::Vector3d{
                     1.200000000000201994242417e-6,
                     -1.400000000000235659949486e-6,
                     8.000000000001346628282777e-7
                 }
             },
             LogarithmCase{
                 Eigen::Vector3d{6e-7, -7e-7, 3.8e-7},
                 Eigen::Vector3d{
                     1.200000000000198775142247e-6,
                     -1.400000000000231904332621e-6,
                     7.60000000000125954450894e-7
                 }
             },
         })
    {
        double const w = std::sqrt(1 - c.v.squaredNorm());
        Eigen::Vector3d const rotation = UnitQuaternion<>::log(Eigen::Quaterniond{w, c.v(0), c.v(1), c.v(2)});
        EXPECT_LT((rotation - c.expected).norm(), 4e-16 * c.expected.norm()) << c.v.transpose();
    }
}

// A half turn has w = 0, where q and -q both have w >= 0: normalize() and the logarithm choose the
// one whose axis points to positive x, then y, then z, so that both signs give one value, and one
// rotation vector of norm π.
TEST(UnitQuaternion, HalfTurnHasOneValueAndOneRotationVector)
{
    for (Eigen::Vector3d const & halfTurnAxis :
         {Eigen::Vector3d{0.0, 0.6, 0.8},
          Eigen::Vector3d{0.0, -0.6, 0.8},
          Eigen::Vector3d{0.0, 0.0, -1.0},
          Eigen::Vector3d{-0.48, 0.6, 0.64}})
    {
        Eigen::Vector3d const chosen = halfTurnAxis
                                     * (halfTurnAxis(0) != 0   ? std::copysign(1.0, halfTurnAxis(0))
                                        : halfTurnAxis(1) != 0 ? std::copysign(1.0, halfTurnAxis(1))
                                                               : std::copysign(1.0, halfTurnAxis(2)));
        auto const value = Eigen::Vector4d{chosen(0), chosen(1), chosen(2), 0.0};
        for (double const sign : {1.0, -1.0})
        {
            Eigen::Vector4d q = sign * Eigen::Vector4d{halfTurnAxis(0), halfTurnAxis(1), halfTurnAxis(2), 0.0};
            Emrys::normalizeValues(UnitQuaternion<>{}, q);
            EXPECT_LT((q - value).norm(), 1e-15) << halfTurnAxis.transpose() << ", " << sign;
            Eigen::Vector3d const rotation = UnitQuaternion<>::log(
                Eigen::Quaterniond{0.0, sign * halfTurnAxis(0), sign * halfTurnAxis(1), sign * halfTurnAxis(2)}
            );
            EXPECT_LT((rotation - std::numbers::pi * chosen).norm(), 1e-15) << halfTurnAxis.transpose() << ", " << sign;
        }
    }
}

// The space's reset Jacobian is its closed-form right Jacobian, which the reset computed by
// automatic differentiation of the same plus() and minus() equals to rounding [covariance-reset], and which is
// also the derivative of plus() in its step: the change of x ⊞ (d + ε) seen from x ⊞ d, by central
// differences, to 1e-9 for a step h of 1e-6.
TEST(UnitQuaternion, ResetJacobianIsTheRightJacobian)
{
    for (auto const & d : steps)
    {
        Eigen::Matrix3d const closed = Emrys::resetJacobian(UnitQuaternion<>{}, turned.coeffs(), d);
        EXPECT_EQ(closed, UnitQuaternion<>::rightJacobian(d));
        Eigen::Matrix3d const automatic = Emrys::resetJacobian(EmrysTest::AutoDiffQuaternion{}, turned.coeffs(), d);
        EXPECT_LT((automatic - closed).norm(), 1e-12) << d.transpose();
    }
    Eigen::Vector3d const d = steps[3];
    Eigen::Vector4d const moved = plus(UnitQuaternion<>{}, turned.coeffs(), d);
    double const h = 1e-6;
    for (int j = 0; j < 3; ++j)
    {
        Eigen::Vector3d const e = h * Eigen::Vector3d::Unit(j);
        Eigen::Vector4d const ahead = plus(UnitQuaternion<>{}, turned.coeffs(), Eigen::Vector3d{d + e});
        Eigen::Vector4d const behind = plus(UnitQuaternion<>{}, turned.coeffs(), Eigen::Vector3d{d - e});
        Eigen::Vector3d const column =
            (minus(UnitQuaternion<>{}, ahead, moved) - minus(UnitQuaternion<>{}, behind, moved)) / (2 * h);
        EXPECT_LT((column - UnitQuaternion<>::rightJacobian(d).col(j)).norm(), 1e-9);
    }
}

// map() of a vector, a const vector, and a column of a matrix is a map over the same memory:
// writable where the argument is, const where it is not, and writing through it writes the vector.
TEST(UnitQuaternion, MapViewsTheBlockWithoutCopying)
{
    Eigen::Vector4d q = turned.coeffs();
    auto writable = UnitQuaternion<>::map(q);
    static_assert(std::is_same_v<decltype(writable), Eigen::Map<Eigen::Quaterniond>>);
    EXPECT_EQ(writable.coeffs().data(), q.data());
    writable = Eigen::Quaterniond::Identity();
    EXPECT_EQ(q, Eigen::Vector4d::UnitW());

    Eigen::Vector4d const fixed = turned.coeffs();
    auto const view = UnitQuaternion<>::map(fixed);
    static_assert(std::is_same_v<std::remove_const_t<decltype(view)>, Eigen::Map<Eigen::Quaterniond const>>);
    EXPECT_EQ(view.coeffs().data(), fixed.data());

    Eigen::Matrix<double, 4, 3> states = Eigen::Matrix<double, 4, 3>::Zero();
    UnitQuaternion<>::map(states.col(1)) = turned;
    EXPECT_EQ(Eigen::Vector4d{states.col(1)}, turned.coeffs());
    EXPECT_EQ(states.col(0), Eigen::Vector4d::Zero());

    Eigen::Matrix<double, 4, 3> const constStates = states;
    static_assert(
        std::is_same_v<decltype(UnitQuaternion<>::map(constStates.col(1))), Eigen::Map<Eigen::Quaterniond const>>
    );
    EXPECT_EQ(UnitQuaternion<>::map(constStates.col(1)).coeffs(), turned.coeffs());
}

// map(block<Path>(space, x)) views the block found by tag path in a whole state, after a position's
// three coordinates, and map(block<Path>(space, x, element)) one repetition of a Repeated block
// after a position, the repeated block itself or the Attitude of a repeated Composite; each is a
// view at the block's own address, writable where the state is.
TEST(UnitQuaternion, MapViewsTheBlockFoundByTagPath)
{
    auto x = Eigen::Matrix<double, 10, 1>{};
    x << 1.0, 2.0, 3.0, turned.coeffs(), 0.1, 0.2, 0.3;
    auto const attitude = UnitQuaternion<>::map(block<Attitude>(Body{}, x));
    EXPECT_EQ(attitude.coeffs().data(), x.data() + 3);
    EXPECT_TRUE(attitude.isApprox(turned));
    UnitQuaternion<>::map(block<Body, Attitude>(x)) = Eigen::Quaterniond::Identity();
    EXPECT_EQ(Eigen::Vector4d{x.segment<4>(3)}, Eigen::Vector4d::UnitW());
    static_assert(std::is_same_v<
                  decltype(UnitQuaternion<>::map(block<Attitude>(Body{}, std::as_const(x)))),
                  Eigen::Map<Eigen::Quaterniond const>>);

    using Formation = Composite<Position, Attitudes>;
    auto const formation = Formation{Position{}, Attitudes{Attitude{}, 3}};
    Eigen::Matrix<double, 15, 1> const values = Eigen::Matrix<double, 15, 1>::Zero();
    EXPECT_EQ(UnitQuaternion<>::map(block<Attitudes>(formation, values, 2)).coeffs().data(), values.data() + 11);

    using Convoy = Composite<Position, Fleet>;
    auto const convoy = Convoy{Position{}, Fleet{Vehicle{}, 3}};
    Eigen::Matrix<double, 24, 1> vehicles = Eigen::Matrix<double, 24, 1>::Zero();
    auto const second = UnitQuaternion<>::map(block<TagPath<Fleet, Attitude>>(convoy, vehicles, 1));
    EXPECT_EQ(second.coeffs().data(), vehicles.data() + 13);
}

// A process model that turns the attitude at Path by a constant body rate, writing through map(),
// in the scalar type of its input so that it can be differentiated.
template <typename Path>
auto
bodyRate(Eigen::Vector3d const & rate, double spectralDensity)
{
    using Tag = Emrys::internal::PathTag<Path>;
    return Emrys::processModel(
        [rate]<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Eigen::Matrix<T, 3, 1> const turn = (dt * rate).template cast<T>();
            UnitQuaternion<>::map(block<Tag>(outSpace, y)) =
                UnitQuaternion<>::map(block<Tag>(inSpace, x)) * UnitQuaternion<>::exp(turn);
            return y;
        },
        Emrys::reads(Emrys::path<Path>),
        Emrys::writes(Emrys::path<Path>),
        Emrys::continuousNoise(Emrys::on<Tag>(spectralDensity))
    );
}

// A measured direction in the world frame of a body-frame vector, propagated through map() of the
// attitude block the measurement is handed.
template <typename Method>
auto
direction(Method method, Eigen::Vector3d const & observed, Eigen::Vector3d const & body)
{
    auto const model = Emrys::measurementModel(
        [body]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            Eigen::Matrix<T, 3, 1> const v = body.cast<T>();
            return Eigen::Matrix<T, 3, 1>{UnitQuaternion<>::map(Emrys::block<Attitude>(inSpace, x)) * v};
        },
        Emrys::reads(Emrys::path<Attitude>),
        Emrys::additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), 0.001 * Eigen::Matrix3d::Identity()})
    );
    return observe(method, model, observed);
}

// The same step with the tests' copying helpers, as the reference: a measurement that rotates a
// copy of its block.
auto
copiedDirection(Eigen::Vector3d const & observed, Eigen::Vector3d const & body)
{
    auto const model = Emrys::measurementModel(
        [body]<typename T>(auto const & inSpace, auto const &, auto const & x) {
            return Eigen::Matrix<T, 3, 1>{
                EmrysTest::rotate(Eigen::Matrix<T, 4, 1>{Emrys::block<Attitude>(inSpace, x)}, body)
            };
        },
        Emrys::reads(Emrys::path<Attitude>),
        Emrys::additiveNoise(GaussianParams<Linear<3>>{Eigen::Vector3d::Zero(), 0.001 * Eigen::Matrix3d::Identity()})
    );
    return observe(methods::linearized(), model, observed);
}

// A Kalman filter whose process block and measurement work through map(), under Linearized (whose
// automatic differentiation runs map() over dual scalars) and Unscented (over sigma points): the
// propagation turns the attitude by Exp(ω dt) exactly, and the update matches the same filter
// written with copies to 1e-12, rounding in two orders of the same arithmetic.
TEST(UnitQuaternion, KalmanFilterRunsModelsThroughMap)
{
    auto mean = Eigen::Matrix<double, 10, 1>{};
    mean << 1.0, 2.0, 3.0, turned.coeffs(), 0.1, 0.2, 0.3;
    Eigen::Matrix<double, 9, 9> const cov = 0.05 * Eigen::Matrix<double, 9, 9>::Identity();
    auto const rate = Eigen::Vector3d{0.2, -0.1, 0.4};
    auto const model = blockwise(bodyRate<Attitude>(rate, 0.01), Emrys::ConstantVelocity<Position, Velocity>{0.1});

    Eigen::Vector3d const body = Eigen::Vector3d::UnitX();
    Eigen::Quaterniond const truth = turned * Eigen::Quaterniond{Eigen::AngleAxisd{0.05, Eigen::Vector3d::UnitY()}};
    Eigen::Vector3d const observed = truth * body;

    auto linearized = KalmanFilter{model, GaussianParams<Body>{mean, cov}};
    auto unscented = KalmanFilter{model, GaussianParams<Body>{mean, cov}, methods::unscented()};
    auto copied = KalmanFilter{model, GaussianParams<Body>{mean, cov}};
    linearized.propagate(0.5);
    copied.propagate(0.5);
    unscented.propagate(0.5);

    Eigen::Quaterniond const turnedOn = turned * UnitQuaternion<>::exp(Eigen::Vector3d{0.5 * rate});
    EXPECT_TRUE(UnitQuaternion<>::map(block<Attitude>(Body{}, linearized.state().mean())).isApprox(turnedOn, 1e-14));
    EXPECT_TRUE(UnitQuaternion<>::map(block<Attitude>(Body{}, unscented.state().mean())).isApprox(turnedOn, 1e-12));

    ASSERT_TRUE(linearized.update(direction(methods::linearized(), observed, body)).value().accepted);
    ASSERT_TRUE(copied.update(copiedDirection(observed, body)).value().accepted);
    ASSERT_TRUE(unscented.update(direction(methods::unscented(), observed, body)).value().accepted);
    EXPECT_TRUE(linearized.state().mean().isApprox(copied.state().mean(), 1e-12));
    EXPECT_TRUE(linearized.state().covarianceLower().isApprox(copied.state().covarianceLower(), 1e-12));
    EXPECT_NEAR(unscented.state().mean().segment<4>(3).norm(), 1.0, 1e-14);
}

}  // namespace
