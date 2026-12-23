#pragma once

/** \file
 * The charts in which a UnitQuaternion steps and spreads its differences (decisions.md [rotation-charts]):
 * charts::RotationVector, the default, the higher-order Cayley transforms charts::Cayley, the generalized Rodrigues
 * parameters charts::GeneralizedRodrigues, and the RotationChart concept that a chart written from scratch satisfies.
 * UnitQuaternion.h builds the rotation, the chart of a rotation, and their Jacobians from a chart. Read
 * UnitQuaternion.h next.
 */

#include <concepts>
#include <type_traits>

#include <Eigen/Core>

#include <EmrysFilter/Core/Math.h>

namespace Emrys
{

/** \ingroup Spaces
 * \brief The charts of a rotation's differences, a template argument of UnitQuaternion (decisions.md
 * [rotation-charts]): RotationVector, the default, and the families Cayley and GeneralizedRodrigues.
 *
 * Each is a vectorial parameterization of rotation in the sense of
 * \ref Bauchau2003 "Bauchau and Trainelli (2003)": the chart's vector of a rotation by \f$ \theta \f$ about the unit
 * axis \f$ a \f$ is \f$ \phi(\theta) \, a \f$, for a generating function \f$ \phi \f$ that is odd and has
 * \f$ \phi'(0) = 1 \f$ (\ref Barfoot2021 "Barfoot, Forbes, and D'Eleuterio (2021)", eq. 16). A space steps by its
 * chart, \f$ q \boxplus \delta = q \otimes R(\delta) \f$ in the local frame, with \f$ R(\delta) \f$ the rotation
 * whose chart's vector is \f$ \delta \f$, so <tt>minus()</tt> undoes <tt>plus()</tt> exactly in every chart and every
 * chart agrees with the rotation vector to first order. An extended filter's estimate depends on the chart only at
 * second order; an unscented filter's depends on it at its sigma points, and two unscented filters that differ only
 * in their chart give different estimates with neither wrong. The group's exp(), log(), compose(), inverse(), and
 * adjoint() do not depend on the chart, nor do the carries between the frames, which turn a chart's vector as they
 * turn a rotation vector.
 *
 * A chart written from scratch is a type with four static functions of a scalar \a T, each in any scalar the library
 * evaluates in, Eigen's \c AutoDiffScalar included: <tt>generating(angle)</tt>, \f$ \phi(\theta) \f$, and its first
 * and second derivatives <tt>generatingDerivative(angle)</tt> and <tt>generatingSecondDerivative(angle)</tt>, for
 * \f$ 0 \le \theta \le \pi \f$; and <tt>angle(norm)</tt>, \f$ \theta \f$ of the vector's norm, its inverse
 * (RotationChart). The rotation, the chart's vector of a rotation, and their Jacobians follow from these four
 * (UnitQuaternion), and a built-in chart gives the same in closed form.
 */
namespace charts
{

/** \ingroup Spaces
 * The rotation vector, \f$ \phi(\theta) = \theta \f$: the group's own exponential coordinates,
 * \f$ q \boxplus \delta = q \otimes \mathrm{Exp}(\delta) \f$, and the default. It is the limit of Cayley as its order
 * grows.
 */
struct RotationVector
{
    /** \returns \f$ \phi(\theta) = \theta \f$ */
    template <typename T>
    [[nodiscard]] static T
    generating(T const & angle)
    {
        return angle;
    }

    /** \returns 1 */
    template <typename T>
    [[nodiscard]] static T
    generatingDerivative(T const &)
    {
        return T(1);
    }

    /** \returns 0 */
    template <typename T>
    [[nodiscard]] static T
    generatingSecondDerivative(T const &)
    {
        return T(0);
    }

    /** \returns \a norm, the angle of a rotation vector of that norm */
    template <typename T>
    [[nodiscard]] static T
    angle(T const & norm)
    {
        return norm;
    }
};

/** \ingroup Spaces
 * The higher-order Cayley transform of the order \a Order,
 * \f$ \phi(\theta) = 2m \tan(\theta / 2m) \f$ with \f$ m \f$ the order
 * (\ref Barfoot2021 "Barfoot, Forbes, and D'Eleuterio (2021)", eq. 44, after
 * \ref Bauchau2003 "Bauchau and Trainelli (2003)"). Cayley<1> is the Cayley transform, whose vector is the Gibbs
 * vector, twice the Rodrigues parameters, \f$ 2 q_v / w \f$, and which a half turn takes to infinity; Cayley<2> gives
 * the modified Rodrigues parameters scaled to agree with the rotation vector to first order, \f$ 4 q_v / (1 + w) \f$,
 * whose singularity a quaternion with \f$ w \ge 0 \f$, which a UnitQuaternion keeps, never reaches. UnitQuaternion
 * gives both in closed form.
 */
template <int Order>
struct Cayley
{
    static_assert(Order >= 1, "a Cayley transform's order is a positive integer: Cayley<1> is the Gibbs vector");

    static constexpr int order = Order;  ///< \f$ m \f$

    /** \returns \f$ \phi(\theta) = 2m \tan(\theta / 2m) \f$ */
    template <typename T>
    [[nodiscard]] static T
    generating(T const & angle)
    {
        T const half = T(angle / T(2 * Order));
        return T(T(2 * Order) * Eigen::numext::sin(half) / Eigen::numext::cos(half));
    }

    /** \returns \f$ \phi'(\theta) = 1 + \tan^2(\theta / 2m) \f$ */
    template <typename T>
    [[nodiscard]] static T
    generatingDerivative(T const & angle)
    {
        T const half = T(angle / T(2 * Order));
        T const tangent = T(Eigen::numext::sin(half) / Eigen::numext::cos(half));
        return T(T(1) + tangent * tangent);
    }

    /** \returns \f$ \phi''(\theta) = \tan(\theta / 2m) (1 + \tan^2(\theta / 2m)) / m \f$ */
    template <typename T>
    [[nodiscard]] static T
    generatingSecondDerivative(T const & angle)
    {
        T const half = T(angle / T(2 * Order));
        T const tangent = T(Eigen::numext::sin(half) / Eigen::numext::cos(half));
        return T(tangent * (T(1) + tangent * tangent) / T(Order));
    }

    /** \returns \f$ \theta = 2m \operatorname{atan}(\phi / 2m) \f$ */
    template <typename T>
    [[nodiscard]] static T
    angle(T const & norm)
    {
        return T(T(2 * Order) * atan2Of<T>(norm, T(2 * Order)));
    }
};

}  // namespace charts

namespace internal
{

/** The generalized Rodrigues parameters of \a A other than 0 and 1, which are Cayley<1> and Cayley<2>: see
 * charts::GeneralizedRodrigues.
 */
template <double A>
struct GeneralizedRodriguesChart
{
    static_assert(A >= 0, "the generalized Rodrigues parameters' a is at least 0: a = 0 is the Gibbs vector");

    static constexpr double a = A;  ///< \f$ a \f$

    /** \returns \f$ \phi(\theta) = f \sin(\theta / 2) / (a + \cos(\theta / 2)) \f$, \f$ f = 2(a + 1) \f$ */
    template <typename T>
    [[nodiscard]] static T
    generating(T const & angle)
    {
        T const half = T(angle / T(2));
        return T(T(2 * (A + 1)) * Eigen::numext::sin(half) / T(T(A) + Eigen::numext::cos(half)));
    }

    /** \returns \f$ \phi'(\theta) = (f / 2)(1 + a \cos(\theta / 2)) / (a + \cos(\theta / 2))^2 \f$ */
    template <typename T>
    [[nodiscard]] static T
    generatingDerivative(T const & angle)
    {
        T const c = T(Eigen::numext::cos(T(angle / T(2))));
        T const denominator = T(T(A) + c);
        return T(T(A + 1) * T(T(1) + T(A) * c) / T(denominator * denominator));
    }

    /** \returns \f$ \phi''(\theta) = (f / 4) \sin(\theta / 2)(2 + a \cos(\theta / 2) - a^2) / (a + \cos(\theta /
     * 2))^3 \f$
     */
    template <typename T>
    [[nodiscard]] static T
    generatingSecondDerivative(T const & angle)
    {
        T const half = T(angle / T(2));
        T const c = T(Eigen::numext::cos(half));
        T const denominator = T(T(A) + c);
        return T(
            T((A + 1) / 2) * Eigen::numext::sin(half) * T(T(2 - A * A) + T(A) * c)
            / T(denominator * denominator * denominator)
        );
    }

    /** \returns \f$ \theta = 2 \operatorname{atan2}(s, c) \f$ with \f$ c = (-a \phi^2 + f \sqrt{f^2 + (1 - a^2)
     * \phi^2}) / (f^2 + \phi^2) \f$ and \f$ s = \phi (a + c) / f \f$, the half angle's cosine and sine
     * (\ref Crassidis2003 "Crassidis and Markley (2003)")
     */
    template <typename T>
    [[nodiscard]] static T
    angle(T const & norm)
    {
        T const f = T(2 * (A + 1));
        T const norm2 = T(norm * norm);
        T const c = T(T(T(-A) * norm2 + f * Eigen::numext::sqrt(T(f * f + T(1 - A * A) * norm2))) / T(f * f + norm2));
        T const s = T(norm * T(T(A) + c) / f);
        return T(T(2) * atan2Of<T>(s, c));
    }
};

}  // namespace internal

namespace charts
{

/** \ingroup Spaces
 * The generalized Rodrigues parameters of \a A,
 * \f$ \phi(\theta) = f \sin(\theta / 2) / (a + \cos(\theta / 2)) \f$ with \f$ f = 2(a + 1) \f$, which agree with the
 * rotation vector to first order (\ref Crassidis2003 "Crassidis and Markley (2003)"), for \f$ a \ge 0 \f$. With
 * \f$ a = 0 \f$ and \f$ a = 1 \f$ they are Cayley<1> and Cayley<2>, and the alias names those types, so that two spaces
 * with the same chart are one space.
 */
template <double A>
using GeneralizedRodrigues = std::
    conditional_t<A == 0.0, Cayley<1>, std::conditional_t<A == 1.0, Cayley<2>, internal::GeneralizedRodriguesChart<A>>>;

}  // namespace charts

/** \ingroup Spaces
 * A chart of a rotation's differences: a type with the static functions <tt>generating(angle)</tt>,
 * <tt>generatingDerivative(angle)</tt>, <tt>generatingSecondDerivative(angle)</tt>, and <tt>angle(norm)</tt> of
 * Emrys::charts, each of any scalar.
 */
template <typename C>
concept RotationChart = requires(double t) {
    { C::generating(t) } -> std::convertible_to<double>;
    { C::generatingDerivative(t) } -> std::convertible_to<double>;
    { C::generatingSecondDerivative(t) } -> std::convertible_to<double>;
    { C::angle(t) } -> std::convertible_to<double>;
};

}  // namespace Emrys
