#pragma once

/** \file
 * The unit quaternion space (decisions.md [unit-quaternion]): UnitQuaternion, an attitude stored in
 * <tt>Eigen::Quaternion</tt>'s own coefficient order with rotation vectors, or the vectors of another chart
 * (RotationCharts.h), in its local or parent frame as its differences, its exponential exp() and logarithm log(), the
 * chart's maps chartRotation() and chartOf(), the closed-form reset Jacobian of [covariance-reset], the
 * members that make it a LieGroup (Group.h) and a rotation that can head a PoseGroup (PoseGroup.h), and map(),
 * which views an attitude block, such as block<Attitude>(space, x) of a state (TagPath.h), as an
 * <tt>Eigen::Quaternion</tt> without copying it.
 *
 * The four coordinates are (x, y, z, w), the order of <tt>Eigen::Quaternion::coeffs()</tt> and of
 * an <tt>Eigen::Map</tt> over one, not the (w, x, y, z) of Eigen's four-scalar constructor
 * <tt>Quaternion(w, x, y, z)</tt>. Build a value with <tt>UnitQuaternion<>::identity()</tt>,
 * <tt>UnitQuaternion<>::coefficientsOf(q)</tt>, or by writing through map(), each also reached through a tag,
 * <tt>Attitude::map(...)</tt>.
 * Reset.h describes the covariance reset this space supplies in closed form. Read Indexing.h next.
 */

#include <concepts>
#include <type_traits>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <EmrysFilter/Core/Forwarding.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/RotationCharts.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Spaces
 * \brief An attitude: a [unit quaternion](https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation)
 * of four coordinates whose differences are three-coordinate rotation vectors in the frame \a Frame_, its local frame
 * by default.
 *
 * Values are stored as (x, y, z, w), the order of <tt>Eigen::Quaternion::coeffs()</tt>, so a
 * state's attitude block is exactly what an <tt>Eigen::Quaternion</tt> stores and map() views it
 * as one; the product is Eigen's, Hamilton's. normalize() scales a value to unit norm with
 * \f$ w > 0 \f$, choosing one of the two quaternions of each rotation, and for a half turn, where
 * \f$ w = 0 \f$, the one whose axis points to positive x, y, then z (hemisphereSign()). Differences are rotation
 * vectors in Linear<3>. In the local frame, frames::Local, the default, they are applied on the right, in the
 * attitude's own frame:
 * \f[ q \boxplus \delta = q \otimes \mathrm{Exp}(\delta), \qquad
 *     q \boxminus p = \mathrm{Log}(p^{-1} \otimes q), \f]
 * the right \f$ \oplus \f$ and \f$ \ominus \f$ of \ref Sola2018 "Solà, Deray, and Atchuthan (2018)"
 * on SO(3), the group's \f$ \boxplus \f$ and \f$ \boxminus \f$ in the sense of
 * \ref Hertzberg2013 "Hertzberg, Wagner, Frese, and Schröder (2013)"; in the parent frame, frames::Parent, on the
 * left, in the frame the attitude is written in, \f$ q \boxplus \zeta = \mathrm{Exp}(\zeta) \otimes q \f$ and
 * \f$ q \boxminus p = \mathrm{Log}(q \otimes p^{-1}) \f$, Solà's left \f$ \oplus \f$ and \f$ \ominus \f$. The
 * logarithm takes the short way round, so a difference has norm at most \f$ \pi \f$. The reset Jacobian is the
 * right Jacobian of SO(3) in closed form (rightJacobian()) in the local frame, and the left one in the parent frame,
 * so a covariance is carried to a moved mean without automatic differentiation (decisions.md [covariance-reset]).
 *
 * Its second parameter, \a Chart_, is the chart of its differences, charts::RotationVector by default (decisions.md
 * [rotation-charts]): under another, such as <tt>UnitQuaternion<frames::Local, charts::Cayley<2>></tt>, the modified
 * Rodrigues parameters, a difference is the chart's vector and \f$ \mathrm{Exp} \f$, \f$ \mathrm{Log} \f$, and the
 * right Jacobian above become chartRotation(), chartOf(), and chartRightJacobian(), while exp(), log(), and the
 * group's other members stay as they are.
 *
 * Name the block with a tag, <tt>struct Attitude : UnitQuaternion<> {};</tt>, and view it in model
 * code with <tt>Attitude::map(block<Attitude>(space, x))</tt>. Use Repeated for several.
 */
template <GroupFrame Frame_ = frames::Local, RotationChart Chart_ = charts::RotationVector>
struct UnitQuaternion
{
    using Frame = Frame_;  ///< the frame of the differences, frames::Local or frames::Parent
    using Chart = Chart_;  ///< the chart of the differences, charts::RotationVector by default (Emrys::charts)

    static constexpr int FixedValueDimension = 4;  ///< four coordinates, (x, y, z, w)
    static constexpr int ValueDimensionStep = 0;   ///< not resizable
    static constexpr int MaxValueDimension = 4;    ///< the value dimension, as for any fixed space

    /** \returns 4, the number of coordinates of a value */
    [[nodiscard]] static constexpr Eigen::Index
    valueDimension()
    {
        return 4;
    }

    /** \returns the difference space: rotation vectors, three plain coordinates */
    [[nodiscard]] Linear<3>
    difference() const
    {
        return {};
    }

    /** Scales each column of \a block, a value (x, y, z, w) per column, to unit norm in the
     * hemisphere of hemisphereSign(), \f$ w > 0 \f$ but for a half turn, writing through the const
     * reference as writable() does.
     */
    template <typename Derived>
    void
    normalize(Eigen::MatrixBase<Derived> const & block) const
    {
        using T = typename Derived::Scalar;
        auto & q = writable(block);
        for (Eigen::Index j = 0; j < q.cols(); ++j)
        {
            T const sign = hemisphereSign(q(0, j), q(1, j), q(2, j), q(3, j));
            q.col(j) *= sign / q.col(j).norm();
        }
    }

    /** \returns 1 or -1, the sign that takes the quaternion (x, y, z, w) to the one of \f$ \pm q \f$
     * whose first nonzero coordinate in the order w, x, y, z is positive: the one with
     * \f$ w > 0 \f$, and for a half turn, where \f$ w = 0 \f$, the one whose axis points to
     * positive x, or failing that y, then z. normalize() and log() both choose by it, so that
     * \f$ q \f$ and \f$ -q \f$ are one value and one rotation vector, the half turn included.
     */
    template <typename T>
    [[nodiscard]] static T
    hemisphereSign(T const & x, T const & y, T const & z, T const & w)
    {
        for (T const * c : {&w, &x, &y, &z})
        {
            if (*c != T(0))
            {
                return *c < T(0) ? T(-1) : T(1);
            }
        }
        return T(1);
    }

    /** Writes \f$ x \boxplus d \f$ through \a out, column by column, normalized: \f$ x \otimes R(d) \f$ in the
     * local frame and \f$ R(d) \otimes x \f$ in the parent frame, with \f$ R(d) \f$ the rotation whose chart's vector
     * is \a d (chartRotation()), \f$ \mathrm{Exp}(d) \f$ in the default chart.
     */
    template <typename X, typename D, typename Out>
    void
    plus(Eigen::MatrixBase<X> const & x, Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        for (Eigen::Index j = 0; j < o.cols(); ++j)
        {
            if constexpr (std::is_same_v<Frame_, frames::Parent>)
            {
                o.col(j) = (chartRotation(d.col(j).template cast<T>()) * quaternionOf<T>(x.col(j))).coeffs();
            }
            else
            {
                o.col(j) = (quaternionOf<T>(x.col(j)) * chartRotation(d.col(j).template cast<T>())).coeffs();
            }
        }
        normalize(o);
    }

    /** Writes \f$ a \boxminus b \f$ through \a out, column by column: the chart's vector (chartOf()) of
     * \f$ b^{-1} \otimes a \f$ in the local frame and of \f$ a \otimes b^{-1} \f$ in the parent frame, its
     * \f$ \mathrm{Log} \f$ in the default chart.
     */
    template <typename A, typename B, typename Out>
    void
    minus(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<B> const & b, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        for (Eigen::Index j = 0; j < o.cols(); ++j)
        {
            if constexpr (std::is_same_v<Frame_, frames::Parent>)
            {
                o.col(j) = chartOf(quaternionOf<T>(a.col(j)) * quaternionOf<T>(b.col(j)).conjugate());
            }
            else
            {
                o.col(j) = chartOf(quaternionOf<T>(b.col(j)).conjugate() * quaternionOf<T>(a.col(j)));
            }
        }
    }

    /** Writes the reset Jacobian at the step \a d through \a out, whatever the value: chartRightJacobian() of \a d
     * in the local frame, and of \f$ -d \f$, the chart's left Jacobian, in the parent frame; the right and left
     * Jacobians of SO(3) in the default chart. See resetJacobian(space, x, d) for what it is and its sources.
     */
    template <typename X, typename D, typename Out>
    void
    resetJacobian(
        Eigen::MatrixBase<X> const &,
        Eigen::MatrixBase<D> const & d,
        Eigen::MatrixBase<Out> const & out
    ) const
    {
        using T = typename Out::Scalar;
        if constexpr (std::is_same_v<Frame_, frames::Parent>)
        {
            writable(out) = chartRightJacobian((-d).template cast<T>().eval());
        }
        else
        {
            writable(out) = chartRightJacobian(d.template cast<T>().eval());
        }
    }

    /** Writes the product \f$ a \otimes b \f$ through \a out, normalized: the group's compose() (Group.h). */
    template <typename A, typename B, typename Out>
    void
    compose(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<B> const & b, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        o = (quaternionOf<T>(a) * quaternionOf<T>(b)).coeffs();
        normalize(o);
    }

    /** Writes the inverse of \a a, its conjugate, through \a out. */
    template <typename A, typename Out>
    void
    inverse(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        writable(out) = quaternionOf<T>(a).conjugate().coeffs();
    }

    /** Writes the identity rotation, (0, 0, 0, 1), through \a out. */
    template <typename Out>
    void
    identity(Eigen::MatrixBase<Out> const & out) const
    {
        writable(out) = identity<typename Out::Scalar>();
    }

    /** Writes the coordinates of \f$ \mathrm{Exp}(d) \f$ through \a out: exp(d) as the group's member. */
    template <typename D, typename Out>
    void
    exp(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        writable(out) = exp(d.template cast<T>()).coeffs();
    }

    /** Writes the rotation vector \f$ \mathrm{Log}(a) \f$ through \a out: log(q) as the group's member. */
    template <typename A, typename Out>
    void
    log(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        writable(out) = log(quaternionOf<T>(a));
    }

    /** Writes the adjoint of \a a through \a out: its rotation matrix, which takes a rotation vector on the right
     * side to the same rotation on the left.
     */
    template <typename A, typename Out>
    void
    adjoint(Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<Out> const & out) const
    {
        rotationMatrix(a, out);
    }

    /** Writes rightJacobian() of \a d through \a out: the group's member. */
    template <typename D, typename Out>
    void
    rightJacobian(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        writable(out) = rightJacobian(d.template cast<T>());
    }

    /// the size of the vectors this rotation turns, for a rotation that heads a PoseGroup
    static constexpr int ActionDimension = 3;

    /** Writes the rotation matrix of \a q through \a out, 3 by 3: what a rotation that heads a PoseGroup turns
     * its vectors by.
     */
    template <typename Q, typename Out>
    void
    rotationMatrix(Eigen::MatrixBase<Q> const & q, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        writable(out) = quaternionOf<T>(q).toRotationMatrix();
    }

    /** Writes \f$ V(d) = \int_0^1 R(\mathrm{Exp}(s d)) \, ds \f$ through \a out, 3 by 3: the left Jacobian of SO(3),
     * \f$ J_r(-d) \f$, by which a PoseGroup's exp() turns a vector's step.
     */
    template <typename D, typename Out>
    void
    integratedRotation(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        Eigen::Matrix<T, 3, 1> const reversed = -d.template cast<T>();
        writable(out) = rightJacobian(reversed);
    }

    /** Writes through \a out, 3 by 3, the derivative of \f$ R(\mathrm{Exp}(\phi)) v \f$ in \f$ \phi \f$ at zero,
     * \f$ -[v]_\times \f$: how a small rotation moves the vector \a v.
     */
    template <typename V, typename Out>
    void
    actionJacobian(Eigen::MatrixBase<V> const & v, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        auto & o = writable(out);
        o << T(0), T(v(2)), -T(v(1)), -T(v(2)), T(0), T(v(0)), T(v(1)), -T(v(0)), T(0);
    }

    /** Writes through \a out, 3 by 3, the block of the right Jacobian of \f$ SE(3) \f$ at the step \f$ (d, v) \f$
     * below the rotation's columns and in the vector's rows, \f$ \int_0^1 -[s \, V(-s d) \, v]_\times \,
     * R(\mathrm{Exp}(-s d)) \, ds \f$, which is \f$ Q(-v, -d) \f$ of \ref Barfoot2017 "Barfoot (2017)", in closed
     * form, and below a small angle the series of its coefficients to \f$ \theta^4 \f$. A PoseGroup headed by
     * this rotation takes its right Jacobian in closed form from it.
     */
    template <typename D, typename V, typename Out>
    void
    actionRightJacobian(
        Eigen::MatrixBase<D> const & d,
        Eigen::MatrixBase<V> const & v,
        Eigen::MatrixBase<Out> const & out
    ) const
    {
        using T = typename Out::Scalar;
        using Matrix = Eigen::Matrix<T, 3, 3>;
        auto const hat = [](Eigen::Matrix<T, 3, 1> const & w) {
            Matrix m;
            m << T(0), -w(2), w(1), w(2), T(0), -w(0), -w(1), w(0), T(0);
            return m;
        };
        Eigen::Matrix<T, 3, 1> const phi = -d.template cast<T>();
        Eigen::Matrix<T, 3, 1> const rho = -v.template cast<T>();
        Matrix const p = hat(phi);
        Matrix const r = hat(rho);
        T const angle2 = phi.squaredNorm();
        T second;
        T third;
        T fourth;
        if (angle2 < T(1e-2))
        {
            second = T(1) / T(6) - angle2 / T(120) + angle2 * angle2 / T(5040);
            third = T(1) / T(24) - angle2 / T(720) + angle2 * angle2 / T(40320);
            fourth = T(1) / T(120) - angle2 / T(2520) + angle2 * angle2 / T(120960);
        }
        else
        {
            T const angle = Eigen::numext::sqrt(angle2);
            T const sine = Eigen::numext::sin(angle);
            T const cosine = Eigen::numext::cos(angle);
            second = (angle - sine) / (angle2 * angle);
            third = (angle2 + T(2) * cosine - T(2)) / (T(2) * angle2 * angle2);
            fourth = (T(2) * angle - T(3) * sine + angle * cosine) / (T(2) * angle2 * angle2 * angle);
        }
        Matrix const pr = p * r;
        Matrix const rp = r * p;
        Matrix const prp = pr * p;
        writable(out) = T(0.5) * r + second * (pr + rp + prp) + third * (p * pr + rp * p - T(3) * prp)
                      + fourth * (prp * p + p * prp);
    }

    /** \returns the unit quaternion of the rotation vector \a d, the exponential map of SO(3):
     * \f$ \mathrm{Exp}(\delta) = (\hat\delta \sin\tfrac\theta2, \cos\tfrac\theta2) \f$ with
     * \f$ \theta = |\delta| \f$, and its series below a small angle, where it stays
     * differentiable. A process model that integrates a body rate \f$ \omega \f$ over \f$ \Delta t \f$
     * writes <tt>auto q = map(block<Attitude>(outSpace, y)); q = q * exp(omega * dt);</tt>.
     */
    template <typename Derived>
    [[nodiscard]] static Eigen::Quaternion<typename Derived::Scalar>
    exp(Eigen::MatrixBase<Derived> const & d)
    {
        using T = typename Derived::Scalar;
        T const angle2 = d.squaredNorm();
        if (angle2 < T(1e-12))
        {
            T const scale = T(0.5) - angle2 / T(48);
            return Eigen::Quaternion<T>{T(1) - angle2 / T(8), d(0) * scale, d(1) * scale, d(2) * scale};
        }
        T const angle = Eigen::numext::sqrt(angle2);
        T const scale = T(Eigen::numext::sin(T(angle / T(2))) / angle);
        return Eigen::Quaternion<T>{Eigen::numext::cos(T(angle / T(2))), d(0) * scale, d(1) * scale, d(2) * scale};
    }

    /** \returns the rotation vector of the unit quaternion \a q, the logarithm map of SO(3), the
     * short way round: \a q and \f$ -q \f$ give the same vector, of norm at most \f$ \pi \f$, a
     * half turn's about the axis hemisphereSign() chooses. Below a small angle it is the series
     * \f$ (2 / w)(1 - s^2 / 3w^2) v \f$ of \f$ 2 \operatorname{atan}(s / w) v / s \f$, with
     * \f$ s = |v| \f$, which keeps its derivative at the identity.
     */
    template <typename Derived>
    [[nodiscard]] static Eigen::Matrix<typename Derived::Scalar, 3, 1>
    log(Eigen::QuaternionBase<Derived> const & q)
    {
        using T = typename Derived::Scalar;
        T const sign = hemisphereSign(q.x(), q.y(), q.z(), q.w());
        T const w = sign * q.w();
        Eigen::Matrix<T, 3, 1> const v = sign * q.vec();
        T const s2 = v.squaredNorm();
        if (s2 < T(1e-12))
        {
            // The cubic term of the arctangent, without which the error is s^2 / 3, 3e-13 at the
            // threshold.
            return v * T(T(2) / w * T(T(1) - s2 / T(T(3) * w * w)));
        }
        T const s = Eigen::numext::sqrt(s2);
        T const angle = T(2) * Eigen::numext::atan2(s, w);
        return v * T(angle / s);
    }

    /** \returns the right Jacobian of SO(3) at the rotation vector \a d,
     * \f[ J_r(\delta) = I - \frac{1 - \cos\theta}{\theta^2} [\delta]_\times
     *     + \frac{\theta - \sin\theta}{\theta^3} [\delta]_\times^2, \qquad \theta = |\delta|, \f]
     * from \ref Sola2018 "Solà, Deray, and Atchuthan (2018)", eq. (143), with
     * \f$ 1 - \cos\theta \f$ computed as \f$ 2 \sin^2(\theta / 2) \f$, which does not cancel, and
     * below a small angle the series of both coefficients to \f$ \theta^2 \f$,
     * \f$ \tfrac12 - \tfrac{\theta^2}{24} \f$ and \f$ \tfrac16 - \tfrac{\theta^2}{120} \f$. It takes
     * a change of the step to the change of \f$ q \boxplus \delta \f$ seen from there, so it is
     * both this space's reset Jacobian and the Jacobian of plus() in its step.
     */
    template <typename Derived>
    [[nodiscard]] static Eigen::Matrix<typename Derived::Scalar, 3, 3>
    rightJacobian(Eigen::MatrixBase<Derived> const & d)
    {
        using T = typename Derived::Scalar;
        auto skew = internal::uninitialized<Eigen::Matrix<T, 3, 3>>();
        skew << T(0), -d(2), d(1), d(2), T(0), -d(0), -d(1), d(0), T(0);
        T const angle2 = d.squaredNorm();
        if (angle2 < T(1e-8))
        {
            T const first = T(0.5) - angle2 / T(24);
            T const second = T(1) / T(6) - angle2 / T(120);
            return Eigen::Matrix<T, 3, 3>::Identity() - first * skew + second * (skew * skew);
        }
        T const angle = Eigen::numext::sqrt(angle2);
        T const halfSine = Eigen::numext::sin(T(angle / T(2)));
        return Eigen::Matrix<T, 3, 3>::Identity() - T(T(2) * halfSine * halfSine / angle2) * skew
             + T((angle - Eigen::numext::sin(angle)) / (angle2 * angle)) * (skew * skew);
    }

    /** \returns the rotation whose chart's vector is \a d, \f$ R(\delta) \f$, the step of plus() from the identity:
     * \f$ \mathrm{Exp}(\delta) \f$ in the default chart, \f$ (\delta / 2, 1) / \sqrt{1 + |\delta|^2 / 4} \f$ under
     * charts::Cayley<1>, \f$ (\delta / 2, 1 - n) / (1 + n) \f$ with \f$ n = |\delta|^2 / 16 \f$ under
     * charts::Cayley<2>, and otherwise \f$ \mathrm{Exp} \f$ of the rotation vector
     * \f$ \theta(|\delta|) \, \delta / |\delta| \f$, with \f$ \theta \f$ the chart's angle(),
     * \ref Barfoot2021 "Barfoot, Forbes, and D'Eleuterio (2021)", eq. 19.
     */
    template <typename Derived>
    [[nodiscard]] static Eigen::Quaternion<typename Derived::Scalar>
    chartRotation(Eigen::MatrixBase<Derived> const & d)
    {
        using T = typename Derived::Scalar;
        if constexpr (std::is_same_v<Chart_, charts::RotationVector>)
        {
            return exp(d);
        }
        else if constexpr (std::is_same_v<Chart_, charts::Cayley<1>>)
        {
            T const scale = T(T(1) / Eigen::numext::sqrt(T(T(1) + T(d.squaredNorm() / T(4)))));
            T const half = T(scale / T(2));
            return Eigen::Quaternion<T>{scale, T(d(0) * half), T(d(1) * half), T(d(2) * half)};
        }
        else if constexpr (std::is_same_v<Chart_, charts::Cayley<2>>)
        {
            T const n = T(d.squaredNorm() / T(16));
            T const scale = T(T(1) / T(T(1) + n));
            T const half = T(scale / T(2));
            return Eigen::Quaternion<T>{T(T(T(1) - n) * scale), T(d(0) * half), T(d(1) * half), T(d(2) * half)};
        }
        else
        {
            Eigen::Matrix<T, 3, 1> const turn = rotationVectorOf(d);
            return exp(turn);
        }
    }

    /** \returns the chart's vector of the rotation \a q, the inverse of chartRotation(), taken from the one of
     * \f$ \pm q \f$ that hemisphereSign() chooses: log() in the default chart, \f$ 2 q_v / w \f$ under
     * charts::Cayley<1>, \f$ 4 q_v / (1 + w) \f$ under charts::Cayley<2>, and otherwise
     * \f$ \phi(\theta) \, \psi / \theta \f$ of the rotation vector \f$ \psi = \mathrm{Log}(q) \f$, \f$ \theta = |\psi|
     * \f$ (\ref Barfoot2021 "Barfoot, Forbes, and D'Eleuterio (2021)", eq. 16).
     */
    template <typename Derived>
    [[nodiscard]] static Eigen::Matrix<typename Derived::Scalar, 3, 1>
    chartOf(Eigen::QuaternionBase<Derived> const & q)
    {
        using T = typename Derived::Scalar;
        if constexpr (std::is_same_v<Chart_, charts::RotationVector>)
        {
            return log(q);
        }
        else if constexpr (std::is_same_v<Chart_, charts::Cayley<1>> || std::is_same_v<Chart_, charts::Cayley<2>>)
        {
            T const sign = hemisphereSign(q.x(), q.y(), q.z(), q.w());
            T const w = T(sign * q.w());
            Eigen::Matrix<T, 3, 1> const v = sign * q.vec();
            if constexpr (std::is_same_v<Chart_, charts::Cayley<1>>)
            {
                return v * T(T(2) / w);
            }
            else
            {
                return v * T(T(4) / T(T(1) + w));
            }
        }
        else
        {
            Eigen::Matrix<T, 3, 1> const turn = log(q);
            T const angle2 = turn.squaredNorm();
            if (angle2 < T(1e-16))
            {
                return turn;
            }
            T const angle = Eigen::numext::sqrt(angle2);
            return turn * T(Chart_::generating(angle) / angle);
        }
    }

    /** \returns the chart's right Jacobian at its vector \a d, the derivative of
     * \f$ \mathrm{Log}(R(\delta)^{-1} R(\delta + \epsilon)) \f$ in \f$ \epsilon \f$ at zero: the space's reset Jacobian
     * in the local frame (resetJacobian()), and at \f$ -\delta \f$ the chart's left Jacobian, the \f$ J \f$ of
     * \ref Barfoot2021 "Barfoot, Forbes, and D'Eleuterio (2021)", eq. 22. It is rightJacobian() in the default chart;
     * \f$ (I - [\delta]_\times / 2) / (1 + t^2) \f$ with \f$ t^2 = |\delta|^2 / 4 \f$ under charts::Cayley<1>;
     * \f$ I / u - [\delta]_\times / 2u^2 + [\delta]_\times^2 / 8u^2 \f$ with \f$ u = 1 + |\delta|^2 / 16 \f$ under
     * charts::Cayley<2>; and otherwise \f$ J_r(\psi) \, \partial\psi / \partial\delta \f$, with \f$ \psi \f$ the
     * rotation vector of chartRotation() and \f$ \partial\psi / \partial\delta = s I + (\theta' - s) a a^T \f$,
     * \f$ a = \delta / |\delta| \f$, \f$ s = \theta / |\delta| \f$, and \f$ \theta' = 1 / \phi'(\theta) \f$.
     */
    template <typename Derived>
    [[nodiscard]] static Eigen::Matrix<typename Derived::Scalar, 3, 3>
    chartRightJacobian(Eigen::MatrixBase<Derived> const & d)
    {
        using T = typename Derived::Scalar;
        using Matrix = Eigen::Matrix<T, 3, 3>;
        if constexpr (std::is_same_v<Chart_, charts::RotationVector>)
        {
            return rightJacobian(d);
        }
        else if constexpr (std::is_same_v<Chart_, charts::Cayley<1>>)
        {
            return (Matrix::Identity() - T(0.5) * skewOf<T>(d)) * T(T(1) / T(T(1) + T(d.squaredNorm() / T(4))));
        }
        else if constexpr (std::is_same_v<Chart_, charts::Cayley<2>>)
        {
            T const u = T(T(1) + T(d.squaredNorm() / T(16)));
            T const u2 = T(u * u);
            Matrix const skew = skewOf<T>(d);
            return Matrix::Identity() * T(T(1) / u) - skew * T(T(1) / T(T(2) * u2))
                 + (skew * skew) * T(T(1) / T(T(8) * u2));
        }
        else
        {
            Eigen::Matrix<T, 3, 1> const turn = rotationVectorOf(d);
            return rightJacobian(turn) * chartTangent(d);
        }
    }

    /** \returns through the chart, the block of a PoseGroup's reset Jacobian below its rotation's columns and in the
     * rows of a vector whose step is \a v, at the rotation's step \a d: \f$ R(\delta)^T \, \partial (J(\delta) v) /
     * \partial \delta \f$, with \f$ J \f$ the chart's left Jacobian, by which the pose's step moves its vectors
     * (\ref Barfoot2021 "Barfoot, Forbes, and D'Eleuterio (2021)", eqs. 34 and 39). It is actionRightJacobian() in
     * the default chart; its derivative in closed form under charts::Cayley<1> and charts::Cayley<2>; and otherwise
     * \f$ Q(\psi, w) \, \partial\psi / \partial\delta + J_r(\psi) \, \partial w / \partial \delta \f$, with
     * \f$ Q \f$ actionRightJacobian() and \f$ w = (\partial\psi / \partial\delta) \, v \f$, whose derivative takes
     * the chart's second derivative.
     */
    template <typename D, typename V>
    [[nodiscard]] static Eigen::Matrix<typename D::Scalar, 3, 3>
    chartActionRightJacobian(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<V> const & v)
    {
        using T = typename D::Scalar;
        using Matrix = Eigen::Matrix<T, 3, 3>;
        using Vector = Eigen::Matrix<T, 3, 1>;
        Vector const p = d;
        Vector const rho = v.template cast<T>();
        Matrix out;
        if constexpr (std::is_same_v<Chart_, charts::RotationVector>)
        {
            UnitQuaternion{}.actionRightJacobian(p, rho, out);
        }
        else if constexpr (std::is_same_v<Chart_, charts::Cayley<1>> || std::is_same_v<Chart_, charts::Cayley<2>>)
        {
            Matrix const turn = chartRotation(p).toRotationMatrix();
            Vector const cross = p.cross(rho);
            Matrix derivative;
            if constexpr (std::is_same_v<Chart_, charts::Cayley<1>>)
            {
                // J(p) rho = (rho + p x rho / 2) / u, u = 1 + |p|^2 / 4.
                T const u = T(T(1) + T(p.squaredNorm() / T(4)));
                derivative = skewOf<T>(rho) * T(T(-1) / T(T(2) * u))
                           - (rho + T(0.5) * cross) * p.transpose() * T(T(1) / T(T(2) * u * u));
            }
            else
            {
                // J(p) rho = rho / u + (p x rho) / 2u^2 + p x (p x rho) / 8u^2, u = 1 + |p|^2 / 16.
                T const u = T(T(1) + T(p.squaredNorm() / T(16)));
                T const u2 = T(u * u);
                T const u3 = T(u2 * u);
                Vector const twice = p.cross(cross);
                derivative = rho * p.transpose() * T(T(-1) / T(T(8) * u2)) - skewOf<T>(rho) * T(T(1) / T(T(2) * u2))
                           - cross * p.transpose() * T(T(1) / T(T(8) * u3))
                           + (Matrix::Identity() * T(p.dot(rho)) + p * rho.transpose() - T(2) * rho * p.transpose())
                                 * T(T(1) / T(T(8) * u2))
                           - twice * p.transpose() * T(T(1) / T(T(32) * u3));
            }
            out = turn.transpose() * derivative;
        }
        else
        {
            Vector const turnVector = rotationVectorOf(p);
            Matrix const tangent = chartTangent(p);
            Vector const w = tangent * rho;
            UnitQuaternion{}.actionRightJacobian(turnVector, w, out);
            out = (out * tangent).eval() + rightJacobian(turnVector) * tangentDerivative(p, rho);
        }
        return out;
    }

    /** Writes chartRightJacobian() of \a d through \a out, 3 by 3: the rotation's own block of the reset Jacobian of
     * a PoseGroup it heads.
     */
    template <typename D, typename Out>
    void
    chartRightJacobian(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        writable(out) = chartRightJacobian(d.template cast<T>().eval());
    }

    /** Writes through \a out, 3 by 3, the chart's left Jacobian at \a d, chartRightJacobian() of \f$ -d \f$: the
     * matrix by which a PoseGroup this rotation heads moves its vectors by their steps, \f$ V(d) \f$, the
     * integratedRotation(), in the default chart.
     */
    template <typename D, typename Out>
    void
    chartLeftJacobian(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        writable(out) = chartRightJacobian((-d).template cast<T>().eval());
    }

    /** Writes the rotation matrix of chartRotation() of \a d through \a out, 3 by 3. */
    template <typename D, typename Out>
    void
    chartRotationMatrix(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<Out> const & out) const
    {
        using T = typename Out::Scalar;
        writable(out) = chartRotation(d.template cast<T>().eval()).toRotationMatrix();
    }

    /** Writes chartActionRightJacobian() of \a d and \a v through \a out, 3 by 3. */
    template <typename D, typename V, typename Out>
    void
    chartActionRightJacobian(
        Eigen::MatrixBase<D> const & d,
        Eigen::MatrixBase<V> const & v,
        Eigen::MatrixBase<Out> const & out
    ) const
    {
        using T = typename Out::Scalar;
        writable(out) = chartActionRightJacobian(d.template cast<T>().eval(), v.template cast<T>().eval());
    }

    /** \returns the coordinates of the identity rotation, (0, 0, 0, 1) in this space's
     * (x, y, z, w) order, where <tt>mean << 1, 0, 0, 0</tt> would be a half turn about x.
     */
    template <typename Scalar = double>
    [[nodiscard]] static Eigen::Matrix<Scalar, 4, 1>
    identity()
    {
        return Eigen::Matrix<Scalar, 4, 1>{Scalar(0), Scalar(0), Scalar(0), Scalar(1)};
    }

    /** \returns the coordinates of \a q in this space's order, (x, y, z, w): its
     * <tt>coeffs()</tt>, for writing an <tt>Eigen::Quaternion</tt> into a mean without counting
     * where w goes.
     */
    template <typename Derived>
    [[nodiscard]] static Eigen::Matrix<typename Derived::Scalar, 4, 1>
    coefficientsOf(Eigen::QuaternionBase<Derived> const & q)
    {
        return q.coeffs();
    }

    /** \returns \a block, four coordinates (x, y, z, w) in one column, as an
     * <tt>Eigen::Map</tt> of an <tt>Eigen::Quaternion</tt> over the same memory: writable where
     * \a block is, otherwise a map of a const quaternion. Nothing is copied, so the map must not
     * outlive the storage, and a non-unit quaternion written through it is canonicalized where the
     * library takes values from outside, by normalizeValues(). Copy it with
     * <tt>Eigen::Quaterniond q = map(block);</tt>. The attitude block of a whole state is
     * <tt>Attitude::map(block<Attitude>(space, x))</tt>, and that of vehicle \a k in a
     * Repeated block <tt>UnitQuaternion<>::map(block<Fleet>(space, x, k))</tt> (TagPath.h).
     *
     * \a block must have direct access with unit inner stride, such as a column, a segment, or a
     * whole vector; an unevaluated expression does not compile, and is to be evaluated first. A
     * plain matrix passed as a temporary does not compile either, since the map would dangle; a
     * temporary <tt>Block</tt>, <tt>Map</tt>, or <tt>Ref</tt> views storage that outlives it and is
     * accepted.
     */
    template <typename Block>
    [[nodiscard]] static auto
    map(Block && block)
    {
        using Derived = std::remove_cvref_t<Block>;
        static_assert(MatrixExpression<Block>, "map() takes an Eigen vector of four coordinates");
        static_assert(
            Derived::ColsAtCompileTime == 1
                && (Derived::RowsAtCompileTime == 4 || Derived::RowsAtCompileTime == Eigen::Dynamic),
            "map() takes one column of four coordinates (x, y, z, w)"
        );
        static_assert(
            (Derived::Flags & Eigen::DirectAccessBit) && Derived::InnerStrideAtCompileTime == 1,
            "map() needs coefficients in memory with unit stride; evaluate the expression first"
        );
        static_assert(
            std::is_lvalue_reference_v<Block> || !std::derived_from<Derived, Eigen::PlainObjectBase<Derived>>,
            "map() of a temporary matrix would dangle; store it first"
        );
        EMRYS_FILTER_ASSERT(block.size() == 4 && "a unit quaternion has four coordinates");
        using Scalar = typename Derived::Scalar;
        if constexpr (!std::is_const_v<std::remove_reference_t<Block>> && bool(Derived::Flags & Eigen::LvalueBit))
        {
            return Eigen::Map<Eigen::Quaternion<Scalar>>{block.derived().data()};
        }
        else
        {
            return Eigen::Map<Eigen::Quaternion<Scalar> const>{block.derived().data()};
        }
    }

private:

    /** \returns the skew-symmetric matrix \f$ [d]_\times \f$ of the vector \a d, in \a T. */
    template <typename T, typename Derived>
    [[nodiscard]] static Eigen::Matrix<T, 3, 3>
    skewOf(Eigen::MatrixBase<Derived> const & d)
    {
        Eigen::Matrix<T, 3, 3> m;
        m << T(0), T(-d(2)), T(d(1)), T(d(2)), T(0), T(-d(0)), T(-d(1)), T(d(0)), T(0);
        return m;
    }

    /** \returns the rotation vector of the rotation whose chart's vector is \a d, \f$ \theta(|d|) \, d / |d| \f$ */
    template <typename Derived>
    [[nodiscard]] static Eigen::Matrix<typename Derived::Scalar, 3, 1>
    rotationVectorOf(Eigen::MatrixBase<Derived> const & d)
    {
        using T = typename Derived::Scalar;
        T const norm2 = d.squaredNorm();
        if (norm2 < T(1e-16))
        {
            // theta(phi) / phi = 1 + O(phi^2), below rounding here.
            return d;
        }
        T const norm = Eigen::numext::sqrt(norm2);
        return d * T(Chart_::angle(norm) / norm);
    }

    /** \returns \f$ \partial\psi / \partial\delta = s I + (\theta' - s) a a^T \f$ at the chart's vector \a d, with
     * \f$ \psi \f$ the rotation vector (rotationVectorOf()), \f$ a = d / |d| \f$, \f$ s = \theta / |d| \f$, and
     * \f$ \theta' = 1 / \phi'(\theta) \f$.
     */
    template <typename Derived>
    [[nodiscard]] static Eigen::Matrix<typename Derived::Scalar, 3, 3>
    chartTangent(Eigen::MatrixBase<Derived> const & d)
    {
        using T = typename Derived::Scalar;
        using Matrix = Eigen::Matrix<T, 3, 3>;
        T const norm2 = d.squaredNorm();
        if (norm2 < T(1e-16))
        {
            return Matrix::Identity();
        }
        T const norm = Eigen::numext::sqrt(norm2);
        T const angle = Chart_::angle(norm);
        T const s = T(angle / norm);
        T const slope = T(T(1) / Chart_::generatingDerivative(angle));
        Eigen::Matrix<T, 3, 1> const a = d / norm;
        return Matrix::Identity() * s + (a * a.transpose()) * T(slope - s);
    }

    /** \returns \f$ \partial (M(d) \rho) / \partial d \f$ with \f$ M \f$ chartTangent(): with \f$ c = \theta' - s \f$,
     * \f$ k = c / |d| \f$, the derivative of \f$ s \f$, and \f$ c' = \theta'' - k \f$,
     * \f$ k (\rho a^T + a \rho^T (I - a a^T) + (a^T \rho)(I - a a^T)) + c' (a^T \rho) a a^T \f$, where
     * \f$ \theta'' = -\phi''(\theta) \theta'^3 \f$. Below a norm of \f$ 10^{-4} \f$, where \f$ c \f$ cancels, it takes
     * \f$ k = \theta'' / 3 \f$ and \f$ c' = 2 \theta'' / 3 \f$, the leading terms of both, since the chart is odd.
     */
    template <typename D, typename R>
    [[nodiscard]] static Eigen::Matrix<typename D::Scalar, 3, 3>
    tangentDerivative(Eigen::MatrixBase<D> const & d, Eigen::MatrixBase<R> const & rho)
    {
        using T = typename D::Scalar;
        using Matrix = Eigen::Matrix<T, 3, 3>;
        T const norm2 = d.squaredNorm();
        if (norm2 == T(0))
        {
            return Matrix::Zero();
        }
        T const norm = Eigen::numext::sqrt(norm2);
        T const angle = Chart_::angle(norm);
        T const slope = T(T(1) / Chart_::generatingDerivative(angle));
        T const curvature = T(-Chart_::generatingSecondDerivative(angle) * slope * slope * slope);
        T k;
        T change;
        if (norm < T(1e-4))
        {
            k = T(curvature / T(3));
            change = T(T(2) * curvature / T(3));
        }
        else
        {
            k = T(T(slope - T(angle / norm)) / norm);
            change = T(curvature - k);
        }
        Eigen::Matrix<T, 3, 1> const a = d / norm;
        T const along = a.dot(rho);
        Matrix const across = Matrix::Identity() - a * a.transpose();
        return (rho * a.transpose() + a * (rho.transpose() * across) + across * along) * k
             + (a * a.transpose()) * T(change * along);
    }

    /** \returns the quaternion of the coefficients (x, y, z, w) in \a coefficients, one column whose
     * size may be known only at run time, in the scalar type \a T. Eigen builds a quaternion only
     * from a vector whose size is four at compile time.
     */
    template <typename T, typename Derived>
    [[nodiscard]] static Eigen::Quaternion<T>
    quaternionOf(Eigen::MatrixBase<Derived> const & coefficients)
    {
        Eigen::Matrix<T, 4, 1> const fixed = coefficients.template cast<T>();
        return Eigen::Quaternion<T>{fixed};
    }

public:

    /** Spaces compare equal: a UnitQuaternion has no parameters. */
    friend bool
    operator==(UnitQuaternion const &, UnitQuaternion const &) = default;
};

}  // namespace Emrys
