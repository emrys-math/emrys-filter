#pragma once

/** \file
 * Checks of a Lie group's members against each other (docs/guide/groups.md; a prototype), for the author of a group
 * written from scratch to run in a test: one function per relation, each returning its residual, and checkGroup(),
 * which runs them all and returns a GroupCheck.
 */

/** \defgroup Checks Checks
 *
 * Checks for a test to run on code written against the library, in the namespace Emrys::checks (decisions.md
 * [layered-headers]). The directory is after every layer and no umbrella header includes it, so a program includes a
 * header of it by name. Checks/GroupChecks.h checks a Lie group's members against each other.
 */

#include <algorithm>
#include <cmath>

#include <unsupported/Eigen/AutoDiff>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

namespace internal
{

/** \returns the largest absolute coefficient of \a v, or 0 when it is empty */
template <typename V>
[[nodiscard]] double
largestCoefficient(V const & v)
{
    return v.size() == 0 ? 0.0 : double(v.cwiseAbs().maxCoeff());
}

/** \returns the largest absolute coordinate of minus(x, y) in the group \a space */
template <LieGroup S, typename X, typename Y>
[[nodiscard]] double
groupDistance(S const & space, X const & x, Y const & y)
{
    return largestCoefficient(DifferenceVector<S>{Emrys::minus(space, ValueVector<S>{x}, ValueVector<S>{y})});
}

/** \returns \a a moved by \a d by the group's product in the frame of \a space's differences, block by block:
 * \f$ a \cdot \mathrm{Exp}(d) \f$ in the local frame and \f$ \mathrm{Exp}(d) \cdot a \f$ in the parent frame.
 */
template <typename S>
[[nodiscard]] Eigen::VectorXd
productPlus(S const & space, Eigen::VectorXd const & a, Eigen::VectorXd const & d)
{
    if constexpr (IsBlockwiseGroup<S>)
    {
        Eigen::VectorXd result{a.size()};
        forEachGroupPart(
            space,
            [&](auto const & block, Eigen::Index v, Eigen::Index n, Eigen::Index dv, Eigen::Index dn) {
                result.segment(v, n) = productPlus(block, a.segment(v, n), d.segment(dv, dn));
            }
        );
        return result;
    }
    else
    {
        ValueVector<S> const va = a;
        ValueVector<S> const step = Emrys::exp(space, DifferenceVector<S>{d});
        return isParentFrame<S> ? Eigen::VectorXd{Emrys::compose(space, step, va)}
                                : Eigen::VectorXd{Emrys::compose(space, va, step)};
    }
}

/** \returns the difference from \a b to \a a by the group's product in the frame of \a space's differences, block by
 * block: \f$ \mathrm{Log}(b^{-1} \cdot a) \f$ in the local frame and \f$ \mathrm{Log}(a \cdot b^{-1}) \f$ in the
 * parent frame.
 */
template <typename S>
[[nodiscard]] Eigen::VectorXd
productMinus(S const & space, Eigen::VectorXd const & a, Eigen::VectorXd const & b)
{
    if constexpr (IsBlockwiseGroup<S>)
    {
        Eigen::VectorXd result{differenceDimension(space)};
        forEachGroupPart(
            space,
            [&](auto const & block, Eigen::Index v, Eigen::Index n, Eigen::Index dv, Eigen::Index dn) {
                result.segment(dv, dn) = productMinus(block, a.segment(v, n), b.segment(v, n));
            }
        );
        return result;
    }
    else
    {
        ValueVector<S> const va = a;
        ValueVector<S> const back = Emrys::inverse(space, ValueVector<S>{b});
        return Eigen::VectorXd{Emrys::log(
            space,
            ValueVector<S>{isParentFrame<S> ? Emrys::compose(space, va, back) : Emrys::compose(space, back, va)}
        )};
    }
}

/** \returns the largest absolute difference between \a jacobian and the automatic derivative in \f$ \epsilon \f$ at
 * zero of \f$ \mathrm{Log}(\mathrm{Exp}(d)^{-1} \mathrm{Exp}(d + \epsilon)) \f$, or, when \a left, of
 * \f$ \mathrm{Log}(\mathrm{Exp}(d + \epsilon) \mathrm{Exp}(d)^{-1}) \f$ */
template <LieGroup S, typename D, typename J>
[[nodiscard]] double
jacobianResidual(S const & space, Eigen::MatrixBase<D> const & d, J const & jacobian, bool left)
{
    using Dual = Eigen::AutoDiffScalar<Eigen::VectorXd>;
    DifferenceVector<S> const step = d;
    Eigen::Index const n = differenceDimension(space);
    auto perturbed = internal::uninitialized<DifferenceVector<S, Dual>>();
    perturbed.resize(n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        perturbed(i) = Dual{step(i), Eigen::VectorXd::Unit(n, i)};
    }
    ValueVector<S, Dual> const moved = Emrys::exp(space, perturbed);
    ValueVector<S, Dual> const back = Emrys::inverse(space, Emrys::exp(space, step)).template cast<Dual>();
    DifferenceVector<S, Dual> const error = Emrys::log(
        space,
        ValueVector<S, Dual>{left ? Emrys::compose(space, moved, back) : Emrys::compose(space, back, moved)}
    );
    double result = 0;
    for (Eigen::Index r = 0; r < n; ++r)
    {
        for (Eigen::Index k = 0; k < n; ++k)
        {
            // AutoDiff leaves the derivatives empty for a coordinate that doesn't depend on epsilon.
            double const derivative = error(r).derivatives().size() == n ? error(r).derivatives()(k) : 0.0;
            result = std::max(result, std::abs(double(jacobian(r, k)) - derivative));
        }
    }
    return result;
}

}  // namespace internal

namespace checks
{

/** \ingroup Checks
 * \returns the largest absolute coordinate of minus() between \f$ a \cdot e \f$ and \f$ a \f$ and between
 * \f$ e \cdot a \f$ and \f$ a \f$ in the group \a space
 */
template <LieGroup S, typename A>
[[nodiscard]] double
checkIdentity(S const & space, Eigen::MatrixBase<A> const & a)
{
    ValueVector<S> const va = a;
    ValueVector<S> const e = Emrys::identity(space);
    return std::max(
        internal::groupDistance(space, Emrys::compose(space, va, e), va),
        internal::groupDistance(space, Emrys::compose(space, e, va), va)
    );
}

/** \ingroup Checks
 * \returns the largest absolute coordinate of minus() between \f$ a \cdot a^{-1} \f$ and \f$ e \f$ and between
 * \f$ a^{-1} \cdot a \f$ and \f$ e \f$ in the group \a space
 */
template <LieGroup S, typename A>
[[nodiscard]] double
checkInverse(S const & space, Eigen::MatrixBase<A> const & a)
{
    ValueVector<S> const va = a;
    ValueVector<S> const e = Emrys::identity(space);
    ValueVector<S> const inverted = Emrys::inverse(space, va);
    return std::max(
        internal::groupDistance(space, Emrys::compose(space, va, inverted), e),
        internal::groupDistance(space, Emrys::compose(space, inverted, va), e)
    );
}

/** \ingroup Checks
 * \returns the largest absolute coordinate of minus() between \f$ (a \cdot b) \cdot c \f$ and
 * \f$ a \cdot (b \cdot c) \f$ in the group \a space, with \f$ c = \mathrm{Exp}(d) \f$
 */
template <LieGroup S, typename A, typename B, typename D>
[[nodiscard]] double
checkAssociativity(
    S const & space,
    Eigen::MatrixBase<A> const & a,
    Eigen::MatrixBase<B> const & b,
    Eigen::MatrixBase<D> const & d
)
{
    ValueVector<S> const va = a;
    ValueVector<S> const vb = b;
    ValueVector<S> const c = Emrys::exp(space, DifferenceVector<S>{d});
    return internal::groupDistance(
        space,
        Emrys::compose(space, ValueVector<S>{Emrys::compose(space, va, vb)}, c),
        Emrys::compose(space, va, ValueVector<S>{Emrys::compose(space, vb, c)})
    );
}

/** \ingroup Checks
 * \returns the largest absolute coordinate of \f$ \mathrm{Log}(\mathrm{Exp}(d)) - d \f$ in the group \a space, for
 * \a d inside the range where log() inverts exp()
 */
template <LieGroup S, typename D>
[[nodiscard]] double
checkLogOfExp(S const & space, Eigen::MatrixBase<D> const & d)
{
    DifferenceVector<S> const step = d;
    ValueVector<S> const c = Emrys::exp(space, step);
    return internal::largestCoefficient(DifferenceVector<S>{Emrys::log(space, c) - step});
}

/** \ingroup Checks
 * \returns the largest absolute coordinate of minus() between plus(a, d) and the product of \a a and
 * \f$ \mathrm{Exp}(d) \f$ in the group \a space, on the side of its frame (Emrys::frames), block by block:
 * \f$ a \cdot \mathrm{Exp}(d) \f$ in the local frame and \f$ \mathrm{Exp}(d) \cdot a \f$ in the parent frame. A space
 * that steps by a chart other than the group's exponential, as a UnitQuaternion in charts::Cayley does, differs from
 * it at second order in \a d by design, and so does its minus() from checkMinus()'s logarithm.
 */
template <LieGroup S, typename A, typename D>
[[nodiscard]] double
checkPlus(S const & space, Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<D> const & d)
{
    ValueVector<S> const va = a;
    DifferenceVector<S> const step = d;
    return internal::groupDistance(
        space,
        Emrys::plus(space, va, step),
        ValueVector<S>{internal::productPlus(space, Eigen::VectorXd{va}, Eigen::VectorXd{step})}
    );
}

/** \ingroup Checks
 * \returns the largest absolute coordinate of minus(a, b) less the logarithm of the product of \a a and \f$ b^{-1}
 * \f$ in the group \a space, on the side of its frame (Emrys::frames), block by block:
 * \f$ \mathrm{Log}(b^{-1} \cdot a) \f$ in the local frame and \f$ \mathrm{Log}(a \cdot b^{-1}) \f$ in the parent frame
 */
template <LieGroup S, typename A, typename B>
[[nodiscard]] double
checkMinus(S const & space, Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<B> const & b)
{
    ValueVector<S> const va = a;
    ValueVector<S> const vb = b;
    return internal::largestCoefficient(
        DifferenceVector<S>{
            Emrys::minus(space, va, vb)
            - DifferenceVector<S>{internal::productMinus(space, Eigen::VectorXd{va}, Eigen::VectorXd{vb})}
        }
    );
}

/** \ingroup Checks
 * \returns the largest absolute coordinate of minus() between \f$ a \cdot \mathrm{Exp}(d) \f$ and
 * \f$ \mathrm{Exp}(\mathrm{Ad}_a d) \cdot a \f$ in the group \a space
 */
template <LieGroup S, typename A, typename D>
[[nodiscard]] double
checkAdjoint(S const & space, Eigen::MatrixBase<A> const & a, Eigen::MatrixBase<D> const & d)
{
    ValueVector<S> const va = a;
    DifferenceVector<S> const step = d;
    DifferenceVector<S> const turned = Emrys::adjoint(space, va) * step;
    return internal::groupDistance(
        space,
        Emrys::compose(space, va, ValueVector<S>{Emrys::exp(space, step)}),
        Emrys::compose(space, ValueVector<S>{Emrys::exp(space, turned)}, va)
    );
}

/** \ingroup Checks
 * \returns the largest absolute difference between rightJacobian(d) and the automatic derivative in \f$ \epsilon \f$
 * at zero of \f$ \mathrm{Log}(\mathrm{Exp}(d)^{-1} \mathrm{Exp}(d + \epsilon)) \f$ in the group \a space
 */
template <LieGroup S, typename D>
[[nodiscard]] double
checkRightJacobian(S const & space, Eigen::MatrixBase<D> const & d)
{
    return internal::jacobianResidual(space, d, Emrys::rightJacobian(space, d), false);
}

/** \ingroup Checks
 * \returns the largest absolute difference between leftJacobian(d) and the automatic derivative in \f$ \epsilon \f$
 * at zero of \f$ \mathrm{Log}(\mathrm{Exp}(d + \epsilon) \mathrm{Exp}(d)^{-1}) \f$ in the group \a space
 */
template <LieGroup S, typename D>
[[nodiscard]] double
checkLeftJacobian(S const & space, Eigen::MatrixBase<D> const & d)
{
    return internal::jacobianResidual(space, d, Emrys::leftJacobian(space, d), true);
}

/** \ingroup Checks
 * What checkGroup() found: the residual of each relation between a group's members, as the function of the same name
 * returns it. Each is near rounding error for a consistent group.
 */
struct GroupCheck
{
    double identity = 0;       ///< checkIdentity()
    double inverse = 0;        ///< checkInverse()
    double associativity = 0;  ///< checkAssociativity()
    double logOfExp = 0;       ///< checkLogOfExp()
    double plus = 0;           ///< checkPlus()
    double minus = 0;          ///< checkMinus()
    double adjoint = 0;        ///< checkAdjoint()
    double rightJacobian = 0;  ///< checkRightJacobian()
    double leftJacobian = 0;   ///< checkLeftJacobian()

    /** \returns the largest of the residuals */
    [[nodiscard]] double
    largestResidual() const
    {
        return std::max(
            {identity, inverse, associativity, logOfExp, plus, minus, adjoint, rightJacobian, leftJacobian}
        );
    }
};

/** \ingroup Checks
 * \returns the residual of each check of this header for the group \a space at the values \a a and \a b and the
 * difference \a d. A test of a group written from scratch asserts that largestResidual() is near rounding error at a
 * few values, with \a d well inside the range where log() inverts exp(), and calls a single check to probe one
 * relation at more values.
 */
template <LieGroup S, typename A, typename B, typename D>
[[nodiscard]] GroupCheck
checkGroup(
    S const & space,
    Eigen::MatrixBase<A> const & a,
    Eigen::MatrixBase<B> const & b,
    Eigen::MatrixBase<D> const & d
)
{
    return GroupCheck{
        .identity = checks::checkIdentity(space, a),
        .inverse = checks::checkInverse(space, a),
        .associativity = checks::checkAssociativity(space, a, b, d),
        .logOfExp = checks::checkLogOfExp(space, d),
        .plus = checks::checkPlus(space, a, d),
        .minus = checks::checkMinus(space, a, b),
        .adjoint = checks::checkAdjoint(space, a, d),
        .rightJacobian = checks::checkRightJacobian(space, d),
        .leftJacobian = checks::checkLeftJacobian(space, d),
    };
}

}  // namespace checks

}  // namespace Emrys
