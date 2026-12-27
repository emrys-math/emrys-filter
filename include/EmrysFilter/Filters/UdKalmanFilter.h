#pragma once

/** \file
 * UdKalmanFilter (decisions.md [filters-and-recursions], [gaussian-forms]): the KalmanFilter over a
 * UdGaussianParams, spelled space first, whose steps update the factors \f$ U \f$ and \f$ D \f$ of the covariance
 * and never form it (UdSteps.h). Read SqrtInfoFilter.h next.
 */

#include <concepts>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Core/Print.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/UdSteps.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Filters
 * \brief The U-D Kalman filter: a KalmanFilter whose state is a UdGaussianParams, a mean and the factors
 * \f$ U \f$ and \f$ D \f$ of the covariance \f$ U D U^T \f$ (decisions.md [gaussian-forms]).
 *
 * Propagation factorizes \f$ F U D U^T F^T + Q \f$ by the modified weighted Gram-Schmidt algorithm on
 * \f$ [\,F U \;\; C\,] \f$ with the weights of \f$ D \f$ and of the noise's columns \f$ C \f$
 * (\ref Thornton1976 "Thornton (1976)", Section 3.3), with \f$ F \f$ the model's transition or the step's Jacobian,
 * or under a sigma-point method on the weighted deviations of points spread from the form's own axes,
 * \f$ U D^{1/2} \f$ as the factors give it, unless the method names others [sigma-point-axes]. The update folds a
 * measurement in one scalar at a time by the update of \ref Bierman1977 "Bierman (1977)" (as given in
 * \ref Thornton1976 "Thornton (1976)", Section 2.5), after the measurement's noise has been made diagonal by its own
 * factors (\ref Ramos2022 "Ramos et al. (2022)", Appendix III.D), with \f$ H \f$ and \f$ S_0 \f$ the statistical
 * linearization of the measurement by its own method [covariance-update-forms]. Neither step subtracts covariances
 * or takes a square root of the state's factors, and no entry of \f$ D \f$ becomes negative, so the covariance stays
 * positive semidefinite where the covariance form's subtraction can lose that, which is the case of a measurement
 * far more precise than the prior. It is the alternative to SqrtKalmanFilter, which triangularizes arrays by
 * Householder reflections and keeps the covariance positive semidefinite too. Their rounding differs: the
 * square-root update triangularizes an array that holds the prior's root beside the noise's, so its error is
 * relative to the larger of the two, while Bierman's update forms each new entry of \f$ D \f$ as
 * \f$ d_j \alpha_{j-1} / \alpha_j \f$, a product and a quotient of sums of terms that are not negative, whose error
 * is relative to the entry. An entry of \f$ U \f$ is a difference, which cancels for some orders of the coordinates.
 * updates::Carlson gives the square-root filter an update of the same kind. On the example of
 * \ref Thornton1976 "Thornton (1976)", Section 2.6, two precise measurements of a state known poorly, in \c float,
 * this filter's covariance agrees with the one computed in \c double to rounding, and the square-root filter's keeps
 * about half the digits; with the two coordinates exchanged both keep about half
 * (tests/Filters/sqrt_filter_carlson_rounding.cpp measures both orders). Neither form is the more accurate on every
 * such measurement: in \c float, on the ranging benchmark's first update, from a prior of metres to far more precise
 * ranges, this filter's mean strays further from the \c double filter's than the square-root filter's does, and over
 * the updates after it neither form stays the more accurate (\c emrys_filter_kfcore_benchmark).
 *
 * propagate() returns a \c std::expected, empty only when an Unscented with a negative center weight leaves the
 * propagated covariance indefinite; update() returns one too, empty when a scalar's innovation has no variance
 * [innovation-cholesky] or the measurement's noise has no factorization (see internal::foldIntoUd()). Measurement
 * noise has one component and the policy is Collapse, Select, or a Gate over them; there is no propagateJoint().
 *
 * It is the KalmanFilter it names with nothing added, as a derived class rather than an alias so that its arguments
 * deduce on every compiler [filters-and-recursions]: <tt>UdKalmanFilter filter{model, *toUd(initial)}</tt>.
 *
 * \tparam Space_   the state space (see \ref Spaces)
 * \tparam Model_   the process model, a ProcessModel or a FixedStepModel
 * \tparam Method_  the propagation method; a FixedStepModel's own
 * \tparam Scalar_  scalar type, \c double by default
 * \tparam Upkeep_  the upkeep maintain() runs on the state (see \ref Upkeep), upkeep::None unless given
 *                  one; RepairCovariance does not apply to this form
 *
 * \sa KalmanFilter, UdGaussianParams, SqrtKalmanFilter
 */
template <
    Space Space_,
    typename Model_,
    typename Method_ = DefaultMethodFor<Model_>,
    RealScalar Scalar_ = double,
    typename Upkeep_ = upkeep::None>
class UdKalmanFilter
    : public KalmanFilter<
          UdGaussian<Space_, Scalar_>,
          Model_,
          Method_,
          KalmanRecursion<UdGaussian<Space_, Scalar_>, Model_, Method_>,
          Upkeep_>
{
public:

    using Base = KalmanFilter<
        UdGaussian<Space_, Scalar_>,
        Model_,
        Method_,
        KalmanRecursion<UdGaussian<Space_, Scalar_>, Model_, Method_>,
        Upkeep_>;  ///< the filter this is

    /** A filter with process model \a model, initial state \a state, and propagation method \a method;
     * a fixed-step model carries its own, so there is none to give. Declared rather than inherited
     * so that only the deduction guide below deduces the filter's arguments.
     */
    UdKalmanFilter(
        Model_ model,
        UdGaussianParams<Space_, Scalar_> state,
        MethodFor<Model_, Method_> method = {},
        std::type_identity_t<Upkeep_> upkeep = {}
    )
        : Base{std::in_place, std::move(model), std::move(state), std::move(method), std::move(upkeep)}
    {}

    /** A filter with process model \a model, initial state \a state, the default propagation method,
     * and upkeep \a upkeep, which maintain() runs.
     */
    UdKalmanFilter(Model_ model, UdGaussianParams<Space_, Scalar_> state, std::type_identity_t<Upkeep_> upkeep)
        requires(!std::same_as<Upkeep_, Emrys::upkeep::None>)
        : Base{std::in_place, std::move(model), std::move(state), MethodFor<Model_, Method_>{}, std::move(upkeep)}
    {}
};

/// \cond DEDUCTION_GUIDES
// One guide with a defaulted method, its parameters in the class's order.
template <typename Space, typename Model, typename Method = DefaultMethodFor<Model>, typename Scalar>
    requires(!internal::UpkeepArgument<Method>)
UdKalmanFilter(Model, UdGaussianParams<Space, Scalar>, Method = {}) -> UdKalmanFilter<
    Space,
    internal::BoundStep<Model, Space, Scalar, internal::stepCachesFor<UdGaussianParams<Space, Scalar>>()>,
    Method,
    Scalar>;

template <typename Space, typename Model, typename Scalar, typename U>
    requires internal::UpkeepArgument<U>
UdKalmanFilter(Model, UdGaussianParams<Space, Scalar>, U) -> UdKalmanFilter<
    Space,
    internal::BoundStep<Model, Space, Scalar, internal::stepCachesFor<UdGaussianParams<Space, Scalar>>()>,
    DefaultMethodFor<Model>,
    Scalar,
    U>;

template <typename Space, typename Model, typename Method, typename Scalar, typename U>
UdKalmanFilter(Model, UdGaussianParams<Space, Scalar>, Method, U) -> UdKalmanFilter<
    Space,
    internal::BoundStep<Model, Space, Scalar, internal::stepCachesFor<UdGaussianParams<Space, Scalar>>()>,
    Method,
    Scalar,
    U>;
/// \endcond

}  // namespace Emrys

#ifndef EMRYS_FILTER_NO_IO

namespace Emrys
{

namespace internal
{

/** Describes \a filter: its name, and its state nested under it. */
template <typename Space_, typename Model_, typename Method_, typename Scalar_, typename Upkeep_>
void
describe(std::ostream & stream, UdKalmanFilter<Space_, Model_, Method_, Scalar_, Upkeep_> const & filter, Indent indent)
{
    describeFilter(stream, "U-D Kalman filter", filter.state(), indent);
}

}  // namespace internal

}  // namespace Emrys

#endif  // EMRYS_FILTER_NO_IO
