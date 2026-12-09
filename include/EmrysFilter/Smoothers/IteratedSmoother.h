#pragma once

/** \file
 * Iterated smoothing of the Kalman family (decisions.md [smoothing], [linearization-reference]):
 * smoothIterated(), which runs the caller's forward pass again linearized about the smoothed
 * estimates of the last one, and smooths it, until the estimates stop moving. Read
 * GaussianHistory.h first; the design review is docs/guide/smoothing.md.
 */

#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

#include <Eigen/Cholesky>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Math.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Smoothers/GaussianHistory.h>
#include <EmrysFilter/Spaces/Space.h>

namespace Emrys
{

/** \ingroup Smoothers
 * \brief The run-time settings of smoothIterated(), given as
 * <tt>smoothIterated(history, latest, pass, {.tolerance = 1e-6})</tt>: what stops the iteration
 * (decisions.md [policy-factories]).
 *
 * \tparam Scalar  the scalar they are held in, the history's
 */
template <RealScalar Scalar = double>
struct IteratedSmoothingOptions
{
    /** the largest change of a smoothed mean that stops the iteration, in the standard deviations of
     * the smoothed estimate it changed from
     */
    Scalar tolerance = Scalar(1e-6);

    std::size_t maxIterations = 10;  ///< the most forward passes it runs again, at least 1
};

/** \ingroup Smoothers
 * \brief What smoothIterated() returns: the latest state of the last pass, which is its own smoothed
 * estimate, and how the iteration ended.
 *
 * \tparam GaussianType_  the history's %Gaussian
 */
template <typename GaussianType_>
struct IteratedSmoothing
{
    GaussianType_ latest;    ///< the last forward pass's state after its newest step
    std::size_t iterations;  ///< the forward passes run again, at least 1
    bool converged;          ///< whether the last pass moved no smoothed mean by more than the tolerance
};

/** \ingroup Smoothers
 * Smooths \a history by iteration: runs the forward pass \a pass again, linearized about the
 * smoothed estimates of the pass before, and smooths the result, until no smoothed mean moves by
 * more than \a options' tolerance or \a options' maxIterations passes have run.
 *
 * \a history holds a forward pass as a filter recorded it, and \a latest is that filter's state
 * after its newest step; smoothIterated() smooths it first. \a pass, called as
 * <tt>pass(next, about)</tt>, runs the forward pass again from its start into \a next, an empty
 * GaussianHistory like \a history, and returns its latest state, or a \c std::expected of it. In it,
 * <tt>about(k)</tt> is a linearizedAbout() reference to the last smoothed estimate of the state at
 * step \a k, counted from 0 at the first recorded step to size() for \a latest's: it goes first
 * among the inputs of the propagation from step \a k and after each measurement at step \a k's time.
 *
 * \code
 * auto const result = smoothIterated(history, filter.state(), [&](auto & next, auto const & about) {
 *     auto pass = KalmanFilter{model, initial};
 *     static_cast<void>(pass.update(fix(z[0]), about(0)));
 *     for (Eigen::Index k = 1; k < count; ++k)
 *     {
 *         next.push(pass.propagateJoint(dt, about(k - 1)));
 *         static_cast<void>(pass.update(fix(z[k]), about(k)));
 *     }
 *     return pass.state();
 * });
 * \endcode
 *
 * Under the Linearized method each pass linearizes at the smoothed means, which is the iterated
 * extended Kalman smoother, Gauss-Newton on the trajectory's posterior mode
 * (\ref Bell1994 "Bell (1994)"); under a sigma-point method each pass takes the statistical linear
 * regressions over the smoothed %Gaussians (\ref GarciaFernandez2015 "García-Fernández et al. (2015)"),
 * which is the iterated posterior linearization smoother of
 * \ref GarciaFernandez2017 "García-Fernández, Svensson, and Särkkä (2017)". On an affine model one
 * pass gives smooth()'s estimates to rounding. Neither iteration need converge; Gauss-Newton can step
 * past the mode, and the result says whether it stopped by the tolerance. The pass is the caller's,
 * so it may hold any measurements, inputs, and updates the first one did, and the history holds no
 * measurement [smoothing].
 *
 * The iteration keeps a second history like \a history, its nodes from \a history's allocator, and a
 * vector of size() + 1 pointers to the references, from the same allocator.
 *
 * \returns the latest state of the last pass and how the iteration ended, with \a history holding
 *          that pass smoothed; or the first error a pass returned, with \a history holding the pass
 *          before it, smoothed
 *
 * \sa GaussianHistory, linearizedAbout(), \ref Smoothers
 */
template <Space Space_, RealScalar Scalar_, typename Allocator_, typename Pass>
[[nodiscard]] std::expected<IteratedSmoothing<GaussianParams<Space_, Scalar_>>, GaussianError>
smoothIterated(
    GaussianHistory<Space_, Scalar_, Allocator_> & history,
    GaussianParams<Space_, Scalar_> latest,
    Pass && pass,
    IteratedSmoothingOptions<Scalar_> const & options = {}
)
{
    using HistoryType = GaussianHistory<Space_, Scalar_, Allocator_>;
    using GaussianType = GaussianParams<Space_, Scalar_>;
    using Index = Eigen::Index;
    EMRYS_FILTER_ASSERT(options.maxIterations >= 1 && "an iterated smoother runs the forward pass at least once more");
    history.smooth(latest);
    auto next = history.lag() ? HistoryType{Lag{*(history.lag())}, history.get_allocator()}
                              : HistoryType{history.get_allocator()};
    using PointerAllocator = internal::ReBound<Allocator_, GaussianType const *>;
    auto references = std::vector<GaussianType const *, PointerAllocator>(PointerAllocator(history.get_allocator()));
    references.reserve(std::size_t(history.size() + 1));
    for (std::size_t iteration = 1; iteration <= options.maxIterations; ++iteration)
    {
        references.clear();
        for (auto const & step : history)
        {
            references.push_back(&step.smoothed);
        }
        references.push_back(&latest);
        auto const about = [&](Index k) {
            EMRYS_FILTER_ASSERT(
                k >= 0 && k < Index(references.size()) && "a reference is to a recorded step or the latest state"
            );
            return linearizedAbout(*(references[std::size_t(k)]));
        };
        next.clear();
        std::expected<GaussianType, GaussianError> passed = pass(next, about);
        if (!passed)
        {
            return std::unexpected{passed.error()};
        }
        EMRYS_FILTER_ASSERT(next.size() == history.size() && "a pass again records as many steps as the history holds");
        next.smooth(*passed);
        // The largest change of a smoothed mean, in the standard deviations of the estimate before.
        auto const change = [](GaussianType const & from, GaussianType const & to) {
            typename GaussianType::DifferenceVectorType const d = Emrys::minus(from.space(), to.mean(), from.mean());
            typename GaussianType::MatrixType const cov =
                from.covarianceLower().template selfadjointView<Eigen::Lower>();
            auto const ldlt = Eigen::LDLT<typename GaussianType::MatrixType>{cov};
            return Eigen::numext::sqrt(Scalar_(d.dot(ldlt.solve(d))));
        };
        Scalar_ largest = change(latest, *passed);
        auto before = history.begin();
        for (auto const & step : next)
        {
            Scalar_ const moved = change(before->smoothed, step.smoothed);
            largest = moved > largest || isNaN(moved) ? moved : largest;
            ++before;
        }
        using std::swap;
        swap(history, next);
        latest = *std::move(passed);
        if (largest <= options.tolerance)
        {
            return IteratedSmoothing<GaussianType>{std::move(latest), iteration, true};
        }
    }
    return IteratedSmoothing<GaussianType>{std::move(latest), options.maxIterations, false};
}

}  // namespace Emrys
