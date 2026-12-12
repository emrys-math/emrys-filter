#pragma once

/** \file
 * The split of a %Gaussian mixture's components by the nonlinearity of a scalar measurement, the
 * binomial %Gaussian mixture filter's of \ref Raitoharju2015 "Raitoharju, Ali-Löytty, and Piché (2015)"
 * (decisions.md [splitting-hooks]): splitCounts(), its Algorithm 1; chooseSplit(), the directions and
 * counts for one %Gaussian; and upkeep::splitByNonlinearity(), the action that splits each component
 * of a mixture before the measurement's update. Read Hessians.h and Distributions/Splitting.h first.
 */

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>
#include <type_traits>
#include <utility>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>

#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/NumericError.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/Splitting.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Models/Hessians.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/Transform.h>

namespace Emrys
{

/** \ingroup Splits
 * \returns the count of children along each direction whose curvature is the matching entry of
 * \a curvatures, which brings the nonlinearity \f$ \sum_i \lambda_i^2 / m_i^2 \f$ to at most
 * \a nonlinearityLimit with as few children in all as \ref Raitoharju2015 "Raitoharju, Ali-Löytty, and
 * Piché (2015)" find, Algorithm 1, unless that would make more than \a componentLimit, when the counts
 * are proportional to \f$ |\lambda_i| \f$ with their product at most \a componentLimit, which leaves the
 * nonlinearity above the limit (decisions.md [splitting-hooks]).
 *
 * The curvatures are the eigenvalues \f$ \lambda_i \f$ of \f$ L^T H L / \sqrt{R} \f$, for a scalar
 * measurement with Hessian \f$ H \f$ and noise variance \f$ R \f$ and the root \f$ L \f$ of the
 * covariance, so that their sum of squares is the paper's nonlinearity
 * \f$ \operatorname{tr}(PHPH)/R \f$ (eq. 41). Children of variance \f$ 1/m_i \f$ along direction
 * \f$ i \f$, as every UnivariateSplit has, divide its curvature by \f$ m_i \f$. Without the integers,
 * the fewest children give each direction one child or a count proportional to \f$ |\lambda_i| \f$
 * (the paper's Appendix 2); the algorithm takes the directions from the flattest, gives each the count
 * that keeps it within an equal share of the nonlinearity still allowed, and leaves what it does not
 * use to the steeper ones. The paper says only that the curvatures are sorted by absolute value; the
 * order from the flattest is the one in which its second loop, which takes the zero curvatures first,
 * and the shares it passes on make sense. Every share is positive while the limit is, so no count
 * divides by zero.
 *
 * \pre \a nonlinearityLimit is positive and \a componentLimit at least one
 * \returns a count, at least one, per curvature, in their order
 *
 * \sa chooseSplit(), splitAlongRoot()
 */
template <typename Derived>
[[nodiscard]] Eigen::
    Matrix<Eigen::Index, Derived::RowsAtCompileTime, 1, Eigen::ColMajor, Derived::MaxRowsAtCompileTime, 1>
    splitCounts(Eigen::MatrixBase<Derived> const & curvatures, double nonlinearityLimit, Eigen::Index componentLimit)
{
    static_assert(Derived::ColsAtCompileTime == 1, "splitCounts() takes a vector of curvatures");
    using IndexVector =
        Eigen::Matrix<Eigen::Index, Derived::RowsAtCompileTime, 1, Eigen::ColMajor, Derived::MaxRowsAtCompileTime, 1>;
    using std::abs;
    using std::ceil;
    using std::exp;
    using std::floor;
    using std::log;
    using std::sqrt;
    EMRYS_FILTER_ASSERT(nonlinearityLimit > 0 && "the nonlinearity limit is positive");
    EMRYS_FILTER_ASSERT(componentLimit >= 1 && "the component limit is at least one");
    Eigen::Index const n = curvatures.rows();
    auto const curvature = [&](Eigen::Index i) {
        return abs(double(curvatures(i, 0)));
    };
    IndexVector order;
    order.resize(n);
    for (Eigen::Index i = 0; i < n; ++i)
    {
        order(i) = i;
    }
    // Ties keep the order of the directions; std::stable_sort would take a buffer from the heap.
    std::sort(order.data(), order.data() + n, [&](Eigen::Index a, Eigen::Index b) {
        return curvature(a) < curvature(b) || (curvature(a) == curvature(b) && a < b);
    });

    // Algorithm 1, lines 1-8: each direction in turn takes the count that keeps it within an equal
    // share of the nonlinearity still allowed, less a few roundings, so that a curvature rounded
    // up from a whole multiple of the share's root takes no extra child. A count beyond the
    // component limit is held at one more than it, and once the product passes the limit the second
    // part replaces every count, so the first stops there, before a held count overdraws the budget.
    IndexVector counts;
    counts.resize(n);
    double budget = nonlinearityLimit;
    double total = 1;
    double const ceiling = double(componentLimit) + 1;
    double const rounding = 1 - 64 * std::numeric_limits<double>::epsilon();
    for (Eigen::Index t = 0; t < n; ++t)
    {
        Eigen::Index const i = order(t);
        double const lambda = curvature(i);
        double const wanted = std::min(ceil(sqrt(double(n - t) / budget) * lambda * rounding), ceiling);
        double const m = std::max(wanted, 1.0);
        counts(i) = Eigen::Index(m);
        budget -= lambda * lambda / (m * m);
        total = std::min(total * m, ceiling);
        if (total > double(componentLimit))
        {
            break;
        }
    }
    if (total <= double(componentLimit))
    {
        return counts;
    }

    // Lines 9-19: one child along each flat direction, and the rest proportional to the curvature,
    // each count the share of what the counts before it leave, in logarithms so that no product
    // overflows.
    Eigen::Index t = 0;
    for (; t < n && curvature(order(t)) == 0; ++t)
    {
        counts(order(t)) = 1;
    }
    double logBefore = 0;
    for (; t < n; ++t)
    {
        double logRest = 0;
        for (Eigen::Index u = t; u < n; ++u)
        {
            logRest += log(curvature(order(u)));
        }
        Eigen::Index const i = order(t);
        double const logScale = (log(double(componentLimit)) - logBefore - logRest) / double(n - t);
        double const m = std::max(floor(exp(log(curvature(i)) + logScale)), 1.0);
        counts(i) = Eigen::Index(m);
        logBefore += log(m);
    }
    return counts;
}

/** \ingroup Splits
 * \brief The split chooseSplit() chooses for a %Gaussian: the root to split along, the count of
 * children along each of its columns, and the nonlinearity it measured.
 *
 * \tparam Space_   the %Gaussian's space
 * \tparam Scalar_  the scalar type
 */
template <Space Space_, RealScalar Scalar_>
struct SplitChoice
{
    using MatrixType = typename Moments<Space_, Scalar_>::MatrixType;  ///< a matrix over differences

    MatrixType root;             ///< \f$ L V \f$, a root of the covariance along the eigenvectors
    SplitCounts<Space_> counts;  ///< the children along each column of the root, all one for no split
    Scalar_ nonlinearity{};      ///< \f$ \operatorname{tr}(PHPH)/R \f$ before the split

    /** \returns the number of children, the product of the counts, one for no split */
    [[nodiscard]] Eigen::Index
    size() const
    {
        return counts.prod();
    }
};

/** \ingroup Splits
 * \brief The source of the Hessians a split by nonlinearity reads that hessians() takes without one,
 * made by hessiansAtMean().
 */
struct HessiansAtMean
{};

/** \ingroup Splits
 * \returns the source of the Hessians a split by nonlinearity reads that hessians() takes without one:
 * the Hessians the model's function writes, given writesHessians(), or automatic differentiation forward
 * over forward, at the mean, as the paper's eq. 43 has them
 */
[[nodiscard]] constexpr HessiansAtMean
hessiansAtMean()
{
    return {};
}

namespace internal
{

/** \returns the covariance of the additive noise of the measurement model \a model, placed on its
 * output for the input \a input
 */
template <typename Model, typename Input>
[[nodiscard]] auto
noiseCovarianceOf(Model const & model, Input const & input)
{
    using G = ModelTransform<Model, Input>;
    auto const g = G{model, input};
    auto const placed = placeNoise(g.out(), model.template namedArgument<NamedArgumentKind::additiveNoise>());
    auto const & noise = placed.distribution();
    using Noise = std::remove_cvref_t<decltype(noise)>;
    static_assert(
        !isGaussianMixture<Noise>,
        "a split by nonlinearity divides by the measurement's noise variance, so the noise is one Gaussian"
    );
    if constexpr (!isGaussianMixture<Noise>)
    {
        using Matrix = typename Noise::MatrixType;
        return Matrix{symmetricFromLower<Matrix>(noise.covarianceLower())};
    }
    else
    {
        // Only where the static_assert above has failed, so that it fails alone.
        return Eigen::Matrix<double, 1, 1>{1.0};
    }
}

/** \returns hessians() of \a model at \a gaussian from \a source: the source of differences given, or,
 * given HessiansAtMean, the Hessians the model writes, else automatic differentiation
 */
template <typename Source, typename Model, typename Gaussian>
[[nodiscard]] auto
hessiansFrom(Source const & source, Model const & model, Gaussian const & gaussian)
{
    if constexpr (isDifferenceSource<Source>)
    {
        return Emrys::hessians(source, model, gaussian);
    }
    else
    {
        static_cast<void>(source);
        return Emrys::hessians(model, gaussian);
    }
}

/** Whether \a Source is a source of the Hessians a split by nonlinearity takes: hessiansAtMean(),
 * finiteDifferences(), or sigmaPointDifferences().
 */
template <typename Source>
inline constexpr bool isHessianSource = isDifferenceSource<Source> || std::is_same_v<Source, HessiansAtMean>;

/** The checks a split by nonlinearity makes of its model \a Model and its source of Hessians \a Source, at
 * compile time. \returns whether they pass, after a message for each that fails.
 */
template <typename Model, typename Source>
consteval bool
checkSplit()
{
    static_assert(
        MeasurementModel<Model>,
        "a split by nonlinearity takes the measurement model whose update follows it"
    );
    static_assert(
        isHessianSource<Source>,
        "a split by nonlinearity reads the Hessians from sigmaPointDifferences(), hessiansAtMean(), or "
        "finiteDifferences()"
    );
    if constexpr (MeasurementModel<Model>)
    {
        static_assert(
            Model::template has<NamedArgumentKind::additiveNoise>,
            "a split by nonlinearity divides by the measurement's noise variance, so the model declares "
            "additiveNoise() of one Gaussian"
        );
        return Model::template has<NamedArgumentKind::additiveNoise> && isHessianSource<Source>;
    }
    else
    {
        return false;
    }
}

/** The check of a univariate split \a Split, at compile time. \returns whether it passes. */
template <typename Split>
consteval bool
checkUnivariateSplit()
{
    static_assert(
        UnivariateSplit<Split>,
        "a univariate split gives split.logWeight(m, k) and split.offset(m, k), the log-weight and mean of child k "
        "of m, each of variance 1/m"
    );
    return UnivariateSplit<Split>;
}

/** chooseSplit() of a model and a source that pass checkSplit(). */
template <typename Gaussian_, typename Model, typename Source>
[[nodiscard]] auto
chooseCheckedSplit(
    Gaussian_ const & gaussian,
    Model const & model,
    double nonlinearityLimit,
    Eigen::Index componentLimit,
    Source const & source
)
{
    using SpaceType = std::remove_cvref_t<decltype(gaussian.space())>;
    using Scalar = typename Gaussian_::Scalar;
    using Choice = SplitChoice<SpaceType, Scalar>;
    using Matrix = typename Choice::MatrixType;
    using Result = std::expected<Choice, GaussianError>;
    using std::sqrt;
    Eigen::LLT<Matrix> const cholesky{Matrix{gaussian.covarianceLower()}};
    if (cholesky.info() != Eigen::Success)
    {
        return Result{std::unexpect, GaussianError::NotPositiveDefinite};
    }
    Matrix const lower = cholesky.matrixL();
    auto const expansion = internal::hessiansFrom(source, model, gaussian);
    using Expansion = std::remove_cvref_t<decltype(expansion)>;
    static_assert(
        Expansion::OutputDifferenceSize == 1 || Expansion::OutputDifferenceSize == Eigen::Dynamic,
        "a split by nonlinearity measures one scalar measurement: give each coordinate its own model, whitening "
        "correlated noise first"
    );
    EMRYS_FILTER_ASSERT(
        expansion.jacobian().rows() == 1 && expansion.jacobian().cols() == lower.cols()
        && "a split by nonlinearity measures one scalar measurement of the Gaussian alone"
    );
    if constexpr (Expansion::OutputDifferenceSize == 1 || Expansion::OutputDifferenceSize == Eigen::Dynamic)
    {
        auto const noise = internal::noiseCovarianceOf(model, gaussian);
        EMRYS_FILTER_ASSERT(noise.rows() == 1 && noise(0, 0) > 0 && "the measurement's noise variance is positive");
        Matrix const hessian = expansion.hessian(0);
        Matrix const curvature = lower.transpose() * hessian * lower / sqrt(Scalar(noise(0, 0)));
        Eigen::SelfAdjointEigenSolver<Matrix> const eigen{curvature};
        auto choice = Choice{};
        choice.root = lower * eigen.eigenvectors();
        choice.nonlinearity = eigen.eigenvalues().squaredNorm();
        choice.counts = SplitCounts<SpaceType>::Ones(lower.cols());
        if (choice.nonlinearity >= Scalar(nonlinearityLimit))
        {
            choice.counts = splitCounts(eigen.eigenvalues(), nonlinearityLimit, componentLimit);
        }
        return Result{std::move(choice)};
    }
    else
    {
        // Only where the static_assert above has failed, so that it fails alone.
        return Result{std::unexpect, GaussianError::NotPositiveDefinite};
    }
}

}  // namespace internal

/** \ingroup Splits
 * \returns the split of \a gaussian that the scalar measurement model \a model's nonlinearity calls
 * for, as the binomial %Gaussian mixture filter of \ref Raitoharju2015 "Raitoharju, Ali-Löytty, and
 * Piché (2015)" chooses it (Algorithm 2, lines 1-5; decisions.md [splitting-hooks]): with \f$ L \f$ the
 * Cholesky factor of the covariance, \f$ H \f$ the Hessian of the model's function from \a source, and
 * \f$ R \f$ its noise variance, the eigendecomposition \f$ V \Lambda V^T = L^T H L / \sqrt{R} \f$ (eq.
 * 43), the nonlinearity \f$ \operatorname{tr}(\Lambda^2) = \operatorname{tr}(PHPH)/R \f$ (eq. 41), the
 * root \f$ L V \f$, and, when the nonlinearity is at least \a nonlinearityLimit, the counts splitCounts()
 * gives within \a componentLimit, else one along every column.
 *
 * \a source is sigmaPointDifferences(), the paper's, by default; hessiansAtMean() takes the Hessian at
 * the mean, and finiteDifferences() differences there. The model takes the %Gaussian as its one input
 * and has one output difference coordinate and additive noise of one %Gaussian; a measurement of
 * several coordinates is split for one at a time, each a model of its own, after whitening correlated
 * noise (the paper's section 4.2).
 *
 * \returns the choice, whose size() is one when no split is called for, or
 *          GaussianError::NotPositiveDefinite if the covariance has no Cholesky factor
 *
 * \sa splitAlongRoot(), upkeep::splitByNonlinearity()
 */
template <typename Gaussian_, typename Model, typename Source = SigmaPointDifferences>
[[nodiscard]] auto
chooseSplit(
    Gaussian_ const & gaussian,
    Model const & model,
    double nonlinearityLimit,
    Eigen::Index componentLimit,
    Source const & source = {}
)
{
    if constexpr (internal::checkSplit<Model, Source>())
    {
        return internal::chooseCheckedSplit(gaussian, model, nonlinearityLimit, componentLimit, source);
    }
}

namespace upkeep
{

/** \ingroup Upkeep
 * \brief Action that splits each component of a %Gaussian mixture whose nonlinearity under a scalar
 * measurement model is at least a limit, as the binomial %Gaussian mixture filter of
 * \ref Raitoharju2015 "Raitoharju, Ali-Löytty, and Piché (2015)" does before each update (Algorithm 3;
 * decisions.md [splitting-hooks]).
 *
 * Each component \f$ k \f$, with normalized weight \f$ w_k \f$, may become at most
 * \f$ \max(1, \lfloor w_k M \rfloor) \f$ components, its share of \c componentLimit \f$ M \f$ (line 4).
 * Those whose nonlinearity chooseSplit() finds at least \c nonlinearityLimit are split along the
 * directions and into the counts it chooses, by splitAlongRoot() with \c split (lines 11-12). The
 * split depends on the model alone, not on the measured value, so the BinoGMF update by one scalar
 * measurement is this action followed by the mixture filter's update:
 *
 * \code
 * auto const split = Emrys::upkeep::splitByNonlinearity(range, 1.0, 16);
 * if (!split(filter.state()) || !filter.update(Emrys::observe(range, z)))
 * {
 *     return;
 * }
 * \endcode
 *
 * The paper then reduces the mixture by Runnalls' cost, which stays the caller's [upkeep].
 *
 * The state is a MixtureParams of Gaussians, the state of a MixtureFilter. The action first checks
 * that every component's covariance has a Cholesky factor, so an error leaves the state as it was.
 *
 * \returns whether a component was split, the WeightError of the weights, or
 *          GaussianError::NotPositiveDefinite
 *
 * \sa splitByNonlinearity(), chooseSplit(), splitAlongRoot()
 */
template <typename Model, typename Split = splits::Binomial, typename Source = SigmaPointDifferences>
struct SplitByNonlinearity
{
    Model model;                      ///< the scalar measurement model whose update follows
    double nonlinearityLimit = 1;     ///< \f$ \eta_{\mathrm{limit}} \f$, the nonlinearity a component may keep
    Eigen::Index componentLimit = 1;  ///< \f$ M \f$, the components the mixture may become
    Split split{};                    ///< each direction's univariate split
    Source source{};                  ///< where the Hessians come from

    /** Splits \a state's components. \returns whether one was split, or the NumericError that stopped it */
    template <typename Component_, typename Allocator_>
    [[nodiscard]] std::expected<bool, NumericError>
    operator()(MixtureParams<Component_, Allocator_> & state) const
    {
        using std::exp;
        using std::floor;
        auto const logTotal = state.logTotalWeight();
        if (!logTotal)
        {
            return std::unexpected{logTotal.error()};
        }
        Eigen::Index const size = state.size();
        for (Eigen::Index i = 0; i < size; ++i)
        {
            using Matrix = typename MixtureParams<Component_, Allocator_>::MomentsType::MatrixType;
            Eigen::LLT<Matrix> const cholesky{Matrix{state[i].component.covarianceLower()}};
            if (cholesky.info() != Eigen::Success)
            {
                return std::unexpected{NumericError::NotPositiveDefinite};
            }
        }
        bool splitAny = false;
        for (Eigen::Index i = 0; i < size; ++i)
        {
            double const share = exp(double(state[i].logWeight - *logTotal)) * double(componentLimit);
            Eigen::Index const limit = std::max(Eigen::Index(floor(share)), Eigen::Index(1));
            if (limit < 2)
            {
                continue;
            }
            auto const choice = chooseSplit(state[i].component, model, nonlinearityLimit, limit, source);
            if (!choice)
            {
                return std::unexpected{choice.error()};
            }
            if (choice->size() > 1)
            {
                state.split(i, splitAlongRoot(state[i].component, choice->root, choice->counts, split));
                splitAny = true;
            }
        }
        return splitAny;
    }
};

/** \ingroup Upkeep
 * \returns a SplitByNonlinearity action that splits, before an update by the scalar measurement model
 * \a model, each component whose nonlinearity is at least \a nonlinearityLimit, the mixture becoming at
 * most \a componentLimit components, along the directions chooseSplit() chooses, by \a split, the
 * binomial split by default, with the Hessians from \a source, sigmaPointDifferences() by default
 */
template <typename Model, typename Split = splits::Binomial, typename Source = SigmaPointDifferences>
[[nodiscard]] auto
splitByNonlinearity(
    Model model,
    double nonlinearityLimit,
    Eigen::Index componentLimit,
    Split split = {},
    Source source = {}
)
{
    constexpr bool Checked = internal::checkSplit<Model, Source>() && internal::checkUnivariateSplit<Split>();
    if constexpr (Checked)
    {
        EMRYS_FILTER_ASSERT(nonlinearityLimit > 0 && "the nonlinearity limit is positive");
        EMRYS_FILTER_ASSERT(componentLimit >= 1 && "the component limit is at least one");
        return SplitByNonlinearity<Model, Split, Source>{
            std::move(model),
            nonlinearityLimit,
            componentLimit,
            std::move(split),
            std::move(source)
        };
    }
}

}  // namespace upkeep

}  // namespace Emrys
