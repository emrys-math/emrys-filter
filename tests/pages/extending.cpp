// The code that docs/recursions.md and docs/sigma-points.md show:
// tools/page_snippets.py copies each region into its page. The types here are
// the pages' own copies of the ones the rest of the tests run through every
// check (tests/user_recursion.h, tests/user_point_set.h,
// tests/user_unscented_rule.h, and tests/user_axes.h).

#include <EmrysFilter/EmrysFilter.h>

#include <Eigen/Cholesky>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <expected>
#include <optional>
#include <type_traits>
#include <utility>

namespace {

struct Position : Emrys::Linear<2> {};
struct Velocity : Emrys::Linear<2> {};
struct Range : Emrys::Linear<1> {};
using State = Emrys::Composite<Position, Velocity>;

auto makeMotion() {
    return Emrys::ConstantVelocity<Position, Velocity>{0.1};
}

auto makeInitial() {
    return Emrys::GaussianParams<State>{
        Emrys::ValueVector<State>{3.0, 4.0, 1.0, 0.5},
        Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()};
}

auto makeMixture() {
    auto mixture = Emrys::GaussianMixtureParams<State>{};
    mixture.add(std::log(0.6), makeInitial());
    mixture.add(
        std::log(0.4),
        Emrys::GaussianParams<State>{
            Emrys::ValueVector<State>{-3.0, 4.0, 1.0, 0.5},
            Emrys::DifferenceVector<State>{10.0, 10.0, 1.0, 1.0}.asDiagonal()});
    return mixture;
}

template <typename Noise>
auto makeGps(Noise noise) {
    return Emrys::measurementModel(
        Emrys::affine(Emrys::on<Position>(Eigen::Matrix2d::Identity())),
        Emrys::additiveNoise(std::move(noise)));
}

auto makeGps() {
    return makeGps(Eigen::Matrix2d{{0.25, 0.0}, {0.0, 0.25}});
}

auto makeRange() {
    return Emrys::measurementModel(
        []<typename T>(auto const & inSpace, auto const & x) {
            return T{Emrys::block<Position>(inSpace, x).norm()};
        },
        Emrys::reads(Emrys::path<Position>),
        Emrys::writes(Emrys::path<Range>),
        Emrys::additiveNoise(
            Emrys::on<Range>(Eigen::Matrix<double, 1, 1>{{0.25}})));
}

// Expects an update of a fix by the method to be the linearized one, as any
// sigma-point method's is on a linear function.
template <typename Method>
void expectExactOnALinearFunction(Method const & method) {
    Eigen::Vector2d const fix{3.4, 4.3};
    auto filter = Emrys::KalmanFilter{makeMotion(), makeInitial()};
    auto linearized = filter;
    ASSERT_TRUE(filter.update(Emrys::observe(method, makeGps(), fix)));
    ASSERT_TRUE(linearized.update(Emrys::observe(makeGps(), fix)));
    EXPECT_LT(
        (filter.state().mean() - linearized.state().mean()).norm(),
        1e-10);
    EXPECT_LT(
        (filter.state().covarianceLower()
         - linearized.state().covarianceLower())
            .norm(),
        1e-10);
}

// snippet: fading-memory
template <Emrys::Recursion Inner>
class FadingMemory {
public:
    // The members the concept checks. StateType is what the steps act on,
    // here GaussianParams<State>; Reentrant is false for a recursion with
    // scratch.
    using Scalar = typename Inner::Scalar;
    using SpaceType = typename Inner::SpaceType;
    using StateType = typename Inner::StateType;
    using ModelType = typename Inner::ModelType;
    using MethodType = typename Inner::MethodType;
    static constexpr bool Reentrant = Inner::Reentrant;
    template <Emrys::Measurement M>
    using UpdateType = typename Inner::template UpdateType<M>;
    template <Emrys::Measurement M>
    using ResultType = typename Inner::template ResultType<M>;

    FadingMemory(Inner inner, Scalar alpha)
        : m_inner{std::move(inner)}
        , m_alpha{alpha} {}

    [[nodiscard]] ModelType const & model() const { return m_inner.model(); }
    [[nodiscard]] ModelType & model() { return m_inner.model(); }
    [[nodiscard]] MethodType const & method() const { return m_inner.method(); }

    // propagate(state, dt, inputs...), or propagate(state, inputs...) with a
    // fixed-step model
    template <typename... Args>
    void propagate(StateType & state, Args const &... args) const {
        m_inner.propagate(state, args...);
        state.setCovariance(m_alpha * m_alpha * state.covarianceLower());
    }

    // Returns UpdateType<M>, a std::expected whose value says whether the
    // policy accepted the measurement and gives the observation's
    // log-likelihood, by which a mixture reweights.
    template <Emrys::Measurement M, typename Policy>
    auto update(StateType & state, M const & m, Policy const & policy) const {
        return m_inner.update(state, m, policy);
    }

    // The same into a result whose storage is reused.
    template <Emrys::Measurement M, typename Policy, typename Result>
    auto update(
        StateType & state,
        M const & m,
        Policy const & policy,
        Result & result) const {
        return m_inner.update(state, m, policy, result);
    }

private:
    Inner m_inner;
    Scalar m_alpha;
};

// end snippet: fading-memory

TEST(PagesRecursions, ARecursionOfYourOwnRunsInsideTheFilters) {
    auto const motion = makeMotion();
    auto const initial = makeInitial();
    auto const mixture = makeMixture();

    // snippet: fading-memory-use
    using Inner =
        Emrys::KalmanRecursion<Emrys::Gaussian<State>, decltype(motion)>;
    auto filter =
        Emrys::KalmanFilter{FadingMemory{Inner{motion}, 1.1}, initial};
    // on each component
    auto bank = Emrys::MixtureFilter{FadingMemory{Inner{motion}, 1.1}, mixture};
    // end snippet: fading-memory-use

    static_assert(Emrys::Recursion<FadingMemory<Inner>>);
    auto plain = Emrys::KalmanFilter{motion, initial};
    filter.propagate(0.5);
    bank.propagate(0.5);
    plain.propagate(0.5);
    Eigen::Matrix4d const inflated =
        1.1 * 1.1 * Eigen::Matrix4d{plain.state().covarianceLower()};
    EXPECT_LT(
        (Eigen::Matrix4d{filter.state().covarianceLower()} - inflated).norm(),
        1e-12);
    EXPECT_LT(
        (Eigen::Matrix4d{bank.state()[0].component.covarianceLower()}
         - inflated)
            .norm(),
        1e-12);

    Eigen::Vector2d const fix{3.4, 4.3};
    plain.setState(filter.state());
    ASSERT_TRUE(filter.update(Emrys::observe(makeGps(), fix)));
    ASSERT_TRUE(plain.update(Emrys::observe(makeGps(), fix)));
    EXPECT_LT((filter.state().mean() - plain.state().mean()).norm(), 1e-12);
    auto const banked = bank.update(Emrys::observe(makeGps(), fix));
    ASSERT_TRUE(banked);
    EXPECT_TRUE(banked->accepted);
}

// snippet: floor-policy
struct Floor {
    double variance;

    template <typename Branches>
    auto operator()(Branches && branches) const {
        // Collapse always returns one.
        auto const g =
            *Emrys::reductions::collapse()(std::forward<Branches>(branches));
        auto cov = g.covarianceLower();
        for (int i = 0; i < 2; ++i) {
            cov(i, i) = std::max(cov(i, i), variance);
        }
        using Gaussian = std::remove_const_t<decltype(g)>;
        return std::optional{Gaussian{g.space(), g.mean(), cov}};
    }
};

// end snippet: floor-policy

TEST(PagesRecursions, APolicyOfYourOwnReturnsTheStateItKeeps) {
    auto filter = Emrys::KalmanFilter{makeMotion(), makeInitial()};
    auto collapsed = filter;
    auto const gps = makeGps();
    Eigen::Vector2d const z{3.4, 4.3};

    // snippet: floor-policy-use
    auto const updated = filter.update(Emrys::observe(gps, z), Floor{0.81});
    // end snippet: floor-policy-use

    ASSERT_TRUE(updated);
    EXPECT_TRUE(updated->accepted);
    ASSERT_TRUE(collapsed.update(Emrys::observe(gps, z)));
    // The fix alone leaves each position variance near its noise's, 0.25.
    EXPECT_LT(collapsed.state().covarianceLower()(0, 0), 0.3);
    EXPECT_DOUBLE_EQ(filter.state().covarianceLower()(0, 0), 0.81);
    EXPECT_DOUBLE_EQ(filter.state().covarianceLower()(1, 1), 0.81);
    EXPECT_EQ(filter.state().mean(), collapsed.state().mean());
}

TEST(PagesRecursions, APolicyOfYourOwnAddsTheBranchesItKeeps) {
    // An inlier and an outlier component of the fix's noise: the fix is
    // close to the first prior component, so its outlier branch there has
    // little probability, and far from the second, whose inlier branch has
    // almost none.
    auto noise = Emrys::GaussianMixtureParams<Emrys::Linear<2>>{};
    noise.add(
        std::log(0.9),
        Eigen::Vector2d::Zero(),
        Eigen::Matrix2d::Identity());
    noise.add(
        std::log(0.1),
        Eigen::Vector2d::Zero(),
        Eigen::Matrix2d{400.0 * Eigen::Matrix2d::Identity()});
    auto mixture = Emrys::GaussianMixtureParams<State>{};
    for (double const x : {3.0, 60.0}) {
        mixture.add(
            std::log(0.5),
            Emrys::GaussianParams<State>{
                Emrys::ValueVector<State>{x, 4.0, 1.0, 0.5},
                Emrys::DifferenceVector<State>{1.0, 1.0, 1.0, 1.0}
                    .asDiagonal()});
    }
    auto filter = Emrys::GaussianMixtureFilter{makeMotion(), mixture};
    auto all = filter;
    auto const fix = Emrys::observe(makeGps(noise), Eigen::Vector2d{3.4, 4.3});

    // snippet: keep-likely
    auto keepLikely = [](auto && branches, auto & out) {
        for (auto & b : branches) {
            if (b.logWeight >= std::log(0.01)) {
                out.add(b.logWeight, std::move(b.posterior));
            }
        }
    };
    // end snippet: keep-likely

    auto const updated = filter.update(fix, keepLikely);
    ASSERT_TRUE(updated);
    EXPECT_TRUE(updated->accepted);
    ASSERT_TRUE(all.update(fix, Emrys::reductions::keep()));
    EXPECT_EQ(all.state().size(), 4);
    EXPECT_GE(filter.state().size(), 2);
    EXPECT_LT(filter.state().size(), 4);
}

// snippet: symmetric-set
template <double CenterWeight>
struct SymmetricSet {
    static constexpr Eigen::Index pointCount(Eigen::Index n) {
        return 2 * n + 1;
    }

    // points is n by pointCount(n), weights has pointCount(n) entries, both
    // in the transform's scalar; returns the index of the point the output
    // mean is taken about, as a tangent-space mean.
    template <typename Points, typename Weights>
    static Eigen::Index
    unitPoints(Eigen::Index n, Points & points, Weights & weights) {
        using Scalar = typename Points::Scalar;
        Scalar const center = Scalar(CenterWeight);
        Scalar const radius =
            Eigen::numext::sqrt(Scalar(n) / (Scalar(1) - center));
        points.setZero();
        for (Eigen::Index i = 0; i < n; ++i) {
            points(i, 1 + i) = radius;
            points(i, 1 + n + i) = -radius;
        }
        weights(0) = center;
        weights.tail(2 * n).setConstant((Scalar(1) - center) / Scalar(2 * n));
        return 0;
    }
};

// end snippet: symmetric-set

TEST(PagesSigmaPoints, APointSetOfYourOwnIsAMethod) {
    auto filter = Emrys::KalmanFilter{makeMotion(), makeInitial()};
    auto const range = makeRange();
    Emrys::ValueVector<Range> const z{5.2};

    // snippet: symmetric-set-use
    auto const updated =
        filter.update(Emrys::observe(SymmetricSet<0.5>{}, range, z));
    // end snippet: symmetric-set-use

    static_assert(Emrys::PointSet<SymmetricSet<0.5>>);
    ASSERT_TRUE(updated);
    EXPECT_TRUE(updated->accepted);
    EXPECT_LT(filter.state().covarianceLower()(0, 0), 10.0);
    expectExactOnALinearFunction(SymmetricSet<0.5>{});
}

// snippet: clamped-fourth-moment
struct ClampedFourthMoment {
    template <typename Scalar>
    static constexpr Emrys::UnscentedParams<Scalar> params(Eigen::Index n) {
        // alpha, beta, kappa
        return {Scalar(1), Scalar(0), n < 3 ? Scalar(3 - n) : Scalar(0)};
    }
};

// end snippet: clamped-fourth-moment

TEST(PagesSigmaPoints, AnUnscentedRuleOfYourOwnIsAMethod) {
    auto filter = Emrys::KalmanFilter{makeMotion(), makeInitial()};
    auto const range = makeRange();
    Emrys::ValueVector<Range> const z{5.2};

    // snippet: clamped-fourth-moment-use
    auto const updated =
        filter.update(Emrys::observe(ClampedFourthMoment{}, range, z));
    // end snippet: clamped-fourth-moment-use

    static_assert(Emrys::UnscentedRule<ClampedFourthMoment>);
    ASSERT_TRUE(updated);
    EXPECT_TRUE(updated->accepted);
    EXPECT_LT(filter.state().covarianceLower()(0, 0), 10.0);
    expectExactOnALinearFunction(ClampedFourthMoment{});
}

// snippet: reversed-cholesky
struct ReversedCholesky {
    // Cholesky fails off the positive definite cone.
    static constexpr bool canFail = true;

    // U with U U^T = P, upper triangular: J L J for the Cholesky factor L of
    // J P J, J the reversal.
    template <typename Derived>
    [[nodiscard]] std::
        expected<Emrys::roots::RootMatrix<Derived>, Emrys::GaussianError>
        root(Eigen::MatrixBase<Derived> const & cov) const {
        using Matrix = Emrys::roots::RootMatrix<Derived>;
        Matrix const full = cov.template selfadjointView<Eigen::Lower>();
        auto const llt = Eigen::LLT<Matrix>{Matrix{full.reverse()}};
        if (llt.info() != Eigen::Success) {
            return std::unexpected{Emrys::GaussianError::NotPositiveDefinite};
        }
        Matrix const lower = llt.matrixL();
        return Matrix{lower.reverse()};
    }
};

// end snippet: reversed-cholesky

TEST(PagesSigmaPoints, AxesOfYourOwnSpreadARule) {
    auto filter = Emrys::KalmanFilter{makeMotion(), makeInitial()};
    auto const range = makeRange();
    Emrys::ValueVector<Range> const z{5.2};
    Eigen::Matrix3d const cov{
        {2.0, 0.3, 0.1},
        {0.3, 1.0, -0.2},
        {0.1, -0.2, 0.5}};

    // snippet: reversed-cholesky-use
    // a std::expected
    auto const upper = Emrys::roots::squareRoot(ReversedCholesky{}, cov);
    auto const axes = Emrys::roots::withFallbacks(
        ReversedCholesky{},
        Emrys::roots::pivoted());
    // cannot fail
    auto const method =
        Emrys::methods::spread(Emrys::methods::cubature(), axes);
    auto const updated = filter.update(Emrys::observe(method, range, z));
    // end snippet: reversed-cholesky-use

    static_assert(Emrys::Axes<ReversedCholesky>);
    ASSERT_TRUE(upper);
    EXPECT_TRUE((*upper * upper->transpose()).isApprox(cov, 1e-12));
    EXPECT_TRUE(upper->isUpperTriangular(1e-12));
    ASSERT_TRUE(updated);
    EXPECT_TRUE(updated->accepted);
    EXPECT_LT(filter.state().covarianceLower()(0, 0), 10.0);
    expectExactOnALinearFunction(method);
}

}  // namespace
