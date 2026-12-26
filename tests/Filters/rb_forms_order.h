#pragma once

// What the tests of the order of a propagation's factors share (tests/Filters/rb_forms_order*.cpp, decisions.md
// [rao-blackwellized-core], [gaussian-forms]): a state of three blocks whose transition couples every coordinate, and
// the comparison of a step that gives its factors in the order their conditioning reads with one that gives them in the
// state's order and factors them again, and with the covariance form's.

#include <EmrysFilter/Distributions/Conditionals.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/PointForms.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Filters/RbForms.h>
#include <EmrysFilter/Filters/RbUpdate.h>
#include <EmrysFilter/Models/Methods.h>

#include <gtest/gtest.h>

#include <string>
#include <type_traits>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::internal::conditionPropagated;
using Emrys::internal::PointForm;
using Emrys::internal::RbForm;
using Emrys::internal::StateOrder;

namespace methods = Emrys::methods;

namespace EmrysTest::RbFormsOrder
{

using Matrix5 = Eigen::Matrix<double, 5, 5>;
using Vector5 = Eigen::Matrix<double, 5, 1>;

struct First : Linear<1>
{};

struct Middle : Linear<2>
{};

struct Last : Linear<2>
{};

using State = Composite<First, Middle, Last>;

// A transition that couples every pair of coordinates, none of whose structure is the same in another order.
inline Matrix5
makeTransition()
{
    Matrix5 f;
    f << 1.0, 0.2, 0.0, 0.3, 0.1,  //
        0.4, 1.2, 0.1, 0.0, 0.2,   //
        -0.3, 0.5, 0.9, 0.2, 0.0,  //
        0.2, -0.1, 0.4, 1.1, 0.3,  //
        0.1, 0.3, -0.2, 0.5, 0.8;
    return f;
}

inline Matrix5
makeNoise()
{
    Matrix5 const f = makeTransition().transpose();
    return 0.3 * f * f.transpose() + Matrix5::Identity();
}

template <typename Matrix>
Eigen::MatrixXd
full(Matrix const & lower)
{
    return lower.template selfadjointView<Eigen::Lower>();
}

// A Gaussian over a rest of `N` coordinates, every pair correlated.
template <typename Rest>
GaussianParams<Rest>
makeRest()
{
    constexpr int N = GaussianParams<Rest>::DifferenceDimensionAtCompileTime;
    using Matrix = Eigen::Matrix<double, N, N>;
    Matrix const a = makeTransition().template topLeftCorner<N, N>();
    Eigen::Matrix<double, N, 1> const mean = Eigen::Matrix<double, N, 1>::LinSpaced(0.3, -0.7);
    return {Rest{}, mean, Matrix{0.4 * a * a.transpose()}};
}

// Checks a step's mean and the conditioning under it against the covariance form's, in the form `Rest`.
template <typename Rest, typename Split, typename Actual, typename Expected>
void
expectConditions(Split const & split, Actual const & actual, Expected const & expected, std::string const & name)
{
    ASSERT_TRUE(actual) << name;
    EXPECT_LT((actual->mean() - expected.mean()).cwiseAbs().maxCoeff(), 1e-10) << name;
    auto const conditioning = conditionPropagated(split, *actual);
    auto const reference = conditionPropagated(split, expected);
    EXPECT_LT((conditioning.gain - reference.gain).cwiseAbs().maxCoeff(), 1e-9) << name;
    EXPECT_LT(
        (conditioning.factor * conditioning.factor.transpose() - reference.factor * reference.factor.transpose())
            .cwiseAbs()
            .maxCoeff(),
        1e-10
    ) << name;
    EXPECT_LT(
        (full(PointForm<Rest>::covarianceOf(conditioning.spread)) - full(reference.spread)).cwiseAbs().maxCoeff(),
        1e-9
    ) << name;
}

template <typename Path, typename Convert, typename Method>
void
expectOrdersAgree(Convert const & convert, Method const & method, std::string const & name)
{
    auto const split = Emrys::internal::BlockSplit<State, Path>{State{}};
    using RestSpace = typename decltype(split)::RestSpace;
    using Covariance = GaussianParams<State>;
    auto const rest = makeRest<RestSpace>();
    auto const held = convert(rest);
    using RestForm = std::remove_cvref_t<decltype(held)>;
    using Whole = Emrys::internal::FormOver<RestForm, State>;
    auto const sampled = Emrys::ValueVector<Path>::Constant(0.6).eval();
    // Bent in every coordinate, so that a second-order or sigma-point method differs from a linearized one.
    auto const bend = []<typename X>(X const & x) {
        using T = typename X::Scalar;
        Eigen::Matrix<T, 5, 1> y = makeTransition().template cast<T>() * x;
        y.array() += T(0.1) * x.array().square();
        return y;
    };
    auto const step =
        Emrys::internal::PointGivenStep<decltype(bend), std::remove_cvref_t<decltype(split)>, decltype(sampled)>{
            bend,
            split,
            sampled
        };
    Matrix5 const noise = makeNoise();
    auto const formNoise = Emrys::internal::wholeNoise<Whole>(noise);
    auto const covarianceNoise = Emrys::internal::wholeNoise<Covariance>(noise);
    auto const expected = RbForm<Covariance>::step(method, step, State{}, rest, covarianceNoise, StateOrder{});
    auto const order = PointForm<Whole>::orderOf(split);
    expectConditions<RestForm>(
        split,
        RbForm<Whole>::step(method, step, State{}, held, formNoise, StateOrder{}),
        expected,
        name + ", in the state's order"
    );
    expectConditions<RestForm>(
        split,
        RbForm<Whole>::step(method, step, State{}, held, formNoise, order),
        expected,
        name + ", in the split's order"
    );
}

// The same for a step by its cached transition, which no method enters.
template <typename Path, typename Convert>
void
expectAffineStepAgrees(Convert const & convert, std::string const & name)
{
    auto const split = Emrys::internal::BlockSplit<State, Path>{State{}};
    using RestSpace = typename decltype(split)::RestSpace;
    using Covariance = GaussianParams<State>;
    auto const rest = makeRest<RestSpace>();
    auto const held = convert(rest);
    using RestForm = std::remove_cvref_t<decltype(held)>;
    using Whole = Emrys::internal::FormOver<RestForm, State>;
    Matrix5 const noise = makeNoise();
    auto const formNoise = Emrys::internal::wholeNoise<Whole>(noise);
    auto const covarianceNoise = Emrys::internal::wholeNoise<Covariance>(noise);
    using Columns = Emrys::internal::RestColumnsOf<Covariance, GaussianParams<RestSpace>>;
    Columns const columns = makeTransition()(Eigen::placeholders::all, split.restDifferenceIndices());
    auto const mean = [] {
        return Vector5{1.0, 2.0, 3.0, 4.0, 5.0};
    };
    auto const affine = RbForm<Covariance>::affineStep(State{}, mean(), columns, rest, covarianceNoise, StateOrder{});
    expectConditions<RestForm>(
        split,
        RbForm<Whole>::affineStep(State{}, mean(), columns, held, formNoise, PointForm<Whole>::orderOf(split)),
        affine,
        name
    );
}

inline auto const toRoot = [](auto const & gaussian) {
    return toSqrt(gaussian).value();
};

inline auto const toFactors = [](auto const & gaussian) {
    return toUd(gaussian).value();
};

// `method`, named `name`, in both forms that hold factors, with the block `Path` sampled.
template <typename Path, typename Method>
void
expectBothFormsAgree(Method const & method, std::string const & name)
{
    expectOrdersAgree<Path>(toRoot, method, "root, " + name);
    expectOrdersAgree<Path>(toFactors, method, "U-D, " + name);
}

}  // namespace EmrysTest::RbFormsOrder
