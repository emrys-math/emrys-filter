#pragma once

// What the tests of batched functions in the square-root form share (tests/Models/batched_forms.cpp,
// tests/Models/batched_form_updates.cpp, [batched-functions]).

#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include "standard_policies.h"
#include "relative_difference.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <execution>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::Composite;
using Emrys::GaussianParams;
using Emrys::Linear;
using EmrysTest::agreesToRounding;

namespace EmrysTest::BatchedForms
{

struct Position : Linear<2>
{};

struct Velocity : Linear<2>
{};

using State = Composite<Position, Velocity>;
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

// A velocity turning at a rate proportional to the speed, batched.
inline auto
turnModel(Emrys::Batched batched)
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
        Emrys::continuousNoise(Emrys::on<Velocity>(0.05))
    );
}

// Three Gaussians over the state, each moving, with the same correlated covariance.
inline std::array<GaussianParams<State>, 3>
makeGaussians()
{
    Matrix4 cov = Matrix4::Zero();
    cov.diagonal() << 4.0, 4.0, 1.0, 1.0;
    cov(0, 2) = cov(2, 0) = 1.2;
    cov(1, 3) = cov(3, 1) = -0.8;
    return {
        GaussianParams<State>{State{}, Vector4{3.0, 1.0, 1.0, 0.5}, cov},
        GaussianParams<State>{State{}, Vector4{-2.0, 4.0, 0.0, 1.5}, cov},
        GaussianParams<State>{State{}, Vector4{1.0, -3.0, -2.0, 0.5}, cov}
    };
}

// The three Gaussians in the square-root form, as a mixture with weights 0.2, 0.3, and 0.5.
inline Emrys::MixtureParams<Emrys::SqrtGaussian<State>>
makeMixture()
{
    auto mixture = Emrys::MixtureParams<Emrys::SqrtGaussian<State>>{State{}};
    auto const weights = std::array{0.2, 0.3, 0.5};
    auto const gaussians = makeGaussians();
    for (std::size_t i = 0; i < gaussians.size(); ++i)
    {
        mixture.add(std::log(weights[i]), Emrys::toSqrt(gaussians[i]).value());
    }
    return mixture;
}

// Whether two square-root forms hold the same numbers, to within rounding.
inline void
expectSame(Emrys::SqrtGaussianParams<State> const & a, Emrys::SqrtGaussianParams<State> const & b, Eigen::Index i)
{
    EXPECT_TRUE(agreesToRounding(a.mean(), b.mean())) << i;
    EXPECT_TRUE(agreesToRounding(a.root(), b.root())) << i;
}

}  // namespace EmrysTest::BatchedForms
