// The consider update ([consider-states]) where a step holds several Gaussians: every branch of mixture noise, each
// mode of an ImmFilter (Filters/ImmFilter.h), and a mixture of square-root or U-D components keeps the considered
// block as the covariance form's consider update does.

#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>

#include <gtest/gtest.h>

#include "Filters/form_filters.h"
#include "unequal_dimensions.h"
#include "Models/consider_problem.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

using Emrys::consider;
using Emrys::GaussianMixtureParams;
using Emrys::GaussianParams;
using Emrys::Linear;
using Emrys::observe;
using Emrys::path;

using EmrysTest::FormFilters::spreadAsIn;

namespace methods = Emrys::methods;
namespace updates = Emrys::updates;
using namespace EmrysTest::Consider;

// With mixture noise every branch is the full update's branch outside the bias and keeps the
// bias's prior, so the branches share the bias's mean and variance, and the branch weights and the
// mixture's log-likelihood are the full update's.
TEST(Consider, EveryBranchOfMixtureNoiseKeepsTheConsideredBlock)
{
    GaussianParams<State> const prior = makePrior();
    auto noise = GaussianMixtureParams<Linear<1>>{1};
    noise.add(std::log(0.9), Vector1{0.0}, Vector1{0.04});
    noise.add(std::log(0.1), Vector1{0.5}, Vector1{2.0});
    auto const model = makeRangeModel(noise);
    auto const z = Vector1{5.6};
    auto const check = [&](auto const & form) {
        auto const full = Emrys::update(prior, observe(methods::unscented(), model, z, form));
        auto const considered =
            Emrys::update(prior, observe(methods::unscented(), model, z, form, consider(path<Bias>)));
        ASSERT_TRUE(full && considered);
        ASSERT_EQ(considered->branches.size(), 2u);
        for (std::size_t i = 0; i < 2; ++i)
        {
            expectConsiderPosterior(
                considered->branches[i].posterior,
                full->branches[i].posterior,
                prior,
                biasRow,
                1e-13
            );
            EXPECT_NEAR(considered->branches[i].logWeight, full->branches[i].logWeight, 1e-13) << i;
        }
        EXPECT_NEAR(considered->logLikelihood(), full->logLikelihood(), 1e-13);
    };
    check(updates::standard());
    check(updates::symmetric());
    check(updates::joseph());
}

// An ImmFilter's update conditions each mode's Gaussian, so each keeps the bias the measurement
// considers, while its position moves.
TEST(Consider, EachModeOfAnImmFilterKeepsTheConsideredBlock)
{
    struct Slow
    {};

    struct Fast
    {};

    struct Mode : Emrys::Named<Slow, Fast>
    {};

    auto const walk = [](double density) {
        return Emrys::blockwise(
            Emrys::RandomWalk<Position>{density},
            Emrys::RandomWalk<Bias>{0.01},
            Emrys::RandomWalk<Drift>{0.01}
        );
    };
    GaussianParams<State> const prior = makePrior();
    auto filter = Emrys::ImmFilter{
        Emrys::ContinuousTimeMarkovChain<Mode>::persistent(0.1),
        Emrys::byMode<Mode>(Emrys::when<Slow>(walk(0.1)), Emrys::when<Fast>(walk(1.0))),
        Emrys::HybridParams{
            Emrys::CategoricalParams<Mode>::fromWeights(Mode{}, Eigen::Array2d{0.5, 0.5}),
            std::vector<GaussianParams<State>>{prior, prior}
        }
    };
    ASSERT_TRUE(
        filter.update(observe(methods::linearized(), makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Bias>)))
    );
    for (Eigen::Index m = 0; m < 2; ++m)
    {
        auto const & mode = filter.state().conditional(m);
        EXPECT_EQ(mode.mean()(biasRow), prior.mean()(biasRow)) << m;
        EXPECT_EQ(mode.covarianceLower()(biasRow, biasRow), prior.covarianceLower()(biasRow, biasRow)) << m;
        EXPECT_GT(std::abs(mode.mean()(0) - prior.mean()(0)), 1e-3) << m;
    }
}

// A mixture of square-root components updates each component in its own form, so each keeps the
// considered bias as the covariance form's mixture does, and the weights and evidence are that
// mixture's.
TEST(Consider, AMixtureOfSquareRootComponentsKeepsTheConsideredBlock)
{
    GaussianParams<State> const first = makePrior();
    auto const second = GaussianParams<State>{State{}, Vector4{2.5, 4.5, -0.1, 0.2}, Matrix4{first.covarianceLower()}};
    auto covariance = GaussianMixtureParams<State>{State{}};
    auto squareRoot = Emrys::MixtureParams<Emrys::SqrtGaussian<State>>{State{}};
    for (auto const & [weight, gaussian] : {std::pair{0.7, first}, std::pair{0.3, second}})
    {
        covariance.add(std::log(weight), gaussian);
        squareRoot.add(std::log(weight), Emrys::toSqrt(gaussian).value());
    }
    auto const process =
        Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Bias>{0.1}, Emrys::RandomWalk<Drift>{0.1});
    auto expected = Emrys::MixtureFilter{process, covariance};
    auto filter = Emrys::MixtureFilter{process, squareRoot};
    auto const measurement =
        observe(methods::unscented(), makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Bias>));
    auto const reference = expected.update(measurement);
    auto const updated = filter.update(measurement);
    ASSERT_TRUE(reference && updated);
    EXPECT_NEAR(updated->logLikelihood(), reference->logLikelihood(), 1e-13);
    ASSERT_EQ(filter.state().size(), 2);
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        auto const & component = filter.state()[i].component;
        auto const & other = expected.state()[i].component;
        EXPECT_NEAR(filter.state()[i].logWeight, expected.state()[i].logWeight, 1e-13) << i;
        EXPECT_LT((Vector4{component.mean()} - Vector4{other.mean()}).norm(), 1e-13) << i;
        EXPECT_LT((*component.covariance() - Matrix4{other.covarianceLower()}).norm(), 1e-13) << i;
        EXPECT_EQ(component.mean()(biasRow), (i == 0 ? first : second).mean()(biasRow)) << i;
    }
}

// A mixture of U-D components updates each in its own form, so each keeps the considered bias as the
// covariance form's mixture does, and the weights and evidence are that mixture's.
TEST(Consider, AMixtureOfUdComponentsKeepsTheConsideredBlock)
{
    GaussianParams<State> const first = makePrior();
    auto const second = GaussianParams<State>{State{}, Vector4{2.5, 4.5, -0.1, 0.2}, Matrix4{first.covarianceLower()}};
    auto covariance = GaussianMixtureParams<State>{State{}};
    auto factored = Emrys::MixtureParams<Emrys::UdGaussian<State>>{State{}};
    for (auto const & [weight, gaussian] : {std::pair{0.7, first}, std::pair{0.3, second}})
    {
        covariance.add(std::log(weight), gaussian);
        factored.add(std::log(weight), Emrys::toUd(gaussian).value());
    }
    auto const process =
        Emrys::blockwise(Emrys::RandomWalk<Position>{0.1}, Emrys::RandomWalk<Bias>{0.1}, Emrys::RandomWalk<Drift>{0.1});
    auto expected = Emrys::MixtureFilter{process, covariance};
    auto filter = Emrys::MixtureFilter{process, factored};
    auto const upper = spreadAsIn<Emrys::UdGaussianParams<State>>(methods::unscented());
    auto const reference =
        expected.update(observe(upper, makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Bias>)));
    auto const updated =
        filter.update(observe(methods::unscented(), makeRangeModel(rangeNoise), Vector1{5.6}, consider(path<Bias>)));
    ASSERT_TRUE(reference && updated);
    EXPECT_NEAR(updated->logLikelihood(), reference->logLikelihood(), 1e-13);
    ASSERT_EQ(filter.state().size(), 2);
    for (Eigen::Index i = 0; i < 2; ++i)
    {
        auto const & component = filter.state()[i].component;
        auto const & other = expected.state()[i].component;
        EXPECT_NEAR(filter.state()[i].logWeight, expected.state()[i].logWeight, 1e-13) << i;
        EXPECT_LT((Vector4{component.mean()} - Vector4{other.mean()}).norm(), 1e-13) << i;
        EXPECT_LT((*component.covariance() - Matrix4{other.covarianceLower()}).norm(), 1e-13) << i;
        EXPECT_EQ(component.mean()(biasRow), (i == 0 ? first : second).mean()(biasRow)) << i;
    }
}
