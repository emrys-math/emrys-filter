// splitAlongRoot() and splits::Binomial of Distributions/Splitting.h ([splitting-hooks]), after Raitoharju,
// Ali-Löytty, and Piché (2015): the binomial split's weights and offsets are the paper's eq. 19 rescaled, and keep a
// unit normal's moments; the children of a Gaussian split along a root keep its mean and covariance (eqs. 24-25), by
// the binomial split and by a split of the test's own; their mixture's density approaches the parent's as the counts
// grow (eq. 26); and a mixture split in place keeps its moments and weight. The refusal of a type that is not a
// UnivariateSplit is a case in compile_errors.cpp.

#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/Splitting.h>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

using Emrys::GaussianParams;
using Emrys::Linear;

namespace
{

// A univariate split of the test's own, as a user would write one: m children of equal weight, evenly spaced, at
// the spacing that leaves them, with variance 1/m each, a unit variance in all.
struct EvenSplit
{
    [[nodiscard]] double
    logWeight(Eigen::Index m, Eigen::Index) const
    {
        return -std::log(double(m));
    }

    [[nodiscard]] double
    offset(Eigen::Index m, Eigen::Index k) const
    {
        double const spacing = std::sqrt(3.0 / (double(m) * double(m + 1)));
        return spacing * double(2 * k - m + 1);
    }
};

static_assert(Emrys::UnivariateSplit<EvenSplit>);
static_assert(Emrys::UnivariateSplit<Emrys::splits::Binomial>);

// The weight, mean, and second moment of a split's children of m, with the children's variance 1/m added.
template <typename Split>
void
expectUnitMoments(Split const & split, Eigen::Index m)
{
    double weight = 0;
    double mean = 0;
    double second = 0;
    for (Eigen::Index k = 0; k < m; ++k)
    {
        double const w = std::exp(split.logWeight(m, k));
        weight += w;
        mean += w * split.offset(m, k);
        second += w * split.offset(m, k) * split.offset(m, k);
    }
    EXPECT_NEAR(weight, 1.0, 1e-12) << m;
    EXPECT_NEAR(mean, 0.0, 1e-12) << m;
    EXPECT_NEAR(second + 1.0 / double(m), 1.0, 1e-12) << m;
}

[[nodiscard]] GaussianParams<Linear<2>>
makeParent()
{
    auto root = Eigen::Matrix2d{};
    root << 2.0, 0.0, 0.7, 0.5;
    return {Eigen::Vector2d{1.0, -3.0}, (root * root.transpose()).eval()};
}

// The mean and covariance of a mixture of children, (log relative weight, moments) pairs, by eqs. 3 and 4.
template <typename Children>
[[nodiscard]] std::pair<Eigen::Vector2d, Eigen::Matrix2d>
momentsOf(Children const & children)
{
    double total = 0;
    Eigen::Vector2d mean = Eigen::Vector2d::Zero();
    for (auto const & [logWeight, child] : children)
    {
        total += std::exp(logWeight);
        mean += std::exp(logWeight) * child.mean();
    }
    mean /= total;
    Eigen::Matrix2d covariance = Eigen::Matrix2d::Zero();
    for (auto const & [logWeight, child] : children)
    {
        Eigen::Vector2d const d = child.mean() - mean;
        Eigen::Matrix2d const own = child.covarianceLower().template selfadjointView<Eigen::Lower>();
        covariance += std::exp(logWeight) / total * (own + d * d.transpose());
    }
    return {mean, covariance};
}

}  // namespace

TEST(Splitting, BinomialWeightsAndOffsetsAreThePapers)
{
    // Child k of 5: weight C(4, k) / 16, offset (2k - 4) / sqrt(5). Not const, so that binomial() is called when the
    // test runs rather than folded into a constant.
    auto binomial = Emrys::splits::binomial();
    double const choose[5] = {1, 4, 6, 4, 1};
    for (Eigen::Index k = 0; k < 5; ++k)
    {
        EXPECT_NEAR(std::exp(binomial.logWeight(5, k)), choose[k] / 16, 1e-15) << k;
        EXPECT_NEAR(binomial.offset(5, k), double(2 * k - 4) / std::sqrt(5.0), 1e-15) << k;
    }
    // Neighbours are 2 / sqrt(m) apart, as close as children of variance 1/m can be with their equal mixture
    // unimodal (Appendix 1).
    EXPECT_NEAR(binomial.offset(5, 3) - binomial.offset(5, 2), 2 / std::sqrt(5.0), 1e-15);
    for (Eigen::Index m : {2, 3, 4, 7, 16, 81, 400})
    {
        expectUnitMoments(binomial, m);
        expectUnitMoments(EvenSplit{}, m);
    }
}

TEST(Splitting, ChildrenKeepTheParentsMoments)
{
    // Figure 1 of the paper: 5 children along one column and 3 along the other, along the Cholesky factor and along
    // a rotation of it, which is a root too.
    auto const parent = makeParent();
    Eigen::Matrix2d const covariance = parent.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Matrix2d const cholesky = covariance.llt().matrixL();
    double const angle = 0.4;
    auto rotation = Eigen::Matrix2d{};
    rotation << std::cos(angle), -std::sin(angle), std::sin(angle), std::cos(angle);
    auto const counts = Emrys::SplitCounts<Linear<2>>{5, 3};
    for (Eigen::Matrix2d const & root : {cholesky, Eigen::Matrix2d{cholesky * rotation}})
    {
        auto const children = Emrys::splitAlongRoot(parent, root, counts);
        EXPECT_EQ(children.size(), 15);
        auto const [mean, spread] = momentsOf(children);
        EXPECT_LT((mean - parent.mean()).norm(), 1e-12);
        EXPECT_LT((spread - covariance).norm(), 1e-12);
        // Every child has the covariance of the parent's with each column's variance divided by its count.
        Eigen::Matrix2d const child = root * Eigen::Vector2d{1.0 / 5, 1.0 / 3}.asDiagonal() * root.transpose();
        for (auto const & [logWeight, moments] : children)
        {
            Eigen::Matrix2d const lower = moments.covarianceLower().template triangularView<Eigen::Lower>();
            Eigen::Matrix2d const expected = child.triangularView<Eigen::Lower>();
            EXPECT_LT((lower - expected).norm(), 1e-12);
        }
    }
    // A split of the user's own keeps them too, and a count of one leaves its column alone.
    auto const even = Emrys::splitAlongRoot(parent, cholesky, Emrys::SplitCounts<Linear<2>>{4, 1}, EvenSplit{});
    EXPECT_EQ(even.size(), 4);
    auto const [mean, spread] = momentsOf(even);
    EXPECT_LT((mean - parent.mean()).norm(), 1e-12);
    EXPECT_LT((spread - covariance).norm(), 1e-12);
}

TEST(Splitting, BinomialMixtureDensityApproachesTheParents)
{
    // Eq. 26 in one dimension: the largest difference between the mixture's density and the parent's, over a grid,
    // falls as the count grows.
    auto const parent = GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>{0.0}, Eigen::Matrix<double, 1, 1>{1.0}};
    auto const root = Eigen::Matrix<double, 1, 1>{1.0};
    auto const normal = [](double x, double mean, double variance) {
        return std::exp(-0.5 * (x - mean) * (x - mean) / variance) / std::sqrt(2 * std::numbers::pi * variance);
    };
    double previous = 1;
    for (Eigen::Index m : {2, 3, 5, 9, 17, 33, 65})
    {
        auto const children = Emrys::splitAlongRoot(parent, root, Emrys::SplitCounts<Linear<1>>::Constant(1, m));
        double worst = 0;
        for (int i = -400; i <= 400; ++i)
        {
            double const x = i * 0.01;
            double density = 0;
            for (auto const & [logWeight, child] : children)
            {
                density += std::exp(logWeight) * normal(x, child.mean()(0), child.covarianceLower()(0, 0));
            }
            worst = std::max(worst, std::abs(density - normal(x, 0, 1)));
        }
        EXPECT_LT(worst, previous) << m;
        previous = worst;
    }
    // Near 1/(2m) at m = 65.
    EXPECT_LT(previous, 1e-2);
}

TEST(Splitting, AMixtureSplitInPlaceKeepsItsMomentsAndWeight)
{
    auto mixture = Emrys::GaussianMixtureParams<Linear<2>>{};
    auto const parent = makeParent();
    mixture.add(std::log(0.25), parent);
    mixture.add(std::log(0.75), Eigen::Vector2d{4.0, 1.0}, Eigen::Matrix2d::Identity());
    auto const before = mixture.toDensity().value().moments();
    Eigen::Matrix2d const covariance = parent.covarianceLower().selfadjointView<Eigen::Lower>();
    Eigen::Matrix2d const root = covariance.llt().matrixL();
    mixture.split(0, Emrys::splitAlongRoot(mixture[0].component, root, Emrys::SplitCounts<Linear<2>>{3, 2}));
    EXPECT_EQ(mixture.size(), 7);
    auto const after = mixture.toDensity().value().moments();
    EXPECT_LT((after.mean() - before.mean()).norm(), 1e-12);
    EXPECT_LT((after.covarianceLower() - before.covarianceLower()).norm(), 1e-12);
    EXPECT_NEAR(mixture.logTotalWeight().value(), 0.0, 1e-12);
}
