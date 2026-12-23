// The resamplers of Core/Resampling.h ([upkeep]): Multinomial, Stratified, Systematic, and
// Residual draw offspring counts in proportion to the weights, never choose a zero-weight particle,
// and the low-variance ones keep each count within one of its expectation; the residual resampler's default,
// stratified remainder varies no more than a multinomial one [residual-remainder]. Each typed test runs over all
// four, the residual one with each remainder, with weights in double and in float, the two scalars a resampler takes.

#include <EmrysFilter/Core/Resampling.h>
#include <EmrysFilter/Core/Weights.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

#include "user_policies.h"

namespace resamplers = Emrys::resamplers;

namespace
{

static_assert(Emrys::Resampler<resamplers::Systematic, double, std::mt19937_64>);
static_assert(Emrys::Resampler<resamplers::Residual<resamplers::Systematic>, float, std::mt19937>);

// The resamplers that need storage sized by the counts take it as scratch; the others don't.
static_assert(Emrys::ResamplerWithScratch<resamplers::Multinomial, double, std::mt19937_64>);
static_assert(Emrys::ResamplerWithScratch<resamplers::Residual<>, double, std::mt19937_64>);
static_assert(Emrys::ResamplerWithScratch<resamplers::Residual<resamplers::Multinomial>, double, std::mt19937_64>);
static_assert(Emrys::ResamplerWithScratch<resamplers::Residual<resamplers::Systematic>, float, std::mt19937>);
static_assert(!Emrys::ResamplerWithScratch<resamplers::Stratified, double, std::mt19937_64>);
static_assert(!Emrys::ResamplerWithScratch<resamplers::Systematic, double, std::mt19937_64>);

// Unnormalized on purpose; index 2 and the last index have zero weight.
std::vector<double> const weights{0.8, 0.4, 0.0, 1.6, 0.2, 0.0};

constexpr double totalWeight = 3.0;

// The weights in Scalar.
template <typename Scalar>
std::vector<Scalar>
weightsIn()
{
    auto converted = std::vector<Scalar>{};
    for (double const w : weights)
    {
        converted.push_back(static_cast<Scalar>(w));
    }
    return converted;
}

template <typename R, typename Scalar = double>
std::vector<std::size_t>
countOffspring(R const & resampler, std::size_t m, std::uint64_t seed)
{
    auto rng = std::mt19937_64{seed};
    auto ancestors = std::vector<Eigen::Index>(m);
    std::vector<Scalar> const scaled = weightsIn<Scalar>();
    resampler(std::span<Scalar const>{scaled}, std::span<Eigen::Index>{ancestors}, rng);
    auto counts = std::vector<std::size_t>(weights.size(), 0);
    for (auto const a : ancestors)
    {
        EXPECT_GE(a, 0);
        EXPECT_LT(a, Eigen::Index(weights.size()));
        if (a >= 0 && a < Eigen::Index(weights.size()))
        {
            ++counts[std::size_t(a)];
        }
    }
    return counts;
}

template <typename R>
class ResamplerTest : public ::testing::Test
{};

using Resamplers = ::testing::Types<
    resamplers::Multinomial,
    resamplers::Stratified,
    resamplers::Systematic,
    resamplers::Residual<>,
    resamplers::Residual<resamplers::Multinomial>,
    resamplers::Residual<resamplers::Systematic>>;

}  // namespace

TYPED_TEST_SUITE(ResamplerTest, Resamplers);

// A resampler that takes scratch draws, from the same seed, the ancestors its three-argument form
// draws: the scratch holds what that form allocates and nothing else.
TYPED_TEST(ResamplerTest, ScratchFormDrawsTheSameAncestors)
{
    if constexpr (Emrys::ResamplerWithScratch<TypeParam, double, std::mt19937_64>)
    {
        constexpr std::size_t m = 7;
        auto const resampler = TypeParam{};
        auto plain = std::vector<Eigen::Index>(m);
        auto withScratch = std::vector<Eigen::Index>(m);
        auto scratch = std::vector<double>(weights.size() + m);
        auto rng = std::mt19937_64{11};
        resampler(std::span<double const>{weights}, std::span<Eigen::Index>{plain}, rng);
        rng = std::mt19937_64{11};
        resampler(
            std::span<double const>{weights},
            std::span<Eigen::Index>{withScratch},
            rng,
            std::span<double>{scratch}
        );
        EXPECT_EQ(plain, withScratch);
    }
}

// Over fifty seeds, no ancestor index has zero weight.
TYPED_TEST(ResamplerTest, NeverChoosesZeroWeight)
{
    for (std::uint64_t seed = 0; seed < 50; ++seed)
    {
        for (auto const & counts :
             {countOffspring<TypeParam, double>(TypeParam{}, 7, seed),
              countOffspring<TypeParam, float>(TypeParam{}, 7, seed)})
        {
            EXPECT_EQ(counts[2], 0u);
            EXPECT_EQ(counts[5], 0u);
        }
    }
}

// With 30,000 draws, each index's offspring count is within five binomial standard deviations of
// its expectation m p, plus one for rounding.
TYPED_TEST(ResamplerTest, OffspringProportionalToWeight)
{
    constexpr std::size_t m = 30000;
    for (auto const & counts :
         {countOffspring<TypeParam, double>(TypeParam{}, m, 1), countOffspring<TypeParam, float>(TypeParam{}, m, 1)})
    {
        for (std::size_t i = 0; i < weights.size(); ++i)
        {
            double const p = weights[i] / totalWeight;
            double const sigma = std::sqrt(double(m) * p * (1 - p));
            EXPECT_NEAR(double(counts[i]), double(m) * p, 5 * sigma + 1) << "index " << i;
        }
    }
}

// With one nonzero weight, every ancestor is that index.
template <typename R, typename Scalar>
void
checkSingleNonzeroWeight()
{
    auto const oneHot = std::vector<Scalar>{0, 0, 2};
    auto rng = std::mt19937_64{3};
    auto ancestors = std::vector<Eigen::Index>(5);
    R{}(std::span<Scalar const>{oneHot}, std::span<Eigen::Index>{ancestors}, rng);
    for (auto const a : ancestors)
    {
        EXPECT_EQ(a, 2);
    }
}

TYPED_TEST(ResamplerTest, SingleNonzeroWeight)
{
    checkSingleNonzeroWeight<TypeParam, double>();
    checkSingleNonzeroWeight<TypeParam, float>();
}

// Under a parallel policy the inversion caps each ancestor at the last particle of positive
// weight, found chunk by chunk; with the weight all in the first of three chunks, the later
// chunks find none, and no ancestor lands past the first.
TYPED_TEST(ResamplerTest, UnderAPolicyNeverChoosesAZeroWeight)
{
    auto spread = std::vector<double>(std::size_t(3 * Emrys::internal::chunkSize), 0.0);
    for (std::size_t i = 0; i < 10; ++i)
    {
        spread[i] = double(i + 1);
    }
    auto ancestors = std::vector<Eigen::Index>(500);
    auto rng = std::mt19937_64{3};
    TypeParam{}(EmrysTest::ThreadsPolicy{}, std::span<double const>{spread}, std::span<Eigen::Index>{ancestors}, rng);
    for (Eigen::Index const a : ancestors)
    {
        EXPECT_GE(a, 0);
        EXPECT_LT(a, 10);
    }
}

// Systematic resampling gives each index either the floor or the ceiling of its expected count, for
// every seed.
TEST(SystematicResampler, CountsAreFloorOrCeil)
{
    constexpr std::size_t m = 17;
    for (std::uint64_t seed = 0; seed < 50; ++seed)
    {
        auto const counts = countOffspring(resamplers::systematic(), m, seed);
        for (std::size_t i = 0; i < weights.size(); ++i)
        {
            double const expected = double(m) * weights[i] / totalWeight;
            EXPECT_GE(double(counts[i]), std::floor(expected)) << "index " << i;
            EXPECT_LE(double(counts[i]), std::ceil(expected)) << "index " << i;
        }
    }
}

// Residual resampling deterministically assigns the floor of each expected count before drawing the
// remainder, so no count falls below it.
TEST(ResidualResampler, CountsAtLeastFloor)
{
    constexpr std::size_t m = 17;
    for (std::uint64_t seed = 0; seed < 50; ++seed)
    {
        auto const counts = countOffspring(resamplers::residual(), m, seed);
        for (std::size_t i = 0; i < weights.size(); ++i)
        {
            EXPECT_GE(double(counts[i]), std::floor(double(m) * weights[i] / totalWeight)) << "index " << i;
        }
    }
}

// The residual resampler's default remainder is stratified [residual-remainder], whose conditional variance
// can only be lower than the multinomial remainder's (Douc, Cappé, and Moulines 2005, §3.3): over 4,000 seeds, the
// variance of each index's count is no greater with it, and their sum is lower.
TEST(ResidualResampler, AStratifiedRemainderVariesNoMoreThanAMultinomialOne)
{
    // 13 leaves three draws to the remainder, past its floors of 3, 1, 0, 6, 0, 0: with one draw
    // left, as 17 leaves, a stratified draw is a multinomial one.
    constexpr std::size_t m = 13;
    constexpr std::uint64_t seeds = 4000;
    auto const variances = [&](auto const & resampler) {
        auto sum = std::vector<double>(weights.size(), 0.0);
        auto squares = std::vector<double>(weights.size(), 0.0);
        for (std::uint64_t seed = 0; seed < seeds; ++seed)
        {
            auto const counts = countOffspring(resampler, m, seed);
            for (std::size_t i = 0; i < weights.size(); ++i)
            {
                sum[i] += double(counts[i]);
                squares[i] += double(counts[i]) * double(counts[i]);
            }
        }
        auto result = std::vector<double>(weights.size());
        for (std::size_t i = 0; i < weights.size(); ++i)
        {
            double const mean = sum[i] / double(seeds);
            result[i] = squares[i] / double(seeds) - mean * mean;
        }
        return result;
    };
    static_assert(std::is_same_v<decltype(resamplers::residual()), resamplers::Residual<resamplers::Stratified>>);
    auto const stratified = variances(resamplers::residual());
    auto const multinomial = variances(resamplers::residual(resamplers::multinomial()));
    double stratifiedTotal = 0.0;
    double multinomialTotal = 0.0;
    for (std::size_t i = 0; i < weights.size(); ++i)
    {
        // A tenth of a count squared covers the sampling error of 4,000 seeds.
        EXPECT_LE(stratified[i], multinomial[i] + 0.1) << "index " << i;
        stratifiedTotal += stratified[i];
        multinomialTotal += multinomial[i];
    }
    EXPECT_LT(stratifiedTotal, multinomialTotal);
}

// A single draw by its weights takes the last index of positive weight when the draw falls past
// their sum, as rounding can leave a normalized sum short of one; here the weights sum to a half
// and the draw is the largest the generator makes.
TEST(DrawIndex, PastTheSumTakesTheLastPositiveWeight)
{
    struct Largest
    {
        using result_type = std::uint64_t;

        static constexpr result_type
        min()
        {
            return 0;
        }

        static constexpr result_type
        max()
        {
            return ~result_type{0};
        }

        result_type
        operator()()
        {
            return max();
        }
    };

    std::vector<double> const halves{0.25, 0.25, 0.0};
    auto rng = Largest{};
    EXPECT_EQ(
        Emrys::internal::drawIndex<double>(
            3,
            [&](Eigen::Index i) {
                return halves[std::size_t(i)];
            },
            rng
        ),
        1
    );
}
