// The hidden Markov model smoother ([smoothing], [emissions]). Over a CategoricalHistory, the smoother, its
// transition posteriors, and its Viterbi path match enumeration of every value sequence, for a discrete chain and
// for a Markov-modulated Poisson process, are certain under identity emissions, agree between fixed-lag and
// fixed-interval, keep a value improbable beyond the scalar's range, break ties to the lowest value, and match
// plain-Eigen smoothing on each axis. Headers: Smoothers/CategoricalHistory.h, Filters/HiddenMarkovFilter.h,
// Distributions/Categorical.h, Distributions/ContinuousTimeMarkovChain.h, Models/Emission.h.

#include "Smoothers/smoothing_problem.h"

using namespace EmrysTest::Smoothing;

namespace
{

using Emrys::ArrivalInterval;
using Emrys::CategoricalHistory;
using Emrys::EmissionTable;
using Emrys::Finite;
using Emrys::HiddenMarkovFilter;

using Hidden = Finite<3>;
using Seen = Finite<2>;

Eigen::Matrix3d const hiddenTransitions{{0.8, 0.15, 0.05}, {0.1, 0.6, 0.3}, {0.25, 0.25, 0.5}};
Eigen::Matrix<double, 3, 2> const hiddenEmissions{{0.9, 0.1}, {0.4, 0.6}, {0.15, 0.85}};
Eigen::Vector3d const hiddenInitial{0.5, 0.3, 0.2};

// The observations at each of five steps: one at most steps, two at step 2, and none at step 3, so
// that the history records propagations with any number of updates between them.
std::array<std::vector<Eigen::Index>, 5> const hiddenObservations{{{0}, {1}, {1, 0}, {}, {1}}};

// The joint probability of the values x and the observations, the product of the initial
// probability, the transitions, and every observation's emission probability.
double
hiddenJoint(std::array<Eigen::Index, 5> const & x)
{
    double p = hiddenInitial(x[0]);
    for (std::size_t k = 0; k < 5; ++k)
    {
        if (k > 0)
        {
            p *= hiddenTransitions(x[k - 1], x[k]);
        }
        for (Eigen::Index const z : hiddenObservations[k])
        {
            p *= hiddenEmissions(x[k], z);
        }
    }
    return p;
}

// Every sequence of five values in Hidden, the first varying slowest.
std::vector<std::array<Eigen::Index, 5>>
everyHiddenSequence()
{
    auto sequences = std::vector<std::array<Eigen::Index, 5>>{};
    for (int code = 0; code < 243; ++code)
    {
        auto x = std::array<Eigen::Index, 5>{};
        int rest = code;
        for (std::size_t k = 5; k > 0; --k)
        {
            x[k - 1] = rest % 3;
            rest /= 3;
        }
        sequences.push_back(x);
    }
    return sequences;
}

}  // namespace

// Over the five steps, the forward pass, the smoother, the pairwise transition posteriors, and
// Viterbi all match brute-force enumeration of the 243 value sequences: the log-evidence is the
// log of the total joint probability, each smoothed distribution is a marginal of the normalized
// joint, each transition posterior a pairwise marginal, and the most probable sequence is the
// joint's argmax with its normalized probability. The tolerances are rounding over a few dozen
// products and sums.
TEST(Smoothing, HiddenMarkovSmootherMatchesEnumeration)
{
    auto const hiddenChain = MarkovChain<Hidden>::create(hiddenTransitions).value();
    auto const table = EmissionTable<Hidden, Seen>::create(hiddenEmissions).value();
    auto filter = HiddenMarkovFilter{hiddenChain, CategoricalParams<Hidden>::fromWeights(Hidden{}, hiddenInitial)};
    auto history = CategoricalHistory<Hidden>{};
    for (std::size_t k = 0; k < 5; ++k)
    {
        if (k > 0)
        {
            history.push(filter.propagateJoint());
        }
        for (Eigen::Index const z : hiddenObservations[k])
        {
            ASSERT_TRUE(filter.update(table.observe(z)));
        }
    }
    history.smooth(filter.state());
    auto const path = mostProbableSequence(history, filter.state());

    double total = 0;
    double best = 0;
    auto argmax = std::array<Eigen::Index, 5>{};
    auto marginals = std::array<Eigen::Vector3d, 5>{};
    marginals.fill(Eigen::Vector3d::Zero());
    auto pairs = std::array<Eigen::Matrix3d, 4>{};
    pairs.fill(Eigen::Matrix3d::Zero());
    for (auto const & x : everyHiddenSequence())
    {
        double const p = hiddenJoint(x);
        total += p;
        if (p > best)
        {
            best = p;
            argmax = x;
        }
        for (std::size_t k = 0; k < 5; ++k)
        {
            marginals[k](x[k]) += p;
            if (k < 4)
            {
                pairs[k](x[k], x[k + 1]) += p;
            }
        }
    }

    EXPECT_NEAR(filter.logEvidence(), std::log(total), 1e-13);
    ASSERT_EQ(history.size(), 4);
    std::size_t k = 0;
    for (auto step = history.begin(); step != history.end(); ++step, ++k)
    {
        EXPECT_TRUE(step->smoothed.logWeights().exp().matrix().isApprox(marginals[k] / total, 1e-13)) << "step " << k;
        auto const & next = std::next(step) == history.end() ? filter.state() : std::next(step)->smoothed;
        EXPECT_TRUE(transitionPosterior(step->joint, next).isApprox(pairs[k] / total, 1e-13)) << "step " << k;
    }
    EXPECT_TRUE(filter.state().toDensity().value().probabilities().matrix().isApprox(marginals[4] / total, 1e-13));

    ASSERT_EQ(path.values.size(), 5U);
    for (std::size_t s = 0; s < 5; ++s)
    {
        EXPECT_EQ(path.values[s], argmax[s]) << "step " << s;
    }
    EXPECT_NEAR(path.logProbability, std::log(best / total), 1e-13);
}

// With an identity emission table every value is observed, so the smoothed distributions are
// certain of the true values, Viterbi returns them, and their sequence has probability one.
TEST(Smoothing, HiddenMarkovSmootherWithIdentityEmissionsIsCertain)
{
    using Space = Finite<4>;
    auto const fourChain = MarkovChain<Space>::persistent(0.6);
    auto const identity = EmissionTable<Space, Space>::create(Eigen::Matrix4d::Identity()).value();
    auto filter = HiddenMarkovFilter{fourChain};
    auto history = CategoricalHistory<Space>{};
    auto const truth = std::array<Eigen::Index, 8>{0, 0, 2, 2, 2, 1, 3, 3};
    for (std::size_t k = 0; k < truth.size(); ++k)
    {
        if (k > 0)
        {
            history.push(filter.propagateJoint());
        }
        ASSERT_TRUE(filter.update(identity.observe(truth[k])));
    }
    history.smooth(filter.state());
    std::size_t k = 0;
    for (auto const & step : history)
    {
        EXPECT_DOUBLE_EQ(step.smoothed.toDensity().value().probability(truth[k++]), 1.0);
    }
    auto const path = mostProbableSequence(history, filter.state());
    ASSERT_EQ(path.values.size(), truth.size());
    for (std::size_t s = 0; s < truth.size(); ++s)
    {
        EXPECT_EQ(path.values[s], truth[s]);
    }
    EXPECT_NEAR(path.logProbability, 0.0, 1e-15);
}

// A value the chain never enters, and which the run doesn't start in, has probability zero at every
// step, smoothed too, and the Viterbi path never passes through it.
TEST(Smoothing, AValueNeverEnteredIsNeverOnThePath)
{
    auto const closed = Eigen::Matrix3d{{0.7, 0.3, 0.0}, {0.4, 0.6, 0.0}, {0.5, 0.5, 0.0}};
    auto const table = EmissionTable<Hidden, Seen>::create(hiddenEmissions).value();
    auto filter = HiddenMarkovFilter{
        MarkovChain<Hidden>::create(closed).value(),
        CategoricalParams<Hidden>::fromWeights(Hidden{}, Eigen::Vector3d{0.5, 0.5, 0.0})
    };
    auto history = CategoricalHistory<Hidden>{};
    auto const observations = std::array<Eigen::Index, 4>{1, 1, 0, 1};
    for (std::size_t k = 0; k < observations.size(); ++k)
    {
        if (k > 0)
        {
            history.push(filter.propagateJoint());
        }
        ASSERT_TRUE(filter.update(table.observe(observations[k])));
    }
    history.smooth(filter.state());
    for (auto const & step : history)
    {
        EXPECT_EQ(step.smoothed.toDensity().value().probability(2), 0.0);
    }
    auto const path = mostProbableSequence(history, filter.state());
    ASSERT_EQ(path.values.size(), observations.size());
    for (Eigen::Index const value : path.values)
    {
        EXPECT_NE(value, 2);
    }
    EXPECT_TRUE(std::isfinite(path.logProbability));
}

// A three-step fixed-lag window ends with the same steps as an unbounded history over the same
// run, smoothed the same, so their estimates are bit-identical: the window's backward pass starts
// from the same filtered state and reads the same joints. Its Viterbi path over the window is the
// most probable one of those values alone, with the earlier ones summed out, so it need not be the
// tail of the full path; the test checks only that it has the window's length.
TEST(Smoothing, HiddenMarkovFixedLagMatchesFixedIntervalOverTheWindow)
{
    auto const hiddenChain = MarkovChain<Hidden>::create(hiddenTransitions).value();
    auto const table = EmissionTable<Hidden, Seen>::create(hiddenEmissions).value();
    auto filter = HiddenMarkovFilter{hiddenChain, CategoricalParams<Hidden>::fromWeights(Hidden{}, hiddenInitial)};
    auto full = CategoricalHistory<Hidden>{};
    auto window = CategoricalHistory<Hidden>{Lag{3}};
    auto const observations = std::array<Eigen::Index, 10>{0, 1, 1, 0, 0, 1, 0, 1, 1, 1};
    for (std::size_t k = 0; k < observations.size(); ++k)
    {
        if (k > 0)
        {
            auto joint = filter.propagateJoint();
            full.push(joint);
            window.push(std::move(joint));
        }
        ASSERT_TRUE(filter.update(table.observe(observations[k])));
    }
    full.smooth(filter.state());
    window.smooth(filter.state());
    ASSERT_EQ(window.size(), 3);
    auto fullStep = std::prev(full.end(), 3);
    for (auto const & step : window)
    {
        EXPECT_TRUE((step.smoothed.logWeights() == fullStep->smoothed.logWeights()).all());
        ++fullStep;
    }
    EXPECT_EQ(mostProbableSequence(window, filter.state()).values.size(), 4U);
}

namespace
{

// The backward step over one joint written by hand, with a value that the filtered distribution
// gives e^far, for a far below the logarithm of the scalar's smallest normal number. The filter's
// own propagation can't make such a joint: it exponentiates its weights about the largest, which
// gives that value none.
template <typename Scalar>
void
expectTheBackwardStepKeepsAnImprobableValue(Scalar far, Scalar tolerance)
{
    using Pair = Finite<2>;
    using Array2 = Eigen::Array<Scalar, 2, 1>;
    using Matrix2 = Eigen::Matrix<Scalar, 2, 2>;
    using Joint = Emrys::CategoricalPropagatedJoint<Pair, Scalar>;
    auto const categorical = [](Scalar first, Scalar second) {
        return CategoricalParams<Pair, Scalar>{Pair{}, Array2{first, second}};
    };
    Scalar const logHalf = std::log(Scalar(0.5));

    // Value 0 at the start has e^far and moves to either value; value 1 moves to value 0 alone. The
    // propagation K^T f is 1 and 0.5 e^far, and the smoothed distribution at the end is 0.5 and 0.5,
    // so value 1 at the end, which only value 0 reaches, is as likely as value 0. With every term
    // in logs, xi_01 = f_0 K_01 s_1 / p_1 = 0.5, xi_10 = f_1 K_10 s_0 / p_0 = 0.5, xi_00 =
    // 0.25 e^far, and xi_11 = 0: the smoothed distribution at the start is 0.5 and 0.5. Dividing
    // every ratio s_j / p_j by the largest, e^-far, left value 1's row with nothing.
    auto const reached = Joint{
        categorical(far, Scalar(0)),
        categorical(Scalar(0), logHalf + far),
        Matrix2{{Scalar(0.5), Scalar(0.5)}, {Scalar(1), Scalar(0)}}
    };
    auto const even = categorical(logHalf, logHalf);
    auto const smoothed = Emrys::smoothStep(reached, even);
    EXPECT_NEAR(smoothed.logWeights()(0), logHalf, tolerance);
    EXPECT_NEAR(smoothed.logWeights()(1), logHalf, tolerance);
    Matrix2 const posterior = Emrys::transitionPosterior(reached, even);
    EXPECT_TRUE(posterior.isApprox(Matrix2{{Scalar(0), Scalar(0.5)}, {Scalar(0.5), Scalar(0)}}, tolerance));

    // A value improbable at both ends of the step: value 1 has e^far at the start and stays with
    // probability 0.7, the propagation gives it 0.7 e^far, and an update leaves it 0.7 e^(far - 5).
    // Its smoothed probability at the start is f_1 (K_10 s_0 / p_0 + K_11 s_1 / p_1) =
    // e^far (0.3 + 0.7 e^-5), which no probability in the scalar holds and its logarithm does.
    Scalar const logStay = std::log(Scalar(0.7));
    auto const stayed = Joint{
        categorical(Scalar(0), far),
        categorical(Scalar(0), logStay + far),
        Matrix2{{Scalar(1), Scalar(0)}, {Scalar(0.3), Scalar(0.7)}}
    };
    auto const unlikely = categorical(Scalar(0), logStay + far - Scalar(5));
    auto const improbable = Emrys::smoothStep(stayed, unlikely);
    EXPECT_NEAR(improbable.logWeights()(0), Scalar(0), tolerance);
    EXPECT_NEAR(
        improbable.logWeights()(1),
        far + std::log(Scalar(0.3) + Scalar(0.7) * std::exp(Scalar(-5))),
        -far * tolerance
    );
    Matrix2 const certain = Emrys::transitionPosterior(stayed, unlikely);
    EXPECT_TRUE(certain.isApprox(Matrix2{{Scalar(1), Scalar(0)}, {Scalar(0), Scalar(0)}}, tolerance));
}

}  // namespace

// smoothStep() and transitionPosterior() keep a value improbable beyond the scalar's range, in
// double at e^-900 and in float at e^-100, where they once returned a smoothed distribution of 1
// and 0 for one of 0.5 and 0.5, and a transition posterior of NaN. The expected values are worked
// out by hand in the function's comments; the tolerance is rounding over a few terms.
TEST(Smoothing, HiddenMarkovBackwardStepKeepsAValueImprobableBeyondTheScalarsRange)
{
    expectTheBackwardStepKeepsAnImprobableValue<double>(-900.0, 1e-13);
    expectTheBackwardStepKeepsAnImprobableValue<float>(-100.0f, 1e-5f);
}

// Ties go to the lowest value, as mostProbableSequence() documents, in each of its two maximizations.
// Over one step with uniform transitions: with equal filtered weights at the start, the values at the
// end tie over their predecessors, and the best predecessor is value 0; with unequal ones at the
// start and equal ones at the end, the final values tie and the sequence ends at value 0. The
// log-probability of each is worked out by hand.
TEST(Smoothing, MostProbableSequenceBreaksTiesToTheLowestValue)
{
    using Pair = Finite<2>;
    using Joint = Emrys::CategoricalPropagatedJoint<Pair, double>;
    auto const categorical = [](double first, double second) {
        return CategoricalParams<Pair>::fromWeights(Pair{}, Eigen::Array2d{first, second});
    };
    auto const uniform = Eigen::Matrix2d{{0.5, 0.5}, {0.5, 0.5}};

    // The predecessors tie, the final values do not: the posterior of the end is 0.8 and 0.2.
    auto inner = CategoricalHistory<Pair>{};
    inner.push(Joint{categorical(0.5, 0.5), categorical(0.5, 0.5), uniform});
    auto const first = mostProbableSequence(inner, categorical(0.8, 0.2));
    ASSERT_EQ(first.values.size(), 2U);
    EXPECT_EQ(first.values[0], 0);
    EXPECT_EQ(first.values[1], 0);
    EXPECT_NEAR(first.logProbability, std::log(0.5 * 0.5 * (0.8 / 0.5)), 1e-14);

    // The final values tie, the predecessors do not: the start is 0.75 and 0.25.
    auto final = CategoricalHistory<Pair>{};
    final.push(Joint{categorical(0.75, 0.25), categorical(0.5, 0.5), uniform});
    auto const second = mostProbableSequence(final, categorical(0.5, 0.5));
    ASSERT_EQ(second.values.size(), 2U);
    EXPECT_EQ(second.values[0], 0);
    EXPECT_EQ(second.values[1], 0);
    EXPECT_NEAR(second.logProbability, std::log(0.75 * 0.5), 1e-14);
}

// A window of one step, Lag{1}, holds the newest step, and its smoothed distribution is the fixed-interval
// pass's last. Each full push() splices the list's only node onto itself and refills it, and the step in
// it is the filtered distribution until smooth() runs again. smooth() of an empty history does nothing.
TEST(Smoothing, HiddenMarkovWindowOfOneStepHoldsTheNewestStep)
{
    auto const hiddenChain = MarkovChain<Hidden>::create(hiddenTransitions).value();
    auto const table = EmissionTable<Hidden, Seen>::create(hiddenEmissions).value();
    auto filter = HiddenMarkovFilter{hiddenChain, CategoricalParams<Hidden>::fromWeights(Hidden{}, hiddenInitial)};
    auto full = CategoricalHistory<Hidden>{};
    auto single = CategoricalHistory<Hidden>{Lag{1}};
    auto const observations = std::array<Eigen::Index, 6>{0, 1, 1, 0, 0, 1};
    for (std::size_t k = 0; k < observations.size(); ++k)
    {
        if (k > 0)
        {
            auto joint = filter.propagateJoint();
            full.push(joint);
            single.push(std::move(joint));
            // Before smooth(), the newest step's smoothed distribution is its filtered one, in a node
            // that smooth() filled at an earlier step as in a new one.
            EXPECT_TRUE((single.back().smoothed.logWeights() == single.back().joint.filtered.logWeights()).all());
            EXPECT_EQ(single.size(), 1);
        }
        ASSERT_TRUE(filter.update(table.observe(observations[k])));
        if (k > 0)
        {
            single.smooth(filter.state());
        }
    }
    full.smooth(filter.state());
    single.smooth(filter.state());
    EXPECT_TRUE((single.back().smoothed.logWeights() == full.back().smoothed.logWeights()).all());
    EXPECT_TRUE((single.back().joint.filtered.logWeights() == full.back().joint.filtered.logWeights()).all());

    auto empty = CategoricalHistory<Hidden>{};
    empty.smooth(filter.state());
    EXPECT_TRUE(empty.empty());
    EXPECT_EQ(mostProbableSequence(empty, filter.state()).values.size(), 1U);
}

// transitionPosterior() of a step in which one value has no probability before or after it: the value's
// row and column are zero, the rest sums to one, and the row sums are smoothStep() and the column sums
// the smoothed distribution at the end. Its smoothed probability there is zero, which the ratios take as
// zero without reading the propagation's.
TEST(Smoothing, HiddenMarkovTransitionPosteriorOfAValueWithoutProbability)
{
    using Triple = Finite<3>;
    using Joint = Emrys::CategoricalPropagatedJoint<Triple, double>;
    auto const categorical = [](Eigen::Array3d const & weights) {
        return CategoricalParams<Triple>::fromWeights(Triple{}, weights);
    };
    auto const transitions = Eigen::Matrix3d{{0.5, 0.5, 0.0}, {0.25, 0.75, 0.0}, {0.3, 0.3, 0.4}};
    auto const filtered = Eigen::Array3d{0.5, 0.5, 0.0};
    Eigen::Array3d const propagated = (transitions.transpose() * filtered.matrix()).array();
    auto const joint = Joint{categorical(filtered), categorical(propagated), transitions};
    auto const next = categorical(Eigen::Array3d{0.2, 0.8, 0.0});

    auto const posterior = Emrys::transitionPosterior(joint, next);
    EXPECT_NEAR(posterior.sum(), 1.0, 1e-14);
    EXPECT_EQ(posterior.row(2).sum(), 0.0);
    EXPECT_EQ(posterior.col(2).sum(), 0.0);
    // xi_ij = f_i K_ij s_j / p_j with p = (0.375, 0.625, 0).
    EXPECT_NEAR(posterior(0, 0), 0.5 * 0.5 * 0.2 / 0.375, 1e-14);
    EXPECT_NEAR(posterior(1, 1), 0.5 * 0.75 * 0.8 / 0.625, 1e-14);
    auto const smoothed = Emrys::smoothStep(joint, next);
    Eigen::Array3d const rows = posterior.rowwise().sum().array();
    EXPECT_TRUE(rows.isApprox(smoothed.logWeights().exp(), 1e-13));
    Eigen::Array3d const columns = posterior.colwise().sum().transpose().array();
    EXPECT_TRUE(columns.isApprox(Eigen::Array3d{0.2, 0.8, 0.0}, 1e-13));
}

// transitionPosterior() over the sub-stochastic step of a Markov-modulated Poisson process, whose
// rows of the transitions sum to less than one: its entries still sum to one, its row sums are the
// smoothed distribution at the step's start and its column sums the one at its end, at every step.
TEST(Smoothing, ModulatedPoissonTransitionPosteriorsKeepTheirSums)
{
    struct Quiet
    {};

    struct Busy
    {};

    struct Regime : Emrys::Named<Quiet, Busy>
    {};

    auto const generator = Eigen::Matrix2d{{-0.4, 0.4}, {1.1, -1.1}};
    auto const rates = Eigen::Array2d{0.5, 6.0};
    auto const gaps = std::array<double, 5>{0.37, 1.12, 0.05, 2.4, 0.81};
    auto filter = HiddenMarkovFilter{
        ContinuousTimeMarkovChain<Regime>::create(generator).value(),
        CategoricalParams<Regime>::fromWeights(Regime{}, Eigen::Vector2d{0.7, 0.3})
    };
    auto history = CategoricalHistory<Regime>{};
    for (std::size_t k = 0; k < gaps.size(); ++k)
    {
        auto joint = filter.propagateJoint(gaps[k], ArrivalInterval<Regime>{rates, k + 1 < gaps.size()});
        ASSERT_TRUE(joint);
        EXPECT_GT(std::abs(joint->transitions.row(0).sum() - 1.0), 0.01);
        history.push(std::move(*joint));
    }
    history.smooth(filter.state());
    // Walk the steps back, each against the distribution after it.
    auto after = filter.state();
    for (auto step = history.end(); step != history.begin();)
    {
        --step;
        Eigen::Matrix2d const posterior = Emrys::transitionPosterior(step->joint, after);
        EXPECT_NEAR(posterior.sum(), 1.0, 1e-13);
        EXPECT_TRUE(
            Eigen::Vector2d{posterior.rowwise().sum()}.isApprox(step->smoothed.logWeights().exp().matrix(), 1e-12)
        );
        EXPECT_TRUE(
            Eigen::Vector2d{posterior.colwise().sum().transpose()}
                .isApprox(after.toDensity().value().probabilities().matrix(), 1e-12)
        );
        after = step->smoothed;
    }
}

namespace
{

struct Wet
{};

struct Dry
{};

struct Weather : Named<Wet, Dry>
{};

struct Hot
{};

struct Cold
{};

struct Temperature : Named<Hot, Cold>
{};

using Climate = Emrys::DiscreteProduct<Weather, Temperature>;

// A hidden space of four values, with the scalar, and whether its cardinality is known at run time.
template <typename Space_, typename Scalar_, bool Runtime_>
struct CategoricalAxis
{
    using Space = Space_;
    using Scalar = Scalar_;

    static Space
    space()
    {
        if constexpr (Runtime_)
        {
            return Space{4};
        }
        else
        {
            return Space{};
        }
    }
};

template <typename Axis>
class CategoricalHistoryAxes : public ::testing::Test
{};

// Each axis once: the size kinds and a product space in double, and float on the fixed size.
using CategoricalAxes = ::testing::Types<
    CategoricalAxis<Finite<4>, double, false>,
    CategoricalAxis<Finite<Eigen::Dynamic>, double, true>,
    CategoricalAxis<Finite<Eigen::Dynamic, 6>, double, true>,
    CategoricalAxis<Climate, double, false>,
    CategoricalAxis<Finite<4>, float, false>>;
TYPED_TEST_SUITE(CategoricalHistoryAxes, CategoricalAxes);

}  // namespace

// The history, its smoothed distributions, and mostProbableSequence() over a fixed, a run-time, a
// bounded, and a product space of four values, and in float: the smoothed distributions match the
// forward-backward recursion in plain Eigen over the chain's matrix, and the most probable sequence
// matches enumeration of the 1024 sequences.
TYPED_TEST(CategoricalHistoryAxes, MatchPlainEigenSmoothing)
{
    using Space = typename TypeParam::Space;
    using Scalar = typename TypeParam::Scalar;
    using Vector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using Matrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;
    auto const hidden = TypeParam::space();
    auto const transitionChain = MarkovChain<Space, Scalar>::persistent(Scalar(0.7), hidden);
    Eigen::Matrix<double, 4, 2> emissionValues;
    emissionValues << 0.9, 0.1, 0.4, 0.6, 0.15, 0.85, 0.5, 0.5;
    Matrix const emission = emissionValues.template cast<Scalar>();
    auto const table = EmissionTable<Space, Finite<2>, Scalar>::create(Matrix{emission}, hidden).value();
    Eigen::Array<double, 4, 1> initialValues;
    initialValues << 0.4, 0.3, 0.2, 0.1;
    Eigen::Array<Scalar, Eigen::Dynamic, 1> const initialWeights = initialValues.template cast<Scalar>();
    auto filter =
        HiddenMarkovFilter{transitionChain, CategoricalParams<Space, Scalar>::fromWeights(hidden, initialWeights)};
    auto history = CategoricalHistory<Space, Scalar>{};
    auto const observations = std::array<Eigen::Index, 5>{0, 1, 1, 0, 1};
    for (std::size_t k = 0; k < observations.size(); ++k)
    {
        if (k > 0)
        {
            history.push(filter.propagateJoint());
        }
        ASSERT_TRUE(filter.update(table.observe(observations[k])));
    }
    history.smooth(filter.state());
    auto const path = mostProbableSequence(history, filter.state());

    Matrix const transitions = transitionChain.matrix();
    auto const normalized = [](Vector v) {
        return Vector{v / v.sum()};
    };
    auto alphas = std::vector<Vector>{};
    alphas.push_back(normalized(Vector{initialWeights.matrix().cwiseProduct(emission.col(observations[0]))}));
    for (std::size_t k = 1; k < observations.size(); ++k)
    {
        alphas.push_back(
            normalized(Vector{(transitions.transpose() * alphas.back()).cwiseProduct(emission.col(observations[k]))})
        );
    }
    auto betas = std::vector<Vector>(observations.size(), Vector::Ones(4));
    for (std::size_t k = observations.size() - 1; k > 0; --k)
    {
        betas[k - 1] = normalized(Vector{transitions * emission.col(observations[k]).cwiseProduct(betas[k])});
    }
    Scalar const tolerance = std::is_same_v<Scalar, float> ? Scalar(1e-5) : Scalar(1e-13);
    ASSERT_EQ(history.size(), 4);
    std::size_t k = 0;
    for (auto const & step : history)
    {
        Vector const expected = normalized(Vector{alphas[k].cwiseProduct(betas[k])});
        Vector const got = step.smoothed.logWeights().exp().matrix();
        EXPECT_LT((got - expected).norm(), tolerance) << "step " << k;
        ++k;
    }
    Vector const latest = filter.state().toDensity().value().probabilities().matrix();
    EXPECT_LT((latest - alphas.back()).norm(), tolerance);

    // Enumeration of the sequences, in double.
    Eigen::MatrixXd const p = transitions.template cast<double>();
    Eigen::MatrixXd const e = emission.template cast<double>();
    Eigen::VectorXd const w0 = initialWeights.matrix().template cast<double>();
    double total = 0;
    double best = 0;
    auto argmax = std::array<Eigen::Index, 5>{};
    for (int code = 0; code < 1024; ++code)
    {
        auto x = std::array<Eigen::Index, 5>{};
        int rest = code;
        for (std::size_t s = 5; s > 0; --s)
        {
            x[s - 1] = rest % 4;
            rest /= 4;
        }
        double joint = w0(x[0]) * e(x[0], observations[0]);
        for (std::size_t s = 1; s < 5; ++s)
        {
            joint *= p(x[s - 1], x[s]) * e(x[s], observations[s]);
        }
        total += joint;
        if (joint > best)
        {
            best = joint;
            argmax = x;
        }
    }
    ASSERT_EQ(path.values.size(), 5U);
    for (std::size_t s = 0; s < 5; ++s)
    {
        EXPECT_EQ(path.values[s], argmax[s]) << "step " << s;
    }
    double const pathTolerance = std::is_same_v<Scalar, float> ? 1e-4 : 1e-12;
    EXPECT_NEAR(double(path.logProbability), std::log(best / total), pathTolerance);
}

// The Markov-modulated Poisson process smoothed over a record of arrivals: the joints from
// propagateJoint(dt, interval) carry the step e^{(Q - Λ)τ} Λ divided by its total, so the smoother
// and Viterbi over them match enumeration of the chain's value at each of the ten epochs (the
// start, eight arrivals, and the end of the record), whose joint probability is
// π(x_0) Π_k M_k(x_k, x_{k+1}) with M_k the unnormalized step, evaluated with plain Eigen.
TEST(Smoothing, ModulatedPoissonSmootherMatchesEnumeration)
{
    struct Quiet
    {};

    struct Busy
    {};

    struct Regime : Emrys::Named<Quiet, Busy>
    {};

    auto const generator = Eigen::Matrix2d{{-0.4, 0.4}, {1.1, -1.1}};
    auto const rates = Eigen::Array2d{0.5, 6.0};
    auto const gaps = std::array<double, 9>{0.37, 1.12, 0.05, 2.4, 0.81, 0.3, 1.9, 0.14, 0.63};
    auto const regimeChain = ContinuousTimeMarkovChain<Regime>::create(generator).value();
    auto filter =
        HiddenMarkovFilter{regimeChain, CategoricalParams<Regime>::fromWeights(Regime{}, Eigen::Vector2d{0.7, 0.3})};
    auto history = CategoricalHistory<Regime>{};
    auto steps = std::array<Eigen::Matrix2d, 9>{};
    for (std::size_t k = 0; k < gaps.size(); ++k)
    {
        bool const arrival = k + 1 < gaps.size();
        auto joint = filter.propagateJoint(gaps[k], ArrivalInterval<Regime>{rates, arrival});
        ASSERT_TRUE(joint);
        history.push(std::move(*joint));
        steps[k] = (Eigen::Matrix2d{generator - Eigen::Matrix2d{rates.matrix().asDiagonal()}} * gaps[k]).exp();
        if (arrival)
        {
            steps[k] = steps[k] * rates.matrix().asDiagonal();
        }
    }
    history.smooth(filter.state());
    auto const path = mostProbableSequence(history, filter.state());

    double total = 0;
    double best = 0;
    int argmax = 0;
    auto marginals = std::array<Eigen::Vector2d, 10>{};
    marginals.fill(Eigen::Vector2d::Zero());
    for (int code = 0; code < 1024; ++code)
    {
        auto const value = [code](std::size_t k) {
            return Eigen::Index((code >> (9 - k)) & 1);
        };
        double p = value(0) == 0 ? 0.7 : 0.3;
        for (std::size_t k = 0; k < 9; ++k)
        {
            p *= steps[k](value(k), value(k + 1));
        }
        total += p;
        if (p > best)
        {
            best = p;
            argmax = code;
        }
        for (std::size_t k = 0; k < 10; ++k)
        {
            marginals[k](value(k)) += p;
        }
    }

    EXPECT_NEAR(filter.logEvidence(), std::log(total), 1e-11);
    std::size_t k = 0;
    for (auto const & step : history)
    {
        EXPECT_TRUE(step.smoothed.logWeights().exp().matrix().isApprox(marginals[k] / total, 1e-11)) << "epoch " << k;
        ++k;
    }
    EXPECT_TRUE(filter.state().toDensity().value().probabilities().matrix().isApprox(marginals[9] / total, 1e-11));
    ASSERT_EQ(path.values.size(), 10U);
    for (std::size_t s = 0; s < 10; ++s)
    {
        EXPECT_EQ(path.values[s], (argmax >> (9 - s)) & 1) << "epoch " << s;
    }
    EXPECT_NEAR(path.logProbability, std::log(best / total), 1e-11);
}

// A categorical history with no steps has nothing to smooth, and the most probable sequence of no steps is the
// latest state's most probable value, with its log-probability.
TEST(Smoothing, AnEmptyCategoricalHistoryHasNothingToSmooth)
{
    auto const latest = CategoricalParams<Hidden>::fromWeights(Hidden{}, Eigen::Vector3d{0.2, 0.5, 0.3});
    auto const path = mostProbableSequence(CategoricalHistory<Hidden>{}, latest);
    ASSERT_EQ(path.values.size(), 1U);
    EXPECT_EQ(path.values[0], 1);
    EXPECT_NEAR(path.logProbability, std::log(0.5), 1e-15);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A fixed-lag history keeps at least one step, so a lag of zero is refused.
TEST(SmoothingDeathTest, ACategoricalHistoryRefusesALagOfZero)
{
    EXPECT_DEATH(CategoricalHistory<Hidden>{Lag{0}}, "keeps at least one step");
}
#endif
