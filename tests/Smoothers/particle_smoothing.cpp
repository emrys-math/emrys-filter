// The particle smoothers ([smoothing]). Ancestor tracing over a ParticleHistory follows a genealogy written by
// hand, refuses two resamples between records, traces particles that were not resampled and through resamples to
// another count, on each axis, and on the affine problem is near the Kalman smoother at short lags while its paths
// collapse at long ones; backward simulation over the same record draws by the backward weights and is near it at
// every lag, closer with more particles and trajectories. Headers: Smoothers/ParticleHistory.h,
// Filters/ParticleFilter.h, Distributions/ParticleSet.h. The allocation cases are in allocation_particles.cpp, and
// the parallel tracing case in parallel_particles.cpp.

#include "Smoothers/smoothing_problem.h"

using namespace EmrysTest::Smoothing;

namespace
{

using Line = Linear<1>;
using Row4 = Eigen::Matrix<double, 1, 4>;

// A resampler that picks the ancestors it is given, so that a genealogy can be written by hand.
struct FixedAncestors
{
    std::array<Eigen::Index, 4> indices;

    void
    operator()(std::span<double const> /*weights*/, std::span<Eigen::Index> ancestors, auto & /*rng*/) const
    {
        std::ranges::copy(indices, ancestors.begin());
    }
};

// Four particles on a line through three recorded steps: a propagation adds ten to every particle,
// a resample with the ancestors 2 2 0 1 falls before the second record, none before the third, and
// one with the ancestors 3 3 3 0 after it. The set stores a bandwidth throughout. Returns the latest
// set, with unequal weights.
ParticleSet<Line>
recordGenealogy(auto & histories)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    set.setBandwidth(Eigen::Matrix<double, 1, 1>{0.5});
    auto const record = [&] {
        for (auto * history : histories)
        {
            history->push(set);
        }
    };
    auto const propagate = [&] {
        set.setStates((set.states().array() + 10.0).matrix());
    };
    record();  // step 0: 0 1 2 3
    propagate();
    EXPECT_TRUE(set.resample(rng, FixedAncestors{{2, 2, 0, 1}}));
    record();  // step 1: 12 12 10 11
    propagate();
    record();  // step 2: 22 22 20 21
    propagate();
    EXPECT_TRUE(set.resample(rng, FixedAncestors{{3, 3, 3, 0}}));  // latest: 31 31 31 32
    set.setLogWeights(Eigen::Array4d{-1.0, -2.0, -3.0, -4.0});
    return set;
}

}  // namespace

// Each particle's smoothed states are its genealogy, traced by hand: latest particle 0 (31) came
// from 21, which was 11 before the second record, which was a copy of step 0's particle 1; the
// last (32) came from 22, 12, and 2. Every step takes the latest weights and drops the filtered
// set's bandwidth, which isn't the smoothed set's. A two-step window traces the same newest two
// steps.
TEST(Smoothing, ParticleTrajectoriesFollowTheirGenealogy)
{
    auto history = ParticleHistory<Line>{};
    auto window = ParticleHistory<Line>{Lag{2}};
    auto histories = std::array<ParticleHistory<Line> *, 2>{&history, &window};
    ParticleSet<Line> const latest = recordGenealogy(histories);
    ASSERT_TRUE(history.front().particles.bandwidth());
    history.smooth(latest);
    window.smooth(latest);

    auto const expected = std::array<Row4, 3>{Row4{1, 1, 1, 2}, Row4{11, 11, 11, 12}, Row4{21, 21, 21, 22}};
    auto const resampled = std::array<bool, 3>{false, true, false};
    ASSERT_EQ(history.size(), 3);
    std::size_t k = 0;
    for (auto const & step : history)
    {
        EXPECT_EQ(step.resampled, resampled[k]) << "step " << k;
        EXPECT_EQ(step.smoothed.states(), expected[k]) << "step " << k;
        EXPECT_TRUE((step.smoothed.logWeights() == latest.logWeights()).all()) << "step " << k;
        EXPECT_FALSE(step.smoothed.bandwidth()) << "step " << k;
        ++k;
    }
    ASSERT_EQ(window.size(), 2);
    EXPECT_EQ(window.front().smoothed.states(), expected[1]);
    EXPECT_EQ(window.back().smoothed.states(), expected[2]);
}

// Onto a history that holds as many steps on another resource, a copy is copied into its steps, and a move is
// moved into them, since a polymorphic allocator stays with its history.
TEST(Smoothing, ParticleHistoryAssignsIntoTheStepsItHolds)
{
    using Pmr = std::pmr::polymorphic_allocator<>;
    using History = ParticleHistory<Line, double, Pmr>;
    auto first = std::pmr::monotonic_buffer_resource{};
    auto second = std::pmr::monotonic_buffer_resource{};
    auto const set = ParticleSet<Line, Emrys::SharedKernel, double, Pmr>{Line{}, Row4{0, 1, 2, 3}, Pmr{&first}};
    auto history = History{Pmr{&first}};
    history.push(set);
    history.push(set);
    auto assigned = History{history, Pmr{&second}};
    assigned = history;
    ASSERT_EQ(assigned.size(), 2);
    EXPECT_EQ(assigned.back().particles.states(), Row4(0, 1, 2, 3));
    auto source = History{history, Pmr{&first}};
    assigned = std::move(source);
    ASSERT_EQ(assigned.size(), 2);
    EXPECT_EQ(assigned.front().particles.states(), Row4(0, 1, 2, 3));

    // One step is assigned from another, copied and moved, as its members are.
    auto step = history.front();
    step = assigned.back();
    EXPECT_EQ(step.particles.states(), Row4(0, 1, 2, 3));
    auto taken = history.back();
    step = std::move(taken);
    EXPECT_EQ(step.smoothed.states(), Row4(0, 1, 2, 3));
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// Two resamples between records leave only the second's ancestors, so the history refuses them.
TEST(SmoothingDeathTest, ParticleHistoryRefusesTwoResamplesBetweenRecords)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    auto history = ParticleHistory<Line>{};
    history.push(set);
    ASSERT_TRUE(set.resample(rng));
    ASSERT_TRUE(set.resample(rng));
    EXPECT_DEATH(history.push(set), "at most one resample");
}
#endif

namespace
{

// A particle filter's run over runForward()'s fixes: the history of the particles before each
// propagation, smoothed by the latest particles, and how many times the effective sample size fell
// below half and they were resampled.
struct ParticleRun
{
    ParticleHistory<State> history;
    int resampled = 0;
};

ParticleRun
runParticles(unsigned seed, Eigen::Index count)
{
    auto rng = std::mt19937_64{seed};
    auto const initial = makeInitial();
    auto filter = ParticleFilter{
        makeModel(),
        ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), count, rng)}
    };
    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
    auto run = ParticleRun{};
    static_cast<void>(filter.update(makeFix(fixAt(0))));
    run.resampled += resampling(filter.state()).value() ? 1 : 0;
    for (int k = 1; k <= stepCount; ++k)
    {
        run.history.push(filter.state());
        filter.propagate(timeStep, rng);
        static_cast<void>(filter.update(makeFix(fixAt(k))));
        run.resampled += resampling(filter.state()).value() ? 1 : 0;
    }
    run.history.smooth(filter.state());
    return run;
}

// The number of distinct states in a smoothed set: the lineages that survive back to its step.
std::size_t
distinctStates(ParticleSet<State> const & smoothed)
{
    auto distinct = std::set<std::array<double, 4>>{};
    for (Eigen::Index j = 0; j < smoothed.size(); ++j)
    {
        auto const x = smoothed.state(j);
        distinct.insert({x(0), x(1), x(2), x(3)});
    }
    return distinct.size();
}

}  // namespace

// On the affine problem of runForward(), with 20,000 particles resampled when the effective sample
// size falls below half, the smoothed sets one to three steps back have the Kalman smoother's
// moments: each mean within 0.2 of its standard deviations and the covariance's trace within 10%,
// about twice the worst seen over 30 seeds (0.093 and 4.7%; Monte Carlo error carried through the
// resamples, not one step's standard error). Further back the paths collapse: the distinct states
// never grow going back, and eight steps back fewer than a tenth of the paths are distinct (650 to
// 750 over those seeds).
TEST(Smoothing, ParticleSmootherIsNearTheKalmanSmootherAtShortLags)
{
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto exact = GaussianHistory<State>{};
    exact.smooth(runForward(filter, exact));
    ParticleRun const run = runParticles(7, 20000);
    EXPECT_GT(run.resampled, 2);
    ASSERT_EQ(run.history.size(), stepCount);

    auto expected = exact.begin();
    std::size_t previous = 0;
    int k = 0;
    for (auto const & step : run.history)
    {
        std::size_t const distinct = distinctStates(step.smoothed);
        EXPECT_GE(distinct, previous) << "step " << k;
        previous = distinct;
        if (k >= stepCount - 3)
        {
            auto const moments = step.smoothed.moments();
            ASSERT_TRUE(moments);
            auto const & smoothed = expected->smoothed;
            Vector4 const error = (moments->mean() - smoothed.mean()).array().abs()
                                / smoothed.covarianceLower().diagonal().array().sqrt();
            EXPECT_LT(error.maxCoeff(), 0.2) << "step " << k;
            EXPECT_NEAR(moments->covarianceLower().trace() / smoothed.covarianceLower().trace(), 1.0, 0.1)
                << "step " << k;
        }
        ++expected;
        ++k;
    }
    EXPECT_LT(distinctStates(run.history.front().smoothed), std::size_t(2000));
}

// A history pushed before each auxiliary step [particle-steps] takes the resample that the step runs
// through the filter's held upkeep as the one resample between two records: over the fully adapted
// auxiliary step of runForward()'s fixes, resampled when the effective sample size falls below half,
// the smoothed sets one to three steps back have the Kalman smoother's moments within the tolerances
// of ParticleSmootherIsNearTheKalmanSmootherAtShortLags.
TEST(Smoothing, ParticleSmootherOverAuxiliaryStepsIsNearTheKalmanSmoother)
{
    auto kalman = KalmanFilter{makeModel(), makeInitial()};
    auto exact = GaussianHistory<State>{};
    exact.smooth(runForward(kalman, exact));
    auto rng = std::mt19937_64{7};
    auto resampling = std::mt19937_64{8};
    auto const initial = makeInitial();
    auto filter = ParticleFilter{
        makeModel(),
        ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), 20000, rng)},
        upkeep::whenEss(std::less{}, 0.5, upkeep::resample(resampling))
    };
    auto history = ParticleHistory<State>{};
    ASSERT_TRUE(filter.update(makeFix(fixAt(0))).has_value());
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.state());
        ASSERT_TRUE(filter.auxiliaryStep(timeStep, makeFix(fixAt(k)), rng).has_value());
    }
    EXPECT_GT(filter.state().resampleCount(), 2);
    history.smooth(filter.state());
    ASSERT_EQ(history.size(), stepCount);

    auto expected = exact.begin();
    int k = 0;
    for (auto const & step : history)
    {
        if (k >= stepCount - 3)
        {
            auto const moments = step.smoothed.moments();
            ASSERT_TRUE(moments);
            auto const & smoothed = expected->smoothed;
            Vector4 const error = (moments->mean() - smoothed.mean()).array().abs()
                                / smoothed.covarianceLower().diagonal().array().sqrt();
            EXPECT_LT(error.maxCoeff(), 0.2) << "step " << k;
            EXPECT_NEAR(moments->covarianceLower().trace() / smoothed.covarianceLower().trace(), 1.0, 0.1)
                << "step " << k;
        }
        ++expected;
        ++k;
    }
}

namespace
{

// The log-density of the affine step x_{k+1} = F x_k + w, w ~ N(0, Q), up to a constant, by hand.
struct AffineTransition
{
    Matrix4 f = transitionMatrix();
    Eigen::LLT<Matrix4> noise{
        Emrys::FixedStepModel{makeModel(), State{}, timeStep, Emrys::stepCaches<Emrys::StepCaches::Noise>}.noise()
    };

    template <typename From, typename To>
    double
    operator()(Eigen::MatrixBase<From> const & from, Eigen::MatrixBase<To> const & to) const
    {
        Vector4 const residual = to - f * from;
        return -0.5 * noise.matrixL().solve(residual).squaredNorm();
    }
};

// The record of one particle run smoothed two ways: by ancestor tracing and by backward simulation.
struct SmoothedTwice
{
    ParticleHistory<State> traced;
    ParticleHistory<State> simulated;
};

// Runs the particle filter of runParticles() and smooths its record by ancestor tracing and by
// backward simulation with draws trajectories.
SmoothedTwice
backwardSimulated(unsigned seed, Eigen::Index count, Eigen::Index draws)
{
    auto rng = std::mt19937_64{seed};
    auto const initial = makeInitial();
    auto filter = ParticleFilter{
        makeModel(),
        ParticleSet<State>{State{}, Emrys::drawSamples(initial.toDensity().value(), count, rng)}
    };
    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
    auto history = ParticleHistory<State>{};
    static_cast<void>(filter.update(makeFix(fixAt(0))));
    static_cast<void>(resampling(filter.state()));
    for (int k = 1; k <= stepCount; ++k)
    {
        history.push(filter.state());
        filter.propagate(timeStep, rng);
        static_cast<void>(filter.update(makeFix(fixAt(k))));
        static_cast<void>(resampling(filter.state()));
    }
    auto traced = history;
    traced.smooth(filter.state());
    history.smoothByBackwardSimulation(rng, filter.state(), draws, AffineTransition{});
    return {std::move(traced), std::move(history)};
}

// The largest error of a smoothed set's mean from the Kalman smoother's, in its standard
// deviations, and the ratio of their covariances' traces.
std::pair<double, double>
errorFrom(ParticleSet<State> const & particles, GaussianParams<State> const & smoothed)
{
    auto const moments = particles.moments();
    EXPECT_TRUE(moments);
    Vector4 const error =
        (moments->mean() - smoothed.mean()).array().abs() / smoothed.covarianceLower().diagonal().array().sqrt();
    return {error.maxCoeff(), moments->covarianceLower().trace() / smoothed.covarianceLower().trace()};
}

}  // namespace

// Backward simulation over three particles on a line in two recorded steps and a latest set, each
// with weights of its own, draws the pair of indices at the two steps with the probability that
// enumeration over the latest index gives (Särkkä 2013, Algorithm 11.2):
// P(i0, i1) = sum_i2 w2(i2) P(i1 | i2) P(i0 | i1), with P(i | j) proportional to w(i) p(x_j | x_i).
// An empty history is left as it is. 40,000 trajectories put each frequency within 0.01 of it, four times the largest
// standard error.
TEST(Smoothing, BackwardSimulationDrawsByTheBackwardWeights)
{
    using Row3 = Eigen::Matrix<double, 1, 3>;
    auto const makeSet = [](Row3 const & states, Eigen::Array3d const & weights) {
        auto set = ParticleSet<Line>{Line{}, states};
        set.setLogWeights(weights.log());
        return set;
    };
    auto const sets = std::array<ParticleSet<Line>, 3>{
        makeSet(Row3{0.0, 0.5, 1.5}, Eigen::Array3d{0.5, 0.3, 0.2}),
        makeSet(Row3{1.0, 1.4, 2.2}, Eigen::Array3d{0.2, 0.5, 0.3}),
        makeSet(Row3{2.1, 2.5, 3.0}, Eigen::Array3d{0.6, 0.3, 0.1})
    };
    auto const logTransition = [](auto const & from, auto const & to) {
        double const r = to(0) - from(0) - 1.0;
        return -0.5 * r * r / 0.25;
    };
    // A history with no steps has nothing to smooth.
    auto none = ParticleHistory<Line>{};
    auto unused = std::mt19937_64{3};
    none.smoothByBackwardSimulation(unused, sets[2], 10, logTransition);
    EXPECT_TRUE(none.empty());

    auto history = ParticleHistory<Line>{};
    history.push(sets[0]);
    history.push(sets[1]);
    auto rng = std::mt19937_64{3};
    Eigen::Index const draws = 40000;
    history.smoothByBackwardSimulation(rng, sets[2], draws, logTransition);

    // P(i | j) at step k, the backward weights toward particle j of step k + 1.
    auto const backward = [&](std::size_t k, Eigen::Index i, Eigen::Index j) {
        double total = 0;
        double chosen = 0;
        for (Eigen::Index m = 0; m < 3; ++m)
        {
            double const w = std::exp(sets[k].logWeights()(m) + logTransition(sets[k].state(m), sets[k + 1].state(j)));
            total += w;
            chosen += m == i ? w : 0.0;
        }
        return chosen / total;
    };
    auto exact = Eigen::Matrix3d{Eigen::Matrix3d::Zero()};
    for (Eigen::Index i2 = 0; i2 < 3; ++i2)
    {
        for (Eigen::Index i1 = 0; i1 < 3; ++i1)
        {
            for (Eigen::Index i0 = 0; i0 < 3; ++i0)
            {
                exact(i0, i1) += std::exp(sets[2].logWeights()(i2)) * backward(1, i1, i2) * backward(0, i0, i1);
            }
        }
    }
    auto const indexOf = [](ParticleSet<Line> const & set, double x) {
        for (Eigen::Index i = 0; i < set.size(); ++i)
        {
            if (set.state(i)(0) == x)
            {
                return i;
            }
        }
        return Eigen::Index(-1);
    };
    auto frequency = Eigen::Matrix3d{Eigen::Matrix3d::Zero()};
    ParticleSet<Line> const & first = history.front().smoothed;
    ParticleSet<Line> const & second = history.back().smoothed;
    ASSERT_EQ(first.size(), draws);
    for (Eigen::Index s = 0; s < draws; ++s)
    {
        Eigen::Index const i0 = indexOf(sets[0], first.state(s)(0));
        Eigen::Index const i1 = indexOf(sets[1], second.state(s)(0));
        ASSERT_TRUE(i0 >= 0 && i1 >= 0);
        frequency(i0, i1) += 1.0 / double(draws);
    }
    EXPECT_NEAR(exact.sum(), 1.0, 1e-12);
    EXPECT_LT((frequency - exact).cwiseAbs().maxCoeff(), 0.01) << "exact\n" << exact << "\nfrequency\n" << frequency;
    EXPECT_TRUE((first.logWeights() == first.logWeights()(0)).all());
}

// Backward simulation on the affine problem of runForward(), with the transition density by hand:
// with 2000 particles and 1000 trajectories every step's smoothed set is near the Kalman
// smoother's moments, each mean within 0.4 of its standard deviations and the covariance's trace
// within 30%, eight steps back too, the bound the filter's own Monte Carlo error at this count
// allows (0.27 seen at seed 7, where ancestor tracing at 20,000 particles stays within 0.1). Eight
// steps back it draws from more distinct particles than ancestor tracing of the same record keeps.
// With 150 particles and 75 trajectories the error summed over the steps is larger: the moments
// approach the smoother's as the counts grow.
TEST(Smoothing, BackwardSimulationApproachesTheKalmanSmootherAsTheCountsGrow)
{
    auto filter = KalmanFilter{makeModel(), makeInitial()};
    auto exact = GaussianHistory<State>{};
    exact.smooth(runForward(filter, exact));
    auto const totalError = [&](ParticleHistory<State> const & history, bool check) {
        double total = 0;
        auto expected = exact.begin();
        int k = 0;
        for (auto const & step : history)
        {
            auto const [error, traceRatio] = errorFrom(step.smoothed, expected->smoothed);
            total += error;
            if (check)
            {
                EXPECT_LT(error, 0.4) << "step " << k;
                EXPECT_NEAR(traceRatio, 1.0, 0.3) << "step " << k;
            }
            ++expected;
            ++k;
        }
        return total;
    };
    SmoothedTwice const many = backwardSimulated(7, 2000, 1000);
    ASSERT_EQ(many.simulated.size(), stepCount);
    EXPECT_EQ(many.simulated.front().smoothed.size(), 1000);
    EXPECT_GT(distinctStates(many.simulated.front().smoothed), distinctStates(many.traced.front().smoothed));
    double const manyError = totalError(many.simulated, true);
    double const fewError = totalError(backwardSimulated(7, 150, 75).simulated, false);
    EXPECT_GT(fewError, manyError);
}

namespace
{

// A resampler that picks the ancestors it is given, as many as the new set has.
struct ListedAncestors
{
    std::vector<Eigen::Index> indices;

    void
    operator()(std::span<double const> /*weights*/, std::span<Eigen::Index> ancestors, auto & /*rng*/) const
    {
        std::ranges::copy(indices, ancestors.begin());
    }
};

}  // namespace

// Particles that were not resampled since the newest record trace by the identity: the lineage starts as
// each latest particle's own index. Here the set is resampled once, before the second record, and
// propagated again after it with no resample before smooth(); the newest step is the latest particles'
// own states one propagation back, and the first is traced through the second's parents. With no
// resample at all, every step is the latest particles' own history. Before smooth() each step's smoothed
// set is its recorded one, also in the node a window of one step refills after a smooth().
TEST(Smoothing, ParticleHistoryTracesParticlesThatWereNotResampled)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    auto history = ParticleHistory<Line>{};
    auto single = ParticleHistory<Line>{Lag{1}};
    auto const record = [&] {
        history.push(set);
        single.push(set);
        EXPECT_EQ(single.back().smoothed.states(), set.states());
        EXPECT_TRUE((single.back().smoothed.logWeights() == set.logWeights()).all());
    };
    auto const propagate = [&] {
        set.setStates((set.states().array() + 10.0).matrix());
    };
    record();  // step 0: 0 1 2 3
    propagate();
    EXPECT_TRUE(set.resample(rng, FixedAncestors{{2, 2, 0, 1}}));
    record();  // step 1: 12 12 10 11
    single.smooth(set);
    propagate();
    set.setLogWeights(Eigen::Array4d{-1.0, -2.0, -3.0, -4.0});
    history.smooth(set);
    single.smooth(set);

    ASSERT_EQ(history.size(), 2);
    EXPECT_FALSE(history.front().resampled);
    EXPECT_TRUE(history.back().resampled);
    EXPECT_EQ(history.back().smoothed.states(), (Row4{12, 12, 10, 11}));
    EXPECT_EQ(history.front().smoothed.states(), (Row4{2, 2, 0, 1}));
    EXPECT_TRUE((history.back().smoothed.logWeights() == set.logWeights()).all());
    ASSERT_EQ(single.size(), 1);
    EXPECT_EQ(single.back().smoothed.states(), (Row4{12, 12, 10, 11}));

    // The window's one node, refilled by the next record, holds that step's own set again.
    single.push(set);
    EXPECT_EQ(single.back().smoothed.states(), set.states());
    EXPECT_FALSE(single.back().resampled);

    // No resample at all after the first record.
    auto never = ParticleHistory<Line>{};
    auto fixed = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    never.push(fixed);
    fixed.setStates((fixed.states().array() + 10.0).matrix());
    never.push(fixed);
    fixed.setStates((fixed.states().array() + 10.0).matrix());
    never.smooth(fixed);
    auto expected = std::array<Row4, 2>{Row4{0, 1, 2, 3}, Row4{10, 11, 12, 13}};
    std::size_t k = 0;
    for (auto const & step : never)
    {
        EXPECT_EQ(step.smoothed.states(), expected[k++]);
    }

    // Empty histories have nothing to smooth.
    auto empty = ParticleHistory<Line>{};
    empty.smooth(fixed);
    EXPECT_TRUE(empty.empty());
}

// A resample to another particle count between records: step 1 has six particles from step 0's four, and
// the latest set has two from step 1's six. The lineage is sized by the latest particles, the traced
// states by their count, and each step's smoothed set takes the latest weights.
TEST(Smoothing, ParticleHistoryTracesThroughResamplesToAnotherCount)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    auto history = ParticleHistory<Line>{};
    auto const propagate = [&] {
        set.setStates((set.states().array() + 10.0).matrix());
    };
    history.push(set);  // step 0: 0 1 2 3
    propagate();
    EXPECT_TRUE(set.resample(rng, 6, ListedAncestors{{0, 0, 1, 2, 3, 3}}));
    history.push(set);  // step 1: 10 10 11 12 13 13
    propagate();
    EXPECT_TRUE(set.resample(rng, 2, ListedAncestors{{5, 1}}));  // latest: 23 20
    set.setLogWeights(Eigen::Array2d{-1.0, -2.0});
    history.smooth(set);

    ASSERT_EQ(history.size(), 2);
    EXPECT_EQ(history.front().particles.size(), 4);
    EXPECT_EQ(history.back().particles.size(), 6);
    EXPECT_EQ(history.back().smoothed.states(), (Eigen::Matrix<double, 1, 2>{13, 10}));
    EXPECT_EQ(history.front().smoothed.states(), (Eigen::Matrix<double, 1, 2>{3, 0}));
    EXPECT_TRUE((history.front().smoothed.logWeights() == set.logWeights()).all());
    EXPECT_TRUE((history.back().smoothed.logWeights() == set.logWeights()).all());
}

namespace
{

// A resampler that picks the ancestors it is given, of any scalar, as many as the new set has.
struct GivenAncestors
{
    std::vector<Eigen::Index> indices;

    void
    operator()(auto const & /*weights*/, std::span<Eigen::Index> ancestors, auto & /*rng*/) const
    {
        std::ranges::copy(indices, ancestors.begin());
    }
};

// A space for the particle history, its scalar, and the value of particle j at record s: distinct for
// every pair. A value has the size of every value of the axis, two coordinates or a quaternion's
// four, even where the space's is set at run time: copied from a vector sized at run time, two floats
// go through Eigen's four-float store, which GCC 14 at -O2 warns reads past them.
template <typename Space_, typename Scalar_>
struct ParticleAxis
{
    using Space = Space_;
    using Scalar = Scalar_;
    using Vector = Eigen::Matrix<Scalar, std::is_same_v<Space, EmrysTest::UnitQuaternion<>> ? 4 : 2, 1>;

    static Space
    space()
    {
        if constexpr (std::is_same_v<Space, EmrysTest::UnitQuaternion<>>)
        {
            return Space{};
        }
        else if constexpr (Emrys::valueDimensionAtCompileTime<Space> == Eigen::Dynamic)
        {
            return Space{2};
        }
        else
        {
            return Space{};
        }
    }

    static Vector
    value(int s, int j)
    {
        if constexpr (std::is_same_v<Space, EmrysTest::UnitQuaternion<>>)
        {
            double const t = 4.0 * s + j;
            return EmrysTest::exponential(Eigen::Vector3d{0.1 * t + 0.05, 0.02 * (s + 1), -0.03 * j})
                .template cast<Scalar>();
        }
        else
        {
            return Vector{Scalar(10 * s + j), Scalar(-(10 * s + j))};
        }
    }
};

template <typename Axis>
class ParticleHistoryAxes : public ::testing::Test
{};

// Each axis once: a run-time size, float, and a manifold.
using ParticleAxes = ::testing::Types<
    ParticleAxis<Linear<2>, float>,
    ParticleAxis<Linear<Eigen::Dynamic>, double>,
    ParticleAxis<EmrysTest::UnitQuaternion<>, double>>;
TYPED_TEST_SUITE(ParticleHistoryAxes, ParticleAxes);

}  // namespace

// The genealogy of ParticleTrajectoriesFollowTheirGenealogy over a linear space of run-time size, over
// float, and over a quaternion, whose value dimension is four and difference dimension three: the
// history gathers value columns, so each smoothed state is the recorded state of the particle's
// ancestor, bit for bit, and each step takes the latest weights.
TYPED_TEST(ParticleHistoryAxes, TraceTheirGenealogy)
{
    using Axis = TypeParam;
    using Scalar = typename Axis::Scalar;
    using Space = typename Axis::Space;
    auto const space = Axis::space();
    auto const states = [&](int s) {
        auto result = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>{Axis::value(s, 0).size(), 4};
        for (int j = 0; j < 4; ++j)
        {
            result.col(j) = Axis::value(s, j);
        }
        return result;
    };
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Space, Emrys::SharedKernel, Scalar>{space, states(0)};
    auto history = ParticleHistory<Space, Scalar>{};
    history.push(set);
    EXPECT_TRUE(set.resample(rng, GivenAncestors{{2, 2, 0, 1}}));
    set.setStates(states(1));
    history.push(set);
    set.setStates(states(2));
    history.push(set);
    EXPECT_TRUE(set.resample(rng, GivenAncestors{{3, 3, 3, 0}}));
    set.setLogWeights(Eigen::Array<Scalar, 4, 1>{Scalar(-1), Scalar(-2), Scalar(-3), Scalar(-4)});
    history.smooth(set);

    // Latest particle i came from record 2's particle {3, 3, 3, 0}[i], which is record 1's with no resample
    // between them, which is record 0's particle {2, 2, 0, 1} of that.
    auto const lineage = std::array<std::array<int, 4>, 3>{{{1, 1, 1, 2}, {3, 3, 3, 0}, {3, 3, 3, 0}}};
    ASSERT_EQ(history.size(), 3);
    int s = 0;
    for (auto const & step : history)
    {
        for (int i = 0; i < 4; ++i)
        {
            EXPECT_TRUE(step.smoothed.states().col(i) == Axis::value(s, lineage[std::size_t(s)][std::size_t(i)]))
                << "step " << s << " particle " << i;
        }
        EXPECT_TRUE((step.smoothed.logWeights() == set.logWeights()).all());
        ++s;
    }
}

// A particle history with no steps has nothing to smooth.
TEST(Smoothing, AnEmptyParticleHistoryHasNothingToSmooth)
{
    auto particles = ParticleHistory<State>{};
    particles.smooth(ParticleSet<State>{State{}, Matrix4::Identity()});
    EXPECT_TRUE(particles.empty());
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG) && !defined(EIGEN_NO_DEBUG)
// A fixed-lag history keeps at least one step, so a lag of zero is refused.
TEST(SmoothingDeathTest, AParticleHistoryRefusesALagOfZero)
{
    EXPECT_DEATH(ParticleHistory<Line>{Lag{0}}, "keeps at least one step");
}

// A record whose resample count is below the one before, as when a copy of a resampled set follows
// the set, is refused. A particle count that differs from the record before, or from the one the
// history smooths to, without a resample between, is refused too.
TEST(SmoothingDeathTest, ParticleHistoryRefusesACountThatChangesWithoutAResample)
{
    auto rng = std::mt19937_64{1};
    auto set = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    ASSERT_TRUE(set.resample(rng));
    auto history = ParticleHistory<Line>{};
    history.push(set);
    ParticleSet<Line> const copy = set;
    ASSERT_EQ(copy.resampleCount(), 0);
    EXPECT_DEATH(history.push(copy), "at most one resample");

    auto never = ParticleHistory<Line>{};
    auto const four = ParticleSet<Line>{Line{}, Row4{0, 1, 2, 3}};
    never.push(four);
    auto const fewer = ParticleSet<Line>{Line{}, Eigen::Matrix<double, 1, 3>{0, 1, 2}};
    EXPECT_DEATH(never.push(fewer), "must be those of the step before");
    EXPECT_DEATH(never.smooth(fewer), "must be those of the newest step");
}
#endif
