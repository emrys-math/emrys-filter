// Allocation control [allocation] for the particle filters: the particle filter, its fixed-lag smoother
// ([smoothing]), and the Rao-Blackwellized particle and point-mass filters over pmr states take
// their allocators and step within their resources after warm-up, with fixed-step models too
// [fixed-step-models], the particle filter under a user's policy that brings its memory, off the global heap
// [execution-policies], its steps that use the measurement and its Metropolis move [particle-steps], its
// propagation with an uncertain input from construction on, Roughen, the kernel density
// estimate, drawSample() and drawSampleWithLogDensity() between steps, a set drawn into its resource, and a Monte
// Carlo divergence from the estimate, every resampler, the prunes of the particle states, the Rao-Blackwellized states'
// collapsed(), and a batched likelihood widened by an uncertain input, whose dual numbers take the
// filter's scratch. Part of the allocation test target; the counters and fixtures are in allocation.h.

#include <EmrysFilter/Distributions/Conditionals.h>
#include <EmrysFilter/Distributions/Divergence.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/Mardia.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Smoothers/ParticleHistory.h>

#include <gtest/gtest.h>

#include "allocation.h"
#include "user_policies.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory_resource>
#include <optional>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

using namespace EmrysTest::Allocation;

using Emrys::FixedStepModel;
using Emrys::Lag;
using Emrys::ParticleFilter;
using Emrys::ParticleHistory;
using Emrys::ParticleSet;
using Emrys::PerPointCovariance;
using Emrys::RandomWalk;
using Emrys::RbParticleFilter;
using Emrys::RbPointMassFilter;
using Emrys::regularGrid;
using Emrys::SharedCovariance;
using Emrys::SharedKernel;

namespace resamplers = Emrys::resamplers;
namespace upkeep = Emrys::upkeep;

template <typename Model, typename Propagate>
void
expectParticleFilterStepsWithinItsResource(Model const & model, Propagate const & propagate)
{
    auto resource = CountingResource{arenaBytes};
    auto const allocator = Pmr{&resource};
    auto rng = std::mt19937_64{1};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), particleCount, rng),
        allocator
    };
    particles.setCapacity(particleCount);
    auto filter = ParticleFilter{model, std::move(particles)};
    EXPECT_EQ(filter.get_allocator(), allocator);

    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
    expectStepsAllocateNothing(
        [&](int k) {
            propagate(filter, rng);
            static_cast<void>(filter.update(makeFix(fixAt(k))));
            static_cast<void>(resampling(filter.state()));
        },
        &resource
    );
    EXPECT_EQ(filter.state().size(), particleCount);
}

// A ParticleFilter over a pmr ParticleSet with a set capacity takes its allocator, and propagate,
// update, and resampling allocate nothing after warm-up, with a fixed-step model too.
TEST(Allocation, ParticleFilterStepsWithinItsResource)
{
    expectParticleFilterStepsWithinItsResource(makeModel(), [](auto & filter, auto & rng) {
        filter.propagate(timeStep, rng);
    });
    expectParticleFilterStepsWithinItsResource(
        FixedStepModel{makeModel(), State{}, timeStep},
        [](auto & filter, auto & rng) {
            filter.propagate(rng);
        }
    );
}

namespace
{

// Constant velocity as a batched function, with continuous noise on the velocity.
auto
batchedModel()
{
    return Emrys::processModel(
        [](auto const & inSpace, auto const & outSpace, auto const & x, double dt, auto & y) {
            using T = typename std::remove_cvref_t<decltype(x)>::Scalar;
            Emrys::block<Position>(outSpace, Emrys::values(y)) =
                Emrys::block<Position>(inSpace, x) + T(dt) * Emrys::block<Velocity>(inSpace, x);
            Emrys::block<Velocity>(outSpace, Emrys::values(y)) = Emrys::block<Velocity>(inSpace, x);
        },
        Emrys::batched(),
        Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::writes(Emrys::path<Position>, Emrys::path<Velocity>),
        Emrys::continuousNoise(Emrys::on<Velocity>(0.1))
    );
}

// The position fix of makeFix() as a batched function.
auto
batchedFix(Eigen::Vector2d const & z)
{
    return observe(
        Emrys::measurementModel(
            [](auto const & inSpace, auto const &, auto const & x, auto & y) {
                Emrys::values(y) = Emrys::block<Position>(inSpace, x);
            },
            Emrys::batched(),
            Emrys::reads(Emrys::path<Position>),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}})
        ),
        z
    );
}

// A bias added to a position fix, an uncertain input the fix is affine in.
struct FixBias : Linear<2>
{};

// The position fix plus its bias as a batched function without a mark of Jacobians: the likelihood
// widened by the bias differentiates it in dual numbers, a column per particle.
auto
batchedBiasedFix(Eigen::Vector2d const & z)
{
    return observe(
        Emrys::measurementModel(
            [](auto const & inSpace, auto const &, auto const & x, auto & y) {
                Emrys::values(y) = Emrys::block<Position>(inSpace, x) + Emrys::block<FixBias>(inSpace, x);
            },
            Emrys::batched(),
            Emrys::reads(Emrys::path<Position>, Emrys::path<FixBias>),
            additiveNoise(GaussianParams<Linear<2>>{Eigen::Vector2d::Zero(), Eigen::Matrix2d{{1.0, 0.2}, {0.2, 0.8}}}),
            Emrys::affine(Emrys::path<FixBias>)
        ),
        z,
        GaussianParams<FixBias>{Eigen::Vector2d{0.1, -0.05}, Eigen::Matrix2d{{0.04, 0.01}, {0.01, 0.03}}}
    );
}

}  // namespace

// A particle filter whose process and measurement models are batched keeps each batch's input and
// output in scratch from its own resource, so its propagate and update allocate nothing after warm-up,
// and so does an update whose uncertain input widens the likelihood, whose dual numbers, a column per
// particle, go into the same scratch ([batched-functions], [allocation]).
TEST(Allocation, ParticleFilterWithBatchedModelsStepsWithinItsResource)
{
    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{3};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), particleCount, rng),
        Pmr{&resource}
    };
    particles.setCapacity(particleCount);
    auto filter = ParticleFilter{batchedModel(), std::move(particles)};
    expectStepsAllocateNothing(
        [&](int k) {
            filter.propagate(timeStep, rng);
            static_cast<void>(filter.update(batchedFix(fixAt(k))));
            static_cast<void>(filter.update(batchedBiasedFix(fixAt(k))));
        },
        &resource
    );
}

// A particle filter given particles from another resource by setState() keeps its own, as a pmr
// assignment does. Given a larger set whose allocator propagates on assignment and differs from
// its own, it takes that allocator, and its scratch follows: the steps after allocate nothing
// through the allocator it had.
TEST(Allocation, ParticleFilterSetStateFollowsTheAllocator)
{
    auto rng = std::mt19937_64{1};
    auto const initial = makeInitial();
    auto const draw = [&](auto const & allocator, Eigen::Index count) {
        return ParticleSet<State, SharedKernel, double, std::remove_cvref_t<decltype(allocator)>>{
            Emrys::drawSamples(initial.toDensity().value(), count, rng),
            allocator
        };
    };
    auto resource = CountingResource{arenaBytes};
    auto other = std::pmr::monotonic_buffer_resource{};
    auto kept = ParticleFilter{makeModel(), draw(Pmr{&resource}, particleCount)};
    kept.setState(draw(Pmr{&other}, 2 * particleCount));
    EXPECT_EQ(kept.get_allocator(), Pmr{&resource});
    EXPECT_EQ(kept.state().size(), 2 * particleCount);
    kept.propagate(timeStep, rng);
    EXPECT_TRUE(kept.update(makeFix(fixAt(1)))->accepted);

    using Allocator = Propagating<std::byte>;
    auto filter = ParticleFilter{makeModel(), draw(Allocator{1}, particleCount)};
    filter.propagate(timeStep, rng);
    EXPECT_TRUE(filter.update(makeFix(fixAt(0)))->accepted);
    filter.setState(draw(Allocator{2}, 2 * particleCount));
    EXPECT_EQ(filter.get_allocator(), Allocator{2});
    auto const before = propagatingAllocations;
    filter.propagate(timeStep, rng);
    EXPECT_TRUE(filter.update(makeFix(fixAt(1)))->accepted);
    EXPECT_TRUE(upkeep::resample(rng)(filter.state()));
    EXPECT_EQ(propagatingAllocations[1], before[1]);
}

namespace
{

// A memory resource that keeps each block given back and hands it out again for a request of its
// size class, a power of two, as a pool does, and asks \a upstream only when it holds none of that
// class. Unlike the standard library's pools, it reuses every block whatever the library: Apple's
// libc++ sent two blocks a step upstream from an unsynchronized_pool_resource that libstdc++,
// LLVM's libc++, and Microsoft's library reused.
class ReusingResource : public std::pmr::memory_resource
{
public:

    explicit ReusingResource(std::pmr::memory_resource * upstream)
        : m_upstream{upstream}
    {}

    ReusingResource(ReusingResource const &) = delete;
    ReusingResource &
    operator=(ReusingResource const &) = delete;

    ~ReusingResource() override
    {
        for (Block const & block : std::span{m_free.data(), m_count})
        {
            m_upstream->deallocate(block.p, block.bytes, block.alignment);
        }
    }

private:

    struct Block
    {
        void * p = nullptr;
        std::size_t bytes = 0;
        std::size_t alignment = 0;
    };

    static std::size_t
    sizeClass(std::size_t bytes)
    {
        return std::bit_ceil(std::max<std::size_t>(bytes, 64));
    }

    void *
    do_allocate(std::size_t bytes, std::size_t alignment) override
    {
        std::size_t const size = sizeClass(bytes);
        auto const free = std::span{m_free.data(), m_count};
        auto const found = std::ranges::find_if(free, [&](Block const & block) {
            return block.bytes == size && block.alignment == alignment;
        });
        if (found == free.end())
        {
            return m_upstream->allocate(size, alignment);
        }
        void * const p = found->p;
        *found = m_free[--m_count];
        return p;
    }

    void
    do_deallocate(void * p, std::size_t bytes, std::size_t alignment) override
    {
        // With no room to keep it, the block goes back upstream, and the next request of its class
        // asks upstream again, which the test counts.
        if (m_count == m_free.size())
        {
            m_upstream->deallocate(p, sizeClass(bytes), alignment);
            return;
        }
        m_free[m_count++] = Block{p, sizeClass(bytes), alignment};
    }

    [[nodiscard]] bool
    do_is_equal(std::pmr::memory_resource const & other) const noexcept override
    {
        return this == &other;
    }

    std::pmr::memory_resource * m_upstream;
    std::array<Block, 64> m_free{};
    std::size_t m_count = 0;
};

// A policy of the user's own that brings its memory: it visits the indices in reverse on the
// calling thread, and its get_allocator() hands out pmr memory, which the library's primitives
// take their scratch from under it [execution-policies].
struct PolicyWithMemory : EmrysTest::ReversedPolicy
{
    std::pmr::memory_resource * resource = nullptr;

    [[nodiscard]] Pmr
    get_allocator() const
    {
        return Pmr{resource};
    }
};

}  // namespace

// Under a user's policy with an allocator, a particle filter of several chunks propagates, updates,
// resamples when its effective sample size falls, and reads its moments without the global heap,
// as under Sequential: its own buffers come from its resource after warm-up, and the primitives'
// scratch from the policy's memory, which a pool reuses after warm-up.
TEST(Allocation, ParticleFilterUnderAUsersPolicyStaysOffTheHeap)
{
    constexpr Eigen::Index count = 3 * Emrys::internal::chunkSize + 5;
    auto resource = CountingResource{arenaBytes};
    auto scratch = CountingResource{arenaBytes};
    auto pool = ReusingResource{&scratch};
    auto const policy = PolicyWithMemory{{}, &pool};
    auto rng = std::mt19937_64{1};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), count, rng),
        Pmr{&resource}
    };
    particles.setCapacity(count);
    auto filter = ParticleFilter{makeModel(), std::move(particles)};
    auto const resampling = upkeep::whenEss(policy, std::less{}, 0.5, upkeep::resample(policy, rng));
    auto const step = [&](int k) {
        filter.propagate(policy, timeStep, rng);
        static_cast<void>(filter.update(policy, makeFix(fixAt(k))));
        static_cast<void>(resampling(filter.state()));
        EXPECT_TRUE(filter.state().moments(policy));
    };
    step(0);
    int const warmed = scratch.allocations();
    EXPECT_GT(warmed, 0) << "the scratch came from the policy's memory";
    expectStepsAllocateNothing(step, &resource);
    EXPECT_EQ(scratch.allocations(), warmed) << "allocations from the policy's memory after warm-up";
}

// The steps that use the measurement [particle-steps] keep each particle's proposal, its weight's
// factor, and the record a move reads in scratch from the state's allocator, grown by the first step
// as an update's likelihoods are: after one warm-up, a guided step, a guided auxiliary step whose held
// upkeep resamples, and a Metropolis move after each allocate nothing, under Sequential and under a
// user's policy whose primitives' scratch comes from the policy's memory, which a pool reuses.
TEST(Allocation, ParticleFilterStepsByTheMeasurementWithinItsResource)
{
    constexpr Eigen::Index count = 3 * Emrys::internal::chunkSize + 5;
    auto resource = CountingResource{arenaBytes};
    auto scratch = CountingResource{arenaBytes};
    auto pool = ReusingResource{&scratch};
    auto const policy = PolicyWithMemory{{}, &pool};
    auto rng = std::mt19937_64{5};
    auto resampling = std::mt19937_64{6};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), count, rng),
        Pmr{&resource}
    };
    particles.setCapacity(count);
    auto filter = ParticleFilter{makeModel(), std::move(particles), upkeep::resample(resampling)};
    auto const step = [&](int k) {
        auto const fix = makeFix(fixAt(k));
        EXPECT_TRUE(filter.step(timeStep, fix, rng).has_value());
        static_cast<void>(filter.metropolisMove(fix, rng));
        EXPECT_TRUE(filter.auxiliaryStep(timeStep, fix, rng).has_value());
        static_cast<void>(filter.metropolisMove(fix, rng));
        EXPECT_TRUE(filter.step(policy, timeStep, fix, rng).has_value());
        static_cast<void>(filter.metropolisMove(policy, fix, rng));
        EXPECT_TRUE(filter.auxiliaryStep(policy, timeStep, fix, rng).has_value());
        static_cast<void>(filter.metropolisMove(policy, fix, rng));
    };
    step(0);
    int const warmed = scratch.allocations();
    expectStepsAllocateNothing(step, &resource);
    EXPECT_EQ(scratch.allocations(), warmed) << "allocations from the policy's memory after warm-up";
    EXPECT_EQ(filter.state().size(), count);
}

namespace
{

// The specific force an accelerometer reads, an uncertain input of the call that a particle filter
// draws once per particle, two more rows of each particle's normals.
struct SpecificForce : Linear<2>
{};

// Velocity driven by the measured acceleration.
template <typename P, typename V>
auto
accelerometerDriven()
{
    return Emrys::processModel(
        []<typename T>(auto const & inSpace, auto const & outSpace, auto const & x, double dt) {
            auto y = Emrys::zeros<T>(outSpace);
            Eigen::Matrix<T, 2, 1> const a = Emrys::block<SpecificForce>(inSpace, x);
            Emrys::block<P>(outSpace, y) =
                Emrys::block<P>(inSpace, x) + T(dt) * Emrys::block<V>(inSpace, x) + T(dt * dt / 2) * a;
            Emrys::block<V>(outSpace, y) = Emrys::block<V>(inSpace, x) + T(dt) * a;
            return y;
        },
        Emrys::reads(Emrys::path<P>, Emrys::path<V>, Emrys::path<SpecificForce>),
        Emrys::writes(Emrys::path<P>, Emrys::path<V>),
        Emrys::continuousNoise(Emrys::on<V>(0.05))
    );
}

auto
accelerated()
{
    return accelerometerDriven<Position, Velocity>();
}

GaussianParams<SpecificForce>
makeAccelerometer()
{
    return GaussianParams<SpecificForce>{Eigen::Vector2d{0.3, -0.1}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}}};
}

// A position fix with Laplace noise, known only by its likelihood [likelihood-measurements].
auto
makeLaplaceFix(Eigen::Vector2d const & z)
{
    return observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Position>),
            Emrys::logLikelihood([](auto const & inSpace, auto const & x, auto const & observed) {
                return -Eigen::Vector2d{observed - Emrys::block<Position>(inSpace, x)}.lpNorm<1>();
            })
        ),
        z
    );
}

// The same fix with its likelihood batched, every point's at once [batched-functions].
auto
makeBatchedLaplaceFix(Eigen::Vector2d const & z)
{
    return observe(
        Emrys::measurementModel(
            Emrys::reads(Emrys::path<Position>),
            Emrys::logLikelihood(
                [](auto const & inSpace, auto const & x, auto const & observed, auto & y) {
                    Emrys::values(y) =
                        -(Emrys::block<Position>(inSpace, x).colwise() - observed).cwiseAbs().colwise().sum();
                },
                Emrys::batched()
            )
        ),
        z
    );
}

}  // namespace

// A particle filter propagating with an uncertain input under Sequential draws one particle's
// normals at a time, so from its first propagation on it asks neither its resource nor the heap for
// memory: no warm-up is excused, since nothing grows to hold the input's rows [allocation].
TEST(Allocation, ParticleFilterPropagatesWithAnUncertainInputFromConstructionOn)
{
    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{7};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), particleCount, rng),
        Pmr{&resource}
    };
    particles.setCapacity(particleCount);
    auto filter = ParticleFilter{accelerated(), std::move(particles)};
    auto const accelerometer = makeAccelerometer();
    int const constructed = resource.allocations();
    int heap = 0;
    {
        auto const watch = HeapWatch{};
        for (int k = 0; k < 100; ++k)
        {
            filter.propagate(timeStep, rng, accelerometer);
        }
        heap = watch.allocations();
    }
    EXPECT_EQ(heap, 0) << "allocations from the global heap";
    EXPECT_EQ(resource.allocations(), constructed) << "allocations from the resource after construction";
}

// A sampled input, a mixture's density [sampled-inputs], is drawn by its drawSample() into the
// particle's column on the stack, so under Sequential the propagation asks neither the resource
// nor the heap for memory either, from the first one on [allocation].
TEST(Allocation, ParticleFilterPropagatesWithASampledInputFromConstructionOn)
{
    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{8};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), particleCount, rng),
        Pmr{&resource}
    };
    particles.setCapacity(particleCount);
    auto filter = ParticleFilter{accelerated(), std::move(particles)};
    auto mixture = Emrys::GaussianMixtureParams<SpecificForce>{SpecificForce{}};
    mixture.add(std::log(0.7), Eigen::Vector2d{0.3, -0.1}, Eigen::Matrix2d{{0.2, 0.05}, {0.05, 0.1}});
    mixture.add(std::log(0.3), Eigen::Vector2d{-0.5, 0.4}, Eigen::Matrix2d{{0.4, 0.0}, {0.0, 0.2}});
    auto const density = mixture.toDensity().value();
    int const constructed = resource.allocations();
    int heap = 0;
    {
        auto const watch = HeapWatch{};
        for (int k = 0; k < 100; ++k)
        {
            filter.propagate(timeStep, rng, density);
        }
        heap = watch.allocations();
    }
    EXPECT_EQ(heap, 0) << "allocations from the global heap";
    EXPECT_EQ(resource.allocations(), constructed) << "allocations from the resource after construction";
}

// Under a user's policy with an allocator, the same propagation draws every particle's normals,
// the input's rows among them, into the filter's own scratch, which the first propagation grows
// past the noise's rows it was reserved for; after that one, neither the filter's resource, the
// policy's memory, nor the heap gives anything [allocation], [execution-policies].
TEST(Allocation, ParticleFilterUnderAUsersPolicyReusesItsDrawsForAnUncertainInput)
{
    constexpr Eigen::Index count = 3 * Emrys::internal::chunkSize + 5;
    auto resource = CountingResource{arenaBytes};
    auto scratch = CountingResource{arenaBytes};
    auto const policy = PolicyWithMemory{{}, &scratch};
    auto rng = std::mt19937_64{9};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), count, rng),
        Pmr{&resource}
    };
    particles.setCapacity(count);
    auto filter = ParticleFilter{accelerated(), std::move(particles)};
    auto const accelerometer = makeAccelerometer();
    auto const step = [&](int) {
        filter.propagate(policy, timeStep, rng, accelerometer);
    };
    int const constructed = resource.allocations();
    step(0);
    EXPECT_GT(resource.allocations(), constructed) << "the first propagation grows the draws";
    int const warmed = scratch.allocations();
    expectStepsAllocateNothing(step, &resource);
    EXPECT_EQ(scratch.allocations(), warmed) << "allocations from the policy's memory after warm-up";
}

// What a system with no heap runs on a particle set between filter steps allocates nothing [allocation]:
// the set's moments and Silverman's bandwidth from them, taken one particle at a time; Roughen
// under Sequential, which draws and moves one particle at a time; mardia(); the kernel density estimate's
// log-density, one particle at a time; drawSample() and drawSampleWithLogDensity() of it, and of a
// Gaussian, which return one draw in a vector sized by the space; and a Monte Carlo divergence from
// it under Sequential, which takes its draws that way and stores none.
TEST(Allocation, RoughenKernelDensityAndSingleDrawsAllocateNothing)
{
    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{3};
    auto const initial = makeInitial();
    auto const gaussian = initial.toDensity().value();
    auto particles =
        ParticleSet<State, SharedKernel, double, Pmr>{Emrys::drawSamples(gaussian, particleCount, rng), Pmr{&resource}};
    particles.setCapacity(particleCount);
    auto const x = Vector4{0.5, -0.5, 0.1, 0.0};
    double total = 0;
    expectStepsAllocateNothing(
        [&](int) {
            auto const moments = particles.moments();
            ASSERT_TRUE(moments);
            total += moments->covarianceLower().trace();
            auto const shape = Emrys::mardia(particles);
            ASSERT_TRUE(shape);
            total += shape->kurtosis;
            ASSERT_TRUE(Emrys::upkeep::roughen(rng, 0.5)(particles));
            auto const kde = particles.toDensity();
            ASSERT_TRUE(kde);
            total += kde->logDensity(x);
            total += Emrys::drawSample(*kde, rng).sum();
            total += Emrys::drawSample(gaussian, rng).sum();
            total += Emrys::drawSampleWithLogDensity(*kde, rng).logDensity;
            total += Emrys::drawSampleWithLogDensity(gaussian, rng).logDensity;
            total += Emrys::kullbackLeibler(Emrys::MonteCarlo{50}, *kde, gaussian, rng).value;
        },
        &resource
    );
    EXPECT_TRUE(std::isfinite(total));
}

// A pmr ParticleSet drawn from a Gaussian over a bounded space reads the draws into its own storage
// [lazy-draws]: building it takes nothing from the global heap, and redrawing it in place with
// assign() at its capacity, or reading a range of draws without collecting it, allocates nothing.
TEST(Allocation, ParticleSetDrawsIntoItsResource)
{
    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{9};
    auto const initial = makeInitial();
    auto const gaussian = initial.toDensity().value();
    auto particles = std::optional<ParticleSet<State, SharedKernel, double, Pmr>>{};
    int heap = 0;
    {
        auto const watch = HeapWatch{};
        particles.emplace(Emrys::drawSamples(gaussian, particleCount, rng), Pmr{&resource});
        heap = watch.allocations();
    }
    EXPECT_EQ(heap, 0) << "allocations from the global heap";
    EXPECT_GT(resource.allocations(), 0);
    EXPECT_EQ(particles->size(), particleCount);
    particles->setCapacity(particleCount);
    double total = 0;
    expectStepsAllocateNothing(
        [&](int) {
            particles->assign(Emrys::drawSamples(gaussian, particleCount, rng));
            for (auto const & draw : Emrys::drawSamples(gaussian, 10, rng))
            {
                total += draw.sum();
            }
        },
        &resource
    );
    EXPECT_TRUE(std::isfinite(total));
}

// A pmr ParticleGaussian drawn from a Gaussian over a bounded space writes its particles and their Gaussians into its
// own storage as it draws them [lazy-draws]: nothing comes from the global heap, under both covariance forms.
template <typename Covariance>
void
expectParticleGaussianDrawsIntoItsResource()
{
    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{9};
    auto const initial = makeInitial();
    int heap = 0;
    Eigen::Index size = 0;
    {
        auto const watch = HeapWatch{};
        auto const state =
            Emrys::drawParticleGaussian<Position>(initial, particleCount, rng, Covariance{}, Pmr{&resource});
        size = state.size();
        heap = watch.allocations();
    }
    EXPECT_EQ(heap, 0) << "allocations from the global heap";
    EXPECT_GT(resource.allocations(), 0);
    EXPECT_EQ(size, particleCount);
}

TEST(Allocation, ParticleGaussianDrawsIntoItsResource)
{
    expectParticleGaussianDrawsIntoItsResource<SharedCovariance>();
    expectParticleGaussianDrawsIntoItsResource<PerPointCovariance>();
}

// Every resampler resamples a pmr ParticleSet within its resource after warm-up [allocation]: the
// stratified and systematic resamplers need no scratch, and the multinomial and residual ones
// take the set's (ResamplerWithScratch), where their three-argument forms would allocate. The
// weights are made unequal first, so that the residual resamplers have a remainder to draw.
template <typename R>
void
expectResamplingAllocatesNothing(R const & resampler)
{
    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{5};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), particleCount, rng),
        Pmr{&resource}
    };
    particles.setCapacity(particleCount);
    expectStepsAllocateNothing(
        [&](int) {
            particles.setLogWeights(-0.5 * particles.states().row(0).transpose().array().square());
            ASSERT_TRUE(particles.resample(rng, resampler));
        },
        &resource
    );
    EXPECT_EQ(particles.size(), particleCount);
}

TEST(Allocation, EveryResamplerStaysWithinTheResource)
{
    expectResamplingAllocatesNothing(resamplers::multinomial());
    expectResamplingAllocatesNothing(resamplers::stratified());
    expectResamplingAllocatesNothing(resamplers::systematic());
    expectResamplingAllocatesNothing(resamplers::residual());
    expectResamplingAllocatesNothing(resamplers::residual(resamplers::multinomial()));
    expectResamplingAllocatesNothing(resamplers::residual(resamplers::systematic()));
    // A resampler built from its parts [resampler-shape]: by ancestors with a child function that moves each child,
    // by offspring counts, which the set lays out in its own scratch, and the regularized resampler's draws.
    expectResamplingAllocatesNothing(Emrys::resampler(resamplers::systematic(), [](auto const & parent, auto & child) {
        Emrys::value(child) = Emrys::value(parent);
        Emrys::value(child)(0) += 0.5;
    }));
    expectResamplingAllocatesNothing(
        Emrys::resampler(Emrys::offspring([](auto const &, std::span<Eigen::Index> counts) {
            std::ranges::fill(counts, Eigen::Index{1});
        }))
    );
    expectResamplingAllocatesNothing(resamplers::regularized());
}

// A set with a kernel per particle splits each particle in two with half its kernel, then prunes back to its size,
// within its resource after warm-up: the counts, the children's kernels, and the kept particles' all go to the
// storage that setCapacity() reserved [resampler-shape].
TEST(Allocation, KernelsPerParticleStayWithinTheResource)
{
    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{6};
    auto const initial = makeInitial();
    using Boxes = ParticleSet<State, Emrys::DiagonalKernels, double, Pmr>;
    auto const states = Emrys::drawSamples(initial.toDensity().value(), particleCount, rng).collect();
    auto particles = Boxes{
        State{},
        states,
        Eigen::ArrayXd::Zero(particleCount),
        Eigen::MatrixXd::Constant(states.rows(), particleCount, 0.25),
        Pmr{&resource}
    };
    particles.setCapacity(2 * particleCount);
    auto const split = Emrys::resampler(
        Emrys::offspring([](auto const &, std::span<Eigen::Index> counts) {
            std::ranges::fill(counts, Eigen::Index{2});
        }),
        [](auto const & parent, Eigen::Index rank, Eigen::Index, auto & child) {
            Emrys::value(child) = Emrys::value(parent);
            Emrys::value(child)(0) += rank == 0 ? -0.1 : 0.1;
            Emrys::kernel(child) = Emrys::kernel(parent) / 4;
            Emrys::logWeight(child) = Emrys::logWeight(parent) - std::log(2.0);
        },
        Emrys::writesWeights(),
        Emrys::writesKernels()
    );
    expectStepsAllocateNothing(
        [&](int) {
            ASSERT_TRUE(particles.resample(rng, split));
            ASSERT_EQ(particles.size(), 2 * particleCount);
            ASSERT_TRUE(Emrys::upkeep::pruneToSize(particleCount)(particles));
        },
        &resource
    );
    EXPECT_EQ(particles.size(), particleCount);
}

// KLD-sampling draws within the set's capacity, into the scratch reserved for it and a table of
// bins that its first call makes, so after one call it allocates nothing, whatever count it
// resamples to: bins wider than the set leave at most two per coordinate, those either side of zero,
// and few draws, and bins narrower than any gap make every draw of a new ancestor a new bin, which
// with a small epsilon fills the capacity.
TEST(Allocation, KldResampleStaysWithinTheResource)
{
    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{8};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), particleCount, rng),
        Pmr{&resource}
    };
    particles.setCapacity(4 * particleCount);
    auto const coarse = upkeep::kldResample(rng, Vector4::Constant(1e6), 0.05, 0.01, 50);
    auto const fine = upkeep::kldResample(rng, Vector4::Constant(1e-9), 0.02, 0.01, 50);
    auto const roughening = upkeep::roughen(rng, 1.0);
    Eigen::Index smallest = 4 * particleCount;
    Eigen::Index largest = 0;
    expectStepsAllocateNothing(
        [&](int step) {
            ASSERT_TRUE(roughening(particles));
            ASSERT_TRUE(step % 2 == 0 ? coarse(particles) : fine(particles));
            smallest = std::min(smallest, particles.size());
            largest = std::max(largest, particles.size());
        },
        &resource
    );
    EXPECT_GE(smallest, 50);
    EXPECT_LT(smallest, largest);
    EXPECT_EQ(largest, 4 * particleCount);
}

// A copy of a pmr ParticleSet keeps its source's resource and capacity, not the default resource
// select_on_container_copy_construction() would give, so a filter built from a copy of another's
// state, and a copy of a whole filter with its scratch, step without a single allocation from the
// global heap or the resource, the first step included [allocation].
TEST(Allocation, CopiesKeepTheirSourcesResourceAndCapacity)
{
    auto resource = CountingResource{arenaBytes};
    auto const allocator = Pmr{&resource};
    auto rng = std::mt19937_64{1};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), particleCount, rng),
        allocator
    };
    particles.setCapacity(particleCount);
    auto filter = ParticleFilter{makeModel(), std::move(particles)};

    ParticleSet<State, SharedKernel, double, Pmr> const copied = filter.state();
    EXPECT_EQ(copied.get_allocator(), allocator);
    EXPECT_EQ(copied.capacity(), particleCount);

    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
    auto const expectNoAllocations = [&](auto & stepped) {
        int const reserved = resource.allocations();
        int heap = 0;
        {
            auto const watch = HeapWatch{};
            for (int k = 0; k < 10; ++k)
            {
                stepped.propagate(timeStep, rng);
                static_cast<void>(stepped.update(makeFix(fixAt(k))));
                static_cast<void>(resampling(stepped.state()));
            }
            heap = watch.allocations();
        }
        EXPECT_EQ(heap, 0) << "allocations from the global heap";
        EXPECT_EQ(resource.allocations(), reserved) << "allocations from the resource";
    };

    auto fromCopy = ParticleFilter{makeModel(), filter.state()};
    EXPECT_EQ(fromCopy.get_allocator(), allocator);
    expectNoAllocations(fromCopy);

    auto wholeCopy = filter;
    EXPECT_EQ(wholeCopy.get_allocator(), allocator);
    expectNoAllocations(wholeCopy);
}

// A ParticleFilter recording its particles in a fixed-lag ParticleHistory over the same resource
// and tracing the window after each step, resampling when the effective sample size falls, takes
// nothing from the resource or the heap once the window is full: a full window copies into its
// oldest node's sets and parents [allocation], [smoothing].
TEST(Allocation, FixedLagParticleSmoothingStepsWithinItsResource)
{
    static constexpr Eigen::Index lag = 5;
    auto resource = CountingResource{arenaBytes};
    auto const allocator = Pmr{&resource};
    auto rng = std::mt19937_64{3};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), particleCount, rng),
        allocator
    };
    particles.setCapacity(particleCount);
    auto filter = ParticleFilter{makeModel(), std::move(particles)};
    auto window = ParticleHistory<State, double, Pmr>{Lag{lag}, allocator};
    EXPECT_EQ(window.get_allocator(), allocator);

    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
    auto const step = [&](int k) {
        window.push(filter.state());
        filter.propagate(timeStep, rng);
        static_cast<void>(filter.update(makeFix(fixAt(k))));
        static_cast<void>(resampling(filter.state()));
        window.smooth(filter.state());
    };
    for (int k = 0; k < lag; ++k)
    {
        step(k);
    }
    expectStepsAllocateNothing(step, &resource);
    EXPECT_EQ(window.size(), lag);
    EXPECT_GT(filter.state().resampleCount(), lag);
    expectHistoryIsAllocatorAware(window);
}

template <typename Covariance, typename Model>
void
expectRbpFilterStepsWithinItsResource(Model const & model)
{
    auto resource = CountingResource{arenaBytes};
    auto const allocator = Pmr{&resource};
    auto rng = std::mt19937_64{2};
    auto state = Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, Covariance{}, allocator);
    state.setCapacity(particleCount);
    auto filter = RbParticleFilter{model, std::move(state)};
    EXPECT_EQ(filter.get_allocator(), allocator);
    // The abbreviation deduces the same filter.
    static_assert(std::is_same_v<decltype(Emrys::RbParticleFilter{model, filter.state()}), decltype(filter)>);
    // The updates refill one result, which owns its arrays; update() would make a new one.
    auto result = typename decltype(filter)::UpdateType{filter.get_allocator()};
    EXPECT_EQ(result.get_allocator(), allocator);
    auto const updateInto = [&](auto const & measurement) {
        if constexpr (std::is_same_v<Covariance, SharedCovariance>)
        {
            return filter.update(measurement, result);
        }
        else
        {
            return filter.update(measurement, Emrys::reductions::collapse(), result);
        }
    };

    // Roughening moves the particles in place, as it does a particle set's.
    auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng), upkeep::roughen(rng, 0.2));
    expectStepsAllocateNothing(
        [&](int k) {
            propagateOverTheStep(filter, rng);
            EXPECT_TRUE(updateInto(makeFix<Position>(fixAt(k))));
            EXPECT_TRUE(updateInto(makeFix<Velocity>(Eigen::Vector2d{1.0, 0.5})));
            EXPECT_TRUE(filter.update(makeLaplaceFix(fixAt(k)), result));
            EXPECT_TRUE(filter.update(makeBatchedLaplaceFix(fixAt(k)), result));
            static_cast<void>(resampling(filter.state()));
            // The whole-state readout streams the particles [allocation].
            static_cast<void>(filter.state().toDensity()->collapsed());
        },
        &resource
    );
    EXPECT_EQ(filter.state().size(), particleCount);
}

// An RbParticleFilter over a pmr ParticleGaussian, under both covariance forms, takes its allocator and runs
// propagate, two updates and two likelihoods, the second batched, into one result, and resampling and roughening
// without allocating after warm-up, with a fixed-step model too, whose propagation given each particle takes the cached
// transition.
TEST(Allocation, RbpFilterStepsWithinItsResource)
{
    auto const fixedStep = FixedStepModel{makeModel(), State{}, timeStep};
    expectRbpFilterStepsWithinItsResource<SharedCovariance>(makeModel());
    expectRbpFilterStepsWithinItsResource<PerPointCovariance>(makeModel());
    expectRbpFilterStepsWithinItsResource<SharedCovariance>(fixedStep);
    expectRbpFilterStepsWithinItsResource<PerPointCovariance>(fixedStep);
}

template <typename Covariance>
void
expectRbpFilterStepsByTheMeasurementWithinItsResource()
{
    auto resource = CountingResource{arenaBytes};
    auto const allocator = Pmr{&resource};
    auto rng = std::mt19937_64{3};
    auto state = Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, Covariance{}, allocator);
    state.setCapacity(particleCount);
    auto filter = RbParticleFilter{makeModel(), std::move(state)};
    auto result = typename decltype(filter)::UpdateType{filter.get_allocator()};
    expectStepsAllocateNothing(
        [&](int k) {
            auto const fix = makeFix<Position>(fixAt(k));
            EXPECT_TRUE(filter.step(timeStep, fix, result, rng));
            EXPECT_TRUE(filter.state().resample(rng));
            static_cast<void>(filter.metropolisMove(fix, rng));
            EXPECT_TRUE(filter.auxiliaryStep(timeStep, makeFix<Position>(fixAt(k + 1)), result, rng));
        },
        &resource
    );
    EXPECT_EQ(filter.state().size(), particleCount);
}

// The range rate from the origin as a batched function, which reads both blocks, so that a Rao-Blackwellized
// update by it moves the velocity's Gaussian.
auto
batchedRangeRateFix(double z)
{
    return observe(
        Emrys::methods::unscented(),
        Emrys::measurementModel(
            [](auto const & inSpace, auto const &, auto const & x, auto & y) {
                auto const p = Emrys::block<Position>(inSpace, x);
                auto const v = Emrys::block<Velocity>(inSpace, x);
                for (Eigen::Index j = 0; j < x.cols(); ++j)
                {
                    Emrys::values(y)(0, j) = p.col(j).dot(v.col(j)) / p.col(j).norm();
                }
            },
            Emrys::batched(),
            Emrys::reads(Emrys::path<Position>, Emrys::path<Velocity>),
            additiveNoise(
                GaussianParams<Linear<1>>{Eigen::Matrix<double, 1, 1>::Zero(), Eigen::Matrix<double, 1, 1>{0.25}}
            )
        ),
        Eigen::Matrix<double, 1, 1>{z}
    );
}

// An RbParticleFilter with a shared covariance whose process and measurement models are batched moves every
// particle's mean and updates every mean through the functions' batches, kept in the filter's and the result's
// scratch from its own resource, so it allocates nothing after warm-up ([batched-functions], [allocation]).
TEST(Allocation, RbpFilterWithBatchedModelsStepsWithinItsResource)
{
    auto resource = CountingResource{arenaBytes};
    auto const allocator = Pmr{&resource};
    auto rng = std::mt19937_64{4};
    auto state =
        Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, SharedCovariance{}, allocator);
    state.setCapacity(particleCount);
    auto filter = RbParticleFilter{batchedModel(), std::move(state)};
    auto result = typename decltype(filter)::UpdateType{filter.get_allocator()};
    expectStepsAllocateNothing(
        [&](int) {
            filter.propagate(timeStep, rng);
            EXPECT_TRUE(filter.update(batchedRangeRateFix(0.4), result));
        },
        &resource
    );
}

// An RbParticleFilter whose particles each have a covariance of their own propagates and updates by the unscented
// transform through batched models, every particle's sigma points in one call, their inputs, outputs, and roots in the
// filter's and the result's scratch from its own resource, so it allocates nothing after warm-up ([batched-functions],
// [allocation]).
TEST(Allocation, RbpFilterWithCovariancesPerParticleStagesSigmaPointsWithinItsResource)
{
    auto resource = CountingResource{arenaBytes};
    auto const allocator = Pmr{&resource};
    auto rng = std::mt19937_64{4};
    auto state =
        Emrys::drawParticleGaussian<Position>(makeInitial(), particleCount, rng, PerPointCovariance{}, allocator);
    state.setCapacity(particleCount);
    auto filter = RbParticleFilter{batchedModel(), std::move(state), Emrys::methods::unscented()};
    auto result = typename decltype(filter)::UpdateType{filter.get_allocator()};
    expectStepsAllocateNothing(
        [&](int) {
            filter.propagate(timeStep, rng);
            EXPECT_TRUE(filter.update(batchedRangeRateFix(0.4), result));
        },
        &resource
    );
}

// An RbParticleFilter over a pmr ParticleGaussian, under both covariance forms, steps by the measurement
// into one result, resamples, moves by Metropolis, and takes an auxiliary step without allocating after
// warm-up: the steps' scratch and record are grown by the first.
TEST(Allocation, RbpFilterStepsByTheMeasurementWithinItsResource)
{
    expectRbpFilterStepsByTheMeasurementWithinItsResource<SharedCovariance>();
    expectRbpFilterStepsByTheMeasurementWithinItsResource<PerPointCovariance>();
}

// An RbParticleFilter whose Gaussian part is a bounded block, under both covariance forms, moves its
// particles without allocating (issue #42): each particle's draw conditions the rest on the position
// by a selection of the rest's rows, and plus() on that selection evaluated it into a temporary of
// no bound.
TEST(Allocation, RbpFilterOverABoundedRestStepsWithoutAllocating)
{
    auto const check = [](auto const & covariance) {
        auto rng = std::mt19937_64{3};
        auto state = Emrys::drawParticleGaussian<Position>(makeBoundedInitial(), particleCount, rng, covariance);
        state.setCapacity(particleCount);
        auto filter = RbParticleFilter{makeDriftModel(), std::move(state)};
        auto result = typename decltype(filter)::UpdateType{filter.get_allocator()};
        auto const resampling = upkeep::whenEss(std::less{}, 0.5, upkeep::resample(rng));
        expectStepsAllocateNothing([&](int k) {
            filter.propagate(timeStep, rng);
            if constexpr (std::is_same_v<std::remove_cvref_t<decltype(covariance)>, SharedCovariance>)
            {
                EXPECT_TRUE(filter.update(makeOffsetFix(fixAt(k)), result));
            }
            else
            {
                EXPECT_TRUE(filter.update(makeOffsetFix(fixAt(k)), Emrys::reductions::collapse(), result));
            }
            static_cast<void>(resampling(filter.state()));
        });
    };
    check(SharedCovariance{});
    check(PerPointCovariance{});
}

// The three prunes of a particle filter's state and of a Rao-Blackwellized particle filter's, with
// a set capacity, allocate nothing after warm-up, each round followed by a resample back to the
// capacity: the order of the weights takes the set's scratch, and the Rao-Blackwellized state's
// list of the particles kept its own.
TEST(Allocation, ParticlePrunesStayWithinTheResource)
{
    auto const prune = [](auto & state, auto & rng) {
        static_cast<void>(state.pruneBelow(std::log(1e-6)));
        static_cast<void>(state.pruneTail(std::log(1e-3)));
        static_cast<void>(state.pruneToSize(particleCount / 2));
        EXPECT_TRUE(state.resample(rng, particleCount));
    };

    auto resource = CountingResource{arenaBytes};
    auto rng = std::mt19937_64{1};
    auto const initial = makeInitial();
    auto particles = ParticleSet<State, SharedKernel, double, Pmr>{
        Emrys::drawSamples(initial.toDensity().value(), particleCount, rng),
        Pmr{&resource}
    };
    particles.setCapacity(particleCount);
    auto filter = ParticleFilter{makeModel(), std::move(particles)};
    expectStepsAllocateNothing(
        [&](int k) {
            filter.propagate(timeStep, rng);
            static_cast<void>(filter.update(makeFix(fixAt(k))));
            prune(filter.state(), rng);
        },
        &resource
    );
    EXPECT_EQ(filter.state().size(), particleCount);

    auto rbResource = CountingResource{arenaBytes};
    auto state =
        Emrys::drawParticleGaussian<Position>(initial, particleCount, rng, SharedCovariance{}, Pmr{&rbResource});
    state.setCapacity(particleCount);
    auto rbFilter = RbParticleFilter{makeModel(), std::move(state)};
    auto result = typename decltype(rbFilter)::UpdateType{rbFilter.get_allocator()};
    expectStepsAllocateNothing(
        [&](int k) {
            propagateOverTheStep(rbFilter, rng);
            EXPECT_TRUE(rbFilter.update(makeFix<Position>(fixAt(k)), result));
            prune(rbFilter.state(), rng);
        },
        &rbResource
    );
    EXPECT_EQ(rbFilter.state().size(), particleCount);
}

// A Rao-Blackwellized particle filter given a larger state whose allocator propagates on assignment
// and differs from its own takes it by setState(), and its scratch follows: the steps after
// allocate nothing through the allocator it had.
template <typename Covariance>
void
expectRbpFilterScratchFollowsAPropagatingAllocator()
{
    using Allocator = Propagating<std::byte>;
    auto rng = std::mt19937_64{2};
    auto const draw = [&](int id, Eigen::Index count) {
        return Emrys::drawParticleGaussian<Position>(makeInitial(), count, rng, Covariance{}, Allocator{id});
    };
    auto filter = RbParticleFilter{makeModel(), draw(1, particleCount)};
    filter.propagate(timeStep, rng);
    ASSERT_TRUE(filter.update(makeFix<Position>(fixAt(0))));
    filter.setState(draw(2, 2 * particleCount));
    EXPECT_EQ(filter.get_allocator(), Allocator{2});
    EXPECT_EQ(filter.state().size(), 2 * particleCount);
    auto const before = propagatingAllocations;
    filter.propagate(timeStep, rng);
    ASSERT_TRUE(filter.update(makeFix<Position>(fixAt(1))));
    ASSERT_TRUE(filter.update(makeFix<Velocity>(Eigen::Vector2d{1.0, 0.5})));
    EXPECT_TRUE(upkeep::resample(rng)(filter.state()));
    EXPECT_EQ(propagatingAllocations[1], before[1]);
}

TEST(Allocation, RbpFilterScratchFollowsAPropagatingAllocator)
{
    expectRbpFilterScratchFollowsAPropagatingAllocator<SharedCovariance>();
    expectRbpFilterScratchFollowsAPropagatingAllocator<PerPointCovariance>();
}

template <typename Covariance, bool FixedStep>
void
expectRbpmFilterStepsWithinItsResource()
{
    auto resource = CountingResource{arenaBytes};
    auto const allocator = Pmr{&resource};
    auto grid =
        regularGrid<State, Position>(Eigen::Vector2d{-4, -4}, Eigen::Vector2d{2, 2}, {5, 5}, std::nullopt, allocator);
    using Rest = typename decltype(grid)::RestSpace;
    auto const velocity = GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d::Identity()};
    // Moved in: a copy would take the allocator select_on_container_copy_construction() gives.
    auto const model = RandomWalk<Velocity>{0.01};
    auto const chosen = [&] {
        if constexpr (FixedStep)
        {
            return FixedStepModel{model, Rest{}, timeStep};
        }
        else
        {
            return model;
        }
    }();
    auto filter = RbPointMassFilter{chosen, Emrys::GridGaussianParams{std::move(grid), velocity, Covariance{}}};
    EXPECT_EQ(filter.get_allocator(), allocator);
    // The updates refill one result, which owns its arrays; update() would make a new one.
    auto result = typename decltype(filter)::UpdateType{filter.get_allocator()};
    EXPECT_EQ(result.get_allocator(), allocator);
    auto const updateInto = [&](auto const & measurement) {
        if constexpr (std::is_same_v<Covariance, SharedCovariance>)
        {
            return filter.update(measurement, result);
        }
        else
        {
            return filter.update(measurement, Emrys::reductions::collapse(), result);
        }
    };

    expectStepsAllocateNothing(
        [&](int k) {
            propagateOverTheStep(filter);
            EXPECT_TRUE(updateInto(makeFix<Position>(Eigen::Vector2d{0.5, -0.5} + 0.1 * fixAt(k) / (k + 1))));
            EXPECT_TRUE(updateInto(makeFix<Velocity>(Eigen::Vector2d{1.0, 0.5})));
            EXPECT_TRUE(filter.update(makeLaplaceFix(Eigen::Vector2d{0.5, -0.5}), result));
            static_cast<void>(upkeep::pruneBelow(1e-12)(filter.state()));
            static_cast<void>(filter.state().toDensity()->collapsed());
        },
        &resource
    );
}

// An RbPointMassFilter over a pmr grid moved in, under both covariance forms, takes its allocator and runs
// propagate, two updates and a likelihood into one result, and PruneBelow without allocating after warm-up, with a
// fixed-step model over the rest too.
TEST(Allocation, RbpmFilterStepsWithinItsResource)
{
    expectRbpmFilterStepsWithinItsResource<SharedCovariance, false>();
    expectRbpmFilterStepsWithinItsResource<PerPointCovariance, false>();
    expectRbpmFilterStepsWithinItsResource<SharedCovariance, true>();
    expectRbpmFilterStepsWithinItsResource<PerPointCovariance, true>();
}

// A point-mass filter whose process model moves the sampled block passes probability between its cells, updates, and
// prunes within the grid's resource, allocating nothing after warm-up, with a time step and a fixed one.
template <bool FixedStep>
void
expectMovingGridStepsWithinItsResource()
{
    auto resource = CountingResource{arenaBytes};
    auto grid = regularGrid<State, Position>(
        Eigen::Vector2d{-4, -4},
        Eigen::Vector2d{2, 2},
        {5, 5},
        std::nullopt,
        Pmr{&resource}
    );
    using Rest = typename decltype(grid)::RestSpace;
    auto const velocity = GaussianParams<Rest>{Rest{}, Eigen::Vector2d::Zero(), Eigen::Matrix2d::Identity()};
    auto const chosen = [&] {
        if constexpr (FixedStep)
        {
            return FixedStepModel{makeModel(), State{}, timeStep};
        }
        else
        {
            return makeModel();
        }
    }();
    auto filter = RbPointMassFilter{chosen, Emrys::GridGaussianParams{std::move(grid), velocity, PerPointCovariance{}}};
    auto result = typename decltype(filter)::UpdateType{filter.get_allocator()};
    expectStepsAllocateNothing(
        [&](int) {
            if constexpr (FixedStep)
            {
                EXPECT_TRUE(filter.propagate());
            }
            else
            {
                EXPECT_TRUE(filter.propagate(timeStep));
            }
            EXPECT_TRUE(filter.update(makeFix<Position>(Eigen::Vector2d{0.5, -0.5}), result));
            static_cast<void>(upkeep::pruneBelow(1e-6)(filter.state()));
        },
        &resource
    );
}

TEST(Allocation, MovingGridStepsWithinItsResource)
{
    expectMovingGridStepsWithinItsResource<false>();
    expectMovingGridStepsWithinItsResource<true>();
}

// A Rao-Blackwellized point-mass filter given a state over a larger grid whose allocator propagates
// on assignment and differs from its own takes it by setState(), and its scratch follows: the
// steps after allocate nothing through the allocator it had.
template <typename Covariance>
void
expectRbpmFilterScratchFollowsAPropagatingAllocator()
{
    using Allocator = Propagating<std::byte>;
    auto const makeGrid = [](int id, Eigen::Index side) {
        return regularGrid<State, Position>(
            Eigen::Vector2d{-4, -4},
            Eigen::Vector2d{2, 2},
            {side, side},
            std::nullopt,
            Allocator{id}
        );
    };
    using Rest = typename decltype(makeGrid(1, 3))::RestSpace;
    auto const velocity = GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d::Identity()};
    auto filter = RbPointMassFilter{
        RandomWalk<Velocity>{0.01},
        Emrys::GridGaussianParams{makeGrid(1, 3), velocity, Covariance{}}
    };
    filter.propagate(timeStep);
    ASSERT_TRUE(filter.update(makeFix<Position>(Eigen::Vector2d{0.5, -0.5})));
    filter.setState(typename decltype(filter)::StateType{makeGrid(2, 5), velocity});
    EXPECT_EQ(filter.get_allocator(), Allocator{2});
    EXPECT_EQ(filter.state().size(), 25);
    auto const before = propagatingAllocations;
    filter.propagate(timeStep);
    ASSERT_TRUE(filter.update(makeFix<Position>(Eigen::Vector2d{0.5, -0.5})));
    ASSERT_TRUE(filter.update(makeFix<Velocity>(Eigen::Vector2d{1.0, 0.5})));
    EXPECT_EQ(propagatingAllocations[1], before[1]);
}

TEST(Allocation, RbpmFilterScratchFollowsAPropagatingAllocator)
{
    expectRbpmFilterScratchFollowsAPropagatingAllocator<SharedCovariance>();
    expectRbpmFilterScratchFollowsAPropagatingAllocator<PerPointCovariance>();
}

// A copy of a pmr Rao-Blackwellized state keeps its source's resource through the conditionals it
// holds beside the particles or the cells: the copy and the move allocate nothing from the global
// heap, and the copy takes from the resource, under both covariance forms [allocation].
template <typename Covariance>
void
expectCopiedConditionalsKeepTheResource()
{
    auto resource = CountingResource{arenaBytes};
    auto const allocator = Pmr{&resource};
    auto rng = std::mt19937_64{4};
    auto const expectCopyAndMoveStayInTheResource = [&](auto const & state) {
        int const reserved = resource.allocations();
        int heap = 0;
        {
            auto const watch = HeapWatch{};
            auto copied = state;
            heap = watch.allocations();
            EXPECT_EQ(copied.get_allocator(), allocator);
            EXPECT_EQ(copied.size(), state.size());
            EXPECT_EQ(copied.conditional(1).mean(), state.conditional(1).mean());
            auto const moved = std::move(copied);
            EXPECT_EQ(moved.get_allocator(), allocator);
            EXPECT_EQ(moved.conditional(1).mean(), state.conditional(1).mean());
        }
        EXPECT_EQ(heap, 0) << "allocations from the global heap";
        EXPECT_GT(resource.allocations(), reserved) << "the copy took nothing from the resource";
    };

    auto const particles = Emrys::drawParticleGaussian<Position>(makeInitial(), 20, rng, Covariance{}, allocator);
    expectCopyAndMoveStayInTheResource(particles);

    auto grid =
        regularGrid<State, Position>(Eigen::Vector2d{-4, -4}, Eigen::Vector2d{2, 2}, {3, 3}, std::nullopt, allocator);
    using Rest = typename decltype(grid)::RestSpace;
    auto const velocity = GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d::Identity()};
    auto const cells = Emrys::GridGaussianParams<decltype(grid), Covariance>{std::move(grid), velocity};
    expectCopyAndMoveStayInTheResource(cells);
}

TEST(Allocation, CopiedRaoBlackwellizedStatesKeepTheirSourcesResource)
{
    expectCopiedConditionalsKeepTheResource<SharedCovariance>();
    expectCopiedConditionalsKeepTheResource<PerPointCovariance>();
}

// A hybrid Rao-Blackwellized particle filter given a larger state whose allocator propagates on assignment
// and differs from its own takes it by setState(), and the scratch of its switching model follows: the steps
// after allocate nothing through the allocator it had.
TEST(Allocation, HybridRbpFilterScratchFollowsAPropagatingAllocator)
{
    using Allocator = Propagating<std::byte>;
    using Rest = typename Emrys::ParticleGaussianParams<State, Position>::RestSpace;
    using Hybrids = Emrys::ParticleGaussianParams<
        State,
        Position,
        PerPointCovariance,
        SharedKernel,
        double,
        Allocator,
        Emrys::HybridGaussian<Rest, Maneuver, double, Allocator>>;
    auto rng = std::mt19937_64{2};
    auto const draw = [&](int id, Eigen::Index count) {
        auto const drawn = Emrys::drawParticleGaussian<Position, PerPointCovariance>(makeInitial(), count, rng);
        auto hybrids = std::vector<Emrys::HybridGaussianParams<Rest, Maneuver, double, Allocator>>{};
        for (Eigen::Index i = 0; i < count; ++i)
        {
            hybrids.emplace_back(
                Emrys::CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{0.6, 0.4}),
                drawn.conditional(i),
                Allocator{id}
            );
        }
        return Hybrids{
            State{},
            Emrys::ParticleSet<Position, SharedKernel, double, Allocator>{
                Position{},
                drawn.particles().states(),
                Allocator{id}
            },
            hybrids
        };
    };
    auto filter = RbParticleFilter{
        Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1),
        Emrys::byMode<Maneuver>(Emrys::when<Cruise>(makeModel(0.01)), Emrys::when<Maneuvering>(makeModel(4.0))),
        draw(1, particleCount)
    };
    ASSERT_TRUE(filter.propagate(timeStep, rng));
    ASSERT_TRUE(filter.update(makeFix<Position>(fixAt(0))));
    filter.setState(draw(2, 2 * particleCount));
    EXPECT_EQ(filter.get_allocator(), Allocator{2});
    EXPECT_EQ(filter.state().size(), 2 * particleCount);
    auto const before = propagatingAllocations;
    ASSERT_TRUE(filter.propagate(timeStep, rng));
    ASSERT_TRUE(filter.update(makeFix<Position>(fixAt(1))));
    ASSERT_TRUE(filter.update(makeFix<Velocity>(Eigen::Vector2d{1.0, 0.5})));
    EXPECT_TRUE(upkeep::resample(rng)(filter.state()));
    EXPECT_EQ(propagatingAllocations[1], before[1]);
}

// A hybrid Rao-Blackwellized point-mass filter given a state over a larger grid whose allocator propagates
// takes it by setState(), and the scratch of its switching model follows: the steps after allocate nothing
// through the allocator it had.
TEST(Allocation, HybridRbpmFilterScratchFollowsAPropagatingAllocator)
{
    using Allocator = Propagating<std::byte>;
    auto const makeGrid = [](int id, Eigen::Index side) {
        return regularGrid<State, Position>(
            Eigen::Vector2d{-4, -4},
            Eigen::Vector2d{2, 2},
            {side, side},
            std::nullopt,
            Allocator{id}
        );
    };
    using Rest = typename decltype(makeGrid(1, 3))::RestSpace;
    auto const hybridIn = [](int id) {
        return Emrys::HybridGaussianParams<Rest, Maneuver, double, Allocator>{
            Emrys::CategoricalParams<Maneuver>::fromWeights(Maneuver{}, Eigen::Vector2d{0.6, 0.4}),
            GaussianParams<Rest>{Rest{}, Eigen::Vector2d{1.0, 0.5}, Eigen::Matrix2d::Identity()},
            Allocator{id}
        };
    };
    auto filter = RbPointMassFilter{
        Emrys::ContinuousTimeMarkovChain<Maneuver>::persistent(0.1),
        Emrys::byMode<Maneuver>(
            Emrys::when<Cruise>(RandomWalk<Velocity>{0.01}),
            Emrys::when<Maneuvering>(RandomWalk<Velocity>{0.5})
        ),
        Emrys::GridGaussianParams{makeGrid(1, 3), hybridIn(1)}
    };
    filter.propagate(timeStep);
    ASSERT_TRUE(filter.update(makeFix<Position>(Eigen::Vector2d{0.5, -0.5})));
    filter.setState(typename decltype(filter)::StateType{makeGrid(2, 5), hybridIn(2)});
    EXPECT_EQ(filter.get_allocator(), Allocator{2});
    EXPECT_EQ(filter.state().size(), 25);
    auto const before = propagatingAllocations;
    filter.propagate(timeStep);
    ASSERT_TRUE(filter.update(makeFix<Position>(Eigen::Vector2d{0.5, -0.5})));
    ASSERT_TRUE(filter.update(makeFix<Velocity>(Eigen::Vector2d{1.0, 0.5})));
    EXPECT_EQ(propagatingAllocations[1], before[1]);
}
