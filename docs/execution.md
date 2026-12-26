# Running loops on threads

An operation whose work grows with a run-time count of elements (a particle set's particles, a grid's cells, a mixture's components, a Monte Carlo estimate's draws) has an overload that takes an execution policy as its first argument, as the standard algorithms do, and the overload without one runs `Emrys::execution::sequential`:

<!-- snippet: tests/pages/upkeep.cpp execution-include execution-policies -->
```cpp
#include <execution>

filter.propagate(std::execution::par, dt, rng);
auto const updated = filter.update(std::execution::par, fix);
auto const resampled =
    Emrys::upkeep::resample(std::execution::par, rng)(filter.state());
auto const moments = filter.state().moments(std::execution::par);
```

This page gives the three kinds of policy, what a policy changes in the results, what the code a parallel loop calls may do, and what a step allocates under a policy.

## The three kinds of policy

`Emrys::execution::sequential`, the constant of type `execution::Sequential`, runs plain loops on the calling thread. It is what every operation did before it took a policy, bitwise, and it brings in nothing from `<execution>`.

Any policy of the standard library, such as `std::execution::par` or `std::execution::par_unseq`, runs the loops through `std::for_each` with that policy. The caller includes `<execution>`; with GCC's library, a parallel run also links TBB, without which the standard library runs the loop on one thread. LLVM's library has the parallel algorithms only under `-fexperimental-library`, and up to its release 22 its default build for Linux runs them on one thread too, so use a policy of your own there.

A policy of your own, such as a handle to an engine's thread pool where the standard library's parallel algorithms are absent or unwanted, is any type with a const `forEachIndex(count, f)` that calls `f(i)` exactly once for each `i` in `[0, count)`, in any order and possibly at once, and returns when every call has. Every loop in the library is built on that one operation. It runs the same chunked loops as a standard policy, so the rest of this page holds for it as for `par`, except where the scratch comes from. A policy may also have a const `get_allocator()`, from which the library takes the scratch of its reductions, scans, and compactions, re-bound to each element type, instead of from the heap; it allocates on the calling thread, before or after a loop and never inside one, so that allocator need not be safe to call from several threads. The library calls nothing else on the policy:

<!-- snippet: tests/pages/upkeep.cpp pool-policy pool-policy-use -->
```cpp
struct PoolPolicy {
    ThreadPool * pool;
    std::pmr::memory_resource * scratch;

    template <typename F>
    void forEachIndex(Eigen::Index count, F const & f) const {
        pool->parallelFor(0, count, f);  // returns when every f(i) has
    }

    [[nodiscard]] std::pmr::polymorphic_allocator<> get_allocator() const {
        return scratch;
    }
};

filter.propagate(PoolPolicy{&pool, &arena}, dt, rng);
```

`std::execution::seq` is a standard policy like the others, not `Sequential`: it runs on the calling thread but takes the chunked path, so it gives the parallel policies' results bitwise, allocates as they do, and, as the standard says of `sequenced_policy`, calls the elements in no specified order. It reproduces a parallel run on one thread; `Sequential` is the plain loops.

## What a policy changes in the results

A for-each, which writes one element per index, gives the same result under every policy. A reduction or a scan, such as a log-sum-exp, a weighted mean, or a cumulative sum, splits the elements into fixed chunks of `internal::chunkSize`, runs the chunks under the policy, and combines their results in order. Its result is the same at any thread count and from run to run, and differs from `Sequential`'s only by rounding. Below a chunk it is `Sequential`'s.

The draws from a `std::uniform_random_bit_generator` stay sequential: they are drawn before a parallel loop, into scratch, so the loop body is a pure function of its index.

## What a parallel loop may call

What a parallel loop calls, such as a model's `propagate()`, a measurement model's function, or a `ParticleSet::forEach()` callback, runs concurrently for different elements, so it must not write shared state. Under `par_unseq` and `unseq` it must not allocate or synchronize either, which rules out a space of dynamic size.

The state's own allocator, unlike a policy's, may be called inside a loop: a result's slot that grows while its element updates, as a mixture filter's component update does into a result from `emptyUpdate()`, asks it for memory from that element's thread, and the cells or particles of a Rao-Blackwellized filter that each hold a hybrid ask it for their IMM scratch, a batch of them at a time. Under a policy other than `Sequential` that allocator must be safe to call from several threads, as `std::pmr::synchronized_pool_resource` is and `std::pmr::monotonic_buffer_resource` is not.

## What a step allocates under a policy

The standard library's parallel algorithms allocate, and so do the chunks' results, so a filter's steps allocate nothing ([allocation.md](allocation.md)) only under `Sequential`. Under a standard policy that memory comes from the heap, not from the state's allocator, which the standard algorithms give no way to pass. Under a policy of your own the library's scratch is the only memory a step asks for beyond `Sequential`'s, so a policy with `get_allocator()` keeps a filter's steps off the heap.
