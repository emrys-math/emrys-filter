# Roadmap

Plans larger than one issue: an aspiration whose issues are not known yet, and the standing work that runs across the library until the launch. Concrete work is a GitHub issue. What the library does and why is in [decisions.md](decisions.md), how code is written in [style.md](style.md), open design questions in the reviews in `docs/guide/`, and the plan for the benchmarks in [benchmarks.md](benchmarks.md). The organization's other projects, the boundary between them and this library, and what no project will carry are in the organization's [projects.md](https://github.com/emrys-math/.github/blob/main/projects.md).

How it is kept:

- It lists only work not done, and records nothing that was: a finished item is deleted, and what happened goes in the commit message and the closed issue.
- An item says what to do, why in a sentence where it isn't plain, and the evidence that finishes it. An item specific enough to be an issue becomes one, and leaves this file.
- Users don't read this file. Every change a user can see goes into `CHANGELOG.md` in the commit that makes it, and the [issues](https://github.com/emrys-math/emrys-filter/issues) list the planned work.

The advertised launch (Launch, below) waits for the issues marked for it; for every design review finished and every guide question answered, breaking or not; and for every algorithm checked against its source, each source read in full (decided 2026-11-16). With no date to meet, a feature that may want a change to the existing API is built before the launch rather than after it.

## Releases to 1.0 — in progress

Each release has one reason to exist. The plan implements a large set of features first, so that the API is shaped to hold all of them while a change to it is still cheap, and then goes back to review the mathematics behind each in detail.

- **0.3.0: Lie groups as spaces.**
- **0.4.0: Feature completeness.** Every feature planned before 1.0 is implemented.
- **0.5.0: A stable public API.** No further break is planned, and every feature is still experimental [experimental-features].
- **0.6.0 to 1.0.0: A detailed review of each feature.** Its algorithm is checked against its source and its area's design review answered, and it leaves experimental when its review is done.

Why each past release was made is in `CHANGELOG.md`.

## GPU backend — deferred

A `Device` policy runs the loops that take an execution policy [execution-policies] on a GPU, with the particles in device memory through the allocator [allocation] and the per-element bodies compiled as device code. Deferred past the advertised launch (decided 2026-11-16), it must then arrive as an addition: #68 readies the public API for it before the launch, and #74 brings the counter-based draws it needs. The experiments below decide whether it is worth its cost and settle its design; its issues are written from what they find, and the choices that survive go into decisions.md.

Done when: a particle filter and a Rao-Blackwellized particle filter run every step on a GPU with only decision scalars crossing to the host, on one NVIDIA and one other device.

### Experiments first

Cheap, in the order to run them:

1. The ranging benchmark's particle filter built with nvc++ `-stdpar=gpu`, timed against `std::execution::par` on the host at $10^3$ to $10^6$ particles: the crossover, with no backend written.
2. libc++'s parallel algorithms at the LLVM version CI uses, whose coverage no status page gave. libstdc++ runs `par` on TBB, which CI's Linux jobs install, and MSVC's are built in.
3. The device annotations recounted in the Eigen 5.0.x that CI fetches: an annotated `LLT` upstream deletes the device Cholesky below.

### Eigen on the device

Eigen runs fixed-size objects inside CUDA and HIP kernels (`EIGEN_GPUCC`; Eigen's page "Using Eigen in CUDA kernels"), meant for numerous small problems, which is all a bounded space produces. Host SIMD is off in device code, and a device build sets `EIGEN_DEFAULT_DENSE_INDEX_TYPE` to `int`. Eigen's SYCL backend serves the Tensor module only.

In Eigen 5.0.0, products, triangular and self-adjoint views, triangular solves, and fixed-size `inverse()` carry `EIGEN_DEVICE_FUNC`; `LLT.h` carries none, `LDLT.h` only `rows()` and `cols()`, and `AutoDiffScalar.h` none. A covariance of a fixed size of at most 24 is factorized by the library's own code [own-cholesky], which compiles for the device as it is, with Eigen's triangular solves; any other goes to `Eigen::LLT`. So:

- On a device a covariance has a fixed size within [own-cholesky]'s bound; a larger one stays on the host, and a device-callable factorization above the bound is a candidate for Upstream to Eigen below.
- On a device the methods are the affine ones, `Unscented`, and `Linearized` with an analytic Jacobian; autodiff, dynamic-size spaces, and unbounded spaces stay on the host.
- `EMRYS_FILTER_DEVICE`, `__host__ __device__` under `EIGEN_GPUCC` and nothing otherwise, marks every library function a kernel body reaches: the spaces' `plus()`, `minus()`, and `normalize()`, `Moments`, the Gaussian density, the process models' `propagate()`, the sensors' `measure()`, and the Kalman update. A CI job that compiles a device-only instantiation with clang holds the line.
- `std::expected`, `std::span`, `std::tuple`, and `std::optional` compile in device code (nvcc wants `--expt-relaxed-constexpr`), and `EMRYS_FILTER_ASSERT` maps to the device `assert`. The no-exceptions, no-`std::function` rules [embedded-builds] are the device's rules already.
- Clang is the compiler the design leans on: it compiles CUDA, HIP, and SYCL (through DPC++ or AdaptiveCpp) in C++23, and checks a device instantiation with no GPU present. Clang 21 parses the CUDA headers up to 12.8 and not 13.x's, so a CI job pairs a Clang with a CUDA it parses. nvcc is a target to test against: CUDA 13's option tables disagree on C++23 from one 13.x release to the next, and nvcc with Visual Studio is unsupported for Eigen.

### The backend

The device workload is $N$ independent small dense problems ($d \lesssim 12$, $m \lesssim 6$), not one large matrix. Batched linear algebra (cuBLAS and cuSOLVER's batched routines, MAGMA, Kokkos Kernels) launches once per operation with every intermediate in global memory, so a Kalman update becomes ten launches; one fused kernel, each thread holding its element's matrices in registers, does it in one, and that is what fixed-size Eigen in device code gives. The library writes no kernels: it has the per-element bodies, and a backend launches them. Batched linear algebra is worth revisiting only for $d > 32$, outside the bounded spaces.

| Runtime | What it gives | Reach | Fit |
| --- | --- | --- | --- |
| nvc++ `-stdpar=gpu` | the standard parallel algorithms over unified memory, no annotations | NVIDIA | experiment 1, with no code changed |
| Thrust / rocThrust | `for_each`, `transform_reduce`, `inclusive_scan`, `gather`, `copy_if`, with `thrust::device` and `universal_allocator` | NVIDIA, AMD | the first backend: the standard's shapes and signatures, shipped with CUDA and ROCm |
| oneDPL over SYCL | the standard algorithms over a `sycl::queue`, `usm_allocator` | Intel, and NVIDIA and AMD through DPC++ or AdaptiveCpp | the second backend: vendor-neutral, and runs the device path on a CPU device in CI |
| Kokkos | its own views, `parallel_for`, `parallel_reduce`, batched kernels | all | a second storage model beside the allocator design |
| Raw CUDA, HIP, or SYCL | everything, by hand | one vendor each | only where a fused step beats the primitives measurably |

Every count-sized step runs on the device with no particle crossing to the host. Reweighting is a for-each, a log-sum-exp reduction, and a for-each, the evidence staying in device memory for the last. The effective sample size is one reduction, and the mean and covariance are reductions with a fixed-size vector and then a matrix as the value, two each on a curved space. Resampling by the systematic, stratified, or multinomial scheme is an inclusive scan of the weights, a binary search per output, and a gather of the ancestors' columns, with no sort. Compaction is a scan of the keep flags and a scatter. What crosses is what a decision needs: the update's log-likelihood and `accepted`, and the effective sample size an upkeep trigger compares, a few bytes per step; the estimate, $d + d^2$ scalars, when asked.

### Memory

The caller chooses device memory by choosing the allocator, through the parameter [allocation] puts on every container:

```cpp
using DeviceParticles = ParticleSet<State, float, thrust::universal_allocator<std::byte>>;
ParticleFilter filter{model, DeviceParticles{space, states, weights}};
filter.propagate(Emrys::Device{stream}, dt, rng);
```

The first device path takes shared memory: CUDA's managed memory (`universal_allocator`) and SYCL's shared USM are host-accessible, so `internal::Buffer`, a `std::vector` over the rebound allocator, and the `Eigen::Map` accessors work unchanged, at the cost of page migration when the host touches what the device just wrote. The filter's count-sized scratch comes from the same allocator, and a backend's own scratch, such as CUB's reduction storage, is sized at the container's capacity once. Device-only memory is faster and never migrates, but `std::vector` cannot hold it and a host-side `Map` over it reads garbage; it needs `BufferFor<Allocator, T>`, defaulting to `std::vector`, and an explicit copy to the host. It is an addition: device-only memory is a new allocator and so a new instantiation of each container, whose `StatesType` and `LogWeightsType` may differ from today's `Eigen::Map`s without changing them for any other allocator.

### Where the GPU pays

Each primitive is a launch of several microseconds, and a particle filter step is six to ten of them, so a step costs about a hundred microseconds before any particle moves. Against the host's parallel path the device should win from about $10^4$ to $10^5$ particles, earlier for a dear model, and never for a mixture of a hundred components; experiment 1 measures it. The Rao-Blackwellized particle filter, a Kalman update per particle at the same launch count, is the best case.

Consumer GPUs run `double` at a thirty-second of the `float` rate, so the device path will mostly be `float`. In single precision the standard resamplers are biased above a few hundred thousand particles, and the Metropolis and rejection resamplers of Murray, Lee, and Jacob (2016), which #74 brings to the host first, are not.

A direction, not a plan: C++26's `std::execution` (senders and receivers) would let a scheduler fuse a propagation and the update after it into one launch, with no `propagateAndUpdate()` in the API. NVHPC 26.3 ships a draft; look again when two toolchains do.

### The work

- [ ] The experiments above.
- [ ] `EMRYS_FILTER_DEVICE` on what a kernel body reaches, and the CI job that compiles a device-only instantiation of each filter the device path takes with clang. Clang's `-foffload-implicit-host-device-templates` leaves a class template's members that are not templates host functions, and nvcc needs every annotation, so they are written out. The device-only check of #68 compiled only a `ParticleFilter` and an `RbParticleFilter`; its edits and test file are in that issue.
- [ ] What that check found the device rejecting inside function bodies. Eigen's indexed views, `x(indices)`, carry no `EIGEN_DEVICE_FUNC`, and become loops over the indices (`Conditionals.h`, `Measurement.h`). `std::pair{offset, tag}` in `TagPath.h` uses a deduction guide that Clang counts as a host function, and becomes `std::make_pair()`. `Composite`'s shared instance of an empty part is a mutable static, which device code cannot name, and becomes one it can, with the non-const `part()` keeping its signature. `selfadjointView().rankUpdate()` in `weightedCovarianceInPlace()` reaches Eigen's blocked product kernel, and becomes a `lazyProduct()`.
- [ ] The loop bodies capture by reference what they read, so a kernel would receive pointers to the host's stack: a backend passes each body what it reads by value or in memory the device reads.
- [ ] `Device` over Thrust (CUDA and rocThrust): the for-each, the reductions, resampling by scan and search, compaction, and a `UniversalAllocator` alias, on shared memory.
- [ ] A second backend over oneDPL and SYCL, which runs the device path on a CPU device in CI.
- [ ] Later: `BufferFor<Allocator, T>` for device-only memory, with an explicit copy to the host.
- [ ] Tests: propagations equal `Sequential` bitwise from the same counter-based seed, reductions within tolerance; compiled in CI, run on hardware by hand.
- [ ] Benchmark: the device path against the host's parallel path over the particle count.

Open questions:

- Where the device gets its normal draws: the standard distributions are not callable on a device, and the library writes no transform of its own. Drawing on the host before the loop is the fallback, and at $10^6$ particles in six dimensions it is $6 \times 10^6$ draws per step, about a tenth of a second, which by Amdahl's law caps the speedup at a few times. The generator signature #74 settles must not rule out an answer.
- Whether a `float` log-sum-exp over $10^7$ particles is accurate enough, or the evidence wants a `double` accumulator while the weights stay `float`.

## Documentation — in progress

The aim is documentation that can accompany a graduate course: every algorithm cited [published-algorithms-only], extensive examples, a well-structured reference, and the design explained for people and agents alike. The documents for each reader:

| Reader | Now | Once the guides are empty |
|---|---|---|
| Any agent, every session | `AGENTS.md` (CLAUDE.md imports it) | the same |
| Contributor | `style.md`, `decisions.md`, `roadmap.md`, the guides | `style.md`, `decisions.md`, `roadmap.md` |
| User and user's agent | `docs/usage.md` and the pages it lists, `examples/`, the public reference, `CHANGELOG.md` | the same |

- [ ] As each guide section settles, move it into the user's pages or the reference: explanation to a Markdown page in `docs/` (style.md, Documentation), examples to `examples/`, reasons to decisions.md; the section becomes a pointer. 0.1.0 was released with the guides as they were, about 8,800 lines and 93 open questions (decided 2026-11-12), and the move continues. The advertised launch waits for every guide reviewed and emptied, every question answered and none moved here (decided 2026-11-16). Work whose area no guide covers gets a review of its own, written as docs/guide/README.md says, before it is done. The guide README's table tracks both.
- [ ] A placed part held by reference, `additiveNoise(on<Range>(std::cref(mixture)))`, which `additiveNoise()` refuses today, though it takes `std::cref()` of a whole noise; `std::cref()` of a placed temporary cannot be written, so `on<>()` outside is the one order (found 2026-12-08).
- [ ] Lookup in both directions (#63, 2026-12-08, from the user's own use of the library): for each call that takes named arguments, marks, or policies, the list of what it takes and under what conditions, and for each of those the calls it may be given to, both checked against the code. The plan discussed: one table as data; a check over the Doxygen XML that each function's comment and each argument's comment agree with it, as `tools/check_policies.py` checks the policy namespaces; a compiled line for each accepted pair and a negative compile test for each refused one; and Doxygen subgroups of `Models` for named arguments, marks, and each kind of policy, so that each has a generated list. [patterns.md](../patterns.md) holds the lists by hand until then.
- [ ] The user's pages that usage.md lists (#63): a quick reference of compiled spellings by layer, and copy each code block of the user's pages from a compiled file by a tool with a `--check` mode, and check the links between the pages, which Doxygen breaks without a warning when they name a section or a file outside its inputs.
- [ ] A user page listing every circumstance in which the library may allocate: a count growing past its reserve, the first use of count-sized scratch [allocation], the standard algorithms under a policy other than `Sequential` [execution-policies], and anything sized by an unbounded space. Audit the headers for it rather than writing it from memory.
- [ ] What is thread-safe, on the user page: which calls on one filter may run at once (none that change it), whether two filters sharing a model may run on two threads, and what an execution policy's body may touch [execution-policies]. Audit the headers for it, as for allocation.
- [ ] An example on recorded data: a small public dataset, chosen for its license, beside an example that reads it with `<fstream>` itself, since I/O is not the library's.
- [ ] More examples beside those in `examples/`, among them learned models: a small network's weights embedded as Eigen matrices, under Unscented and under Linearized with its own Jacobian [returned-jacobians]; a heteroscedastic network as input noise; a learned process noise as an uncertain input [propagation-inputs]; an ensemble as the modes of a switching model. And a wide prior located by precise nonlinear measurements, such as ranges or Doppler shifts, under a `GaussianMixtureFilter` and as a mixture of IMMs, the row of choosing.md's table that has none.
- [ ] Contributor skills, in this repository's `.claude/skills/` (and `.agents/skills/` if another agent works here; [user-skills] says which agent reads which), apart from the user skills: `pre-pr` (the full suite in order, rebase before building, the batch from `next` to `dev`; AGENTS.md's CI and Doxygen paragraphs move into it), `new-entity` (test file and CMake entry, `\file` and `\ingroup`, deduction guides in `\cond` with a test through the alias and a row in patterns.md, allocation and `parallel.cpp` cases, bibliography entry, roadmap row), `record-decision`, `guide-review`, `guide-to-reference`, and `benchmark`. Each states a procedure and points to style.md and decisions.md.
- [ ] `emptyUpdate<M>()` of a `KalmanFilter`, and so of each filter whose result holds a `FilterUpdate` of a fixed number of branches, fails to compile for a measurement without mixture noise: the branches are a `std::array` of `FilterBranch`, whose `Innovation` has no default constructor, so `FilterUpdate<MeasurementSpace, 1>` has none. Decide what an empty innovation is (sized by the measurement space, as `Moments` is), or constrain `emptyUpdate()` to a run-time number of branches and say so (found 2026-11-22).

## Agent-friendly use — in progress

Make it cheap for a coding agent, working for someone who has just cloned the repository, to build a working estimator: few tokens read, few compile loops, and a numeric check that it is right. `docs/usage.md` and the programs in `examples/`, each run as a test that fails when its consistency check does, are the start, with the first user skill, `emrys-filter-build-estimator`, the CMake target that installs it [user-skills], and `examples/consumer/`, a project to copy that fetches the library, keeps template errors short, and installs the skills.

- [ ] Friction met writing the examples, for the library. Missing: `simulate()` of a `SwitchingModel` with its mode (imm.cpp draws the mode by hand from the chain's rows), built-in coordinated-turn and gyroscope-integration blocks (unicycle.cpp and attitude.cpp write their own, the largest part of each), the NEES of a particle set without building a `GaussianParams` from its moments, one mode's probability in fewer than three calls, and the weight of a region by tag path rather than a row index. A particle set that degenerates onto one particle reports nothing; only a NEES in the 1e43s showed it. GCC 14 warns `-Wmaybe-uninitialized` inside `GaussianParams`' copy (the cached `std::optional<Eigen::LLT>`) when `additiveNoise()` copies one, depending on inlining.
- [ ] A filter's description naming its model, its method, and its last update (accepted, NIS), after its name and state [printing-and-simulation].
- [ ] Usage page and skill: once the API index and `checkModel` exist, point to them, in usage.md and in step 3 of `emrys-filter-build-estimator`.
- [ ] Short compile errors: the model contracts as named concepts, checked by `static_assert`s with plain messages at each filter's entry, and `checkModel<Model, Space>()`.
- [ ] A compact API index generated from the Doxygen XML: each header's `\file` description and its public signatures.
- [ ] More user skills, as the evaluation shows where agents go wrong; candidates are choosing a filter for a problem, writing a process model, and checking an estimator on recorded data.
- [ ] An evaluation: fresh agents in a clean copy of `examples/consumer/` given fixed tasks (GPS and odometry EKF, quaternion attitude, a multimodal tracker), recording tokens, compile loops, and whether the consistency checks pass, with and without the skills, repeated after each change.
- [ ] The evaluation under agents other than Claude Code, each given the task, prompt, and pass criteria of the Doppler transmitter run: Codex CLI (a different model family, reading AGENTS.md and `.agents/skills/`, installed with `AGENT_SKILLS_DIRECTORY`), Copilot agent mode in VS Code and the Copilot coding agent working alone from an issue, Gemini CLI (GEMINI.md by default, so whether it finds usage.md unprompted), Cursor, and Aider, which loads no instructions file or skills and so tests usage.md alone. Record for each whether it found usage.md unprompted, installed and used the skills, and chose the filter choosing.md would.

Done when: a fresh agent's estimator passes its consistency check on the evaluation tasks, and its tokens and compile loops have dropped measurably from a baseline taken before this section.

## Verification — not started

Evidence that the library is efficient and builds where embedded users need it [benchmarks], [coverage], [embedded-builds], in the order each supports the next.

- [ ] Warnings: the tests, examples, and benchmarks build with `-Werror` and `/WX` (`EMRYS_FILTER_WARNINGS`, GCC without `-Wmaybe-uninitialized`, which Eigen's inlined code trips), and with `-Wshadow -Wconversion -Wsign-conversion -Wold-style-cast` under GCC and Clang since 2026-11-22. Left: a release build of the test suite in CI: the release presets build only the benchmark runners and the compile-cost units, so a variable read only by `EMRYS_FILTER_ASSERT` goes unused under `NDEBUG` unseen, as `ProcessModel.h`'s `propagate()` did until the Cortex-M build found it.
- [ ] Coverage [coverage]: `tools/coverage.py` and the `coverage` job report the headers by layer. On 2026-11-06 every one of the 1439 public functions was instantiated, 99.9% of 7055 regions executed, 96.5% of 2082 branch outcomes, and about 88% of 86,500 instantiations ran. The 10 regions never executed, listed in `coverage_unexecuted.txt` in the build directory, are accepted, not worth chasing: guards no input was found to reach, the modified Lentz method's two in `ChiSquared.h`, the quantile's bracket doubling to infinity (no probability below one at up to 1e9 degrees of freedom, in `float` or `double`), and `FormSteps.h:1166`; a factor's conditional failing in `Product.h` and `StudentT.h`, which no factor that passed its check does (a product checks its factors when it is made); `WithFallbacks::rootFromFactor()`'s assertion that a last fallback that cannot fail did not (`Roots.h:1097`); and `leafSupport()` (`Composite.h:690`), evaluated only at compile time but `constexpr` for MSVC. Each claimed compile error has a negative compile test, which `tools/check_compile_errors.py` checks, and the tests run in each `<compiler>-compile-errors` workflow. Found by the region tests and not fixed: `chiSquaredCdf()` in `float` loses its accuracy past about a million degrees of freedom, where its log-prefactor cancels. Left: the axis checklist with typed suites, for the branch outcomes and instantiations.
- [ ] No exceptions [embedded-builds]: the `gcc-no-exceptions` preset and CI job build the suite with `-fno-exceptions -fno-rtti`, leaving out the tests of the standard parallel policies, whose libstdc++ implementation catches exceptions (`tests/standard_policies.h`). Credible once the instantiation tier of coverage is met.
- [ ] Cortex-M [embedded-builds]: `benchmarks/cortex_m/` and its CI job run the ranging tests in `float` on the M4F and M7 under QEMU, with no heap, and report `.text`, `.data`, and stack per function. With `-DEMRYS_CORTEX_M_TARGET=nucleo` the same programs run on a NUCLEO-F446RE and a NUCLEO-F767ZI through OpenOCD, and `cycles.cpp` counts the cycles of a step; CI builds them for the boards and runs none. Left for benchmark 6 (benchmarks.md): a program of the filter alone, since the sizes now include the tests' double reference filter, simulator, and chi-squared quantiles, and the attitude filter, which is `double` only.
- [ ] Benchmarks [benchmarks]: the Callgrind CI job and the instruction-count ceiling (benchmarks.md has the plan). The ranging, attitude, and particle pairs exist and agree with their hand code; their ratios are in `docs/benchmarks.md`, and the cases over the ceiling are in benchmarks.md, section 1.

Done when: CI is warning-free with warnings as errors, the coverage job reports every public entity instantiated and every region executed, the no-exceptions and Cortex-M jobs pass, and the ranging numbers are published.

## Launch — in progress

What a first visitor meets before any feature matters, then what a reviewer looks for.

The launch is in two parts (decided 2026-11-12). The soft launch was 0.1.0, without an announcement, before the guides are empty (Documentation above). The advertised launch, the posts of #102, follows it, and waits for what the opening of this file says (decided 2026-11-16). Each guide question answered goes into a 0.x release with its `CHANGELOG.md` entry. The vcpkg and Conan submissions wait for the advertised launch (decided 2026-11-12, #100), and Discussions are turned on with it.

The repository is public since 2026-11-12, from one squashed commit, `cccafd0`. A release is tagged on `main`, which `dev` fast-forwards, and published there as a GitHub release; Zenodo archives each published release, not a pushed tag, so a release is published only from its tag. The reference is on Pages, and Discussions are off.

The front door:

- [ ] The Eigen 5.0 features the library uses, in the README. Its opening names Eigen 5, and its Install section says that 5 is required and 3.4 is not enough; `Core/Version.h` rejects an older Eigen.
- [ ] A C++23 module beside the headers [layered-headers], built if the three compiler families import it reliably; if not, a decision records why.
- [ ] What a precondition failure does, on the user's page: `EMRYS_FILTER_ASSERT` is `eigen_assert`, which aborts, and `NDEBUG` or `EIGEN_NO_DEBUG` silences it. A user's own definition may be an expression or a statement (`tests/assert_override.cpp`); a throwing one terminates inside a parallel loop body and across the containers' `noexcept` moves, such as `ParticleSet`'s. The other way an exception can come out is `std::bad_alloc` from a count-sized container's allocator when exceptions are on.

Getting the word out, once the front door is done: the README's comparison table and its numbers are what a reader checks in the first hour, and a thread that finds them wrong is the launch.

- [ ] Benchmarks against the other libraries that run the same problem, those in the README's comparison table and the ones a user would otherwise pick, by the method of benchmarks.md (claim 9), since a reader's first question is "how fast against X". The pairs written, the library paired for each claim and kind of user with each reason (the user's decisions, 2026-11-28), and what was found and left are in design/benchmarks.md, sections 1, 3, and 9; the results are in `docs/benchmarks.md`. A pair that does not agree is timed with a mark [benchmarks], behind a test that the difference is the other library's. OpenCV is found rather than fetched (`EMRYS_FILTER_BENCHMARK_OPENCV`, off by default). The pivoted LDLTs of a block that may be singular, and the LU inverses of `inverseFrom()`, stay Eigen's (the user's decision, 2026-11-26), and the fixed cost at 2D with 4 anchors is left as it is (the user's decision, 2026-11-29). Cycles per step on the Cortex-M are counted on a NUCLEO-F446RE and a NUCLEO-F767ZI against the hand code and TinyEKF (since 2026-12-03; omitted before for want of a board). To do: the pairs against sfwa/ukf on the attitude problem and kalmanif on a Lie group, with IKFoM in kalmanif's place if it does not build (#17); against WPILib's steady-state filter (#18); against pf (#7); and a problem with small updates against the hand code, TinyEKF, and mherb/kalman (#121). FrancoisCarouge/Kalman's pair was removed, its Joseph-form finding going to the options table, and OpenCV's rows on the results page are a sentence. beluga, SymForce, which ships no recursive filter, and MCKL are not compared.
- [ ] The projects in the README's comparison table: an example that wraps a manif group as a `Space`, written before the advertised launch and sent to manif's authors; GTSAM's forum is where "a recursion, not a graph" questions land.
- [ ] The academic track, in parallel and months long: a JOSS paper beside the `CITATION.cff` and its DOI, since "every algorithm cited, nothing invented here" and documentation that can accompany a graduate course are what JOSS reviews for, and a paper is what puts a library on a syllabus; and `docs/research.md`'s open problems sent to advisors in the ISIF and FUSION community directly, since each is scoped for a graduate student.
- [ ] After the advertised launch, an email to each author whose algorithm the library implements, inviting a review of the implementation (proposed 2026-11-22). One email per person, not per paper, to the corresponding author at a current address; for a source whose authors have died, such as Kalman's, a current group in the area instead. Each email names the entries it covers, links the code that implements each at a tagged release (not `dev`, whose lines move), lists the departures the entry's note records with a question on each, and links a program that runs the method: where the paper has an example, that example reproduced, built and run as a test (`examples/papers/<anchor>.cpp` or a test file) so it keeps compiling, printing the paper's numbers beside the library's, with any that differ named as a question rather than left out. It says that coding agents wrote much of the code, offers a public place for the answer (a GitHub Discussion, or an "algorithm review" issue template), and asks whether the author would like to be named in an acknowledgments list. Waits for the review of every algorithm against its source, #80 and #99: no email goes out for an entry that says **Not read.** Before the emails, a prioritized list of the algorithms for the maintainer's own full review, reading the paper and checking the code against it, first those the most users run and those whose notes record departures; since the emails go out over time, the maintainer reads as many of each email's papers as possible before that email goes out, and each email says which of its papers the maintainer read in person. Sent a few at a time, so that what the first replies find is fixed before the next. The list of recipients, their addresses, and their replies are kept outside this public repository; what an answer changes goes in the code and the entry's note. The email to Barfoot, Forbes, and D'Eleuterio also asks what the family of their eq. 44, $\phi(\theta) = 2m \tan(\theta / 2m)$, should be called: the paper introduces it as a generalization "using higher-order Cayley transformations" and gives it no name, and `charts::Cayley<m>` may be renamed by the answer.
- [ ] JOSS's README badge beside the DOI and the OpenSSF Best Practices badge, added once the paper above is accepted, since it is the one badge that stands for peer review. Repology's packaging badge is #100's.
- [ ] The agent story as a second launch, after the main one so that neither post explains the other: the skill in `skills/` submitted to the skills directories and written up on its own. It waits for the evaluation under agents other than Claude Code (Agent-friendly use above), since "agent-friendly" is then a claim about Codex, Copilot, Gemini CLI, Cursor, and Aider with that evaluation's results as the evidence, and the write-up says what each found unprompted and whether its estimator passed its consistency check.
- [ ] Not channels: Chocolatey, winget, and Scoop install applications, not libraries a build finds; they are where a contributor gets CMake, Ninja, clang-format, and Doxygen.

Allocation [allocation]:

- [ ] A Rao-Blackwellized update under mixture noise allocates each point's branches, since its result, which now owns its arrays, has no slot to keep them in.
- [ ] A point-mass filter with a hybrid per cell, and a particle filter with a hybrid per particle, allocate at every update the IMM result they reuse across the points (rao-blackwellized-filters.md Q26), and run their points only in order (Q25).
- [ ] `drawSamples()` of a gamma, `drawParticleGaussian()`, the fitting, and the samplers' batches build owning sample sets, which a bounded space shouldn't need.
- [ ] `GridGaussianParams::subdivide()`, `PointGrid::subdivided()`, and `collapseGivenPoints` allocate from the global heap (rao-blackwellized-filters.md Q18); `PoissonEmission`, `ExponentialEmission`, and `ArrivalInterval` copy their rates into every measurement (hidden-markov-filter.md Q5).
- [ ] The smoothers refactorize each step's propagated covariance on every `smooth()`, and the information form builds the covariance where the root suffices. Left as they are, with reasons: the histories copy the filtered estimate into the smoothed slot at `push()`; `MixtureFitter` allocates per iteration; the measurement steps of FormSteps.h factorize the read block again after `Transform::root()`; `Transform` evaluates the function once more to size a resizable output.

Decisions and comments that disagree with the code:

- [ ] The page numbers of Särkkä, Bunch, and Godsill (2012) in the bibliography, from the SYSID 2012 proceedings.
- [ ] GCC 14 at CI's `-Og` with `-Wmaybe-uninitialized` (checked over every test, example, and benchmark on 2026-11-22) is silent on the sites `-O1` flagged before: the autodiff reset in `Reset.h`, the arrival step, `smoothStep`, the hybrid smoother, `FloorModes`, the hybrid collapse, and `additiveNoise()`. It flags Eigen's copy of a `Map`'s empty `Stride` in `isApprox()`, which the build's `-Wno-maybe-uninitialized` is for, and one false positive: `GivenComponent`'s `pinned{space, measurement}` (`ImmFilter.h`), whose members are declared in order, seen in the Rao-Blackwellized filters' tests through the temporary built in `ImmRecursion`'s update given a block. The flag stays off while Eigen's warning shows; a `GivenComponent` named before the call may silence the other.

Performance with no change to results:

- [ ] The Gauss-Hermite rule runs an eigensolver on every transform; compute it at compile time without a stored table (a `consteval` bisection on the Sturm count found the roots exactly). The spherical simplex's steps are computed on every transform too. Decide what a multiprecision or autodiff scalar takes.

**Breaking**: guide questions whose likely answer breaks code or changes results, to answer first of the questions the advertised launch waits for (an answer that keeps today's behavior settles one too):

- [ ] hidden-markov-filter.md Q1 (the chain first in `HiddenMarkovFilter`), Q3 (an emission in another scalar), Q6 (`persistent()` takes a probability in one chain and a rate in the other).
- [ ] particle-filter.md Q7, Q9, and Q10.
- [ ] rao-blackwellized-filters.md Q1, Q3, Q4, Q8, Q11, Q13, Q16, and Q19.
- [ ] smoothing.md Q8 (`ValueSequence::values` holds flat indices), whose favored answer is typed queries on a flat index, `has<Turn>(space, v)` (what `internal::ValueLocation::matches` does) and `indexIn<Cell>(space, v)`, the reverse of `valueOf` and `at<>()`, not a value type; Q1 under its unfavored option.

## Upstream to Eigen

General-purpose pieces Eigen lacks, to offer once ours have settled [eigen-partner].

- **Inverse regularized incomplete gamma** for `unsupported/Eigen/SpecialFunctions`, $P^{-1}(a, p)$ and $Q^{-1}(a, q)$; `chiSquaredQuantile()`'s safeguarded Newton iteration on `numext::igamma` is the prototype.
- **Allocators for dynamic-size matrices**, which is why [allocation] leaves unbounded spaces on the global heap. A separate project.
- **Triangularization in place without the orthogonal factor**: `triangularize()` in `Core/Triangularization.h` [gaussian-forms], as a `HouseholderQR::computeInPlace()` that discards the reflections or a free function.

## Deferred past the advertised launch

- The GPU backend (above), with its API made ready by #68.
- Counter-based random numbers, #74 (decided 2026-11-21): `std::philox4x32` is standardized in C++26, so the work waits for a standard library that has it and brings no generator of its own.
- Particle flow as a proposal (Daum and Huang 2007; Li and Coates 2017).
- Teaching aids (decided 2026-11-16): a course syllabus, an ordered path through the examples and the user's pages that a graduate course can follow, from the constant-velocity Kalman filter to the hybrid filters, with the fixed-gain, GPB, and ensemble filters where a course meets them; and a Gemini Gem for students, given the syllabus, usage.md, choosing.md, and the examples as its knowledge.
- Maybe before the advertised launch, undecided (2026-11-16): the Rao-Blackwellized point-mass filter's propagation between cells (Šmídl and Gašperin 2013; Duník et al. 2019): the block moves by a convolution of the cell probabilities with its transition density, the rest entering as noise on the block (Pocoma et al. 2023, §III-D), which [rb-point-mass] now rejects. It revives pruned cells and costs a pass over cell pairs, so it waits for a use whose fixed block moves; until then that use is `RbParticleFilter`'s.
