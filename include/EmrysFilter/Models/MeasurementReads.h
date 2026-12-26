#pragma once

/** \file
 * How an update reads a measurement, all internal (decisions.md [model-arguments], [measurement-space-functions],
 * [additive-noise], [method-per-measurement]): ResolvedMeasurement, an observation resolved against a state space,
 * which builds on ResolvedReads.h's resolution of the model's reads() against the state and the call's arguments,
 * builds the output space, places the additive noise, calls the function with its input gathered once per evaluation,
 * and splits a returned Jacobian by input; the predicted measurement's moments; and the covariance the uncertain
 * inputs carry through the function. Read IteratedUpdate.h next.
 */

#include <array>
#include <concepts>
#include <cstddef>
#include <expected>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <Eigen/Cholesky>

#include <EmrysFilter/Core/Allocation.h>
#include <EmrysFilter/Core/Cholesky.h>
#include <EmrysFilter/Core/Execution.h>
#include <EmrysFilter/Core/Macros.h>
#include <EmrysFilter/Core/Multiply.h>
#include <EmrysFilter/Core/Solve.h>
#include <EmrysFilter/Core/Weights.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/Product.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/MeasurementUpdate.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/ResolvedReads.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>

namespace Emrys
{

namespace internal
{

/** What a ResolvedMeasurement holds in place of additive noise when its model has none. */
struct NoNoise
{};

/** An observation \a M (an Observed) resolved against the state space \a Space (decisions.md
 * [model-arguments]): its model's reads() resolved against the state and the call's arguments
 * (ResolvedReads), its output space, the additive noise placed in the output space, and the
 * function called with its input gathered once per evaluation, a returned Jacobian split by input.
 * An update resolves its measurement once, at its start, and reads this. Valid while the
 * observation and the space are.
 *
 * \a M may also wrap an observation with noise of its own (WithNoiseComponent), marked by \c OwnNoise,
 * whose noise() is then read in place of the model's named argument.
 *
 * A model that names no output space has it found by calling its function in \a StateScalar, the
 * scalar of the state it is resolved for, the scalar the function is called in at a point, so that a
 * function written for that scalar alone is called in it. The observation, the noise, the call's inputs,
 * and the constants of affine() are in that scalar too, which this checks for every filter
 * (decisions.md [measurement-scalars]).
 */
template <typename StateScalar, typename M, typename Space>
class ResolvedMeasurement : public ResolvedReads<typename M::ModelType, typename M::ArgumentsType, Space>
{
    /** The reads() resolved, which this builds on. */
    using Base = ResolvedReads<typename M::ModelType, typename M::ArgumentsType, Space>;

public:

    using ObservedType = M;                         ///< the observation
    using Model = typename M::ModelType;            ///< the model
    using Function = typename Model::FunctionType;  ///< its function, or NoFunction
    using Method = typename M::MethodType;          ///< the method, or NoMethod

    static constexpr bool HasFunction = Model::HasFunction;      ///< whether the model has a function
    static constexpr bool HasMethod = M::HasMethod;              ///< whether a method was given
    static constexpr bool HasObservation = M::HasObservation;    ///< whether an observed value was given
    static constexpr bool OwnNoise = requires { M::OwnNoise; };  ///< whether \a M brings its own noise

    /// whether the measurement has additive noise, from the model's named argument or its own
    static constexpr bool HasAdditiveNoise = OwnNoise || Model::template has<NamedArgumentKind::additiveNoise>;

    // A filter that tracks the noise's mode axis gives each mode its own component (OwnNoise); any other
    // reads the alternatives as a mixture, by their weights [by-mode].
    static_assert(
        OwnNoise || !Model::template has<NamedArgumentKind::additiveNoise>
            || !isUnweightedModeNoise<typename Model::template NamedArgumentType<NamedArgumentKind::additiveNoise>>,
        "a filter without the noise's mode axis reads its alternatives as a mixture, so give each a weight: "
        "when<Value>(noise).weight(probability)"
    );

    /// whether the model has a likelihood of its own, logLikelihood(g)
    static constexpr bool HasLogLikelihood = Model::template has<NamedArgumentKind::logLikelihood>;

    /// whether the model has a draw of its observation, sample(g)
    static constexpr bool HasSample = Model::template has<NamedArgumentKind::sample>;

    /// whether that likelihood is batched, logLikelihood(g, batched()) (decisions.md [batched-functions])
    static constexpr bool BatchedLikelihood = [] {
        if constexpr (HasLogLikelihood)
        {
            return isBatched<decltype(Model::template NamedArgumentType<NamedArgumentKind::logLikelihood>::function)>;
        }
        else
        {
            return false;
        }
    }();

    using Base::ArgumentCount;
    using Base::InputCount;
    using Base::ItemCount;
    using Base::StateCount;
    using typename Base::In;
    using typename Base::Reads;
    using typename Base::StatePaths;

    /** Item \a I of reads(). */
    template <std::size_t I>
    using Item = typename Base::template Item<I>;

    /** Argument \a J of the call. */
    template <std::size_t J>
    using Argument = typename Base::template Argument<J>;

    /** A vector in the input space, in \a T. */
    template <typename T>
    using InVector = typename Base::template InVector<T>;

private:

    using Base::argumentIsUncertain;
    using Base::argumentOf;
    using Base::inputIndexOf;
    using Base::inputItems;
    using Base::inState;
    using Base::m_differenceRows;
    using Base::m_in;
    using Base::m_reads;
    using Base::m_stateDifferenceSize;
    using Base::m_valueRows;
    using Base::stateIndexOf;
    using Base::stateItems;

    /** The scalar the output space is probed with: the state's. */
    using ProbeScalar = StateScalar;

    /// whether the output space is the space of the model's one unplaced additive noise
    static constexpr bool OutputFromNoise = [] {
        if constexpr (Model::template has<NamedArgumentKind::outputSpace>
                      || Model::template has<NamedArgumentKind::writes>)
        {
            return false;
        }
        else if constexpr (Model::template has<NamedArgumentKind::additiveNoise>)
        {
            return Model::template NamedArgumentType<NamedArgumentKind::additiveNoise>::HasOwnSpace;
        }
        else
        {
            return false;
        }
    }();

    /** \returns the output space's type, wrapped (decisions.md [sensors]): from outputSpace(), from
     * writes(), the space of the one unplaced additive noise, from a function that names it, or a
     * Linear sized by what the function returns; NoOutputSpace for a model with no function
     */
    [[nodiscard]] static consteval auto
    outputType()
    {
        if constexpr (Model::template has<NamedArgumentKind::outputSpace>)
        {
            using Named = typename Model::template NamedArgumentType<NamedArgumentKind::outputSpace>;
            return std::type_identity<decltype(std::declval<Named const &>().in(std::declval<Space const &>()))>{};
        }
        else if constexpr (Model::template has<NamedArgumentKind::writes>)
        {
            return std::type_identity<
                typename Model::template NamedArgumentType<NamedArgumentKind::writes>::OutputSpace>{};
        }
        else if constexpr (OutputFromNoise)
        {
            return std::type_identity<typename Model::template NamedArgumentType<
                NamedArgumentKind::additiveNoise>::Distribution::SpaceType>{};
        }
        else if constexpr (requires { typename Function::OutputSpaceType; })
        {
            return std::type_identity<typename Function::OutputSpaceType>{};
        }
        else if constexpr (HasFunction && functionForm<Function, In, NoOutputSpace, InVector<ProbeScalar>> == 0)
        {
            // A function in no form: instantiating callForm() gives its message, and a space of one
            // coordinate stands in for the output's, so that what follows adds no errors about it.
            using Refused [[maybe_unused]] = decltype(callForm(
                std::declval<Function const &>(),
                std::declval<In const &>(),
                std::declval<NoOutputSpace const &>(),
                std::declval<InVector<ProbeScalar> const &>()
            ));
            return std::type_identity<Linear<1>>{};
        }
        else if constexpr (HasFunction)
        {
            using Returned = decltype(vectorReturned(callForm(
                std::declval<Function const &>(),
                std::declval<In const &>(),
                std::declval<NoOutputSpace const &>(),
                std::declval<InVector<ProbeScalar> const &>()
            )));
            using Evaluated = std::remove_cvref_t<decltype(valueOf(std::declval<Returned>()).eval())>;
            static_assert(Evaluated::ColsAtCompileTime == 1, "a measurement model's function returns a column vector");
            return std::type_identity<Linear<Evaluated::RowsAtCompileTime, Evaluated::MaxRowsAtCompileTime>>{};
        }
        else
        {
            return std::type_identity<NoOutputSpace>{};
        }
    }

public:

    /** The output space. */
    using Out = typename decltype(outputType())::type;

    static constexpr bool HasOutputSpace = !std::is_same_v<Out, NoOutputSpace>;  ///< whether there is one

    /** The additive noise, placed in the output space (placeNoise()), the observation's own, or NoNoise. */
    using NoiseType = typename decltype([] {
        if constexpr (OwnNoise)
        {
            return std::type_identity<typename M::NoiseType>{};
        }
        else if constexpr (HasAdditiveNoise)
        {
            static_assert(
                HasOutputSpace,
                "additive noise needs the model's output space, from writes(), outputSpace(), or its function's result"
            );
            return std::type_identity<decltype(placeNoise(
                std::declval<Out const &>(),
                std::declval<Model const &>().template namedArgument<NamedArgumentKind::additiveNoise>()
            ))>{};
        }
        else
        {
            return std::type_identity<NoNoise>{};
        }
    }())::type;

private:

    /// whether the observation, if there is one, is in the state's scalar
    static constexpr bool ObservationInScalar = [] {
        if constexpr (HasObservation)
        {
            return isInScalar<decltype(std::declval<M const &>().observation()), StateScalar>();
        }
        else
        {
            return true;
        }
    }();

    /// whether the additive noise, if there is any, is in the state's scalar
    static constexpr bool NoiseInScalar = [] {
        if constexpr (HasAdditiveNoise)
        {
            return isInScalar<typename NoiseType::Distribution, StateScalar>();
        }
        else
        {
            return true;
        }
    }();

    // One scalar for the state and the whole measurement (decisions.md [measurement-scalars]).
    static_assert(
        ObservationInScalar,
        "the observation given to observe() has another scalar than the state: a filter in float takes an "
        "observation in float, z.cast<float>() (decisions.md [measurement-scalars])"
    );
    static_assert(
        NoiseInScalar && argumentsInScalar<typename M::ArgumentsType, ArgumentKind::noise, StateScalar>,
        "the measurement's noise has another scalar than the state: a filter in float takes additiveNoise() and "
        "measurementNoise() in float (decisions.md [measurement-scalars])"
    );
    static_assert(
        argumentsInScalar<typename M::ArgumentsType, ArgumentKind::uncertain, StateScalar>
            && argumentsInScalar<typename M::ArgumentsType, ArgumentKind::sure, StateScalar>,
        "an input of the measurement has another scalar than the state: a filter in float takes uncertain and sure "
        "inputs in float (decisions.md [measurement-scalars])"
    );
    static_assert(
        affineConstantsInScalar<Function, StateScalar>,
        "a matrix or an offset in the measurement model's affine() has another scalar than the state: a filter in "
        "float takes them in float (decisions.md [measurement-scalars])"
    );

public:

    /// whether the additive noise is a mixture, so an update has a branch per component
    static constexpr bool MixtureNoise = [] {
        if constexpr (HasAdditiveNoise)
        {
            return isGaussianMixture<typename NoiseType::Distribution>;
        }
        else
        {
            return false;
        }
    }();

    /** The repair of an innovation covariance that is not positive definite, as the observation
     * names it (decisions.md [innovation-cholesky]).
     */
    using InnovationRepair = typename M::InnovationRepair;

    /** The blocks the update considers, as the observation names them (decisions.md [consider-states]). */
    using ConsiderType = typename M::ConsiderType;

    /** Resolves \a measurement against \a space, which both outlive this. */
    ResolvedMeasurement(M const & measurement, Space const & space)
        : Base{measurement.arguments(), space, measurement.model()}
        , m_measurement{measurement}
        , m_out{makeOut(measurement, space)}
        , m_noise{makeNoise(measurement)}
    {}

    /** \returns the observation */
    [[nodiscard]] M const &
    observed() const
    {
        return m_measurement;
    }

    /** \returns the model */
    [[nodiscard]] Model const &
    model() const
    {
        return m_measurement.model();
    }

    /** \returns the method */
    [[nodiscard]] Method const &
    method() const
    {
        return m_measurement.method();
    }

    /** \returns the observed value */
    [[nodiscard]] decltype(auto)
    observation() const
        requires HasObservation
    {
        return m_measurement.observation();
    }

    /** \returns the covariance update form */
    [[nodiscard]] decltype(auto)
    covarianceUpdate() const
    {
        return m_measurement.covarianceUpdate();
    }

    /** \returns what carries the covariance when the update moves the mean */
    [[nodiscard]] auto
    covarianceCarry() const
    {
        return m_measurement.covarianceCarry();
    }

    /** \returns the output space instance, the measurement space */
    [[nodiscard]] Out const &
    space() const
        requires HasOutputSpace
    {
        return m_out;
    }

    /** \returns the additive noise, placed in the output space */
    [[nodiscard]] NoiseType const &
    noise() const
        requires HasAdditiveNoise
    {
        return m_noise;
    }

    /** \returns the function at the blocks read, given as \a joint, a vector over the joint space of
     * reads(), and at the uncertain inputs \a inputs, one vector each in the order of inputs(): its
     * value, or a WithJacobian whose blocks are the joint's and then each input's (decisions.md
     * [returned-jacobians])
     */
    template <typename Joint, typename... Inputs>
    [[nodiscard]] auto
    evaluate(Joint const & joint, Inputs const &... inputs) const
    {
        static_assert(sizeof...(Inputs) == InputCount, "the function takes one vector per uncertain input");
        using T = typename Joint::Scalar;
        return split<false>(call(this->template gather<T>(joint, std::tuple<Inputs const &...>{inputs...})), joint);
    }

    /// whether the model's function is given writesHessians(), so that evaluateHessians() asks for them
    static constexpr bool WritesHessians = writesPointHessians<Function>;

    /** \returns the function, given writesHessians(), at the blocks read, given as \a joint, and at the
     * uncertain inputs \a inputs, as evaluate() takes them, asked for its Hessians: a WithHessians whose
     * Jacobian and Hessians are in the joint differences of the blocks read and then each input's
     * (jointHessians(), decisions.md [second-order-methods])
     */
    template <typename Joint, typename... Inputs>
    [[nodiscard]] auto
    evaluateHessians(Joint const & joint, Inputs const &... inputs) const
        requires WritesHessians
    {
        static_assert(sizeof...(Inputs) == InputCount, "the function takes one vector per uncertain input");
        using T = typename Joint::Scalar;
        auto const x = this->template gather<T>(joint, std::tuple<Inputs const &...>{inputs...});
        return this->template jointHessians<false>(m_measurement.model().function().withHessians(m_in, m_out, x));
    }

    /** \returns evaluateHessians() at the whole state \a state, a vector in the state space, as
     * evaluateAtState() takes it: its Jacobian and Hessians in the whole state's differences, zero outside the
     * blocks read, and then each input's
     */
    template <typename State, typename... Inputs>
    [[nodiscard]] auto
    evaluateHessiansAtState(State const & state, Inputs const &... inputs) const
        requires WritesHessians
    {
        static_assert(sizeof...(Inputs) == InputCount, "the function takes one vector per uncertain input");
        using T = typename State::Scalar;
        auto const x =
            this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<Inputs const &...>{inputs...});
        return this->template jointHessians<true>(m_measurement.model().function().withHessians(m_in, m_out, x));
    }

    /** \returns evaluate() of the value alone: a function given writesJacobians() asked for no
     * Jacobian, and any other's Jacobian dropped
     */
    template <typename Joint, typename... Inputs>
    [[nodiscard]] auto
    evaluateValue(Joint const & joint, Inputs const &... inputs) const
    {
        static_assert(sizeof...(Inputs) == InputCount, "the function takes one vector per uncertain input");
        static_assert(HasFunction, "a measurement model known by its likelihood alone has no function to evaluate");
        using T = typename Joint::Scalar;
        auto const x = this->template gather<T>(joint, std::tuple<Inputs const &...>{inputs...});
        return vectorReturned(callValueForm(m_measurement.model().function(), m_in, m_out, x));
    }

    /** \returns evaluate() with a function given writesJacobians() asked for the Jacobian of the
     * blocks the factored transform reads alone (factoredBlocks()), zero in the others' columns
     */
    template <bool Shared = true, typename Joint, typename... Inputs>
    [[nodiscard]] auto
    evaluateFactored(Joint const & joint, Inputs const &... inputs) const
    {
        static_assert(sizeof...(Inputs) == InputCount, "the function takes one vector per uncertain input");
        static_assert(HasFunction, "a measurement model known by its likelihood alone has no function to evaluate");
        using T = typename Joint::Scalar;
        auto const x = this->template gather<T>(joint, std::tuple<Inputs const &...>{inputs...});
        constexpr auto wanted = Base::template factoredBlocks<std::tuple_size_v<InputBlocks<In>>, Shared>();
        return split<false>(
            vectorReturned(callWantedForm(m_measurement.model().function(), wanted, m_in, m_out, x)),
            joint
        );
    }

    /** \returns the function at the whole state \a state, a vector in the state space, and at the
     * uncertain inputs \a inputs, one vector each in the order of inputs(), or at their means when
     * none is given: its value, or a WithJacobian whose blocks are one over the whole state's
     * differences, zero outside the blocks read, and then each input's
     */
    template <typename State, typename... Inputs>
    [[nodiscard]] auto
    evaluateAtState(State const & state, Inputs const &... inputs) const
    {
        static_assert(
            sizeof...(Inputs) == InputCount || sizeof...(Inputs) == 0,
            "the function takes one vector per uncertain input, or none to read each at its mean"
        );
        using T = typename State::Scalar;
        return split<true>(
            call(this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<Inputs const &...>{inputs...})),
            state
        );
    }

    /** \returns evaluateAtState() with a function given writesJacobians() asked for the Jacobian of
     * the blocks \a wanted says alone, one flag per block of its input, zero in the others' columns
     */
    template <typename Wanted, typename State, typename... Inputs>
    [[nodiscard]] auto
    evaluateAtStateWanted(Wanted const & wanted, State const & state, Inputs const &... inputs) const
    {
        static_assert(sizeof...(Inputs) == InputCount, "the function takes one vector per uncertain input");
        static_assert(HasFunction, "a measurement model known by its likelihood alone has no function to evaluate");
        using T = typename State::Scalar;
        auto const x =
            this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<Inputs const &...>{inputs...});
        return split<true>(
            vectorReturned(callWantedForm(m_measurement.model().function(), wanted, m_in, m_out, x)),
            state
        );
    }

    /** \returns whether every block the function reads lies within the block of the state that the path \a Block
     * names or has no coordinate in it, as the types of a fixed-size state say, so that evaluateAtStateOutside()
     * serves: false for a model that reads the whole state, selected repetitions, or a vector of a pose, whose columns
     * turn at the point read ([pose-parts])
     */
    template <typename Block>
    [[nodiscard]] static consteval bool
    readsApartFrom()
    {
        if constexpr (Base::Whole || !FixedSizeSpace<Space> || ReadsPoseVector)
        {
            return false;
        }
        else
        {
            return []<std::size_t... K>(std::index_sequence<K...>) {
                return (itemApartFrom<Block, stateItems(K)>() && ... && true);
            }(std::make_index_sequence<StateCount>{});
        }
    }

    /** \returns evaluateAtState() with a function given writesJacobians() asked for no block that lies within the
     * block of the state that \a Block names, whose rows among the differences are \a block, and with the state's
     * Jacobian over the \a Cols differences outside it alone, in order. The function readsApartFrom() the block.
     */
    template <int Cols, typename Block, typename State, typename... Inputs>
    [[nodiscard]] auto
    evaluateAtStateOutside(BlockRows const & block, State const & state, Inputs const &... inputs) const
    {
        static_assert(sizeof...(Inputs) == InputCount, "the function takes one vector per uncertain input");
        static_assert(HasFunction, "a measurement model known by its likelihood alone has no function to evaluate");
        using T = typename State::Scalar;
        auto const x =
            this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<Inputs const &...>{inputs...});
        constexpr auto wanted = blocksOutside<Block>();
        return splitOutside<Cols, Block>(
            vectorReturned(callWantedForm(m_measurement.model().function(), wanted, m_in, m_out, x)),
            block
        );
    }

    /** \returns evaluateAtState() of the value alone: a function given writesJacobians() asked for
     * no Jacobian, and any other's Jacobian dropped
     */
    template <typename State, typename... Inputs>
    [[nodiscard]] auto
    evaluateValueAtState(State const & state, Inputs const &... inputs) const
    {
        static_assert(sizeof...(Inputs) == InputCount, "the function takes one vector per uncertain input");
        static_assert(HasFunction, "a measurement model known by its likelihood alone has no function to evaluate");
        using T = typename State::Scalar;
        auto const x =
            this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<Inputs const &...>{inputs...});
        return vectorReturned(callValueForm(m_measurement.model().function(), m_in, m_out, x));
    }

    /** \returns the model's own \f$ \log p(z \mid x) \f$ at the whole state \a state, from its
     * logLikelihood() named argument, <tt>g(inSpace, x, z)</tt>, with each uncertain input at its mean
     */
    template <typename State>
    [[nodiscard]] auto
    logLikelihoodAt(State const & state) const
        requires(HasLogLikelihood && HasObservation)
    {
        return logLikelihoodAtRows(state, Eigen::Index{0});
    }

    /** \returns the model's own \f$ \log p(z \mid x) \f$ at the rows \a rows of a state from row
     * \a start on, which must hold every block read, with each uncertain input at its mean
     */
    template <typename Rows>
    [[nodiscard]] auto
    logLikelihoodAtRows(Rows const & rows, Eigen::Index start) const
        requires(HasLogLikelihood && HasObservation)
    {
        using T = typename Rows::Scalar;
        if constexpr (BatchedLikelihood)
        {
            // A batch of one column.
            auto x = internal::uninitialized<InMatrix<T>>();
            x.resize(valueDimension(m_in), 1);
            this->template gatherColumnsFromRows<T>(
                x,
                [&](Eigen::Index) -> Rows const & {
                    return rows;
                },
                start
            );
            auto result = Eigen::Matrix<T, 1, 1>{T(0)};
            batchedLogLikelihoods(x, result);
            return result(0);
        }
        else
        {
            return callWithScalar<T>(
                model().template namedArgument<NamedArgumentKind::logLikelihood>().function,
                m_in,
                this->template gatherFromRows<T>(rows, start, std::tuple<>{}),
                m_measurement.observation()
            );
        }
    }

    /** \returns a draw of the observation at the whole state \a state from \a rng, by the model's
     * sample() named argument, <tt>g(inSpace, x, rng)</tt>, with the uncertain inputs at the vectors \a inputs,
     * one per input, or at their means when none is given
     */
    template <typename State, typename G, typename... Inputs>
    [[nodiscard]] auto
    sampleAtState(State const & state, G & rng, Inputs const &... inputs) const
        requires HasSample
    {
        static_assert(
            sizeof...(Inputs) == InputCount || sizeof...(Inputs) == 0,
            "the draw takes one vector per uncertain input, or none to read each at its mean"
        );
        using T = typename State::Scalar;
        return callWithScalar<T>(
            model().template namedArgument<NamedArgumentKind::sample>().function,
            m_in,
            this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<Inputs const &...>{inputs...}),
            rng
        );
    }

    /** A matrix whose columns are vectors in the input space, in \a T: a batched function's input. */
    template <typename T>
    using InMatrix = MatrixOf<
        T,
        valueDimensionAtCompileTime<In>,
        Eigen::Dynamic,
        maxValueDimensionAtCompileTime<In>,
        Eigen::Dynamic>;

    /// whether the function is batched, given batched() (decisions.md [batched-functions])
    static constexpr bool BatchedFunction = takesBatches<Function>;

    /// whether the batched function's Jacobian is taken in dual numbers, its mark giving none
    static constexpr bool DifferentiatesBatches =
        BatchedFunction && std::is_same_v<BatchMarkOrNone<Function>, NoJacobians>;

    /** A matrix whose columns are vectors in the output space, in \a T: a batched function's output. */
    template <typename T, typename S = Out>
    using OutMatrix =
        MatrixOf<T, valueDimensionAtCompileTime<S>, Eigen::Dynamic, maxValueDimensionAtCompileTime<S>, Eigen::Dynamic>;

    /** \returns the most points the batched function is given in one call, batchSize() */
    [[nodiscard]] Eigen::Index
    batchSize() const
        requires BatchedFunction
    {
        return batchSizeOf(m_measurement.model().function());
    }

    /** \returns the most points the batched logLikelihood() is given in one call, batchSize() */
    [[nodiscard]] Eigen::Index
    likelihoodBatchSize() const
        requires BatchedLikelihood
    {
        return batchSizeOf(model().template namedArgument<NamedArgumentKind::logLikelihood>().function);
    }

    /** Calls the batched function once over \a x, the inputs of a batch, a column per point, writing
     * into \a y a column per point in the output space, with no Jacobian wanted (decisions.md
     * [batched-functions]).
     */
    template <typename X, typename Y>
    void
    evaluateBatch(X const & x, Y && y) const
        requires BatchedFunction
    {
        callBatched(m_measurement.model().function(), m_in, m_out, x, y);
    }

    /** Writes into \a y the function at \a x, the inputs of a batch, a column per point, by one call
     * of the batched function, and into \a jacobians its Jacobian over the uncertain inputs, in the
     * order of inputs(), a block of columns per point, any dual numbers it is differentiated in made in
     * \a room, or in storage of their own where it is null (internal::callBatchedWithJacobiansIn())
     */
    template <typename X, typename Y, typename J>
    void
    evaluateBatchWithInputJacobians(
        X const & x,
        Y & y,
        J & jacobians,
        BatchDual<In, typename X::Scalar> * room = nullptr
    ) const
        requires BatchedFunction
    {
        auto wanted = std::array<bool, std::tuple_size_v<InputBlocks<In>>>{};
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((wanted[I] = argumentIsUncertain(I)), ...);
        }(std::make_index_sequence<ItemCount>{});
        callBatchedWithJacobiansIn(
            room,
            m_measurement.model().function(),
            m_in,
            m_out,
            x,
            wanted,
            Base::template sharedBlocks<std::tuple_size_v<InputBlocks<In>>>(),
            y,
            jacobians
        );
    }

    /// whether a block read is a vector of a PoseGroup, whose Jacobian's columns are turned by the rotation at the
    /// point read, which a stage that evaluated the function in a batch does not keep
    static constexpr bool ReadsPoseVector = [] {
        for (std::size_t k = 0; k < Reads::Count; ++k)
        {
            if (Reads::part(k) == PosePart::vectors)
            {
                return true;
            }
        }
        return false;
    }();

    /// whether the function is batched and writes its Jacobians, writesJacobians() (decisions.md
    /// [returned-jacobians]), so that a stage evaluates it with them in a batch: not where it reads a vector of a
    /// pose, whose columns turn at the point read ([pose-parts])
    static constexpr bool BatchedWithJacobians = [] {
        if constexpr (BatchedFunction)
        {
            return !std::is_same_v<BatchMark<Function>, NoJacobians> && !ReadsPoseVector;
        }
        else
        {
            return false;
        }
    }();

    /** \returns the columns of the function's Jacobian at one point with every block of its input
     * wanted, as evaluate() asks for it: the input's difference coordinates
     */
    [[nodiscard]] Eigen::Index
    jacobianColumns() const
    {
        return differenceDimension(m_in);
    }

    /** Writes into \a column the function's input at the whole state \a state, a vector in the state
     * space, and the uncertain inputs \a inputs, one vector each in the order of inputs(), as
     * evaluateAtState() gathers it, and as evaluate() does at the blocks of it read: a column of a batch.
     */
    template <typename T, typename Column, typename State, typename... Inputs>
    void
    gatherAtState(Column && column, State const & state, Inputs const &... inputs) const
    {
        static_assert(sizeof...(Inputs) == InputCount, "the function takes one vector per uncertain input");
        column = this->template gatherFromRows<T>(state, Eigen::Index{0}, std::tuple<Inputs const &...>{inputs...});
    }

    /** Calls the batched function once over \a x, the inputs of a batch, a column per point, writing
     * into \a values a column per point in the output space and into \a jacobians its Jacobian at each,
     * jacobianColumns() columns per point side by side, every block wanted: for each column what the
     * function gives evaluate() at that point (decisions.md [batched-functions]). \a values and
     * \a jacobians are plain matrices sized for the batch, zeroed first as the call at one point zeroes
     * its own.
     */
    template <typename X, typename Values, typename Jacobians>
    void
    evaluateBatchWithJacobians(X const & x, Values && values, Jacobians && jacobians) const
        requires BatchedWithJacobians
    {
        values.setZero();
        jacobians.setZero();
        auto wanted = std::array<bool, std::tuple_size_v<InputBlocks<In>>>{};
        wanted.fill(true);
        callBatchedWithJacobians(
            m_measurement.model().function(),
            m_in,
            m_out,
            x,
            wanted,
            Base::template sharedBlocks<std::tuple_size_v<InputBlocks<In>>>(),
            values,
            jacobians
        );
    }

    /** \returns what evaluate() returns at a point from the function's \a value and \a jacobian there, a
     * column of evaluateBatchWithJacobians() and its block of jacobianColumns() columns; with
     * \a WholeState, what evaluateAtState() returns, its first block over the whole state's differences
     */
    template <bool WholeState = false, typename Value, typename J>
    [[nodiscard]] auto
    returnedFrom(Value const & value, J const & jacobian) const
    {
        return split<WholeState>(pointReturned(value, jacobian), std::monostate{});
    }

    /** \returns what evaluateAtStateOutside() returns at a point from the function's \a value and \a jacobian there,
     * as returnedFrom() takes them
     */
    template <int Cols, typename Block, typename Value, typename J>
    [[nodiscard]] auto
    returnedFromOutside(BlockRows const & block, Value const & value, J const & jacobian) const
    {
        return splitOutside<Cols, Block>(pointReturned(value, jacobian), block);
    }

    /** \returns the function's \a value and \a jacobian at a point of a batch as one call returns them */
    template <typename Value, typename J>
    [[nodiscard]] static auto
    pointReturned(Value const & value, J const & jacobian)
    {
        using T = typename Value::Scalar;
        using PointValue = MatrixOf<T, valueDimensionAtCompileTime<Out>, 1, maxValueDimensionAtCompileTime<Out>, 1>;
        using PointJacobian = MatrixOf<
            T,
            valueDimensionAtCompileTime<DifferenceSpace<Out>>,
            valueDimensionAtCompileTime<DifferenceSpace<In>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<Out>>,
            maxValueDimensionAtCompileTime<DifferenceSpace<In>>>;
        // No block read is a vector of a pose (BatchedWithJacobians), so no column turns and no point is needed.
        static_assert(!ReadsPoseVector);
        return withJacobian(PointValue{value}, PointJacobian{jacobian});
    }

    /** \returns the inputs of a batch, a column per point in the input space, as many as \a Y has:
     * column \a j gathered from column \a j of \a joint, the blocks read, and of each of \a inputs,
     * the uncertain inputs in the order of inputs()
     */
    template <typename Y, typename Joint, typename... Inputs>
    [[nodiscard]] auto
    gatherColumns(Joint const & joint, Inputs const &... inputs) const
    {
        static_assert(sizeof...(Inputs) == InputCount);
        using T = typename Joint::Scalar;
        using X = MatrixOf<
            T,
            valueDimensionAtCompileTime<In>,
            Y::ColsAtCompileTime,
            maxValueDimensionAtCompileTime<In>,
            Y::MaxColsAtCompileTime>;
        auto x = internal::uninitialized<X>();
        x.resize(valueDimension(m_in), joint.cols());
        for (Eigen::Index j = 0; j < joint.cols(); ++j)
        {
            x.col(j) = this->template gather<T>(joint.col(j), std::tuple{inputs.col(j)...});
        }
        return x;
    }

    /** Writes into \a y the function at a batch of points, a column each in the output space, by one
     * call of the batched function: column \a j at column \a j of \a joint, the blocks read as
     * evaluate() takes them, and of each of \a inputs, the uncertain inputs in the order of inputs()
     * (decisions.md [batched-functions]).
     */
    template <typename Y, typename Joint, typename... Inputs>
    void
    evaluateColumns(Y & y, Joint const & joint, Inputs const &... inputs) const
        requires BatchedFunction
    {
        callBatched(m_measurement.model().function(), m_in, m_out, gatherColumns<Y>(joint, inputs...), y);
    }

    /** Writes into \a y the function at a batch of points by one call of the batched function, as
     * evaluateAtState() gives it at each: column \a j at column \a j of \a states, a column each in
     * the state space, and of each of \a inputs, the uncertain inputs in the order of inputs()
     */
    template <typename Y, typename States, typename... Inputs>
    void
    evaluateStateColumns(Y & y, States const & states, Inputs const &... inputs) const
        requires BatchedFunction
    {
        static_assert(sizeof...(Inputs) == InputCount);
        using T = typename States::Scalar;
        using X = MatrixOf<
            T,
            valueDimensionAtCompileTime<In>,
            Y::ColsAtCompileTime,
            maxValueDimensionAtCompileTime<In>,
            Y::MaxColsAtCompileTime>;
        auto x = internal::uninitialized<X>();
        x.resize(valueDimension(m_in), states.cols());
        for (Eigen::Index j = 0; j < states.cols(); ++j)
        {
            x.col(j) = this->template gatherFromRows<T>(states.col(j), Eigen::Index{0}, std::tuple{inputs.col(j)...});
        }
        callBatched(m_measurement.model().function(), m_in, m_out, x, y);
    }

    /** evaluateColumns() with the function's Jacobian over the items the model's affine() factors
     * out written into \a jacobians, a block of columns per point in the order of reads(), the
     * coordinates affineCoordinates() gives (internal::callBatchedWithJacobians())
     */
    template <typename Y, typename J, typename Joint, typename... Inputs>
    void
    evaluateColumnsWithAffineJacobians(Y & y, J & jacobians, Joint const & joint, Inputs const &... inputs) const
        requires BatchedFunction
    {
        auto const x = gatherColumns<Y>(joint, inputs...);
        evaluateBatchWithAffineJacobians(x, y, jacobians);
    }

    /** Calls the batched function once over \a x, the inputs of a batch, a column per point (gather()),
     * writing into \a y a column per point in the output space and into \a jacobians its Jacobian over the
     * items the model's affine() factors out, a block of columns per point, any dual numbers it is
     * differentiated in made in \a room, or in storage of their own where it is null
     * (internal::callBatchedWithJacobiansIn()): evaluateColumnsWithAffineJacobians() after its gather.
     */
    template <typename X, typename Y, typename J>
    void
    evaluateBatchWithAffineJacobians(
        X const & x,
        Y & y,
        J & jacobians,
        BatchDual<In, typename X::Scalar> * room = nullptr
    ) const
        requires BatchedFunction
    {
        auto wanted = std::array<bool, std::tuple_size_v<InputBlocks<In>>>{};
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((wanted[I] = Base::template itemFactored<I>()), ...);
        }(std::make_index_sequence<ItemCount>{});
        callBatchedWithJacobiansIn(
            room,
            m_measurement.model().function(),
            m_in,
            m_out,
            x,
            wanted,
            Base::template sharedBlocks<std::tuple_size_v<InputBlocks<In>>>(),
            y,
            jacobians
        );
    }

    /** Writes the model's own \f$ \log p(z \mid x_j) \f$ into \a result, a row with an entry per
     * column \f$ x_j \f$ of \a x, the inputs of a batch, by one call of its batched
     * logLikelihood(), <tt>g(inSpace, X, z, Y)</tt> (decisions.md [batched-functions]).
     */
    template <typename X, typename Result>
    void
    batchedLogLikelihoods(X const & x, Result && result) const
        requires(BatchedLikelihood && HasObservation)
    {
        using T = typename X::Scalar;
        using Likelihood = typename Model::template NamedArgumentType<NamedArgumentKind::logLikelihood>;
        using Output = BatchedOutput<In, Linear<1>, T, typename decltype(Likelihood::function)::MarkType>;
        EMRYS_FILTER_ASSERT(result.size() == x.cols() && "give one entry per column of the batch");
        auto y = Output{
            typename Output::ValuesType{result.data(), 1, x.cols()},
            typename Output::JacobiansType{nullptr, 1, 0},
            m_in,
            {}
        };
        callWithScalar<T>(
            model().template namedArgument<NamedArgumentKind::logLikelihood>().function.function,
            m_in,
            x,
            m_measurement.observation(),
            y
        );
    }

private:

    /** \returns the output space instance in \a space: from outputSpace(), the noise's space, the
     * empty instance of a fixed-size space, or a Linear sized by a function that knows its rows
     */
    [[nodiscard]] static Out
    makeOut([[maybe_unused]] M const & measurement, [[maybe_unused]] Space const & space)
    {
        if constexpr (Model::template has<NamedArgumentKind::outputSpace>)
        {
            return measurement.model().template namedArgument<NamedArgumentKind::outputSpace>().in(space);
        }
        else if constexpr (OutputFromNoise)
        {
            return measurement.model()
                .template namedArgument<NamedArgumentKind::additiveNoise>()
                .distribution()
                .space();
        }
        else if constexpr (FixedSizeSpace<Out> || !HasOutputSpace)
        {
            return Out{};
        }
        else
        {
            static_assert(
                requires(Function const & f) { f.outputRows(); },
                "a function that returns a vector of run-time size names its output with writes() or outputSpace()"
            );
            return Out{measurement.model().function().outputRows()};
        }
    }

    /** \returns the additive noise: the observation's own, the model's placed in the output space,
     * or NoNoise
     */
    [[nodiscard]] NoiseType
    makeNoise([[maybe_unused]] M const & measurement) const
    {
        if constexpr (OwnNoise)
        {
            return measurement.noise();
        }
        else if constexpr (HasAdditiveNoise)
        {
            return placeNoise(m_out, measurement.model().template namedArgument<NamedArgumentKind::additiveNoise>());
        }
        else
        {
            return {};
        }
    }

    /** \returns the function called at the input vector \a x, an expression it returned evaluated
     * and a scalar wrapped as a vector of one coordinate
     */
    template <typename X>
    [[nodiscard]] auto
    call(X const & x) const
    {
        static_assert(HasFunction, "a measurement model known by its likelihood alone has no function to evaluate");
        return vectorReturned(callForm(m_measurement.model().function(), m_in, m_out, x));
    }

    /** Turns the columns of \a stateBlock that are block \a K's of the state read, when the block is among the
     * vectors of a PoseGroup, from the block's own differences to its differences in the pose, at \a point
     * (turnColumns()): by the pose's rotation in its local frame, and into the rotation's columns in its parent frame;
     * nothing for any other block. A member function, since GCC 14 does not find the class's members
     * from a lambda that a pack expansion repeats.
     */
    template <bool Whole, std::size_t K, typename Point, typename StateBlock>
    void
    turnReadColumns([[maybe_unused]] Point const & point, [[maybe_unused]] StateBlock & stateBlock) const
    {
        if constexpr (Reads::template Part<K> == PosePart::vectors)
        {
            m_reads.template withPoseOf<K>([&](auto const & pose) {
                using PoseSpace = std::remove_cvref_t<decltype(pose)>;
                Eigen::Index const size = m_differenceRows[stateItems(K)].size;
                turnColumns(
                    pose,
                    point.template middleRows<PoseSpace::RotationValueDimension>(
                        Whole ? m_reads.rotationStart(K) : m_reads.jointRotationStart(K)
                    ),
                    point.middleRows(Whole ? m_reads.rows(K).start : m_reads.jointStart(K), size),
                    stateBlock.template middleCols<PoseSpace::RotationDifferenceDimension>(
                        Whole ? m_reads.rotationDifferenceStart(K) : m_reads.jointRotationDifferenceStart(K)
                    ),
                    stateBlock
                        .middleCols(Whole ? m_reads.differenceRows(K).start : m_reads.jointDifferenceStart(K), size)
                );
            });
        }
    }

    /** \returns what the function returned, \a returned, with a Jacobian it returned over the whole
     * input split into a block for the blocks read and a block per uncertain input, as the transform
     * takes them: the blocks read in their joint difference coordinates, or when \a Whole over the
     * whole state's differences, zero outside them. The columns of a block that is among the vectors of an
     * PoseGroup, which the function returned over the block's own differences, are turned to the block's differences
     * in the pose by the pose's rotation at \a point, the joint vector the function was called at, or when
     * \a Whole the state ([pose-parts]).
     */
    template <bool Whole, typename R, typename Point>
    [[nodiscard]] auto
    split(R && returned, [[maybe_unused]] Point const & point) const
    {
        using Plain = std::remove_cvref_t<R>;
        if constexpr (!isWithJacobian<Plain>)
        {
            return std::forward<R>(returned);
        }
        else
        {
            using J = std::remove_cvref_t<decltype(returned.jacobian)>;
            auto const & jacobian = returned.jacobian;
            EMRYS_FILTER_ASSERT(
                jacobian.cols() == differenceDimension(m_in)
                && "a returned Jacobian has a column per difference coordinate of the model's input"
            );
            using Scalar = typename J::Scalar;
            constexpr int Rows = J::RowsAtCompileTime;
            constexpr int MaxRows = J::MaxRowsAtCompileTime;
            constexpr int Cols = Whole ? valueDimensionAtCompileTime<DifferenceSpace<Space>> : Reads::DifferenceSize;
            constexpr int MaxCols =
                Whole ? maxValueDimensionAtCompileTime<DifferenceSpace<Space>> : Reads::DifferenceMaxSize;
            using StateBlock = MatrixOf<Scalar, Rows, Cols, MaxRows, MaxCols>;
            StateBlock stateBlock =
                StateBlock::Zero(jacobian.rows(), Whole ? m_stateDifferenceSize : m_reads.differenceIndices().size());
            // Each block's columns have its space's fixed size where it has one, so that Eigen unrolls the copy.
            [&]<std::size_t... K>(std::index_sequence<K...>) {
                ((middleColsOf<rowsAtCompileTime<true, typename Item<stateItems(K)>::NameType>>(
                      stateBlock,
                      Whole ? m_reads.differenceRows(K).start : m_reads.jointDifferenceStart(K),
                      m_differenceRows[stateItems(K)].size
                  ) =
                      middleColsOf<rowsAtCompileTime<true, typename Item<stateItems(K)>::NameType>>(
                          jacobian,
                          m_differenceRows[stateItems(K)].start,
                          m_differenceRows[stateItems(K)].size
                      )),
                 ...);
                (turnReadColumns<Whole, K>(point, stateBlock), ...);
            }(std::make_index_sequence<StateCount>{});
            return withInputBlocks(std::move(returned.value), std::move(stateBlock), jacobian);
        }
    }

    /** \returns \a value with the Jacobian \a stateBlock of the state and, from the function's \a jacobian, each
     * uncertain input's: the one block, or a tuple of them all where there are inputs
     */
    template <typename Value, typename StateBlock, typename J>
    [[nodiscard]] auto
    withInputBlocks(Value value, StateBlock stateBlock, [[maybe_unused]] J const & jacobian) const
    {
        if constexpr (InputCount == 0)
        {
            return withJacobian(std::move(value), std::move(stateBlock));
        }
        else
        {
            auto blocks = [&]<std::size_t... P>(std::index_sequence<P...>) {
                return std::tuple{std::move(stateBlock), inputBlock<P>(jacobian)...};
            }(std::make_index_sequence<InputCount>{});
            return withJacobian(std::move(value), std::move(blocks));
        }
    }

    /** \returns whether item \a I of reads(), a block of the fixed-size state, lies within the block that \a Block
     * names or has no coordinate in it (readsApartFrom())
     */
    template <typename Block, std::size_t I>
    [[nodiscard]] static consteval bool
    itemApartFrom()
    {
        if constexpr (Item<I>::Selected)
        {
            return false;
        }
        else
        {
            using Path = typename Item<I>::PathType;
            return pathWithin<Space, Path, Block>() || pathOutside<Space, Path, Block>();
        }
    }

    /** \returns which blocks of the function's input evaluateAtStateOutside() reads the Jacobian of, one flag per
     * block in order: an item of the state outside the block that \a Block names, and each uncertain input
     */
    template <typename Block>
    [[nodiscard]] static consteval std::array<bool, Base::ItemCount>
    blocksOutside()
    {
        std::array<bool, Base::ItemCount> wanted{};
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ((wanted[I] = blockOutside<Block, I>()), ...);
        }(std::make_index_sequence<Base::ItemCount>{});
        return wanted;
    }

    /** \returns blocksOutside() of item \a I */
    template <typename Block, std::size_t I>
    [[nodiscard]] static consteval bool
    blockOutside()
    {
        if constexpr (Base::inState(I))
        {
            return pathOutside<Space, typename Item<I>::PathType, Block>();
        }
        else
        {
            return Base::argumentIsUncertain(I);
        }
    }

    /** \returns split() over the whole state of what the function returned, \a returned, with the columns of the
     * \a Cols differences outside the block that \a Block names alone, \a block the block's rows among the
     * differences: each block read outside it is written once, where it stays
     */
    template <int Cols, typename Block, typename R>
    [[nodiscard]] auto
    splitOutside(R && returned, BlockRows const & block) const
    {
        using Plain = std::remove_cvref_t<R>;
        if constexpr (!isWithJacobian<Plain>)
        {
            return std::forward<R>(returned);
        }
        else
        {
            using J = std::remove_cvref_t<decltype(returned.jacobian)>;
            auto const & jacobian = returned.jacobian;
            EMRYS_FILTER_ASSERT(
                jacobian.cols() == differenceDimension(m_in)
                && "a returned Jacobian has a column per difference coordinate of the model's input"
            );
            using StateBlock = MatrixOf<typename J::Scalar, J::RowsAtCompileTime, Cols, J::MaxRowsAtCompileTime, Cols>;
            StateBlock stateBlock = StateBlock::Zero(jacobian.rows(), Cols);
            [&]<std::size_t... K>(std::index_sequence<K...>) {
                (placeColumnsOutside<Block, K>(jacobian, block, stateBlock), ...);
            }(std::make_index_sequence<StateCount>{});
            return withInputBlocks(std::move(returned.value), std::move(stateBlock), jacobian);
        }
    }

    /** Writes the columns of \a jacobian, the function's, that are block \a K's of the state read to \a stateBlock,
     * splitOutside()'s, unless the block lies within the one that \a Block names, whose rows are \a block.
     */
    template <typename Block, std::size_t K, typename J, typename StateBlock>
    void
    placeColumnsOutside(
        [[maybe_unused]] J const & jacobian,
        [[maybe_unused]] BlockRows const & block,
        [[maybe_unused]] StateBlock & stateBlock
    ) const
    {
        constexpr std::size_t I = stateItems(K);
        if constexpr (blockOutside<Block, I>())
        {
            constexpr int Size = rowsAtCompileTime<true, typename Item<I>::NameType>;
            Eigen::Index const start = m_reads.differenceRows(K).start;
            middleColsOf<Size>(stateBlock, start < block.start ? start : start - block.size, m_differenceRows[I].size) =
                middleColsOf<Size>(jacobian, m_differenceRows[I].start, m_differenceRows[I].size);
        }
    }

    /** \returns the columns of \a jacobian for uncertain input \a P */
    template <std::size_t P, typename J>
    [[nodiscard]] auto
    inputBlock(J const & jacobian) const
    {
        using Input =
            std::remove_cvref_t<decltype(inputOf(std::declval<Argument<argumentOf(inputItems(P))> const &>()))>;
        using Block = MatrixOf<
            typename J::Scalar,
            J::RowsAtCompileTime,
            Input::DifferenceDimensionAtCompileTime,
            J::MaxRowsAtCompileTime,
            Input::MaxDifferenceDimensionAtCompileTime>;
        BlockRows const & rows = m_differenceRows[inputItems(P)];
        Block block = jacobian.middleCols(rows.start, rows.size);
        return block;
    }

    M const & m_measurement;                           ///< the observation
    EMRYS_FILTER_NO_UNIQUE_ADDRESS Out m_out;          ///< the output space instance
    EMRYS_FILTER_NO_UNIQUE_ADDRESS NoiseType m_noise;  ///< the additive noise, placed
};

/** The function of the resolved measurement \a R as the transforms call it: at the blocks read, a
 * vector over the joint space of reads(), and a vector per uncertain input (ResolvedMeasurement::evaluate()),
 * and for a batched function also at a batch of points in one call (decisions.md
 * [batched-functions]). Valid while the resolved measurement is.
 */
template <typename R>
class ResolvedFunction
{
public:

    /// whether the transforms evaluate a batch of points in one call, evaluateBatch()
    static constexpr bool EvaluatesBatches = R::BatchedFunction;

    /** The function of \a resolved, which outlives this. */
    explicit ResolvedFunction(R const & resolved)
        : m_resolved{resolved}
    {}

    /** \returns the most points the batched function is given in one call (decisions.md [batched-functions]) */
    [[nodiscard]] Eigen::Index
    batchSize() const
        requires EvaluatesBatches
    {
        return m_resolved.batchSize();
    }

    /** \returns the function at the blocks read, \a joint, and at the uncertain inputs \a inputs */
    template <typename Joint, typename... Inputs>
    [[nodiscard]] auto
    operator()(Joint const & joint, Inputs const &... inputs) const
    {
        return m_resolved.evaluate(joint, inputs...);
    }

    /// whether values() gives the function for the value alone, which a transform evaluates
    static constexpr bool EvaluatesValues = true;

    /** The function for one call of \a R that gives a part of what operator()() gives. */
    template <bool Factored, bool Shared = true>
    struct Part
    {
        R const & resolved;  ///< the resolved model

        /** \returns the value alone, or with the Jacobian of the factored blocks alone */
        template <typename Joint, typename... Inputs>
        [[nodiscard]] auto
        operator()(Joint const & joint, Inputs const &... inputs) const
        {
            if constexpr (Factored)
            {
                return resolved.template evaluateFactored<Shared>(joint, inputs...);
            }
            else
            {
                return resolved.evaluateValue(joint, inputs...);
            }
        }
    };

    /** \returns the function that gives the value alone, which a transform evaluates at each of its
     * points, so that a function given writesJacobians() is asked for no Jacobian
     */
    [[nodiscard]] Part<false>
    values() const
    {
        return {m_resolved};
    }

    /** \returns the function that gives the value with the Jacobian of the blocks the factored
     * transform reads alone
     */
    template <bool Shared = true>
    [[nodiscard]] Part<true, Shared>
    factored() const
    {
        return {m_resolved};
    }

    /// whether the model's function is given writesHessians(), so that hessiansPart() asks for them
    static constexpr bool WritesHessians = R::WritesHessians;

    /** The function that asks the model's function for its Hessians, ResolvedMeasurement::evaluateHessians(). */
    struct HessiansPart
    {
        R const & resolved;  ///< the resolved model

        /** \returns evaluateHessians() at the blocks read \a joint and the uncertain inputs \a inputs */
        template <typename Joint, typename... Inputs>
        [[nodiscard]] auto
        operator()(Joint const & joint, Inputs const &... inputs) const
        {
            return resolved.evaluateHessians(joint, inputs...);
        }
    };

    /** \returns the function that asks the model's function for its Hessians, for methods::secondOrder() */
    [[nodiscard]] HessiansPart
    hessiansPart() const
        requires WritesHessians
    {
        return {m_resolved};
    }

    /** Writes into \a y the function at the points that are the columns of \a joint and of each of
     * \a inputs, by one call of the batched function
     */
    template <typename Y, typename Joint, typename... Inputs>
    void
    evaluateBatch(Y & y, Joint const & joint, Inputs const &... inputs) const
        requires EvaluatesBatches
    {
        m_resolved.evaluateColumns(y, joint, inputs...);
    }

    /** evaluateBatch() with the Jacobian over the coordinates the factored transform takes as affine
     * written into \a jacobians, a block of columns per point
     */
    template <typename Y, typename J, typename Joint, typename... Inputs>
    void
    evaluateBatchWithAffineJacobians(Y & y, J & jacobians, Joint const & joint, Inputs const &... inputs) const
        requires EvaluatesBatches
    {
        m_resolved.evaluateColumnsWithAffineJacobians(y, jacobians, joint, inputs...);
    }

private:

    R const & m_resolved;  ///< the resolved measurement
};

/** \returns \a measurement resolved against the state space \a space, for a state in \a Scalar
 * (see ResolvedMeasurement)
 */
template <typename Scalar, typename Space, typename M>
[[nodiscard]] ResolvedMeasurement<Scalar, M, Space>
resolveMeasurement(M const & measurement, Space const & space)
{
    static_assert(
        !hasSampled<typename M::ArgumentsType>,
        "an input that is not Gaussian, such as a mixture's density, is drawn only by a particle filter's "
        "propagation; a measurement takes a Gaussian or a sure input (decisions.md [sampled-inputs])"
    );
    return ResolvedMeasurement<Scalar, M, Space>{measurement, space};
}

/** \returns the observed value of \a resolved in \a space, its measurement space, in the scalar
 * \a Scalar and normalized there, as values from outside are. Every Kalman update reads its
 * observation here, so a NaN or infinite one, which would make the posterior NaN with the update
 * accepted, is asserted against here.
 */
template <typename Scalar, typename R, typename Space>
[[nodiscard]] typename Moments<Space, Scalar>::VectorType
observedValue(R const & resolved, Space const & space)
{
    using Vector = typename Moments<Space, Scalar>::VectorType;
    auto const & observation = resolved.observation();
    EMRYS_FILTER_ASSERT(
        observation.size() == valueDimension(space) && "the observation must be a value in the measurement space"
    );
    Vector result = observation.template cast<Scalar>();
    EMRYS_FILTER_ASSERT(result.allFinite() && "the observation must be finite");
    normalizeValues(space, result);
    return result;
}

/** \returns the residual \f$ z \boxminus \hat z \f$ of the observation of \a resolved from
 * \a predicted, a value in \a space, its measurement space
 */
template <typename Scalar, typename R, typename Space, typename Predicted>
[[nodiscard]] typename Moments<Space, Scalar>::DifferenceVectorType
observedResidual(R const & resolved, Space const & space, Eigen::MatrixBase<Predicted> const & predicted)
{
    using Difference = typename Moments<Space, Scalar>::DifferenceVectorType;
    return Difference{Emrys::minus(space, observedValue<Scalar>(resolved, space), predicted)};
}

/** The positional transform by \a method of the model's function \a f into the measurement space of \a resolved,
 * over \a args.
 */
template <typename R, typename Method, typename F, typename... Args>
[[nodiscard]] auto
transformMeasurementOver(R const & resolved, Method const & method, F const & f, Args const &... args)
{
    return transformBy(method, f, resolved.space(), args...);
}

/** transformMeasurement() by \a method, whose axes, if it has its own, cannot fail, with the
 * coordinates affine() names factored out where \a Factors.
 */
template <bool Factors, typename R, typename Method, typename F, typename Read>
[[nodiscard]] auto
transformMeasurementBy(R const & resolved, Method const & method, F const & f, Read const & read)
{
    return std::apply(
        [&](auto const &... inputs) {
            if constexpr (Factors && isSigmaPointMethod<Method> && R::factorsAffine())
            {
                auto const factored = FactoredAt<R::affineSize(), R::affineMaxSize(), Method>{
                    method,
                    resolved.template affineCoordinates<false>(),
                    resolved.affineShared()
                };
                return transformMeasurementOver(resolved, factored, f, withCross(read), inputs...);
            }
            else
            {
                return transformMeasurementOver(resolved, method, f, withCross(read), inputs...);
            }
        },
        resolved.inputs()
    );
}

/** transformMeasurementOver() of the blocks read, \a read, marked for the cross-covariance, and of the
 * call's uncertain inputs after it, with the coordinates the model's affine() names factored out
 * of a sigma-point method (decisions.md [affine-coordinates]). A method spread by axes that can fail
 * takes their root of the blocks read first, and the result is then a \c std::expected, with the
 * axes' error, GaussianError::NotPositiveDefinite for the library's, when that root fails
 * (decisions.md [sigma-point-axes]).
 */
template <typename R, typename Method, typename F, typename Read>
[[nodiscard]] auto
transformMeasurement(R const & resolved, Method const & method, F const & f, Read const & read)
{
    if constexpr (isSpread<Method> && AxesOf<Method>::canFail)
    {
        // The root of the blocks read by axes that can fail, taken here so that a failure is the
        // update's error, and given to the transform, whose axes cannot fail (decisions.md [sigma-point-axes]).
        static_assert(
            !R::factorsAffine(),
            "an update spreads by axes that can fail only over the whole of the blocks it reads, and affine() "
            "spreads over part of them: append roots::pivoted() to the list"
        );
        auto const root = inputRoot(method.axes, read);
        using Matrix = typename std::remove_cvref_t<decltype(root)>::value_type;
        using Given = decltype(methods::spread(method.rule, GivenRoot<Matrix>{}));
        using Result = std::
            expected<decltype(transformMeasurementBy<false>(resolved, std::declval<Given>(), f, read)), GaussianError>;
        if (!root)
        {
            return Result{std::unexpected{root.error()}};
        }
        return Result{
            transformMeasurementBy<false>(resolved, methods::spread(method.rule, GivenRoot<Matrix>{&*root}), f, read)
        };
    }
    else
    {
        return transformMeasurementBy<true>(resolved, method, f, read);
    }
}

/** \returns \a use called with the value \a outcome holds: \a outcome itself, or the value of a
 * \c std::expected, whose error it returns in place of calling \a use, as a \c std::expected of what
 * \a use returns, or what it returns when that is one already. So a step that may fail, such as
 * transformMeasurement() by axes that can fail, passes its error out of the update that made it.
 */
template <typename Outcome, typename Use>
[[nodiscard]] decltype(auto)
withValue(Outcome && outcome, Use && use)
{
    if constexpr (isExpected<std::remove_cvref_t<Outcome>>)
    {
        using Used = std::remove_cvref_t<decltype(use(*std::forward<Outcome>(outcome)))>;
        using Result = std::conditional_t<isExpected<Used>, Used, std::expected<Used, GaussianError>>;
        if (!outcome)
        {
            return Result{std::unexpected{outcome.error()}};
        }
        return Result{use(*std::forward<Outcome>(outcome))};
    }
    else
    {
        return use(std::forward<Outcome>(outcome));
    }
}

/** The value of \a T, what withValue() gives its function: \a T itself, or a \c std::expected's
 * value type.
 */
template <typename T>
struct ValueOfOutcome
{
    using type = T;  ///< not a std::expected
};

/// \cond INTERNAL_SPECIALIZATIONS
template <typename T, typename E>
struct ValueOfOutcome<std::expected<T, E>>
{
    using type = T;  ///< the value
};

/// \endcond

/** The method of a linearization from \a given, a GivenEvaluation of the resolved measurement \a resolved's
 * function evaluated before in a batch, which linearizeMeasurement() takes in place of a linear method, so
 * that an update that calls the function itself takes the path it took before staging (decisions.md
 * [batched-functions]).
 */
template <typename R, typename Given>
struct GivenLinearization
{
    R const & resolved;   ///< the resolved measurement
    Given const & given;  ///< its function's value and Jacobian at the point
};

/** Whether \a T is a GivenLinearization. */
template <typename T>
inline constexpr bool isGivenLinearization = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename R, typename Given>
inline constexpr bool isGivenLinearization<GivenLinearization<R, Given>>{true};

/// \endcond

/** \returns \a problem's LinearizationAt from the value and Jacobian \a method holds */
template <typename R, typename Given, typename Problem>
[[nodiscard]] auto
linearizeAt(GivenLinearization<R, Given> const & method, Problem const & problem)
{
    return linearizeReturnedFrom(problem, method.resolved.returnedFrom(method.given.value, method.given.jacobian));
}

/** Calls \a g with the Transform of the model's function \a f over \a args, into the measurement
 * space of \a resolved, and that Transform's linearizeAt() by the linear \a method.
 */
template <typename R, typename Method, typename F, typename G, typename... Args>
[[nodiscard]] decltype(auto)
linearizeMeasurementOver(R const & resolved, Method const & method, F const & f, G const & g, Args const &... args)
{
    using Problem = Transform<F const, typename R::Out, Args...>;
    auto const problem = Problem{f, resolved.space(), args...};
    return g(problem, linearizeAt(method, problem));
}

/** linearizeMeasurementOver() of the blocks read, \a read, marked for the cross-covariance, and of the
 * call's uncertain inputs after it, as transformMeasurement() lays them out.
 */
template <typename R, typename Method, typename F, typename Read, typename G>
[[nodiscard]] decltype(auto)
linearizeMeasurement(R const & resolved, Method const & method, F const & f, Read const & read, G const & g)
{
    return std::apply(
        [&](auto const &... inputs) -> decltype(auto) {
            return linearizeMeasurementOver(resolved, method, f, g, withCross(read), inputs...);
        },
        resolved.inputs()
    );
}

/** A linearized predicted measurement's space, mean, and covariance \f$ J \Sigma_{xy} \f$ as its two factors,
 * which conditionOnPredictedMeasurement() reads as it would a %Gaussian's, without one being assembled. The
 * covariance is formed only when asked for, so that covariancePlus() can accumulate it into the noise.
 * Valid while its parts are.
 */
template <typename Space, typename Vector, typename Jacobian, typename Cross>
class PredictedMeasurementMoments
{
public:

    /** The predicted measurement in \a space with mean \a mean and covariance \a jacobian times
     * \a cross, the Jacobian in the joint input and that input's cross-covariance with the measurement.
     */
    PredictedMeasurementMoments(
        Space const & space,
        Vector const & mean,
        Jacobian const & jacobian,
        Cross const & cross
    )
        : m_space{space}
        , m_mean{mean}
        , m_jacobian{jacobian}
        , m_cross{cross}
    {}

    /** \returns the measurement space */
    [[nodiscard]] Space const &
    space() const
    {
        return m_space;
    }

    /** \returns the predicted measurement's mean */
    [[nodiscard]] Vector const &
    mean() const
    {
        return m_mean;
    }

    /** \returns the predicted measurement's covariance, as an expression */
    [[nodiscard]] auto
    covarianceLower() const
    {
        return multiply(m_jacobian, m_cross);
    }

    /** \returns the predicted measurement's covariance plus \a noise, as a \a Matrix, with the product accumulated
     * into a copy of \a noise; or, where every size is fixed and a column of \a Matrix is not a
     * whole number of 16-byte packets (internal::paddedSize), in one pass, the noise added to each
     * coefficient of the product. There the copy is read back by the accumulation in packets other
     * than those it was written in, and in `float` at six measurements with AVX the processor
     * waited on each, 20 ns of a 200 ns step [benchmarks]. At other sizes the one pass took more
     * instructions and no less time. A diagonal \a noise is added to the product's diagonal.
     */
    template <typename Matrix, typename Noise>
    [[nodiscard]] Matrix
    covariancePlus(Noise const & noise) const
    {
        using JacobianType = std::remove_cvref_t<decltype(m_jacobian)>;
        using CrossType = std::remove_cvref_t<decltype(m_cross)>;
        constexpr int rows = Matrix::RowsAtCompileTime;
        if constexpr (DiagonalExpression<Noise>)
        {
            // A diagonal noise is added to the product's diagonal alone (decisions.md [diagonal-noise]), and
            // the product is written into a result left uninitialized: built from the product, or empty, the
            // result is zero-filled first, which at 24 measurements cost more than the dense path (#113).
            auto result = uninitialized<Matrix>();
            result.noalias() = multiply(m_jacobian, m_cross);
            result += noise;
            return result;
        }
        else if constexpr (JacobianType::RowsAtCompileTime != Eigen::Dynamic
                           && JacobianType::ColsAtCompileTime != Eigen::Dynamic
                           && CrossType::ColsAtCompileTime != Eigen::Dynamic && rows != Eigen::Dynamic
                           && paddedSize<typename Matrix::Scalar, rows> != rows)
        {
            Matrix result = noise + m_jacobian.lazyProduct(m_cross);
            return result;
        }
        else
        {
            Matrix result = noise;
            result.noalias() += multiply(m_jacobian, m_cross);
            return result;
        }
    }

    /** \returns the length of the mean */
    [[nodiscard]] Eigen::Index
    valueDimension() const
    {
        return Emrys::valueDimension(m_space);
    }

    /** \returns the rows of the covariance */
    [[nodiscard]] Eigen::Index
    differenceDimension() const
    {
        return Emrys::differenceDimension(m_space);
    }

private:

    Space const & m_space;        ///< the measurement space
    Vector const & m_mean;        ///< the predicted measurement's mean
    Jacobian const & m_jacobian;  ///< the Jacobian in the joint input
    Cross const & m_cross;        ///< the joint input's cross-covariance with the measurement
};

/** \returns the covariance of the predicted measurement \a y plus the noise covariance \a noise, as
 * a \a Matrix: by PredictedMeasurementMoments::covariancePlus() when \a y has it, and otherwise as \a y's
 * covariance added to a copy of \a noise, or a diagonal \a noise added to the diagonal of a copy of
 * \a y's covariance.
 */
template <typename Matrix, typename Output, typename Noise>
[[nodiscard]] Matrix
innovationCovariancePlus(Output const & y, Noise const & noise)
{
    if constexpr (requires { y.template covariancePlus<Matrix>(noise); })
    {
        return y.template covariancePlus<Matrix>(noise);
    }
    else if constexpr (DiagonalExpression<Noise>)
    {
        Matrix result = y.covarianceLower();
        result += noise;
        return result;
    }
    else
    {
        Matrix result = noise;
        result += y.covarianceLower();
        return result;
    }
}

/** Where an update puts each branch's posterior: a new %Gaussian in the branch, as update()
 * returns them in a MeasurementUpdate.
 */
struct NewPosteriors
{};

/** Where an update puts its one branch's posterior: into \a state, the prior itself, conditioned
 * in place, the update returning a FilterUpdate without posteriors (decisions.md [borrowed-intermediates]).
 * \a accept, an acceptor such as AcceptEvery, decides on the NIS before the state is written, and
 * an innovation it refuses leaves the state as it was and the update not accepted
 * [update-outcomes].
 */
template <typename G, typename Accept = AcceptEvery>
struct IntoPrior
{
    G & state;      ///< the prior, conditioned where it is
    Accept accept;  ///< whether to write the state, from the NIS and its dimension
};

/** Whether \a Sink is an IntoPrior. */
template <typename Sink>
inline constexpr bool isIntoPrior = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename G, typename Accept>
inline constexpr bool isIntoPrior<IntoPrior<G, Accept>>{true};

/// \endcond

/** Where an update of mixture noise puts its branches: into \a update, a MeasurementUpdate of a
 * run-time number of branches that is cleared and refilled where it is, and returned by reference,
 * so that a filter refilling a result allocates nothing once the result has held as many branches
 * (see \ref Allocation). The update is filled in place rather than moved out and back, since a
 * standard library with iterator debugging allocates on every move of a container. An update of
 * one branch ignores the sink.
 */
template <typename Update>
struct ReusedUpdate
{
    Update * update;  ///< the update whose storage is reused
};

/** Whether \a Sink is a ReusedUpdate. */
template <typename Sink>
inline constexpr bool isReusedUpdate = false;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename Update>
inline constexpr bool isReusedUpdate<ReusedUpdate<Update>>{true};

/// \endcond

/** \returns the empty MeasurementUpdate of a run-time number of branches, over \a Space with
 * innovations in \a MeasurementSpace, that an update of mixture noise fills: a reference to
 * \a sink's own, cleared, where it reuses one (ReusedUpdate), and a new one by value otherwise
 */
template <typename Space, typename MeasurementSpace, typename Scalar, typename Sink>
[[nodiscard]] decltype(auto)
mixtureUpdateFor(Sink & sink)
{
    if constexpr (isReusedUpdate<Sink>)
    {
        using Update = std::remove_cvref_t<decltype(*sink.update)>;
        static_assert(
            std::is_same_v<typename Update::SpaceType, Space>
                && std::is_same_v<typename Update::MeasurementSpaceType, MeasurementSpace>
                && Update::BranchCount == std::dynamic_extent,
            "the update reused must be over the state and the innovation, with a run-time number of branches"
        );
        Update & result = *sink.update;
        result.branches.clear();
        return result;
    }
    else
    {
        return MeasurementUpdate<Space, MeasurementSpace, std::dynamic_extent, Scalar>{};
    }
}

/** What an update of mixture noise into \a Sink returns: only whether it succeeded where it
 * refilled the sink's own update (ReusedUpdate), and otherwise the new \a Update; in either case
 * the error when a component's covariance is not positive definite (decisions.md [innovation-cholesky]).
 */
template <typename Sink, typename Update>
using MixtureOutcome =
    std::conditional_t<isReusedUpdate<Sink>, std::expected<void, GaussianError>, std::expected<Update, GaussianError>>;

/** \returns the successful MixtureOutcome of \a update, which mixtureUpdateFor() gave: success
 * alone where \a Sink reuses the update, and \a update, moved, otherwise
 */
template <typename Sink, typename Update>
[[nodiscard]] MixtureOutcome<Sink, Update>
mixtureOutcome(Update & update)
{
    if constexpr (isReusedUpdate<Sink>)
    {
        return {};
    }
    else
    {
        return std::move(update);
    }
}

/** What updates::Joseph takes from a measurement's linearization (decisions.md [linearization-forms]): its Jacobian
 * \f$ H_S \f$ in the prior's difference coordinates \a indices, zero outside them, and \a error, a
 * callable returning \f$ N + \Omega \f$, the covariance the linearization leaves unexplained before
 * additive noise, which only that form calls. Each method gives both from its propagation's parts,
 * as products, so that the update needs no factorization of the prior and recovers no noise by
 * subtraction: the linear methods their Jacobian and the inputs' \f$ \sum_k J_k C_k J_k^T \f$, the
 * sigma-point methods \f$ \Psi^T S^{-1} \f$ and their \f$ N + \Omega \f$. The indices are the
 * blocks read, or every coordinate where the measurement reads the whole prior, as an update given a
 * block does.
 */
template <typename Jacobian, typename Indices, typename Error>
struct ReadLinearization
{
    Jacobian jacobian;        ///< \f$ H_S \f$, output differences by the coordinates \a indices
    Indices const & indices;  ///< the prior's difference coordinates that the Jacobian's columns are
    Error error;              ///< returns \f$ N + \Omega \f$, over the output's differences
};

/// \cond DEDUCTION_GUIDES
template <typename Jacobian, typename Indices, typename Error>
ReadLinearization(Jacobian, Indices const &, Error) -> ReadLinearization<Jacobian, Indices, Error>;

/// \endcond

/** \returns \f$ N \f$ of a linear method's propagation of \a resolved, whose joint Jacobian over the
 * Transform \a problem is \a jacobian, as a \a Matrix: \f$ \sum_k J_k C_k J_k^T \f$ over the call's
 * uncertain inputs, which follow the blocks read among the problem's inputs, and zero without them.
 * \a covariances are the \f$ C_k \f$, symmetric, as symmetricInputCovariances() makes them.
 */
template <typename Matrix, typename R, typename Problem, typename Jacobian, typename Covariances>
[[nodiscard]] Matrix
inputsCovariance(
    R const & /*resolved*/,
    Problem const & problem,
    Jacobian const & jacobian,
    Covariances const & covariances
)
{
    using Scalar = typename Matrix::Scalar;
    Eigen::Index const m = jacobian.rows();
    Matrix result = Matrix::Zero(m, m);
    [&]<std::size_t... P>(std::index_sequence<P...>) {
        [[maybe_unused]] auto const add = [&]<std::size_t K>(std::integral_constant<std::size_t, K>) {
            auto const & cov = std::get<K>(covariances);
            using Cov = std::remove_cvref_t<decltype(cov)>;
            using InputJacobian = MatrixOf<
                Scalar,
                Matrix::RowsAtCompileTime,
                Cov::RowsAtCompileTime,
                Matrix::MaxRowsAtCompileTime,
                Cov::MaxRowsAtCompileTime>;
            InputJacobian const block = jacobian.middleCols(problem.differenceOffset(K + 1), cov.rows());
            result.noalias() += multiply(multiply(block, cov), block.transpose());
        };
        (add(std::integral_constant<std::size_t, P>{}), ...);
    }(std::make_index_sequence<R::InputCount>{});
    if constexpr (R::InputCount > 0)
    {
        internal::symmetrize(result);
    }
    return result;
}

/** \returns the covariance of each of the call's uncertain inputs of \a resolved, made symmetric
 * from its lower triangle, in \a Scalar, as a tuple in their order: what inputsCovariance() carries
 * through the Jacobian, made once for a caller that carries it at many points.
 */
template <typename Scalar, typename R>
[[nodiscard]] auto
symmetricInputCovariances(R const & resolved)
{
    return std::apply(
        [](auto const &... argument) {
            // Unused where the call has no uncertain inputs.
            [[maybe_unused]] auto const symmetricOf = [](auto const & input) {
                using Input = std::remove_cvref_t<decltype(input)>;
                using Cov = MatrixOf<
                    Scalar,
                    Input::DifferenceDimensionAtCompileTime,
                    Input::DifferenceDimensionAtCompileTime,
                    Input::MaxDifferenceDimensionAtCompileTime,
                    Input::MaxDifferenceDimensionAtCompileTime>;
                return symmetricFromLower<Cov>(covarianceLowerOf(input));
            };
            return std::tuple{symmetricOf(inputOf(argument))...};
        },
        resolved.inputs()
    );
}

/** inputsCovariance() with the inputs' symmetric covariances made here. */
template <typename Matrix, typename R, typename Problem, typename Jacobian>
[[nodiscard]] Matrix
inputsCovariance(R const & resolved, Problem const & problem, Jacobian const & jacobian)
{
    return inputsCovariance<Matrix>(
        resolved,
        problem,
        jacobian,
        symmetricInputCovariances<typename Matrix::Scalar>(resolved)
    );
}

/** Whether the block that the path \a P names lies in none of the blocks \a Qs name but itself. */
template <typename P, typename... Qs>
inline constexpr bool liesInNoOther = ((std::is_same_v<P, Qs> || !pathLiesIn<P, Qs>) && ...);

/** The rows of the blocks that the Consider \a C names, resolved against a state's space. */
template <typename C>
struct ConsideredRowsOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Paths>
struct ConsideredRowsOf<Consider<Paths...>>
{
    /** \returns the rows of the blocks named, in \a space, the state's space */
    template <typename Space>
    [[nodiscard]] static ConsideredRows<sizeof...(Paths)>
    resolve([[maybe_unused]] Space const & space)
    {
        auto result = ConsideredRows<sizeof...(Paths)>{};
        static_assert(
            ([]<typename First, typename... Rest>(TagPath<First, Rest...> *) {
                return countTag<First, Space>() > 0;
            }(static_cast<Paths *>(nullptr))
             && ...),
            "a path of consider() names no block of the state"
        );
        static_assert((liesInNoOther<Paths, Paths...> && ...), "a block of consider() lies in another it names");
        (result.add(differenceBlockRows<Paths>(space)), ...);
        return result;
    }
};

/// \endcond

/** The most repetitions the selection \a Selection names of the repeated block the path \a Path
 * runs through in \a Space: one for no selection or an integer, the block's bound for any other,
 * which may be unboundedRows.
 */
template <typename Space, typename Path, typename Selection>
inline constexpr std::size_t consideredBound = [] {
    if constexpr (std::is_same_v<Selection, NoSelection> || RepetitionIndex<Selection>)
    {
        return std::size_t{1};
    }
    else
    {
        return withRepeatedSplit<Path>([]<typename Outer, typename RepeatedTag, typename... Inner>() {
            return RepeatedTag::MaxCount == Eigen::Dynamic ? unboundedRows : std::size_t(RepeatedTag::MaxCount);
        });
    }
}();

/** The considered rows of items whose bounds are \a Bounds: unboundedRows if one is, and their sum otherwise. */
template <std::size_t... Bounds>
inline constexpr std::size_t consideredCapacity = ((Bounds == unboundedRows) || ...) ? unboundedRows : (Bounds + ...);

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Items>
struct ConsideredRowsOf<ConsiderItems<Items...>>
{
    /** \returns the rows of the blocks and the repetitions \a consider names, in \a space, the state's
     * space, one BlockRows per block or repetition, after asserting that no coordinate is named twice
     */
    template <typename Space>
    [[nodiscard]] static auto
    resolve(Space const & space, ConsiderItems<Items...> const & consider)
    {
        static_assert(
            ([]<typename First, typename... Rest>(TagPath<First, Rest...> *) {
                return countTag<First, Space>() > 0;
            }(static_cast<typename Items::PathType *>(nullptr))
             && ...),
            "a path of consider() names no block of the state"
        );
        auto result = ConsideredRows<
            consideredCapacity<consideredBound<Space, typename Items::PathType, typename Items::SelectionType>...>>{};
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            (
                [&] {
                    using Item = std::tuple_element_t<I, std::tuple<Items...>>;
                    using Path = typename Item::PathType;
                    [[maybe_unused]] auto const & selection = consider.template selection<I>();
                    if constexpr (!Item::Selected)
                    {
                        result.add(differenceBlockRows<Path>(space));
                    }
                    else if constexpr (RepetitionIndex<typename Item::SelectionType>)
                    {
                        result.add(repetitionBlockRows<true, Path>(space, selection));
                    }
                    else
                    {
                        withRepeatedSplit<Path>([&]<typename Outer, typename RepeatedTag, typename... Inner>() {
                            auto const * tag = locateRepeated<false, Outer>(space).second;
                            auto const repetitions = resolveRepetitions<RepeatedTag::MaxCount>(tag->count(), selection);
                            for (Eigen::Index r = 0; r < repetitions.size(); ++r)
                            {
                                result.add(repetitionBlockRows<true, Path>(space, Eigen::Index(repetitions[r])));
                            }
                        });
                    }
                }(),
                ...
            );
        }(std::index_sequence_for<Items...>{});
        EMRYS_FILTER_ASSERT(distinctConsidered(result) && "consider() names no coordinate twice");
        return result;
    }

private:

    /** \returns whether the blocks \a rows are disjoint */
    template <typename Rows>
    [[nodiscard]] static bool
    distinctConsidered(Rows const & rows)
    {
        for (auto a = rows.begin(); a != rows.end(); ++a)
        {
            for (auto b = a + 1; b != rows.end(); ++b)
            {
                if (a->start < b->start + b->size && b->start < a->start + a->size)
                {
                    return false;
                }
            }
        }
        return true;
    }
};

/// \endcond

/** \returns the rows of the blocks that the measurement \a resolved considers, resolved against
 * \a space, the state's space (decisions.md [consider-states]): none for a full update
 */
template <typename R, typename Space>
[[nodiscard]] auto
consideredRows(R const & resolved, Space const & space)
{
    using C = typename R::ConsiderType;
    if constexpr (requires { requires std::is_empty_v<C>; })
    {
        return ConsideredRowsOf<C>::resolve(space);
    }
    else
    {
        return ConsideredRowsOf<C>::resolve(
            space,
            argumentOfKind<ArgumentKind::consider>(resolved.observed().arguments(), Consider<>{})
        );
    }
}

template <
    bool Statistics,
    typename Prior,
    typename R,
    typename Output,
    typename Cross,
    typename Jacobian,
    typename Sink>
[[nodiscard]] decltype(auto)
conditionOnPredictedMeasurement(
    Prior const & prior,
    R const & resolved,
    Output const & y,
    Cross const & cross,
    Jacobian const & readJacobian,
    Sink && sink
);

}  // namespace internal

}  // namespace Emrys
