#pragma once

/** \file
 * What a step() that carries uncertain inputs with the state through the update needs in every filter that has one
 * (decisions.md [carried-inputs]): which inputs of the call it carries, whether the process model reads one, the
 * measurement with the carried inputs given to it, and the Composite of the state's blocks and the inputs' spaces
 * with the model that holds each input constant over the step. KalmanFilter.h carries them in each form of the
 * %Gaussian, ParticleFilter.h draws them with the particles' process noise, and RbParticleFilter.h carries them in
 * each particle's %Gaussian over the rest.
 */

#include <cstddef>
#include <tuple>
#include <type_traits>
#include <utility>

#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Spaces/Composite.h>

namespace Emrys::internal
{

/** Whether \a Input, an input of a step(), is carried with the state through the update: an UncertainInput,
 * not a sure input or a named argument such as linearizedAbout().
 */
template <typename Input>
inline constexpr bool isCarriedInput = UncertainInput<Input>;

/** The number of the inputs \a Inputs of a step() that it carries with the state (isCarriedInput). */
template <typename... Inputs>
inline constexpr std::size_t carriedInputCount = (std::size_t{0} + ... + std::size_t{isCarriedInput<Inputs>});

/** \returns \a input in a tuple of one reference where whether it is carried (isCarriedInput) is \a Carried, and
 * otherwise an empty tuple: one term of inputsWhere()
 */
template <bool Carried, typename Input>
[[nodiscard]] auto
inputWhere(Input const & input)
{
    if constexpr (isCarriedInput<Input> == Carried)
    {
        return std::tuple<Input const &>{input};
    }
    else
    {
        return std::tuple<>{};
    }
}

/** \returns the inputs among \a inputs that a step() carries with the state, for \a Carried true, or the rest, for
 * \a Carried false, as a tuple of references in their order
 */
template <bool Carried, typename... Inputs>
[[nodiscard]] auto
inputsWhere(Inputs const &... inputs)
{
    return std::tuple_cat(inputWhere<Carried>(inputs)...);
}

/** Whether the process model \a Model reads \a Input, an input of a step() that it carries (isCarriedInput), by its
 * tag. A model with no reads() reads the state alone.
 */
template <typename Model, typename Input>
[[nodiscard]] consteval bool
readsCarried()
{
    if constexpr (!isCarriedInput<Input>)
    {
        return false;
    }
    else if constexpr (!requires { typename ReadItemsOf<Model>; })
    {
        return false;
    }
    else
    {
        using Items = ReadItemsOf<Model>;
        return itemNamed<Items, typename Input::SpaceType>() < std::tuple_size_v<Items>;
    }
}

/** Whether a step() through the process model \a Model with the inputs \a Inputs carries one that the model reads,
 * so that the propagation needs it beside the state; otherwise the step is the propagation and then the update
 * with the carried inputs given to the measurement, which is the same posterior.
 */
template <typename Model, typename... Inputs>
inline constexpr bool propagationReadsCarried = (readsCarried<Model, Inputs>() || ...);

/** Whether a step() can give the inputs it carries to the measurement \a M, an observe() whose arguments it
 * extends.
 */
template <typename M>
inline constexpr bool extendsMeasurement = requires(M const & measurement) {
    measurement.method();
    measurement.model();
    measurement.observation();
    measurement.arguments();
};

/** \returns \a measurement, an observe(), with the inputs among \a inputs that a step() carries (isCarriedInput)
 * after its own arguments, and its model by reference
 */
template <typename M, typename... Inputs>
[[nodiscard]] auto
measurementWithCarried(M const & measurement, Inputs const &... inputs)
{
    return std::apply(
        [&](auto const &... arguments) {
            return std::apply(
                [&](auto const &... carried) {
                    return observe(
                        measurement.method(),
                        std::cref(measurement.model()),
                        measurement.observation(),
                        arguments...,
                        carried...
                    );
                },
                inputsWhere<true>(inputs...)
            );
        },
        measurement.arguments()
    );
}

/** Whether a step() that carries an input through the fixed-step model \a Fixed, or \c std::nullptr_t for a model
 * of no fixed step, keeps its \f$ Q \f$ and its factor, padded with zeros on the inputs, rather than computing them
 * again: where the model holds them, as a filter's does. Noise turned to each step's mean is turned over the state
 * with the inputs appended. A model whose process noise is one step's, additiveNoise(), is propagated so alone.
 */
template <typename Fixed>
inline constexpr bool reusesFixedNoise = requires { requires Fixed::HoldsNoise; };

/** \returns \a given, a process noise or its factor over the state's differences, as \a Target over \a size
 * differences, with \a given's at \a offset and zero on the rest: a dense matrix, or a diagonal where \a Target is
 */
template <typename Target, typename Given>
[[nodiscard]] Target
paddedNoise(Given const & given, Eigen::Index size, Eigen::Index offset)
{
    if constexpr (requires { typename Target::DiagonalVectorType; })
    {
        Target padded;
        padded.diagonal().setZero(size);
        padded.diagonal().segment(offset, given.rows()) = given.diagonal();
        return padded;
    }
    else
    {
        Target padded = Target::Zero(size, size);
        padded.block(offset, offset, given.rows(), given.cols()) = denseOf(given);
        return padded;
    }
}

/** The Composite of the blocks in the tuple type \a Blocks, a state's, followed by the carried inputs' spaces
 * \a Tags: the space a particle filter's step() carries its inputs in.
 */
template <typename Blocks, typename... Tags>
struct CarriedAfterOf;

/// \cond INTERNAL_SPECIALIZATIONS
template <typename... Blocks, typename... Tags>
struct CarriedAfterOf<std::tuple<Blocks...>, Tags...>
{
    using type = Composite<Blocks..., Tags...>;  ///< the state's blocks, then the inputs' spaces
};

/// \endcond

/** The Composite of the state space \a StateSpace's blocks followed by the spaces of the carried inputs
 * \a Inputs (CarriedAfterOf).
 */
template <typename StateSpace, typename... Inputs>
using CarriedAfter = typename CarriedAfterOf<CompositeBlocks<StateSpace>, typename Inputs::SpaceType...>::type;

/** \returns the CarriedAfter space of \a space, a Composite, and \a carried, the inputs a step() carries: the
 * state's blocks with their parameters, then each input's space, so that a value of it is the state's value
 * followed by each input's
 */
template <typename StateSpace, typename... Inputs>
[[nodiscard]] CarriedAfter<StateSpace, Inputs...>
carriedAfter(StateSpace const & space, Inputs const &... carried)
{
    using Blocks = CompositeBlocks<StateSpace>;
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        return CarriedAfter<StateSpace, Inputs...>{space.template block<I>()..., carried.space()...};
    }(std::make_index_sequence<std::tuple_size_v<Blocks>>{});
}

/** \returns a Constant for each of the inputs \a Inputs, in a tuple: the parts that hold each input over the step
 * beside the filter's model in a carrying step's blockwise model, which borrows them (borrowedBlockwise()), so the
 * caller keeps the tuple while the model lives
 */
template <typename... Inputs>
[[nodiscard]] std::tuple<Constant<typename Inputs::SpaceType>...>
carriedConstants(Inputs const &...)
{
    return {};
}

}  // namespace Emrys::internal
