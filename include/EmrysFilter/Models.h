#pragma once

/** \file
 * Everything in the Models layer: transforms of a distribution through a function, process and
 * measurement models, mode-switching models, the branch reduction policies, the consistency
 * statistics, simulation, and linear constraints on a filter's state.
 */

/** \defgroup Models Models
 *
 * The fourth layer (decisions.md [layered-headers]): how a distribution moves through a function and what a
 * filter is given to work with. A model's noise is parameters, which a step reads through their
 * density ("Parameters and densities" in docs/distributions.md). Transform.h propagates a
 * distribution with the methods of Methods.h, over the arguments of TransformArgs.h, into the
 * results of Linearization.h, which Condition.h conditions on an observation; ProcessModel.h and
 * Measurement.h, with the measurement models of MeasurementModel.h, the named arguments of NamedArguments.h, and the
 * placements and blockwise models of Placement.h, are the models [model-arguments], [model-placement],
 * [affine-coordinates], [templated-measurements], [method-per-measurement], [additive-noise], [sensors],
 * [continuous-time-noise], [weighted-branches], and [propagation-inputs], with the colored noise of ColoredNoise.h
 * [colored-noise]; SwitchingModel.h adds a mode chain
 * [switching-models], [imm], and ByMode.h a part per value of a mode axis [by-mode]; Emission.h measures a discrete
 * state [emissions]; Reduction.h and Consistency.h reduce an update's branches and test them [weighted-branches],
 * [reduction-policies], [composed-features], and Simulation.h draws the true states that Consistency.h's nees() tests a
 * filter against, and CramerRao.h's posterior Cramér-Rao bound bounds its error along them [cramer-rao-bound], and
 * TransitionDensity.h evaluates the density of the next state that Simulation.h draws [transition-density];
 * FormSteps.h holds the steps of the square-root and information forms of the %Gaussian and UdSteps.h those of the
 * U-D form [gaussian-forms]; Batched.h marks a function that takes every point at once [batched-functions];
 * Increments.h holds a process model's function that returns the increment of the blocks it writes, and
 * IncrementBlocks.h moves those blocks by it [increment-models]; TimeDerivatives.h holds one that returns their time
 * derivative, which it integrates over the step [time-derivative-models]; and
 * Hessians.h gives a function's Hessians at its inputs' means, which NonlinearSplit.h reads to split a mixture's
 * components before a measurement's update by how far the measurement is from affine over each [splitting-hooks];
 * Constraint.h applies linear equality and inequality constraints that the model does not enforce to a filter's
 * state after an update [state-constraints]; and AdaptiveNoise.h gives a measurement's noise or a step's process
 * noise for one call, and the prior of an adapted noise, which the fixed-point methods of Methods.h update
 * [adaptive-noise].
 *
 * docs/process-models.md and docs/measurement-models.md say how to use and write the models, docs/transforms.md
 * how transform() carries a distribution through a function, docs/batched-functions.md how a function takes
 * every point at once, docs/constraints.md how a filter's state is constrained, docs/adaptive-noise.md how a
 * measurement's noise is adapted or made robust to outliers, and docs/checking.md how a filter is
 * checked in simulation and bounded by the posterior Cramér-Rao bound. The decisions behind those are
 * [innovation-statistics], [likelihood-measurements], [returned-jacobians], and [whole-state-models]. Read \ref Filters
 * next.
 */

/** \defgroup NamedArguments Named arguments
 * \ingroup Models
 *
 * The calls that say which fact of a model, a measurement, or a step their value is, as reads(), additiveNoise(),
 * and consider() do (decisions.md [argument-wrappers], [model-arguments]). "Named arguments" in docs/patterns.md
 * says what one is, and docs/lookup.md lists which call takes which, in both directions.
 */

/** \defgroup Marks Marks
 * \ingroup Models
 *
 * The calls that wrap one value among a call's arguments to say something about it: the block it belongs to, as
 * on() does; the mode it is for, as when() does; that it is the same at every point, shared(); or what else is
 * returned about it, withCross() (decisions.md [argument-wrappers]). "Marks" in docs/patterns.md says what one is,
 * and docs/lookup.md lists which call takes which.
 */

/** \defgroup Combinators Model combinators
 * \ingroup Models
 *
 * The calls that make a model from models: blockwise(), a model per block; on() and onEach() of a model, which
 * place it on a block; byMode(), a model per value of a mode axis; fixedStep(), a model with its step; and
 * withMethod(), a model with its method (decisions.md [argument-wrappers], [model-placement], [by-mode]). A
 * policy's combinators are in its namespace, as methods::iterated() is. "Combinators" in docs/patterns.md says what
 * one is.
 */

#include <EmrysFilter/Models/AdaptiveNoise.h>
#include <EmrysFilter/Models/AffineConstants.h>
#include <EmrysFilter/Models/Batched.h>
#include <EmrysFilter/Models/ByMode.h>
#include <EmrysFilter/Models/ColoredNoise.h>
#include <EmrysFilter/Models/Condition.h>
#include <EmrysFilter/Models/Consistency.h>
#include <EmrysFilter/Models/Constraint.h>
#include <EmrysFilter/Models/CramerRao.h>
#include <EmrysFilter/Models/Emission.h>
#include <EmrysFilter/Models/Expansion.h>
#include <EmrysFilter/Models/FormSteps.h>
#include <EmrysFilter/Models/GroupModels.h>
#include <EmrysFilter/Models/Hessians.h>
#include <EmrysFilter/Models/IncrementBlocks.h>
#include <EmrysFilter/Models/Increments.h>
#include <EmrysFilter/Models/Insertion.h>
#include <EmrysFilter/Models/IteratedUpdate.h>
#include <EmrysFilter/Models/Likelihood.h>
#include <EmrysFilter/Models/Linearization.h>
#include <EmrysFilter/Models/Measurement.h>
#include <EmrysFilter/Models/MeasurementModel.h>
#include <EmrysFilter/Models/MeasurementReads.h>
#include <EmrysFilter/Models/MeasurementUpdate.h>
#include <EmrysFilter/Models/Methods.h>
#include <EmrysFilter/Models/NonlinearSplit.h>
#include <EmrysFilter/Models/Placement.h>
#include <EmrysFilter/Models/PointOutput.h>
#include <EmrysFilter/Models/NamedArguments.h>
#include <EmrysFilter/Models/ProcessModel.h>
#include <EmrysFilter/Models/Reduction.h>
#include <EmrysFilter/Models/Simulation.h>
#include <EmrysFilter/Models/SwitchingModel.h>
#include <EmrysFilter/Models/TimeDerivatives.h>
#include <EmrysFilter/Models/Transform.h>
#include <EmrysFilter/Models/TransitionDensity.h>
#include <EmrysFilter/Models/UdSteps.h>
#include <EmrysFilter/Models/TransformArgs.h>
