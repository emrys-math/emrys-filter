#pragma once

/** \file
 * Everything in the Filters layer: the Kalman, %Gaussian mixture, interacting multiple model,
 * particle, Rao-Blackwellized, and hidden Markov model filters.
 */

/** \defgroup Filters Filters
 *
 * The fifth layer (decisions.md [layered-headers]): a filter owns its process model and a state, propagates with
 * `propagate(dt, inputs...)`, and updates with `update(measurement)` [filters-and-recursions]. A filter is named by
 * the density of its state and holds the state's parameters, which each step changes in place
 * ("Parameters and densities" in docs/distributions.md). KalmanFilter.h is the
 * shape the others follow, and over a form of the %Gaussian it is the filter that
 * InfoFilter.h, SqrtKalmanFilter.h, SqrtInfoFilter.h, and UdKalmanFilter.h spell [gaussian-forms];
 * MixtureFilter.h, ImmFilter.h, ParticleFilter.h, RbPointMassFilter.h, and RbParticleFilter.h
 * differ from it in their state, with RbUpdate.h and RbForms.h, the steps in each form of the %Gaussian, shared by the
 * last two, while HiddenMarkovFilter.h
 * has nothing left %Gaussian [emissions]. AmmFilter.h spells the IMM on the identity chain [autonomous-multiple-model].
 * Upkeep between steps is the caller's [upkeep]: a filter holds the upkeep it was given, FilterUpkeep.h's, and
 * runs it on its state when the caller calls maintain(). So is the record of the forward pass
 * that the histories of \ref Smoothers smooth [smoothing]. Recursion.h spells what KalmanFilter.h's and
 * MixtureFilter.h's filters ask of the recursion that runs their steps, so that one of the user's own runs inside them
 * [user-extension-points]. SageHusa.h keeps the Sage-Husa estimates of a Kalman filter's noises beside it
 * [adaptive-noise]. CarriedInputs.h holds what the Kalman, particle, and Rao-Blackwellized filters' step() share to
 * carry an uncertain input through the update [carried-inputs].
 *
 * docs/filters.md says how a filter's steps are called and what they return, docs/filter-structure.md what the
 * filters share and what each does with a part of its state that a measurement rules out, and docs/upkeep.md
 * what the caller does to the state between steps. The decisions behind those are [component-first],
 * [innovation-cholesky], and [update-outcomes]. Read \ref Smoothers next.
 */

#include <EmrysFilter/Filters/AmmFilter.h>
#include <EmrysFilter/Filters/CarriedInputs.h>
#include <EmrysFilter/Filters/FilterUpkeep.h>
#include <EmrysFilter/Filters/MixtureFilter.h>
#include <EmrysFilter/Filters/HiddenMarkovFilter.h>
#include <EmrysFilter/Filters/ImmFilter.h>
#include <EmrysFilter/Filters/InfoFilter.h>
#include <EmrysFilter/Filters/KalmanFilter.h>
#include <EmrysFilter/Filters/Recursion.h>
#include <EmrysFilter/Filters/SqrtInfoFilter.h>
#include <EmrysFilter/Filters/SqrtKalmanFilter.h>
#include <EmrysFilter/Filters/UdKalmanFilter.h>
#include <EmrysFilter/Filters/ParticleFilter.h>
#include <EmrysFilter/Filters/RbForms.h>
#include <EmrysFilter/Filters/RbUpdate.h>
#include <EmrysFilter/Filters/RbParticleFilter.h>
#include <EmrysFilter/Filters/RbPointMassFilter.h>
#include <EmrysFilter/Filters/SageHusa.h>
