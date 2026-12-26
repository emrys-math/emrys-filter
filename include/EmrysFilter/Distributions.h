#pragma once

/** \file
 * Everything in the Distributions layer: the distributions, their parameters and densities, the
 * read-only views over them, their moments, samples, statistics, sampling, fitting,
 * upkeep, and the divergences between them.
 */

/** \defgroup Distributions Distributions
 *
 * The third layer (decisions.md [layered-headers]): the distributions, each stored as parameters and evaluated
 * through a density, and what is computed from them. docs/distributions.md explains the two types, what a
 * density may be used for and when it stops being valid, what threads may share, and marginals,
 * conditionals, and draws. The decisions behind those are [params-and-density], [view-stamp],
 * [execution-policies], [tag-addressing], [element-marginals], [conditional-evidence], and [random-draws].
 *
 * <b>The headers.</b> Params.h pairs parameters with their densities. Moments.h holds the mean and
 * covariance that every distribution is matched to, SampleSet.h a matrix of samples, and Roots.h
 * the square roots of a covariance by the axes and repairs of \c Emrys::roots. The
 * Gaussian (Gaussian.h) comes first, with its draws (Sampling.h) and its square-root, information, and U-D
 * forms SqrtGaussian, InfoGaussian, SqrtInfoGaussian, and UdGaussian, which GaussianForm.h ties
 * together [gaussian-forms]. The distributions that are their own parameters are Uniform, Gamma, StudentT,
 * and Product, and InverseGamma and InverseWishart, the priors of a noise's variances and covariance
 * [adaptive-noise]. CategoricalParams and Categorical are the distribution over a discrete space [discrete-spaces], and
 * ContinuousTimeMarkovChain.h moves one over an interval [emissions]. The containers of weighted
 * elements share the statistics in Statistics.h and, where the elements are Gaussians, the
 * Component concept (Component.h, [component-first]): GaussianMixture (Mixture.h), with splitAlongRoot()
 * dividing a component along a root of its covariance (Splitting.h, [splitting-hooks]), and uniformComponents()
 * giving, one at a time, the components that approximate a Uniform, or the Uniform factors of a
 * Product, to fill one (UniformMixture.h, [uniform-mixtures]),
 * HybridGaussian (Hybrid.h, [imm]), and
 * ParticleSet with its KernelDensity, whose shape mardia() compares with a Gaussian's (Mardia.h,
 * [mardia-statistics]), and Kernels.h names the forms of the kernels that particles and a grid's cells have. Fitting.h
 * fits a mixture by expectation-maximization; Upkeep.h holds the actions a caller applies to a state between steps
 * [upkeep]; Divergence.h compares two distributions [divergences]; and PointForms.h, Conditionals.h, GridGaussian.h,
 * and ParticleGaussian.h are the Rao-Blackwellized states [rao-blackwellized-core], [rb-particle-filter]. Read Params.h
 * first, and \ref Models next.
 *
 */

#include <EmrysFilter/Distributions/Categorical.h>
#include <EmrysFilter/Distributions/Component.h>
#include <EmrysFilter/Distributions/Conditionals.h>
#include <EmrysFilter/Distributions/ContinuousTimeMarkovChain.h>
#include <EmrysFilter/Distributions/Divergence.h>
#include <EmrysFilter/Distributions/Draws.h>
#include <EmrysFilter/Distributions/Fitting.h>
#include <EmrysFilter/Distributions/Gamma.h>
#include <EmrysFilter/Distributions/Gaussian.h>
#include <EmrysFilter/Distributions/GaussianForm.h>
#include <EmrysFilter/Distributions/Mardia.h>
#include <EmrysFilter/Distributions/Mixture.h>
#include <EmrysFilter/Distributions/GridGaussian.h>
#include <EmrysFilter/Distributions/Upkeep.h>
#include <EmrysFilter/Distributions/Hybrid.h>
#include <EmrysFilter/Distributions/InfoGaussian.h>
#include <EmrysFilter/Distributions/InverseGamma.h>
#include <EmrysFilter/Distributions/InverseWishart.h>
#include <EmrysFilter/Distributions/Kernels.h>
#include <EmrysFilter/Distributions/Moments.h>
#include <EmrysFilter/Distributions/ParticleGaussian.h>
#include <EmrysFilter/Distributions/Params.h>
#include <EmrysFilter/Distributions/PointForms.h>
#include <EmrysFilter/Distributions/PoseConversion.h>
#include <EmrysFilter/Distributions/ParticleSet.h>
#include <EmrysFilter/Distributions/Product.h>
#include <EmrysFilter/Distributions/Roots.h>
#include <EmrysFilter/Distributions/SampleSet.h>
#include <EmrysFilter/Distributions/Sampling.h>
#include <EmrysFilter/Distributions/Splitting.h>
#include <EmrysFilter/Distributions/SqrtGaussian.h>
#include <EmrysFilter/Distributions/SqrtInfoGaussian.h>
#include <EmrysFilter/Distributions/Statistics.h>
#include <EmrysFilter/Distributions/StudentT.h>
#include <EmrysFilter/Distributions/UdGaussian.h>
#include <EmrysFilter/Distributions/Uniform.h>
#include <EmrysFilter/Distributions/UniformMixture.h>
