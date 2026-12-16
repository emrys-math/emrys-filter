#pragma once

/** \file
 * Everything in the Spaces layer: continuous spaces and their tag paths, the index utilities,
 * the unit quaternion, and discrete spaces.
 */

/** \defgroup Spaces Spaces
 *
 * The second layer (decisions.md [layered-headers]): where values live. A continuous space says how long its
 * values and differences are and how to add and subtract them (Space.h, [sizes-and-dimensions]). Its coordinate
 * types are Linear and Periodic (Coordinates.h, [no-bounded-coordinates]), Composite and Repeated build spaces from
 * spaces (Composite.h, [several-resizable-blocks]), tag paths name their blocks and idx() and block() index them
 * (TagPath.h, [index-names]), and Subspace.h builds the space a path names and grows and shrinks blocks; a discrete
 * space is a finite set of named values (Discrete.h, [discrete-spaces]); Reset.h carries a covariance to the tangent
 * space at a moved mean [covariance-reset]; UnitQuaternion.h is an attitude stored as Eigen stores a quaternion
 * [unit-quaternion]; Indexing.h holds what marginals and conditionals by path are built from; and Selection.h indexes
 * several repetitions of a repeated block at once. Read Space.h first.
 *
 * docs/spaces.md says how to declare a space and compute on its values and differences,
 * docs/space-sizes.md how its sizes, a resizable space, and a block read by its path [tag-addressing] work, and
 * docs/discrete-spaces.md what a discrete space is. Read \ref Distributions next.
 */

#include <EmrysFilter/Spaces/Composite.h>
#include <EmrysFilter/Spaces/Coordinates.h>
#include <EmrysFilter/Spaces/Discrete.h>
#include <EmrysFilter/Spaces/PoseGroup.h>
#include <EmrysFilter/Spaces/Group.h>
#include <EmrysFilter/Spaces/Indexing.h>
#include <EmrysFilter/Spaces/Reset.h>
#include <EmrysFilter/Spaces/RotationCharts.h>
#include <EmrysFilter/Spaces/Selection.h>
#include <EmrysFilter/Spaces/Space.h>
#include <EmrysFilter/Spaces/Subspace.h>
#include <EmrysFilter/Spaces/TagPath.h>
#include <EmrysFilter/Spaces/UnitQuaternion.h>
