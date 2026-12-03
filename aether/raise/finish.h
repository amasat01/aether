// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0

#pragma once

/**
 * @file finish.h
 * @brief The traced `aether::Terminated`: the assignment of a condition to the
 * mask records the `Finish` of the IR.
 *
 * The finish is a sink of the kernel, as the statement that finishes a mask is.
 * It commits whether or not a branch around it is taken, so it sits at the top
 * level of the body, once.
 */

#include <string>

#include "aether/raise/real.h"
#include "aether/raise/views.h"

namespace aether {

/** @brief The mask of the samples that are finished, named by the parameter
 * that declares it. */
class Terminated {
public:
    explicit Terminated(std::string name)
        : name_(std::move(name))
    {
    }

    /** @brief Finishes the samples for which `condition` holds. */
    Terminated& operator=(const trace::Bool& condition)
    {
        if (trace::tape().branchDepth > 0 || trace::tape().loopDepth > 0)
            trace::planes::refuse(6,
                "the finish of " + name_
                    + " sits in a branch or a loop body; it would commit "
                      "whether or not the branch is taken, write it at the "
                      "top level of the kernel");
        if (finished_)
            trace::planes::refuse(4,
                name_
                    + " is finished twice; a mask takes exactly one "
                      "assignment, combine the conditions into one");
        finished_ = true;
        trace::tape().finishes.push_back(
            trace::makeNode("Finish", "bool", { condition.node },
                "(('kind', 'finish'), ('role', 'terminated'), ('name', '"
                    + name_ + "'))"));
        return *this;
    }

private:
    std::string name_;
    bool finished_ = false;
};

} // namespace aether
