// A kernel that uses a group, built in a normal build: the compiler stops at the group's first entry.
#include "aether/group/Group.h"

void total(aether::PerSample<aether::Real> x, aether::Mutable<aether::Real> y) {
    aether::Group g = aether::group(aether::lanes(8));
    y = g.sum(x);
}
