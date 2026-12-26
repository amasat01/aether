// The range the plain-state guard compares starts above the frame of the function that makes it, on every target. Run
// with no argument, a traced branch, a branch that returns and a loop run through the guard; run with one argument, a
// guard made with a boundary that is not above itself must stop the raise with status 70.
#include <new>

#include "aether/raise/real.h"

using aether::Real;
namespace trace = aether::trace;

int main(int argc, char**) {
    char entry = 0;
    trace::tape().stackBase = &entry;
    if (argc > 1) {
        alignas(trace::detail::PlainStateGuard) char storage[sizeof(trace::detail::PlainStateGuard)];
        new (storage) trace::detail::PlainStateGuard(storage);
        return 0;
    }
    Real v(trace::makeNode("Leaf", "f64", {}, trace::leafFields("vocab_read", "plane_in", "v")));
    Real z = v;
    trace::detail::branch(v > 1.0, [&] { z = v * 2.0; }, [&] {});
    Real y = trace::detail::choose(v > 1.0, [&] { return z * 2.0; }, [&] { return z + 1.0; });
    trace::detail::loop(0, 3, 1, "i", {{&z, "z"}}, [&](auto, auto&) { z = z + y; });
    std::printf("guard ranges hold\n");
    return 0;
}
