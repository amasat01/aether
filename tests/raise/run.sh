#!/bin/sh
# Raise: kernel bodies written in native C++ are raised to the IR and compared.
#
# needs   CXX        a C++20 compiler
#         RAPTOR_IR  a raptor checkout holding rs/ir/include and a built target/release/libraptor_ir.a
#         cargo      for the statement reader and the raise driver
# option  PYTHON     an interpreter that imports hawk with a cpu backend: adds the build-and-run legs
#         LDLIBS     extra link libraries for the trace arm
# Every leg prints one line that starts with LEG; the last line is ALL OK or the count of red legs.
cd "$(dirname "$0")" || exit 2
: "${CXX:?set CXX to a C++20 compiler}" "${RAPTOR_IR:?set RAPTOR_IR to a raptor checkout with a built libraptor_ir.a}"
here=$(pwd)
aether=$(cd ../.. && pwd)
rs=$aether/rs
raise=$rs/raise/target/release/raise
reader=$rs/reader/target/release/aether_reader
arm=$aether/aether/raise/arm
ir="-I$RAPTOR_IR/rs/ir/include"
lib="$RAPTOR_IR/target/release/libraptor_ir.a ${LDLIBS:-}"
flags="-std=c++20 -O1 -Wall -Wextra"
red=0
leg() { if [ "$2" = 0 ]; then echo "LEG $1: PASS"; else echo "LEG $1: RED"; red=$((red + 1)); fi; }
rm -rf out && mkdir -p out/shadow/model

(cd "$rs/reader" && cargo test --release > "$here/out/reader_tests.log" 2>&1 && cargo build --release >> "$here/out/reader_tests.log" 2>&1)
leg "reader builds and its tests pass" $?

status=0
for name in helper kernels more; do
    $reader rewrite src/model/$name.h out/shadow/model/$name.h >> out/rewrite.log || status=1
done
leg "reader rewrites the three kernel files" $status

status=0
for set in kernels more; do
    $CXX $flags "-I$aether" -Isrc values_$set.cpp -o out/values_$set && ./out/values_$set > out/values_$set.txt || status=1
done
leg "normal arm builds and runs" $status

$CXX $flags -DAETHER_TRACE -Iout/shadow "-I$arm" "-I$aether" -Isrc $ir trace_all.cpp $lib -o out/trace \
    && ./out/trace > out/trace.log && [ "$(grep -c '^raised ' out/trace.log)" = 8 ]
leg "trace arm builds and raises eight kernels, each recorded twice with equal result" $?

$CXX $flags -DAETHER_TRACE -Iout/shadow "-I$arm" "-I$aether" -Isrc $ir rules.cpp $lib -o out/rules && ./out/rules > out/rules.log 2>&1
[ $? = 5 ] && grep -q "^raised flagged" out/rules.log && grep -q "kernel counting records differently" out/rules.log
leg "a condition that only converts to bool is taken; a kernel on a global counter is refused" $?

status=0
$CXX $flags "-I$aether" wave.cpp -o out/wave_values && ./out/wave_values > out/values_wave.txt || status=1
$CXX $flags -DAETHER_TRACE "-I$arm" "-I$aether" $ir wave.cpp $lib -o out/wave_trace && ./out/wave_trace > out/wave.log || status=1
leg "a kernel on the library math headers, unchanged, builds in both arms" $status

status=0
$CXX $flags "-I$aether" bucket.cpp -o out/bucket_values && ./out/bucket_values > out/values_bucket.txt || status=1
$CXX $flags -DAETHER_TRACE "-I$arm" "-I$aether" $ir bucket.cpp $lib -o out/bucket_trace && ./out/bucket_trace > out/bucket.log || status=1
leg "an integer kernel on the library integer header builds in both arms and raises" $status

(cd "$rs/raise" && cargo test --release > "$here/out/driver_tests.log" 2>&1 && cargo build --release >> "$here/out/driver_tests.log" 2>&1)
leg "raise driver builds and its tests pass" $?

example=project
mkdir -p out/driver
link=""; for word in ${LDLIBS:-}; do link="$link --link $word"; done
$raise --entry $example/physics/kernels.cpp --kernel physics::drag --kernel physics::relax \
    --kernel physics::band --kernel physics::gear --root $example/physics --root $example/numerics -I $example/physics/include \
    -I $example/numerics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/driver $link \
    > out/driver.log 2>&1 && [ "$(ls out/driver/*.ir | wc -l | tr -d ' ')" = 4 ] && [ ! -s out/driver/left.txt ]
leg "raise driver raises the four kernels of a project with two roots, nothing left" $?

$raise --entry $example/negative/bad.h --kernel bad::unbounded --root $example/negative \
    --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/driver $link > out/driver_negative.log 2>&1
[ $? != 0 ] && grep -q "bad.h:9" out/driver_negative.log
leg "raise driver stops an unbounded while on a traced value, naming the source line" $?

status=0
$CXX $flags -DAETHER_CPP_MODE "-I$aether" -I$example/physics/include views_values.cpp -o out/views_values \
    && ./out/views_values > out/views_values.txt || status=1
leg "the view kernels, unchanged, build on the library's own view headers and run" $status

mkdir -p out/views_driver
$raise --entry $example/physics/view_kernels.cpp --kernel physics::vscale --kernel physics::gather \
    --kernel physics::scatter --kernel physics::tally --kernel physics::vgate --kernel physics::vsum --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/views_driver $link \
    > out/views_driver.log 2>&1 && [ "$(ls out/views_driver/*.ir | wc -l | tr -d ' ')" = 6 ] && [ ! -s out/views_driver/left.txt ]
leg "raise driver raises the six view kernels (component access, gather, scatter, accumulate, store under a branch, component loop)" $?

$CXX $flags -DAETHER_TRACE "-I$arm" "-I$aether" $ir leaky.cpp $lib -o out/leaky && ./out/leaky > out/leaky.log 2>&1
[ $? = 3 ]
leg "a plain variable assigned under a traced condition is refused" $?

if [ -n "${PYTHON:-}" ]; then
    # The value legs compare a unit the backend builds with the normal arm built above. The two need
    # not agree to the last bit (fused multiply-add, two math libraries): each leg pins the ulp bound
    # that ulp.py derives from the kernel's IR.
    "$PYTHON" raised_kernels.py > out/raised_kernels.log 2>&1 && [ "$(grep -c 'within the bound$' out/raised_kernels.log)" = 9 ]
    leg "eight raised kernels build and run through hawk, within their ulp bound of the normal arm" $?
    grep "^digest " out/raised_kernels.log > out/digests.txt; cmp -s expected/digests.txt out/digests.txt
    leg "canonical digests of the eleven raised kernels equal the reference" $?
    "$PYTHON" digest_twins.py > out/digest_twins.log 2>&1 && [ "$(grep -c ' equal True$' out/digest_twins.log)" = 8 ]
    leg "eight of the raised kernels have the digest of their hawk-authored twin" $?
    "$PYTHON" check_bucket.py > out/bucket_values.log 2>&1 && grep -q "mismatches against the normal C++ arm: 0 of" out/bucket_values.log
    leg "the raised integer kernel builds and runs through hawk, equal to the normal arm" $?
    $CXX $flags -I$example/physics/include -I$example/numerics/include "-I$aether" driver_values.cpp -o out/driver_values \
        && ./out/driver_values > out/driver/values.txt && "$PYTHON" driver_check.py > out/driver_values.log 2>&1 \
        && [ "$(grep -c 'within the bound$' out/driver_values.log)" = 4 ]
    leg "the four kernels the driver raised run through hawk, within their ulp bound of the normal arm" $?
    "$PYTHON" views_check.py > out/views_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/views_values.log)" = 6 ] \
        && [ "$(grep -c 'within the bound$' out/views_values.log)" = 6 ]
    leg "the six view kernels: digests equal their hawk twins, built units within their ulp bound of the normal arm" $?
    "$PYTHON" wave_unit.py > out/wave_values.log 2>&1 && grep -q "within the bound$" out/wave_values.log
    leg "the math kernel as a built unit is within its ulp bound of the normal arm" $?
fi
if [ $red = 0 ]; then echo "ALL OK"; else echo "RED LEGS: $red"; exit 1; fi
