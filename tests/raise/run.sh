#!/bin/sh
# Raise: kernel bodies written in native C++ are raised to the IR and compared.
#
# needs   CXX        a C++20 compiler
#         RAPTOR_IR  a raptor checkout holding rs/ir/include, rs/wings/include and the built target/release libraptor_ir.a and libraptor_wings.a
#         cargo      for the statement reader and the raise driver
# option  PYTHON     an interpreter that imports hawk with a cpu backend: adds the build-and-run legs
#         LDLIBS     extra link libraries for the trace arm
#         NVCC       a CUDA compiler: adds the legs of the group kernels launched on the device
#         DEVICE_RUN a command put before each run of a device program (a lock on the card)
# Every leg prints one line that starts with LEG; the last line is ALL OK or the count of red legs.
cd "$(dirname "$0")" || exit 2
: "${CXX:?set CXX to a C++20 compiler}" "${RAPTOR_IR:?set RAPTOR_IR to a raptor checkout with a built libraptor_ir.a}"
here=$(pwd)
aether=$(cd ../.. && pwd)
rs=$aether/rs
raise=$rs/raise/target/release/raise
reader=$rs/reader/target/release/aether_reader
arm=$aether/aether/raise/arm
ir="-I$RAPTOR_IR/rs/ir/include -I$RAPTOR_IR/rs/wings/include"
lib="$RAPTOR_IR/target/release/libraptor_wings.a $RAPTOR_IR/target/release/libraptor_ir.a ${LDLIBS:-}"
# the IR contract's integer header: the library's address type, read by every build of it
integers="-I$RAPTOR_IR/rs/core/include"
flags="-std=c++20 -O1 -Wall -Wextra $integers"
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

# A kernel the request does not name never stops the kernels it names; one it names and the reader cannot read is refused by name.
mkdir -p out/mixed_driver
$raise --entry $example/negative/mixed.h --kernel mixed::good --root $example/negative \
    --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/mixed_driver $link > out/mixed_driver.log 2>&1 \
    && [ "$(ls out/mixed_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/mixed_driver/left.txt ]
leg "raise driver raises the readable kernel of a file whose other kernel it cannot read" $?
$raise --entry $example/negative/mixed.h --kernel mixed::good --kernel mixed::unreadable --root $example/negative \
    --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/mixed_both $link > out/mixed_both.log 2>&1
[ $? != 0 ] && grep -q "in mixed::unreadable" out/mixed_both.log
leg "raise driver refuses the kernel it is asked for and cannot read, naming it" $?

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
$CXX $flags -DAETHER_TRACE "-I$arm" "-I$aether" $ir guard_range.cpp $lib -o out/guard_range > out/guard_range_build.log 2>&1 \
    && ./out/guard_range > out/guard_range.log 2>&1 && grep -q "^guard ranges hold$" out/guard_range.log \
    && { ./out/guard_range inside > out/guard_inside.log 2>&1; [ $? = 70 ] && grep -q "not above the frame making it" out/guard_inside.log; }
leg "the plain-state guard compares from above the frame that makes it: branch, branch that returns and loop run through it, and a boundary inside that frame stops the raise" $?

mkdir -p out/groups_driver
$raise --entry $example/physics/group_kernels.cpp --kernel physics::groupTotal --kernel physics::groupRunning \
    --kernel physics::groupBefore --kernel physics::groupRing --kernel physics::groupRows --kernel physics::groupKeyed --kernel physics::groupVectorTotal \
    --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" \
    --out out/groups_driver $link > out/groups_driver.log 2>&1 \
    && [ "$(ls out/groups_driver/*.ir | wc -l | tr -d ' ')" = 7 ] && [ ! -s out/groups_driver/left.txt ]
leg "raise driver raises the seven group kernels (sum, running sums, scratch behind a barrier, an axis, a key, a vector in scratch)" $?

for refusal in late:10:group-late twice:10:group-twice nested:10:group-nested; do
    name=${refusal%%:*}; rest=${refusal#*:}; line=${rest%%:*}; kind=${rest#*:}
    $raise --entry $example/negative/group_$name.h --kernel bad::$name --root $example/negative \
        --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/driver $link > out/group_$name.log 2>&1
    [ $? != 0 ] && grep -q "group_$name.h:$line: $kind" out/group_$name.log
    leg "raise driver stops a group declared $name, naming the file and line" $?
done

$CXX $flags "-I$aether" -I$example/physics/include group_native.cpp -o out/group_native > out/group_native_build.log 2>&1 \
    && ./out/group_native > out/group_native_values.txt
leg "the six group kernels build in a normal build and run through the launcher" $?

for misuse in mismatch:"the body declares lanes(4) and the launcher was given lanes(8)" \
    outside:"called outside aether::launchGroups" twice:"the body declares its group twice" \
    maxsize:"above maxSize(3)"; do
    name=${misuse%%:*}; message=${misuse#*:}
    ./out/group_native "$name" > out/group_native_$name.log 2>&1
    [ $? != 0 ] && grep -q "$message" out/group_native_$name.log
    leg "the launcher stops a group misuse ($name) with its message" $?
done

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" group_native_check.py out/group_native_values.txt > out/group_native_check.log 2>&1 \
        && [ "$(grep -c 'within the bound$' out/group_native_check.log)" = 3 ] \
        && [ "$(grep -c 'equal the reference$' out/group_native_check.log)" = 4 ]
    leg "the six group kernels run natively: sums within their bound, the rest equal their NumPy references" $?
fi

if [ -n "${NVCC:-}" ]; then
    # Contraction is off as the host arm has no product to fuse; the example's kernels take their axes
    # and sample index whether the body reads them or not, which the host build only warns about.
    $NVCC -x cu -std=c++20 -O2 -arch=native -Wno-deprecated-gpu-targets -fmad=false \
        -Xcompiler=-ffp-contract=off,-Wall,-Wextra,-Wno-unused-parameter --Werror all-warnings "-ccbin=$CXX" \
        -DAETHER_HAS_CUDA=1 $integers "-I$aether" -I$example/physics/include group_device.cu -o out/group_device > out/group_device_build.log 2>&1
    leg "the six group kernels, unchanged, build for the device with the device launcher and no warning" $?
    ${DEVICE_RUN:-} ./out/group_device out/group_native_values.txt > out/group_device_values.txt \
        && cmp out/group_native_values.txt out/group_device_values.txt
    leg "the six group kernels launched on the device print the bytes of the host native run" $?
    ${DEVICE_RUN:-} ./out/group_device combines > out/group_device_combines.log 2>&1
    leg "on the device the combines, a scratch plane asked for twice, uneven groups, spanned axes and a strided key give their closed forms" $?
    ${DEVICE_RUN:-} ./out/group_device zero > out/group_device_zero.log 2>&1
    leg "on the device a table read outside the table and a group's place past its size read zero, and the atomic or equals its definition" $?
    $NVCC -x cu -std=c++20 -O2 -arch=native -Wno-deprecated-gpu-targets -fmad=false \
        -Xcompiler=-ffp-contract=off,-Wall,-Wextra,-Wno-unused-parameter --Werror all-warnings "-ccbin=$CXX" \
        -DAETHER_HAS_CUDA=1 $integers "-I$aether" -I$example/physics/include break_sample_device.cu -o out/break_sample_device \
        > out/break_sample_device_build.log 2>&1
    leg "the plain-break kernels and the sampled read, unchanged, build for the device and no warning" $?
    ${DEVICE_RUN:-} ./out/break_sample_device > out/break_sample_device.log 2>&1 \
        && [ "$(grep -c ' 0 of ' out/break_sample_device.log)" = 4 ]
    leg "on the device the plain-break kernels and the sampled read equal their closed forms" $?
    for misuse in mismatch:"the body declares lanes(4) and the launcher was given lanes(8)" \
        twice:"the body declares its group twice" \
        limit:"a group of 1025 lanes is above the block limit" \
        otheraxis:"the body declares over(row) and the launcher was given over(col)" \
        noaxis:"the grid has no axis row" \
        nogrid:"needs the extents of the launch's axes" \
        maxsize:"above maxSize(3)" \
        badkey:"lane 4 holds key 1 outside [0, 1)" \
        otherlargest:"the body declares key(plane, 2), maxSize(8) and the launcher was given key(plane, 2), maxSize(16)" \
        twotypes:"the plane t is declared with two element types" \
        room:"does not fit the block" \
        outside:"Scratch::operator[]: place 2 is outside the group of 2" \
        unruled:"place 3 is outside the group of 2 under the rule given"; do
        name=${misuse%%:*}; message=${misuse#*:}
        ${DEVICE_RUN:-} ./out/group_device misuse "$name" > out/group_device_$name.log 2>&1
        [ $? != 0 ] && grep -qF "$message" out/group_device_$name.log
        leg "the device launcher stops a group misuse ($name) with its message" $?
    done
    if [ -n "${PYTHON:-}" ]; then
        "$PYTHON" group_native_check.py out/group_device_values.txt > out/group_device_check.log 2>&1 \
            && [ "$(grep -c 'within the bound$' out/group_device_check.log)" = 3 ] \
            && [ "$(grep -c 'equal the reference$' out/group_device_check.log)" = 4 ]
        leg "the six group kernels launched on the device: sums within their bound, the rest equal their NumPy references" $?
    fi
fi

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
    "$PYTHON" group_check.py > out/group_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/group_values.log)" = 7 ] \
        && [ "$(grep -c 'within the bound$' out/group_values.log)" = 6 ] && grep -q "^groupKeyed: rank and size equal the reference$" out/group_values.log
    leg "the seven group kernels: digests equal their hawk twins, built units equal their NumPy references" $?
    "$PYTHON" wave_unit.py > out/wave_values.log 2>&1 && grep -q "within the bound$" out/wave_values.log
    leg "the math kernel as a built unit is within its ulp bound of the normal arm" $?
fi

# The small values of a launch, the terminated mask and the sums over all the samples under a contract.
mkdir -p out/samples_driver
$raise --entry $example/physics/small_kernels.cpp --kernel physics::samplePlace --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/samples_driver $link \
    > out/samples_driver.log 2>&1 && [ "$(ls out/samples_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/samples_driver/left.txt ]
leg "raise driver raises the kernel of the sample index, position and count" $?

mkdir -p out/finish_driver
$raise --entry $example/physics/small_kernels.cpp --kernel physics::finishAbove --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/finish_driver $link \
    > out/finish_driver.log 2>&1 && [ "$(ls out/finish_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/finish_driver/left.txt ]
leg "raise driver raises the kernel that finishes samples through the terminated mask" $?

mkdir -p out/sums_driver
$raise --entry $example/physics/small_kernels.cpp --kernel physics::sampleSums --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/sums_driver $link \
    > out/sums_driver.log 2>&1 && [ "$(ls out/sums_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/sums_driver/left.txt ]
leg "raise driver raises the kernel of the sums, minimum, maximum and mean over all the samples" $?

mkdir -p out/totals_driver
$raise --entry $example/physics/small_kernels.cpp --kernel physics::sampleTotals --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/totals_driver $link \
    > out/totals_driver.log 2>&1 && [ "$(ls out/totals_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/totals_driver/left.txt ]
leg "raise driver raises the kernel whose results are reductions over all the samples: the sum under each contract, the minimum and the maximum" $?

mkdir -p out/winners_driver
$raise --entry $example/physics/small_kernels.cpp --kernel physics::sampleWinners --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/winners_driver $link \
    > out/winners_driver.log 2>&1 && [ "$(ls out/winners_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/winners_driver/left.txt ]
leg "raise driver raises the kernel whose results are the smallest and largest value over all the samples and the sample that holds each" $?

mkdir -p out/scatter_driver
$raise --entry $example/physics/small_kernels.cpp --kernel physics::scatterTotals --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/scatter_driver $link \
    > out/scatter_driver.log 2>&1 && [ "$(ls out/scatter_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/scatter_driver/left.txt ]
leg "raise driver raises the kernel that scatters by key under the default and the ordered contract" $?

$CXX $flags -fsyntax-only "-I$aether" -I$example/physics/include small_normal.cpp > out/small_normal.log 2>&1
status=$?; [ $status != 0 ] && status=0 || status=1
for entry in sampleIndex samplePosition sampleCount Terminated sum min max argmin argmax mean scatter; do
    grep -q "aether::$entry cannot run in a native build" out/small_normal.log || status=1
done
# the automatic contract, the edge rule and the ordered fold of a scatter element stop the same way, one message per overload
$CXX $flags -fsyntax-only "-I$aether" -I$example/physics/include scatter_edge_normal.cpp > out/scatter_edge_normal.log 2>&1 && status=1
[ "$(grep -c 'aether::scatter cannot run in a native build' out/scatter_edge_normal.log)" = 3 ] || status=1
leg "the small values, built in a normal build, stop at compile time with one message each" $status

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" small_check.py > out/small_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/small_values.log)" = 6 ] \
        && grep -q "^samplePlace: index, position and count equal the reference$" out/small_values.log \
        && grep -q "^finishAbove: result and mask equal the reference$" out/small_values.log \
        && grep -q "^sampleSums ordered sum: refused by name$" out/small_values.log \
        && [ "$(grep -c '^sampleSums .*within the bound$' out/small_values.log)" = 3 ] \
        && [ "$(grep -c '^sampleSums .*: equal the reference$' out/small_values.log)" = 2 ] \
        && grep -q "^sampleTotals ordered sum: refused by name$" out/small_values.log \
        && [ "$(grep -c '^sampleTotals .*within the bound$' out/small_values.log)" = 2 ] \
        && [ "$(grep -c '^sampleTotals .*: equal the reference$' out/small_values.log)" = 2 ] \
        && [ "$(grep -c '^sampleWinners .*: equal the reference$' out/small_values.log)" = 2 ] \
        && [ "$(grep -c '^scatterTotals .*within the bound$' out/small_values.log)" = 2 ]
    leg "the small-value kernels: digests equal their hawk twins, built units equal their NumPy references (the winners with a tie and a NaN lane)" $?
fi

# Scalar calls: the trace arm's overloads are generated from the writers' vocabulary table.
(cd "$rs/writers" && RAPTOR_IR_LIB="$RAPTOR_IR/target/release/libraptor_ir.a" cargo test --release --test trace_overloads > "$here/out/overloads_test.log" 2>&1)
leg "the committed trace overloads are what the writers' vocabulary table generates" $?

mkdir -p out/scalars_driver
$raise --entry $example/physics/scalar_kernels.cpp --kernel physics::mathUnary --kernel physics::mathRounding \
    --kernel physics::mathBinary --kernel physics::mathFlags --kernel physics::integerHelpers --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/scalars_driver $link \
    > out/scalars_driver.log 2>&1 && [ "$(ls out/scalars_driver/*.ir | wc -l | tr -d ' ')" = 5 ] && [ ! -s out/scalars_driver/left.txt ]
leg "raise driver raises the five scalar-call kernels (math calls, rounding, two and three operands, tests, integer helpers)" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" scalar_check.py > out/scalar_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/scalar_values.log)" = 5 ] \
        && [ "$(grep -c 'within the bound$' out/scalar_values.log)" = 3 ] && grep -q "^mathFlags: equal to the reference$" out/scalar_values.log \
        && grep -q "^integerHelpers: equal to the reference$" out/scalar_values.log
    leg "the five scalar-call kernels: digests equal their hawk twins (integers: nodes built directly), built units equal their NumPy references" $?
fi
# Atomic updates: the library's own calls on the slot of a plane are raised as the IR update.
$CXX $flags -DAETHER_CPP_MODE -fsyntax-only "-I$aether" -I$example/physics/include $example/physics/atomic_kernels.cpp > out/atomic_normal.log 2>&1
leg "the atomic-update kernels, unchanged, build on the library's own atomic header" $?

mkdir -p out/atomics_driver
$raise --entry $example/physics/atomic_kernels.cpp --kernel physics::atomicFolds --kernel physics::atomicOld --kernel physics::atomicBits \
    --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/atomics_driver $link \
    > out/atomics_driver.log 2>&1 && [ "$(ls out/atomics_driver/*.ir | wc -l | tr -d ' ')" = 3 ] && [ ! -s out/atomics_driver/left.txt ]
leg "raise driver raises the three atomic-update kernels (min and max, exchange, compare-exchange and fetch-add, and, xor)" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" atomic_check.py > out/atomic_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/atomic_values.log)" = 3 ] \
        && [ "$(grep -c ': equal to the reference$' out/atomic_values.log)" = 3 ]
    leg "the three atomic-update kernels: digests equal their hawk twins, built units equal their NumPy references" $?
fi
# The atomic or.
mkdir -p out/atomic_or_driver
$raise --entry $example/physics/atomic_or_kernels.cpp --kernel physics::atomicOr --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/atomic_or_driver $link \
    > out/atomic_or_driver.log 2>&1 && [ "$(ls out/atomic_or_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/atomic_or_driver/left.txt ]
leg "raise driver raises the atomic-or kernel" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" atomic_or_check.py > out/atomic_or_values.log 2>&1 && grep -q "^digest atomicOr equal True$" out/atomic_or_values.log \
        && grep -q "^atomicOr: equal to the reference$" out/atomic_or_values.log
    leg "the atomic-or kernel: digest equals its hawk twin, built unit equals its NumPy reference" $?
fi
# Edge rules and the extent of a plane: the library's own calls on a lookup plane are raised as the IR read and the axis extent.
mkdir -p out/edges_driver
$raise --entry $example/physics/edge_kernels.cpp --kernel physics::tableEdges --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/edges_driver $link \
    > out/edges_driver.log 2>&1 && [ "$(ls out/edges_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/edges_driver/left.txt ]
leg "raise driver raises the edge-rule kernel (clamp, wrap, unchecked reads of a lookup plane, and its extent)" $?

$raise --entry $example/negative/edge_custom.h --kernel bad::customEdge --root $example/negative \
    --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/driver $link > out/edge_custom.log 2>&1
[ $? != 0 ] && grep -q "an edge rule is aether::edge::clamp, aether::edge::wrap or aether::edge::unchecked" out/edge_custom.log
leg "raise driver refuses a read under an edge rule of the kernel's own, by name" $?

# A call into code that is not written in the library's vocabulary stops the raise by name: a helper of a header
# outside the project roots and a standard function without an overload (the trace arm has one for each function of
# aether::math and aether::integer that the writers emit).
status=0
for pair in foreign_helper:outsideHelper:"softKnee(x)" foreign_standard:standardFunction:"std::lgamma(x)"; do
    file=${pair%%:*}; rest=${pair#*:}; kernel=${rest%%:*}; call=${rest#*:}
    $raise --entry $example/negative/$file.h --kernel bad::$kernel --root $example/negative -I foreign \
        --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/driver $link > out/$file.log 2>&1
    [ $? != 0 ] && grep -q "$file.h:[0-9]*: \`.*$call.*\` passes a traced value to code that is not written in this library's vocabulary" out/$file.log \
        && grep -q "only code written in this library's vocabulary can be raised; write the call in it or keep it outside the kernel" out/$file.log || status=1
done
leg "raise driver refuses a call into a helper outside the project roots and into a standard function without an overload, naming the call" $status

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" edge_check.py > out/edge_values.log 2>&1 && grep -q "^digest tableEdges equal True$" out/edge_values.log \
        && grep -q "^tableEdges: equal to the reference$" out/edge_values.log
    leg "the edge-rule kernel: digest equals its hawk twin, built unit equals its NumPy reference" $?
fi
$CXX $flags -DAETHER_CPP_MODE "-I$aether" -I$example/physics/include edges_native.cpp -o out/edges_native > out/edges_native_build.log 2>&1 \
    && ./out/edges_native > out/edges_native_values.txt
leg "the edge-rule kernel builds in a normal build and runs on the library's own view headers" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" edge_native_check.py out/edges_native_values.txt > out/edges_native_check.log 2>&1 \
        && grep -q "^tableEdges native: equal to the reference$" out/edges_native_check.log
    leg "the edge-rule kernel run natively equals the NumPy reference of the raised unit" $?
fi
# The zero edge rule and the atomic or in a normal build, against their definitions.
$CXX $flags "-I$aether" -I$example/physics/include zero_or_native.cpp -o out/zero_or_native > out/zero_or_native_build.log 2>&1 \
    && ./out/zero_or_native > out/zero_or_native.log 2>&1 && grep -q "^zero edge and atomic or: equal to their definitions$" out/zero_or_native.log
leg "the zero-edge kernels and the atomic or, built in a normal build, equal their definitions" $?
# The zero edge rule.
mkdir -p out/edge_zero_driver
$raise --entry $example/physics/edge_zero_kernels.cpp --kernel physics::tableZero --kernel physics::groupZero --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/edge_zero_driver $link \
    > out/edge_zero_driver.log 2>&1 && [ "$(ls out/edge_zero_driver/*.ir | wc -l | tr -d ' ')" = 2 ] && [ ! -s out/edge_zero_driver/left.txt ]
leg "raise driver raises the zero-edge kernels (a lookup plane and a group's scratch plane)" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" edge_zero_check.py > out/edge_zero_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/edge_zero_values.log)" = 2 ] \
        && [ "$(grep -c ': equal to the reference$' out/edge_zero_values.log)" = 2 ]
    leg "the zero-edge kernels: digests equal their hawk twins, built units equal their NumPy references" $?
fi
# A scatter that states the automatic contract, an edge rule on the key, and a fold by key in sample order.
mkdir -p out/scatter_edge_driver
$raise --entry $example/physics/scatter_edge_kernels.cpp --kernel physics::scatterAuto --kernel physics::scatterClamp \
    --kernel physics::scatterWrap --kernel physics::scatterZero --kernel physics::scatterEdgeDefault \
    --kernel physics::orderedMin --kernel physics::orderedMax --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/scatter_edge_driver $link \
    > out/scatter_edge_driver.log 2>&1 && [ "$(ls out/scatter_edge_driver/*.ir | wc -l | tr -d ' ')" = 7 ] && [ ! -s out/scatter_edge_driver/left.txt ]
leg "raise driver raises the scatter kernels of the automatic contract, of the clamp, wrap and zero edge rules and of the ordered minimum and maximum" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" scatter_edge_check.py > out/scatter_edge_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/scatter_edge_values.log)" = 7 ] \
        && [ "$(grep -c 'within the bound$' out/scatter_edge_values.log)" = 5 ] \
        && [ "$(grep -c ': equal to the reference$' out/scatter_edge_values.log)" = 2 ]
    leg "the scatter kernels: digests equal their hawk twins, the edge kernels equal np.add.at on the mapped key, the ordered folds equal np.minimum.at and np.maximum.at" $?
fi
# A loop whose body stores by key runs once per trip, each trip its own commit.
mkdir -p out/loop_stores_driver
$raise --entry $example/physics/loop_stores_kernels.cpp --kernel physics::loopStores --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/loop_stores_driver $link \
    > out/loop_stores_driver.log 2>&1 && [ "$(ls out/loop_stores_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/loop_stores_driver/left.txt ]
leg "raise driver raises the loop-store kernel (a bounded loop that folds into planes by key)" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" loop_stores_check.py > out/loop_stores_values.log 2>&1 && grep -q "^digest loopStores equal True$" out/loop_stores_values.log \
        && grep -q "^loopStores: equal to the reference$" out/loop_stores_values.log
    leg "the loop-store kernel: digest equals its hawk twin, built unit equals its NumPy reference" $?
fi
# Carried values of a loop that read each other within one step.
mkdir -p out/coupled_driver
$raise --entry $example/physics/coupled_kernels.cpp --kernel physics::coupledPair --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/coupled_driver $link \
    > out/coupled_driver.log 2>&1 && [ "$(ls out/coupled_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/coupled_driver/left.txt ]
leg "raise driver raises the coupled-carry kernel (two carried values that read each other in one step)" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" coupled_check.py > out/coupled_values.log 2>&1 && grep -q "^digest coupledPair equal True$" out/coupled_values.log \
        && grep -q "^coupledPair: .*within the bound$" out/coupled_values.log
    leg "the coupled-carry kernel: digest equals its hawk twin, built unit within its ulp bound of NumPy" $?
fi
# Vectors: the library's vector value is raised as one IR value, not unrolled into scalars.
$CXX $flags -DAETHER_CPP_MODE -fsyntax-only "-I$aether" -I$example/physics/include $example/physics/vector_kernels.cpp > out/vectors_normal.log 2>&1
leg "the vector kernels, unchanged, build on the library's own vector headers" $?

mkdir -p out/vectors_driver
$raise --entry $example/physics/vector_kernels.cpp --kernel physics::vectorProducts --kernel physics::vectorAlgebra --kernel physics::vectorTotals --kernel physics::vectorStores --kernel physics::vectorNegations \
    --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/vectors_driver $link \
    > out/vectors_driver.log 2>&1 && [ "$(ls out/vectors_driver/*.ir | wc -l | tr -d ' ')" = 5 ] && [ ! -s out/vectors_driver/left.txt ]
leg "raise driver raises the five vector kernels (dot, cross, norm, component sum, a whole-vector store, negation, component-wise arithmetic, a built vector, the outer product)" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" vector_check.py > out/vector_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/vector_values.log)" = 5 ] \
        && [ "$(grep -c 'within the bound$' out/vector_values.log)" = 11 ]
    leg "the five vector kernels: digests equal their hawk twins, built units within their ulp bound of NumPy" $?
fi
if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" tensor_compare_check.py > out/tensor_compare.log 2>&1 && [ "$(grep -c 'spelled True, digest equal True, values within the bound of NumPy True$' out/tensor_compare.log)" = 2 ]
    leg "a component-wise comparison and select on tensors: written, raised to the same digest, values within the bound of NumPy" $?
fi
$CXX $flags -DAETHER_CPP_MODE "-I$aether" -I$example/physics/include vectors_native.cpp -o out/vectors_native > out/vectors_native_build.log 2>&1 \
    && ./out/vectors_native > out/vectors_native_values.txt
leg "the vector negation kernel builds in a normal build and runs on the library's own vector headers" $?
if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" vectors_native_check.py out/vectors_native_values.txt > out/vectors_native_check.log 2>&1 \
        && grep -q "^vectorNegations native: equal to NumPy$" out/vectors_native_check.log
    leg "the vector negation kernel run natively equals NumPy" $?
fi
# Recurrences in counted loops, over traced scratch arrays and over plain numbers.
mkdir -p out/scratch_loops_driver
$raise --entry $example/physics/scratch_loops_kernels.cpp --kernel physics::legendreFive --kernel physics::powerFive --kernel physics::triangleFill \
    --kernel physics::triangleSum --kernel physics::plainProduct --kernel physics::plainRecurrence --root $example/physics -I $example/physics/include \
    --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/scratch_loops_driver $link > out/scratch_loops_driver.log 2>&1 \
    && [ "$(ls out/scratch_loops_driver/*.ir | wc -l | tr -d ' ')" = 6 ] && [ ! -s out/scratch_loops_driver/left.txt ]
leg "raise driver raises the six recurrence kernels (scratch arrays of traced values, plain numbers moved by a loop)" $?
if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" scratch_loops_check.py > out/scratch_loops_values.log 2>&1 && [ "$(grep -c 'within the bound$' out/scratch_loops_values.log)" = 6 ]
    leg "the six recurrence kernels: built units within their ulp bound of NumPy" $?
fi
$raise --entry $example/negative/plain_carry.h --kernel bad::plainCarry --root $example/negative \
    --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/plain_carry $link > out/plain_carry.log 2>&1
[ $? != 0 ] && grep -q "a recorded loop cannot carry a plain variable" out/plain_carry.log
leg "raise driver refuses a loop that carries a plain number without reading its index, by name" $?
# A loop header written with each bound the reader knows: up with `<=` and `!=`, down with `>` and `>=`.
mkdir -p out/loop_bounds_driver
$raise --entry $example/physics/loop_bounds_kernels.cpp --kernel physics::coupledLessEqual --kernel physics::coupledNotEqual --kernel physics::coupledDown \
    --kernel physics::coupledDownEqual --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" \
    --out out/loop_bounds_driver $link > out/loop_bounds_driver.log 2>&1 && [ "$(ls out/loop_bounds_driver/*.ir | wc -l | tr -d ' ')" = 4 ] \
    && [ ! -s out/loop_bounds_driver/left.txt ]
leg "raise driver raises the four loops written with <=, !=, > and >=, nothing left" $?
if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" loop_bounds_check.py > out/loop_bounds_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/loop_bounds_values.log)" = 4 ] \
        && [ "$(grep -c 'within the bound$' out/loop_bounds_values.log)" = 4 ]
    leg "the four loop-bound kernels: digests equal the < spelling or a hawk loop counting down, built units within their ulp bound of NumPy" $?
fi
# Loops that end early on `if (condition) break;`: at the top of the body, in the middle of it, and nested.
mkdir -p out/early_break_driver
$raise --entry $example/physics/early_break_kernels.cpp --kernel physics::breakAtTop --kernel physics::breakInTheMiddle --kernel physics::breakInAnInnerLoop \
    --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/early_break_driver $link \
    > out/early_break_driver.log 2>&1 && [ "$(ls out/early_break_driver/*.ir | wc -l | tr -d ' ')" = 3 ] && [ ! -s out/early_break_driver/left.txt ]
leg "raise driver raises the three loops that end early, nothing left" $?
$CXX $flags -DAETHER_CPP_MODE -fsyntax-only "-I$aether" -I$example/physics/include $example/physics/early_break_kernels.cpp > out/early_break_normal.log 2>&1
leg "the loops that end early, unchanged, build on the library's own headers" $?
if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" early_break_check.py > out/early_break_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/early_break_values.log)" = 3 ] \
        && [ "$(grep -c 'within the bound$' out/early_break_values.log)" = 3 ]
    leg "the three loops that end early: digests equal their hawk twins, built units within their ulp bound of NumPy" $?
fi
# A sum carried across the turns of a bounded loop: plain, with the library's error-free sum, and Kahan's and Neumaier's written out.
mkdir -p out/compensated_driver
$raise --entry $example/physics/compensated_kernels.cpp --kernel physics::plainSum --kernel physics::libraryCompensated --kernel physics::kahanSum \
    --kernel physics::neumaierSum --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" \
    --out out/compensated_driver $link > out/compensated_driver.log 2>&1 && [ "$(ls out/compensated_driver/*.ir | wc -l | tr -d ' ')" = 4 ] \
    && [ ! -s out/compensated_driver/left.txt ]
leg "raise driver raises the four table-sum kernels (a plain sum, the library's error-free sum, Kahan's and Neumaier's loops)" $?
if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" compensated_check.py > out/compensated_values.log 2>&1 && [ "$(grep -c 'within the bound$' out/compensated_values.log)" = 4 ] \
        && [ "$(grep -c 'worse than the bound$' out/compensated_values.log)" = 2 ]
    leg "the compensated sums are within their bound of math.fsum, and the plain sum is worse than it" $?
fi
# Traced integers against plain ones, and a choice between plain literals under a traced condition.
mkdir -p out/traced_values_driver
$raise --entry $example/physics/traced_values_kernels.cpp --kernel physics::integerCombination --kernel physics::literalChoice --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/traced_values_driver $link \
    > out/traced_values_driver.log 2>&1 && [ "$(ls out/traced_values_driver/*.ir | wc -l | tr -d ' ')" = 2 ] && [ ! -s out/traced_values_driver/left.txt ]
leg "raise driver raises the integer-combination and literal-choice kernels" $?
if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" traced_values_check.py > out/traced_values_values.log 2>&1 && [ "$(grep -c ': equal to NumPy$' out/traced_values_values.log)" = 2 ]
    leg "the integer-combination and literal-choice kernels: built units equal their NumPy references" $?
fi
# Accumulation: `+=` and `-=` on the plane other kernels also add to; the plane's earlier contents are the starting value.
$CXX $flags -DAETHER_CPP_MODE -fsyntax-only "-I$aether" -I$example/physics/include $example/physics/accumulate_kernels.cpp > out/accumulate_normal.log 2>&1
leg "the accumulating kernels, unchanged, build on the library's own view headers" $?
mkdir -p out/accumulate_driver
$raise --entry $example/physics/accumulate_kernels.cpp --kernel physics::accumulateScalar --kernel physics::accumulateOnPlane --kernel physics::accumulateVector \
    --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/accumulate_driver $link \
    > out/accumulate_driver.log 2>&1 && [ "$(ls out/accumulate_driver/*.ir | wc -l | tr -d ' ')" = 3 ] && [ ! -s out/accumulate_driver/left.txt ]
leg "raise driver raises the three accumulating kernels (a written scalar, a plane of scalars, a plane of 3-vectors)" $?
if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" accumulate_check.py > out/accumulate_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/accumulate_values.log)" = 3 ] \
        && [ "$(grep -c 'within the bound$' out/accumulate_values.log)" = 3 ]
    leg "the three accumulating kernels: digests equal their hawk twins, built units on a non-zero plane within their ulp bound of NumPy" $?
fi
# Sums and means over the lanes along some axes, read back per lane: raised with the key and the count the lane
# coordinates give; the sum in lane order is a wing kind, which the trace arm's context declares as hawk's does.
mkdir -p out/lane_sums_driver
$raise --entry $example/physics/lane_sum_kernels.cpp --kernel physics::rowShares --kernel physics::rowCentred --kernel physics::rowCompensated \
    --kernel physics::columnShares --kernel physics::columnOrdered --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" \
    --out out/lane_sums_driver $link > out/lane_sums_driver.log 2>&1 && [ "$(ls out/lane_sums_driver/*.ir | wc -l | tr -d ' ')" = 5 ] \
    && [ ! -s out/lane_sums_driver/left.txt ]
leg "raise driver raises the sums and the mean over some axes (kept row or kept column, auto, compensated and ordered contracts)" $?
if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" lane_sum_check.py > out/lane_sum_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/lane_sum_values.log)" = 5 ] \
        && [ "$(grep -c '^grid .* equal True$' out/lane_sum_values.log)" = 5 ] \
        && [ "$(grep -c 'within the bound$' out/lane_sum_values.log)" = 5 ]
    leg "the five kernels over some axes: digests and launch grids equal their hawk twins, built units within their bound of NumPy" $?
fi
# Matrices: the product with a vector, the product of two matrices, the transpose and the component-wise product.
$CXX $flags -DAETHER_CPP_MODE -fsyntax-only "-I$aether" -I$example/physics/include $example/physics/matrix_kernels.cpp > out/matrices_normal.log 2>&1
leg "the matrix kernels, unchanged, build on the library's own matrix headers" $?

mkdir -p out/matrices_driver
$raise --entry $example/physics/matrix_kernels.cpp --kernel physics::matrixProducts --kernel physics::matrixTransposes --kernel physics::matrixSquares --kernel physics::vectorChoices \
    --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/matrices_driver $link \
    > out/matrices_driver.log 2>&1 && [ "$(ls out/matrices_driver/*.ir | wc -l | tr -d ' ')" = 4 ] && [ ! -s out/matrices_driver/left.txt ]
leg "raise driver raises the four matrix kernels (matrix times vector, matrix times matrix of square and non-square shapes, transpose, component-wise product, the choice between vectors and the splat)" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" matrix_check.py > out/matrix_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/matrix_values.log)" = 4 ] \
        && [ "$(grep -c 'within the bound$' out/matrix_values.log)" = 10 ]
    leg "the four matrix kernels: digests equal their hawk twins, built units within their ulp bound of NumPy" $?
fi
# Factorisations: the library's LU and Cholesky factors, their solves, the determinant and the stored triangle. The
# library's linalg headers need the facts header of the raptor wing in a normal build.
$CXX $flags -DAETHER_CPP_MODE -include raptor_facts.h "-I$aether/tests/facts/cpu" -fsyntax-only "-I$aether" -I$example/physics/include \
    $example/physics/factor_kernels.cpp > out/factors_normal.log 2>&1
leg "the factorisation kernels, unchanged, build on the library's own linalg headers" $?

mkdir -p out/factors_driver
$raise --entry $example/physics/factor_kernels.cpp --kernel physics::luSolve2 --kernel physics::luSolve3 --kernel physics::luSolve4 \
    --kernel physics::choleskySolve2 --kernel physics::choleskySolve3 --kernel physics::choleskySolve4 --kernel physics::choleskyFromSolve --kernel physics::factorStatus3 --kernel physics::eighParts \
    --kernel physics::transposedSolve3 --kernel physics::triangularSolve3 \
    --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/factors_driver $link \
    > out/factors_driver.log 2>&1 && [ "$(ls out/factors_driver/*.ir | wc -l | tr -d ' ')" = 11 ] && [ ! -s out/factors_driver/left.txt ]
leg "raise driver raises the eleven factorisation kernels (LU solve of a vector and of two columns and the determinant, Cholesky solve and triangle, a built triangle, the statuses, the eigendecomposition read by element, the transposed LU solves, the solves against the Cholesky triangle; orders 2, 3 and 4)" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" factor_check.py > out/factor_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/factor_values.log)" = 9 ] \
        && [ "$(grep -c 'within the bound$' out/factor_values.log)" = 22 ] \
        && [ "$(grep -c ' equal to NumPy' out/factor_values.log)" = 6 ]
    leg "the factorisation kernels: nine digests equal their hawk twins (hawk spells no transposed or triangular solve), built units within their bound of NumPy and every status equal to NumPy's" $?
fi
# Reads at a real coordinate: the library's `sample` on a lookup plane is raised as the reads and weights it stands for.
mkdir -p out/sample_driver
$raise --entry $example/physics/sample_kernels.cpp --kernel physics::tableSample --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/sample_driver $link \
    > out/sample_driver.log 2>&1 && [ "$(ls out/sample_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/sample_driver/left.txt ]
leg "raise driver raises the sampled-read kernel (linear under clamp, wrap and zero, and the nearest element)" $?
$raise --entry $example/physics/sample_kernels.cpp --kernel physics::tableRise --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/sample_driver $link \
    > out/sample_rise_driver.log 2>&1 && [ -f out/sample_driver/physics_tableRise.ir ] && [ ! -s out/sample_driver/left.txt ]
leg "raise driver raises the kernel that reads the table at the whole index of the position and at the next" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" sample_check.py > out/sample_values.log 2>&1 && grep -q "^digest tableSample equal True$" out/sample_values.log \
        && grep -q "^digest tableRise equal True$" out/sample_values.log \
        && [ "$(grep -c 'within the bound$' out/sample_values.log)" = 3 ] && grep -q "^tableSample nearest: equal to the reference$" out/sample_values.log \
        && grep -q "^tableRise rise: equal to the reference$" out/sample_values.log
    leg "the sampled-read kernels: digests equal their hawk twins, built units within their ulp bound of np.interp, equal to the nearest element and to the NumPy rise" $?
fi
$CXX $flags -DAETHER_CPP_MODE "-I$aether" -I$example/physics/include sample_native.cpp -o out/sample_native > out/sample_native_build.log 2>&1 \
    && ./out/sample_native > out/sample_native_values.txt
leg "the sampled-read kernel builds in a normal build and runs on the library's own view headers" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" sample_check.py out/sample_native_values.txt > out/sample_native_check.log 2>&1 \
        && [ "$(grep -c 'within the bound$' out/sample_native_check.log)" = 3 ] \
        && grep -q "^tableSample native nearest: equal to the reference$" out/sample_native_check.log \
        && grep -q "^tableRise native rise: equal to the reference$" out/sample_native_check.log
    leg "the sampled-read kernels run natively are within their ulp bound of np.interp, equal to the nearest element and to the NumPy rise" $?
fi
# A loop index beside a traced real: it stays one loop, as hawk records it.
mkdir -p out/index_driver
$raise --entry $example/physics/index_kernels.cpp --kernel physics::indexBesideReal --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/index_driver $link \
    > out/index_driver.log 2>&1 && [ "$(ls out/index_driver/*.ir | wc -l | tr -d ' ')" = 1 ] && [ ! -s out/index_driver/left.txt ] \
    && grep -q "^n|Loop|" out/index_driver/physics_indexBesideReal.ir
leg "raise driver raises the kernel that reads its loop index beside a real as one loop" $?
$raise --entry $example/physics/index_kernels.cpp --kernel physics::indexCompared --root $example/physics \
    -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/index_driver $link \
    > out/index_compared_driver.log 2>&1 && grep -q "^n|Loop|" out/index_driver/physics_indexCompared.ir
leg "raise driver raises the kernel that compares its loop index held in an aether::Int as one loop" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" index_check.py > out/index_values.log 2>&1 && grep -q "^digest indexBesideReal equal True$" out/index_values.log \
        && grep -q "^digest indexCompared equal True$" out/index_values.log \
        && grep -q "^indexBesideReal: within the bound of the reference$" out/index_values.log \
        && grep -q "^indexCompared: within the bound of the reference$" out/index_values.log
    leg "the loop index beside a real and compared in an aether::Int: digests equal their hawk twins and the built units are within their bound of NumPy" $?
fi
# Ray intersections and quaternion operations: the library's own calls on an item, the four values of an
# intersection read by element.
$CXX $flags -DAETHER_CPP_MODE -include raptor_facts.h "-I$aether/tests/facts/cpu" -fsyntax-only "-I$aether" -I$example/physics/include \
    $example/physics/geometry_kernels.cpp > out/geometry_normal.log 2>&1
leg "the ray and quaternion kernels, unchanged, build on the library's own geometry and expression headers" $?

mkdir -p out/geometry_driver
$raise --entry $example/physics/geometry_kernels.cpp --kernel physics::rayHits --kernel physics::quaternionOps \
    --root $example/physics -I $example/physics/include --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out out/geometry_driver $link \
    > out/geometry_driver.log 2>&1 && [ "$(ls out/geometry_driver/*.ir | wc -l | tr -d ' ')" = 2 ] && [ ! -s out/geometry_driver/left.txt ]
leg "raise driver raises the ray kernel (a triangle, a box and a sphere) and the quaternion kernel (the six operations)" $?

if [ -n "${PYTHON:-}" ]; then
    "$PYTHON" geometry_check.py > out/geometry_values.log 2>&1 && [ "$(grep -c '^digest .* equal True$' out/geometry_values.log)" = 2 ] \
        && [ "$(grep -c 'within the bound$' out/geometry_values.log)" = 9 ] \
        && [ "$(grep -c 'hit flags equal to NumPy' out/geometry_values.log)" = 3 ]
    leg "the ray and quaternion kernels: digests equal their hawk twins, built units within their bound of NumPy" $?
fi
if [ $red = 0 ]; then echo "ALL OK"; else echo "RED LEGS: $red"; exit 1; fi
