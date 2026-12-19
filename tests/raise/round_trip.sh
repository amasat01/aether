#!/bin/sh
# Round trip: every kernel run.sh raises is written back as author-form C++ by the writers, raised
# again, and the digest of the second IR must equal the digest of the first.
#
# needs   CXX, RAPTOR_IR, PYTHON, cargo (as run.sh), and a run of run.sh first: its raised
#         documents under out/ are the first IRs
# output  one line per kernel (same, different, or refused: <reason>), the counts, and
#         ROUND TRIP OK when no kernel is different
cd "$(dirname "$0")" || exit 2
: "${CXX:?set CXX to a C++20 compiler}" "${RAPTOR_IR:?set RAPTOR_IR to a raptor checkout with a built libraptor_ir.a}"
: "${PYTHON:?set PYTHON to an interpreter that imports hawk with a cpu backend}"
here=$(pwd)
aether=$(cd ../.. && pwd)
raise=$aether/rs/raise/target/release/raise
writer=$aether/rs/writers/target/release/examples/author_text
trips=out/round_trip
rm -rf "$trips" && mkdir -p "$trips"
link=""; for word in ${LDLIBS:-}; do link="$link --link $word"; done

(cd "$aether/rs/writers" && RAPTOR_IR_LIB="$RAPTOR_IR/target/release/libraptor_ir.a" cargo build --release --example author_text) \
    > "$trips/build.log" 2>&1 || { echo "the author writer does not build: see $trips/build.log"; exit 1; }

# the kernels run.sh raises, by their unqualified names
kernels=$(grep -o -e '--kernel physics::[A-Za-z0-9]*' run.sh | sed 's/--kernel physics:://' | sort -u)
pairs=$trips/pairs.txt; : > "$pairs"; : > "$trips/refused.txt"
covered=0; refused=0
for name in $kernels; do
    first=$(ls out/*/physics_$name.ir 2>/dev/null | head -1)
    if [ -z "$first" ]; then echo "$name: different (no first IR: run run.sh first)"; refused=$((refused + 1)); continue; fi
    mkdir -p "$trips/$name"
    # the correction planes the raise states in its plane report, as <correction>=<plane> words
    corrections=$(sed -n 's/^plane_out \([^ ]*\) .* corrects \(.*\)$/\1=\2/p' "${first%.ir}.planes")
    if ! "$writer" "$trips/$name" "$name" "$first" $corrections > "$trips/$name/write.log" 2>&1; then
        reason=$(sed -n 's/^refused: //p' "$trips/$name/write.log")
        echo "$name: refused: ${reason:-the writer failed, see $trips/$name/write.log}"
        echo "$name $reason" >> "$trips/refused.txt"; refused=$((refused + 1)); continue
    fi
    # the text is wrapped in a namespace so the driver can name it; its includes stay at the top
    {
        grep '^#' "$trips/$name/$name.h"
        echo; echo "namespace roundtrip {"
        grep -v '^#' "$trips/$name/$name.h"
        echo "} // namespace roundtrip"
    } > "$trips/$name/source.h"
    if $raise --entry "$trips/$name/source.h" --kernel "roundtrip::$name" --root "$trips/$name" \
        --cxx "$CXX" --trace-include "$aether" --ir "$RAPTOR_IR" --out "$trips/$name/again" $link \
        > "$trips/$name/raise.log" 2>&1; then
        echo "$name $first $trips/$name/again/roundtrip_$name.ir" >> "$pairs"
    else
        echo "$name: different (the written text does not raise: see $trips/$name/raise.log)"
        echo "$name raise-failed" >> "$trips/different.txt"
    fi
done

"$PYTHON" round_trip_digest.py "$pairs" > "$trips/digests.txt" 2> "$trips/digests.err" \
    || { echo "the digest judge failed: see $trips/digests.err"; exit 1; }
while read -r name verdict; do
    echo "$name: $verdict"
    if [ "$verdict" = different ]; then echo "$name digest" >> "$trips/different.txt"; else covered=$((covered + 1)); fi
done < "$trips/digests.txt"
# The value rows: the existing checks of a math kernel set and of the group kernels, run on the
# SECOND documents (copied under the names the checks read); each check compares the unit hawk
# builds from them with its NumPy reference and the digest with the hawk-authored twin.
value_row() {
    script=$1; kernel_names=$2; expect=$3; pattern=${4:-equal True$}
    folder=$trips/value_${script%.py}; mkdir -p "$folder"
    for kernel in $kernel_names; do
        for suffix in ir planes; do cp "$trips/$kernel/again/roundtrip_$kernel.$suffix" "$folder/physics_$kernel.$suffix" || return 1; done
    done
    sed "s|^out = .*|out = pathlib.Path(\"$here/$folder\")|" "$script" > "$trips/$script"
    PYTHONPATH="$here:${PYTHONPATH:-}" "$PYTHON" "$trips/$script" > "$folder/values.log" 2>&1 || return 1
    [ "$(grep -c -E "$pattern" "$folder/values.log")" = "$expect" ]
}
value_red=0
if value_row scalar_check.py "mathUnary mathRounding mathBinary mathFlags integerHelpers" 5; then
    echo "VALUE math kernels on the second IR: equal to their references (scalar_check.py)"
else value_red=$((value_red + 1)); echo "VALUE math kernels on the second IR: RED (see $trips/value_scalar_check/values.log)"; fi
if value_row group_check.py "groupTotal groupRunning groupBefore groupRing groupVectorTotal groupRows groupKeyed" 7; then
    echo "VALUE group kernels on the second IR: equal to their references (group_check.py)"
else value_red=$((value_red + 1)); echo "VALUE group kernels on the second IR: RED (see $trips/value_group_check/values.log)"; fi
if value_row matrix_check.py "matrixProducts matrixTransposes matrixSquares vectorChoices" 4; then
    echo "VALUE matrix kernels on the second IR: equal to their references (matrix_check.py)"
else value_red=$((value_red + 1)); echo "VALUE matrix kernels on the second IR: RED (see $trips/value_matrix_check/values.log)"; fi
if value_row factor_check.py "luSolve2 luSolve3 luSolve4 choleskySolve2 choleskySolve3 choleskySolve4 choleskyFromSolve factorStatus3 eighParts transposedSolve3 triangularSolve3" 9; then
    echo "VALUE factorisation kernels on the second IR: equal to their references (factor_check.py)"
else value_red=$((value_red + 1)); echo "VALUE factorisation kernels on the second IR: RED (see $trips/value_factor_check/values.log)"; fi

if value_row compensated_check.py "plainSum libraryCompensated kahanSum neumaierSum" 6 'within the bound$|worse than the bound$'; then
    echo "VALUE table-sum kernels on the second IR: compensated within their bound, the plain sum worse (compensated_check.py)"
else value_red=$((value_red + 1)); echo "VALUE table-sum kernels on the second IR: RED (see $trips/value_compensated_check/values.log)"; fi

if value_row lane_sum_check.py "rowShares rowCentred rowCompensated columnShares columnOrdered" 10; then
    echo "VALUE sums and means over some axes on the second IR: equal to their references (lane_sum_check.py)"
else value_red=$((value_red + 1)); echo "VALUE sums and means over some axes on the second IR: RED (see $trips/value_lane_sum_check/values.log)"; fi

if value_row scatter_edge_check.py "scatterAuto scatterClamp scatterWrap scatterZero scatterEdgeDefault orderedMin orderedMax" 7; then
    echo "VALUE scatter and ordered fold kernels on the second IR: equal to their references (scatter_edge_check.py)"
else value_red=$((value_red + 1)); echo "VALUE scatter and ordered fold kernels on the second IR: RED (see $trips/value_scatter_edge_check/values.log)"; fi

# hawk's derivatives of the factorisation kernels (the LU solve's reverse, the Cholesky solve's and the triangular
# solves' reverse and forward) are written back by the writers, built natively and checked against hawk's run and NumPy.
mkdir -p "$trips/derivative"
if PYTHONPATH="$here:${PYTHONPATH:-}" "$PYTHON" derivative_check.py "$writer" "$here/$trips/derivative" "$aether" "$aether/tests/facts/cpu" "$RAPTOR_IR/rs/core/include" \
    > "$trips/derivative/values.log" 2>&1 && [ "$(grep -c 'within the bound$' "$trips/derivative/values.log")" = 20 ] \
    && ! grep -q 'OUTSIDE' "$trips/derivative/values.log"; then
    echo "VALUE derivatives written back and built natively: equal to hawk's run and NumPy's (derivative_check.py)"
else value_red=$((value_red + 1)); echo "VALUE derivatives written back and built natively: RED (see $trips/derivative/values.log)"; fi

if value_row geometry_check.py "rayHits quaternionOps" 2; then
    echo "VALUE ray and quaternion kernels on the second IR: equal to their references (geometry_check.py)"
else value_red=$((value_red + 1)); echo "VALUE ray and quaternion kernels on the second IR: RED (see $trips/value_geometry_check/values.log)"; fi

# The written texts of a clamped gather and of the edge-rule kernel, built in a normal build: a clamped read
# must clamp there too, not read outside the table.
if $CXX -std=c++20 -O1 -DAETHER_CPP_MODE "-I$RAPTOR_IR/rs/core/include" "-I$aether" -DROUND_TRIP_GATHER="\"$here/$trips/gather/source.h\"" \
    -DROUND_TRIP_EDGES="\"$here/$trips/tableEdges/source.h\"" round_trip_native.cpp -o "$trips/native" > "$trips/native_build.log" 2>&1 \
    && "$trips/native" > "$trips/native_values.txt" && "$PYTHON" round_trip_native_check.py "$trips/native_values.txt" > "$trips/native_check.log" 2>&1 \
    && [ "$(grep -c 'written natively: equal to the reference$' "$trips/native_check.log")" = 2 ]; then
    echo "VALUE written kernels built natively: equal to their references (round_trip_native_check.py)"
else value_red=$((value_red + 1)); echo "VALUE written kernels built natively: RED (see $trips/native_build.log, $trips/native_check.log)"; fi

# The written texts of the linear algebra, ray, quaternion and vector-choice kernels build against the library's own headers: the factor types, the
# statuses and the arrays of a decomposition are the normal arm's.
linalg_kernels="luSolve2 luSolve3 luSolve4 choleskySolve2 choleskySolve3 choleskySolve4 choleskyFromSolve factorStatus3 eighParts transposedSolve3 triangularSolve3 rayHits quaternionOps vectorChoices"
status=0
for kernel in $linalg_kernels; do
    $CXX -std=c++20 -DAETHER_CPP_MODE -include raptor_facts.h "-I$aether/tests/facts/cpu" "-I$RAPTOR_IR/rs/core/include" "-I$aether" -x c++ -fsyntax-only \
        "$trips/$kernel/source.h" > "$trips/$kernel/normal_build.log" 2>&1 || status=1
done
if [ $status = 0 ]; then echo "VALUE written linear algebra, ray, quaternion and vector-choice kernels build in a normal build"
else value_red=$((value_red + 1)); echo "VALUE written linear algebra, ray, quaternion and vector-choice kernels build in a normal build: RED (see $trips/*/normal_build.log)"; fi

different=0; [ -f "$trips/different.txt" ] && different=$(wc -l < "$trips/different.txt" | tr -d ' ')
echo "covered $covered, refused $refused, different $different"
if [ "$refused" != 0 ]; then
    echo "refused by construct:"; sed 's/^[A-Za-z]* //' "$trips/refused.txt" | sort | uniq -c
fi
if [ "$different" = 0 ] && [ "$value_red" = 0 ]; then echo "ROUND TRIP OK"; else echo "ROUND TRIP RED"; exit 1; fi
