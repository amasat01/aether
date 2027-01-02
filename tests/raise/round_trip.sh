#!/bin/sh
# Round trip: every kernel run.sh raises is written back as author-form C++ by the writers and raised
# again; out/round_trip/pairs.txt names each first and second IR by absolute path, whose digests the front end's
# tests compare.
#
# needs   CXX, RAPTOR_IR, cargo (as run.sh), and a run of run.sh first: its raised
#         documents under out/ are the first IRs
# output  one line per kernel that is refused or does not raise again, the counts, and
#         ROUND TRIP OK when every written kernel raises again
cd "$(dirname "$0")" || exit 2
: "${CXX:?set CXX to a C++20 compiler}" "${RAPTOR_IR:?set RAPTOR_IR to a raptor checkout with a built libraptor_ir.a}"
here=$(pwd)
aether=$(cd ../.. && pwd)
raise=$aether/rs/raise/target/release/raise
writer=$aether/rs/writers/target/release/examples/author_text
trips=out/round_trip
rm -rf "$trips" && mkdir -p "$trips"
link=""; for word in ${LDLIBS:-}; do link="$link --link $word"; done

(cd "$aether/rs/writers" && cargo build --release --example author_text) \
    > "$trips/build.log" 2>&1 || { echo "the author writer does not build: see $trips/build.log"; exit 1; }

# the kernels run.sh raises, by their unqualified names
kernels=$(grep -o -e '--kernel physics::[A-Za-z0-9]*' run.sh | sed 's/--kernel physics:://' | sort -u)
pairs=$trips/pairs.txt; : > "$pairs"; : > "$trips/refused.txt"
refused=0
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
        echo "$name $here/$first $here/$trips/$name/again/roundtrip_$name.ir" >> "$pairs"
    else
        echo "$name: different (the written text does not raise: see $trips/$name/raise.log)"
        echo "$name raise-failed" >> "$trips/different.txt"
    fi
done

covered=$(grep -c . "$pairs")
value_red=0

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
echo "raised again $covered, refused $refused, different $different"
if [ "$refused" != 0 ]; then
    echo "refused by construct:"; sed 's/^[A-Za-z]* //' "$trips/refused.txt" | sort | uniq -c
fi
if [ "$different" = 0 ] && [ "$value_red" = 0 ]; then echo "ROUND TRIP OK"; else echo "ROUND TRIP RED"; exit 1; fi
