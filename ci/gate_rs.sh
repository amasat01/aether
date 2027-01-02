#!/bin/sh
# The Rust legs of the gate. Usage: sh ci/gate_rs.sh [leg ...]   (no argument: every leg, in this order)
#   fmt deps globals test clippy modules imports strategy
# The fmt, test and clippy legs examine the seven crates of rs/ (contract, the writer core, its three wings, reader, raise) and print what
# each examined; deps examines the writer core and each wing, globals the core and the wings, modules the core alone.
# The raise crate's tests run the real compiler: CXX names it (the test leg is RED without it) and RAPTOR_IR names the raptor checkout (default: the sibling).
# The writers' tests build a host unit with CXX against HAWK_EAGLE_INCLUDE, the eagle checkout (default: the sibling).
# strategy examines what raises to the IR: it names no part of how the emulated precision is emulated.
# imports examines every tracked file: none may import the front end, whose tests of the raise live in its own tree.
# Each leg prints what it examined and is RED when it examined nothing. The exit status is non-zero when any leg is red.
cd "$(dirname "$0")/.." || exit 2
JOBS=${JOBS:-2}
CRATE=rs/writers
WINGS="rs/writer_host rs/writer_device rs/writer_c"
CRATES="rs/contract rs/writers $WINGS rs/reader rs/raise"
RAPTOR_IR=${RAPTOR_IR:-$(cd .. && pwd)/raptor}
export RAPTOR_IR
# the writers' tests build a generated host unit against eagle's plugin headers (default: the sibling checkout)
HAWK_EAGLE_INCLUDE=${HAWK_EAGLE_INCLUDE:-$(cd .. && pwd)/eagle}
export HAWK_EAGLE_INCLUDE
out=$(mktemp "${TMPDIR:-/tmp}/gate_rs.XXXXXX")
trap 'rm -f "$out" "$out".*' EXIT

need() { [ "$2" -gt 0 ] || { echo "RED: $1 examined nothing"; return 1; }; }

leg_fmt() {
  for crate in $CRATES; do
    cargo fmt --manifest-path $crate/Cargo.toml --check >"$out" 2>&1 || { head -5 "$out"; echo "RED: fmt differs in $crate"; return 1; }
    n=$(git ls-files $crate | grep -c '\.rs$'); echo "examined: $n rust files in $crate"; need "fmt $crate" "$n" || return 1
  done
}

# The names of the entries of a manifest's table `table` ("dependencies" or "dev-dependencies"), sorted, one line.
entries() {
  awk -v want="[$2]" '/^\[/ { sec = $0; next } sec == want && $0 !~ /^(#|[ \t]*$)/ { sub(/[ \t]*=.*/, ""); print }' "$1" | sort | tr '\n' ' '
}

# The writer core depends on exactly the contract crate (`aether_contract`) and raptor's door crate (`raptor_door`), and its tests
# on exactly the three wings and raptor's IR core and wing analyses, which resolve what the door declares; each wing depends on exactly the core, the contract crate and the door crate, the C wing also on raptor's codec crate (the digest its report states). No other crate is named.
leg_deps() {
  n=0
  for want in "$CRATE|dependencies|aether_contract raptor_door " "$CRATE|dev-dependencies|raptor_ir raptor_wings writer_c writer_device writer_host " \
    "rs/writer_host|dependencies|aether_contract aether_writers raptor_door " \
    "rs/writer_device|dependencies|aether_contract aether_writers raptor_door " \
    "rs/writer_c|dependencies|aether_contract aether_writers codec raptor_door "; do
    crate=${want%%|*}; rest=${want#*|}; table=${rest%%|*}; names=${rest#*|}
    got=$(entries $crate/Cargo.toml "$table")
    n=$((n + 1))
    echo "examined: [$table] of $crate: $got"
    [ "$got" = "$names" ] || { echo "RED: [$table] of $crate names '$got', not '$names'"; return 1; }
  done
  # no crate's build script emits a link line: cargo hands a library's link lines to every consumer, which would then link
  # whatever archive the line names besides the crates it already has
  for crate in $CRATES; do
    [ -f $crate/build.rs ] || continue
    n=$((n + 1)); echo "examined: link lines of $crate/build.rs"
    hits=$(grep -nE 'rustc-link-(lib|search)' $crate/build.rs)
    [ -z "$hits" ] || { echo "$hits" | head -5; echo "RED: $crate/build.rs emits a link line its consumers inherit"; return 1; }
  done
  # a wing's tests name only the core, with the fixtures it shares (feature `testing`), and the two raptor crates
  for crate in $WINGS; do
    other=$(entries $crate/Cargo.toml dev-dependencies)
    [ "$other" = "raptor_ir raptor_wings " ] || [ "$other" = "aether_writers raptor_ir raptor_wings " ] || { echo "RED: $crate has dev-dependencies: $other"; return 1; }
  done
  need deps "$n"
}

leg_globals() {
  # shellcheck disable=SC2086
  files=$(for crate in $CRATE $WINGS; do git ls-files $crate/src; done | grep '\.rs$'); n=$(echo "$files" | grep -c .)
  echo "examined: $n rust files in the src of $CRATE $WINGS"; need globals "$n" || return 1
  # shellcheck disable=SC2086
  hits=$(grep -nE 'static +mut|thread_local!|OnceLock|LazyLock|OnceCell|lazy_static|static +[A-Za-z_0-9]+ *: *[A-Za-z_:]*(Mutex|RwLock|Atomic[A-Za-z0-9]*)' $files)
  [ -z "$hits" ] || { echo "$hits" | head -10; echo "RED: global mutable state: $(echo "$hits" | wc -l | tr -d ' ') site(s)"; return 1; }
}

# cargo test of each crate; the raise crate's tests link the built raptor archives and the writers' door test must run at least one test
leg_test() {
  [ -f "$RAPTOR_IR/target/release/libraptor_ir.a" ] || { echo "RED: $RAPTOR_IR/target/release/libraptor_ir.a not found (build raptor_ir first)"; return 1; }
  [ -n "$CXX" ] || { echo "RED: CXX is not set: the raise crate's tests run a C++ compiler"; return 1; }
  for crate in $CRATES; do
    (cd $crate && cargo test --release -j "$JOBS") >"$out" 2>&1
    rc=$?
    total=$(awk '/^test result:/ { p += $4 } END { print p + 0 }' "$out")
    grep -E "FAILED|panicked|^error" "$out" | head -5
    if [ "$crate" = "$CRATE" ]; then
      door=$(awk '/Running .*door/ { d = 1; next } d && /^test result:/ { print $4; exit }' "$out")
      echo "examined: $total tests passed in $crate, door test passed ${door:-0}"
    else
      echo "examined: $total tests passed in $crate"
    fi
    [ $rc -eq 0 ] || { echo "RED: cargo test in $crate"; return 1; }
    need "tests of $crate" "$total" || return 1
    [ "$crate" != "$CRATE" ] || need "door test" "${door:-0}" || return 1
  done
}

# clippy with every warning denied: the contract, the writer core and its wings, the reader and the raise crate
leg_clippy() {
  n=0
  for run in "rs/contract|" "$CRATE|" "rs/writer_host|" "rs/writer_device|" "rs/writer_c|" "rs/reader|" "rs/raise|"; do
    crate=${run%%|*}; feats=${run#*|}
    (cd $crate && cargo clippy --release -j "$JOBS" --all-targets ${feats:+--features "$feats"} -- -D warnings) >"$out" 2>&1
    rc=$?
    n=$((n + 1))
    echo "examined: clippy on $crate, features '${feats:-none}', warnings denied"
    [ $rc -eq 0 ] || { grep -E '^(warning|error)' -A3 "$out" | head -12; echo "RED: clippy on $crate with features '${feats:-none}'"; return 1; }
  done
  need clippy "$n"
}

# The edges between the crate's modules (see WRITERS_DESIGN.md section 1): one line per `crate::` path in code, as
# "file line from to". `from` and `to` are top-level modules; `unit/wing` (the wing a unit is written for) is its own module.
module_edges() {
  for f in $(git ls-files $CRATE/src | grep '\.rs$'); do
    rel=${f#$CRATE/src/}
    [ "$rel" = lib.rs ] && continue
    awk -v file="$rel" '
      BEGIN { split(file, p, "/"); from = p[1]; sub(/\.rs$/, "", from); if (file == "unit/wing.rs") from = "unit/wing" }
      /^[ \t]*\/\// { next }
      { code = $0; sub(/\/\/.*/, "", code)
        while (match(code, /crate::[A-Za-z_0-9]+(::[A-Za-z_0-9]+)?/)) {
          path = substr(code, RSTART + 7, RLENGTH - 7); code = substr(code, RSTART + RLENGTH)
          split(path, q, "::"); to = q[1]
          if (to == "unit" && q[2] == "wing") to = "unit/wing"
          print file, NR, from, to } }' "$f"
  done
}

# whether `from` may use `to`: kind uses nothing; ir and spell use only kind; body uses the leaves and reads the wing (`unit/wing`); lanes uses
# body, the wing and the leaves; unit and unit/wing use all. A module may always use itself.
leg_modules() {
  module_edges >"$out.edges"
  n=$(grep -c . "$out.edges"); echo "examined: $n crate:: paths in $CRATE/src"
  need modules "$n" || return 1
  awk '{ c[$3 " -> " $4]++ } END { for (k in c) printf "  %-32s %d\n", k, c[k] }' "$out.edges" | sort
  awk '
    function leaf(t) { return t == "kind" || t == "ir" || t == "spell" }
    function ok(f, t) {
      if (f == t) return 1
      if (f == "kind") return 0
      if (f == "ir" || f == "spell") return t == "kind"
      if (f == "body") return leaf(t) || t == "unit/wing"
      if (f == "lanes") return leaf(t) || t == "body" || t == "unit/wing"
      return 1 }
    { if (!ok($3, $4)) c[$1 ":" $3 ">" $4]++ }
    END { for (k in c) print k ":" c[k] }' "$out.edges" | sort >"$out.now"
  # a bare mention of the JSON reader below the unit entry is as bad as a path to it
  for f in $(git ls-files $CRATE/src | grep '\.rs$' | grep -vE "/(unit/entry.rs|door.rs|lib.rs)"); do
    grep -nE '\b(Json|Contract)\b' "$f" | grep -vE '^[0-9]+: *//' | sed -E "s|^([0-9]+):.*|${f#$CRATE/src/}:\1|" ; done >"$out.json"
  [ ! -s "$out.json" ] || { head -5 "$out.json"; echo "RED: the JSON reader is named below the unit entry"; return 1; }
  # the lane model and its entry points belong to lanes/: a file under body/ that names one of them knows the lanes
  lanes_words='CutLoop|SampleSegments|SampleSplit|lane_model|CutEmitter|SplitEmitter|sample_segments|sample_split|emit_cut|emit_split|segments_of'
  nb=$(git ls-files $CRATE/src/body | grep -c '\.rs$')
  echo "examined: $nb files under $CRATE/src/body for the lane vocabulary ($lanes_words)"
  for f in $(git ls-files $CRATE/src/body | grep '\.rs$'); do
    grep -nE "\\b($lanes_words)\\b" "$f" | grep -vE '^[0-9]+: *//' | sed -E "s|^([0-9]+):.*|${f#$CRATE/src/}:\1|" ; done >"$out.lanes"
  [ ! -s "$out.lanes" ] || { head -5 "$out.lanes"; echo "RED: the body names the lane vocabulary"; return 1; }
  sed 's/ *#.*//' ci/rs_modules_allowed.txt | grep . | sort >"$out.allow"
  echo "allow-list: $(grep -c . "$out.allow") entries (file:from>to:count)"
  bad=$(diff "$out.allow" "$out.now" | grep -E '^[<>]' | sed -e 's/^</gone or smaller, shrink the list:/' -e 's/^>/new or larger:/')
  [ -z "$bad" ] || { echo "$bad" | head -15; echo "RED: module edges differ from ci/rs_modules_allowed.txt"; return 1; }
}

# No tracked file imports the front end: a test that needs it lives in the front end's tree.
leg_imports() {
  n=$(git ls-files | grep -c .); echo "examined: $n tracked files for an import of the front end"
  need imports "$n" || return 1
  hits=$(git grep -n -E '(^|[^[:alnum:]_.])(import|from)[[:space:]]+hawk([^[:alnum:]_]|$)')
  [ -z "$hits" ] || { echo "$hits" | head -10; echo "RED: $(echo "$hits" | wc -l | tr -d ' ') line(s) import the front end"; return 1; }
}

# The IR is not affected by how the emulated precision is emulated: what raises kernels to the IR and the raise tests' documents
# name none of the emulation's own types, limbs or widths, which stay in aether's headers and its readers and writers.
leg_strategy() {
  n=$(git ls-files rs/raise aether/raise tests/raise | grep -c .); echo "examined: $n files that raise to the IR or hold its documents"
  need strategy "$n" || return 1
  hits=$(git grep -n -i -E 'banded|Band(Accum|Partial|Cell|edReal)|limbs?\b|(cell|partial)_bytes' -- rs/raise aether/raise tests/raise)
  [ -z "$hits" ] || { echo "$hits" | head -10; echo "RED: $(echo "$hits" | wc -l | tr -d ' ') line(s) name how the precision is emulated"; return 1; }
}

legs=${*:-fmt deps globals test clippy modules imports strategy}
green=; red=
for l in $legs; do
  echo "== $l"
  if "leg_$l"; then green="$green $l"; else red="$red $l"; fi
done
echo "GREEN:$green"; [ -z "$red" ] || echo "RED:$red"
[ -z "$red" ]
