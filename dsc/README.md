# aether-dsc

The sealed AETHER header payload (`aether_dsc`) and CPU/GPU arrays for Python (`aether`), in one wheel.
No runtime dependencies. `python -m aether_dsc.seal` takes `--layout-header PATH` when eagle is not the sibling checkout.

## What the payload is

aether ships to Python-only users as ONE opaque, digest-named blob instead of
readable headers inside a wheel's include tree. `aether_dsc.payload()`
returns a `Payload(digest, headers)`: `digest` is a sha256 over the sorted
`(name, bytes)` pairs of `headers`; `headers` maps include-relative names
(`aether/...`, `rtc/<std name>`, `plugin/gref_layout.h`, `plugin/gref_abi.h`)
to bytes — the exact set an NVRTC-compiled HAWK device kernel needs, plus
what a host compiler needs through `Payload.serve()`.

Two consumers: **device** — NVRTC compiles a kernel straight from
`payload().headers`, in memory, nothing written to disk; **host, or any
file-only compiler** — `payload().serve()` is a context manager materialising
the headers into a private, owner-only (`0700`) RAM directory (`/dev/shm`
when it is a tmpfs, else `$TMPDIR`), removed on both the normal exit path
AND a `with`-block exception.

## How to seal one

```bash
python -m aether_dsc.seal
```
Reads this checkout's aether headers — scoped to the committed manifest
`aether_dsc/payload_headers.txt` (package data, not every file under
`aether/` — see that file's comment for why) — the seven `rtc/` shims, and
the sibling `eagle` checkout's `plugin/gref_layout.h` + `plugin/gref_abi.h`
(host path only — NVRTC gets an alias to the layout header's bytes instead);
runs the NVRTC-clean gate (every device-reachable header compiles under
NVRTC with zero diagnostics); only then writes
`aether_dsc/_payload/<digest>.bin` — a payload failing the gate is
refused, never shipped silently broken.

## Opacity, not secrecy

The blob is a zlib-compressed tar — not obfuscation against a determined
reader, just enough that `strings`/`cat` on the wheel does not hand back
readable C++ source.

## The C reference core

`aether_dsc.c_core` is a pure-Python (standard library only) generator of
plain C99 functions that reproduce, bit for bit, what aether's expression
templates evaluate on the host: vector, matrix, quaternion and scalar
kinds at `f64` and `f32`. `c_core.function(kind, shape=..., width=...)`
returns one function (its name, text, `deps` and `libm`), and
`c_core.emit(names)` writes the typedefs and functions for those names and
everything they depend on as one block of C text. Compile it with
`-ffp-contract=off`.

`aether_dsc.msl_core` spells the same functions as Metal Shading Language
(f32 only): request functions with `msl_core.function(kind, shape=...)`, then
paste `msl_core.emit(names)` into a Metal kernel source. Only `emit`'s text is
pasteable: it adds the prelude (the pragmas that pin bit identity), the structs
and `namespace aether::msl` (`aether_c_f32_vec3_dot` is `aether::msl::vec3_dot`).
What each kind computes lives once, in `aether_dsc._numerics`; the two cores
only spell it. See `docs/content/msl_core.rst`, including how Apple GPUs
differ from the host.

## Threading

Free-threaded CPython (3.14t/3.15t) is supported: the compiled modules declare GIL-free operation and the GIL stays disabled after import. Any number of threads may call module-level functions, build, compile, plan and cache concurrently. Distinct objects may be used from distinct threads without synchronisation. One stateful object (a stream, capture, launcher, graph, composer, plan, pipeline, active set, host kernel or arg block) shared by several threads is memory-safe — its calls serialise and a consumed object raises — but the ORDER of those calls is the caller's responsibility, exactly as for a NumPy array or a CuPy stream. CUDA adds two rules of its own: a stream capture is begun, filled and ended by one thread, and while any capture is open no thread may synchronise the whole device (stream-level synchronisation is fine). GPU routes are supported on free-threaded 3.14; the CPU route runs elsewhere.
