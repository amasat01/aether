//! The C text compiled as the embedded backend's build checks it: every warning of its card an error, in each C standard it
//! builds for, with the stricter warnings of the targets' other compilers.
use aether_contract::types::Unit;
use raptor_door::safe::RxCtxPtr;

/// The warnings the embedded backend's build card states for a unit, each an error, with those a stricter compiler of the
/// targets turns on under them: a test of an unsigned value against zero, and a mix of signedness in a comparison or a conversion.
const CARD: [&str; 13] = [
    "-Wtype-limits",
    "-Wtautological-unsigned-zero-compare",
    "-Wtautological-compare",
    "-Wsign-conversion",
    "-Wsign-compare",
    "-pedantic",
    "-Wall",
    "-Wextra",
    "-Wconversion",
    "-Wshadow",
    "-Werror",
    "-ffp-contract=off",
    "-O2",
];

/// Compiles the C text of `unit` over the walk `walk` of `ctx` (the environment's `CC`, else `cc`) under `CARD` in C99 and C11;
/// the compiler's message when either fails.
pub fn embedded_build(test: &str, ctx: RxCtxPtr, walk: u32, unit: &Unit) -> Result<(), String> {
    let unit = writer_c::c::write(ctx, walk, unit).map_err(|why| why.reason)?;
    let dir = std::env::temp_dir().join(format!("aether_embedded_{test}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("k.h"), &unit.header).unwrap();
    std::fs::write(dir.join("k.c"), &unit.source).unwrap();
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    let mut failed = None;
    for std in ["-std=c99", "-std=c11"] {
        let built = std::process::Command::new(&cc)
            .arg(std)
            .args(CARD)
            .arg("-c")
            .arg(dir.join("k.c"))
            .arg("-o")
            .arg(dir.join("k.o"))
            .output()
            .unwrap();
        if !built.status.success() && failed.is_none() {
            failed = Some(format!("{std}: {}", String::from_utf8_lossy(&built.stderr)));
        }
    }
    std::fs::remove_dir_all(&dir).unwrap();
    failed.map_or(Ok(()), Err)
}
