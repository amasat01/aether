//! Writes the author-form text of the kernels in dump files, for the round trip script: each
//! argument is a dump file, written as `<name>` and its text to the output folder.
//!
//! Usage: `author_text <out-folder> <kernel-name> <dump-file> [<correction>=<plane> ...]`: each pair after the dump file
//! declares the correction plane of a compensated accumulate. A refusal is printed as `refused: <reason>` and the exit code
//! is 3.
use aether_writers::author::kernel_text;
use aether_writers::door::RxCtx;
use std::ffi::c_char;

extern "C" {
    fn rx_ctx_new() -> *mut RxCtx;
    fn rx_ctx_free(ctx: *mut RxCtx);
    fn rw_declare_kinds(ctx: *mut RxCtx) -> i32;
    fn rx_load(
        ctx: *mut RxCtx,
        text: *const c_char,
        n: usize,
        roots: *mut u32,
        cap: usize,
        nroots: *mut usize,
    ) -> i32;
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let [_, out, name, file, pairs @ ..] = args.as_slice() else {
        eprintln!(
            "usage: author_text <out-folder> <kernel-name> <dump-file> [<correction>=<plane> ...]"
        );
        std::process::exit(2);
    };
    let companions: Vec<(String, String)> = pairs
        .iter()
        .filter_map(|pair| pair.split_once('='))
        .map(|(correction, plane)| (correction.to_string(), plane.to_string()))
        .collect();
    let dump = std::fs::read_to_string(file).expect("the dump file is readable");
    // SAFETY: the context is made here, used only through the calls below and freed at the end.
    let ctx = unsafe { rx_ctx_new() };
    // SAFETY: the context is live; the wing kinds (a sum in lane order is one) are declared before the load.
    assert_eq!(
        unsafe { rw_declare_kinds(ctx) },
        0,
        "the wing kinds are declared"
    );
    let mut roots = vec![0u32; 64];
    let mut count = 0usize;
    // SAFETY: the text and the root buffer are valid for the lengths given.
    let status = unsafe {
        rx_load(
            ctx,
            dump.as_ptr().cast(),
            dump.len(),
            roots.as_mut_ptr(),
            64,
            &mut count,
        )
    };
    assert_eq!(status, 0, "{}", aether_writers::door::last_error(ctx));
    let result = kernel_text(ctx, &roots[..count], name, &companions);
    // SAFETY: the context is live and nothing reads it afterwards.
    unsafe { rx_ctx_free(ctx) };
    match result {
        Ok(text) => {
            std::fs::write(format!("{out}/{name}.h"), text).expect("the output is writable")
        }
        Err(why) => {
            println!("refused: {why}");
            std::process::exit(3);
        }
    }
}
