//! Sets the `raptor_ir_lib` condition when RAPTOR_IR_LIB names the IR core's static library: the host wing's tests that
//! build a written unit against the IR core's headers run only then. The writer core's build links the library.
fn main() {
    println!("cargo:rerun-if-env-changed=RAPTOR_IR_LIB");
    println!("cargo:rustc-check-cfg=cfg(raptor_ir_lib)");
    if std::env::var_os("RAPTOR_IR_LIB").is_some() {
        println!("cargo:rustc-cfg=raptor_ir_lib");
    }
}
