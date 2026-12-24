use std::{env, fs, path::PathBuf};

/// ROCm release the checked-in bindings were generated from.
const BINDINGS_ROCM: &str = "7.1";

const LIBS: &[(&str, &str)] = &[
    ("HIP", "amdhip64"),
    ("HIPRTC", "hiprtc"),
    ("HIPBLAS", "hipblas"),
    ("HIPBLASLT", "hipblaslt"),
    ("HIPFFT", "hipfft"),
    ("HIPRAND", "hiprand"),
    ("HIPSOLVER", "hipsolver"),
    ("HIPSPARSE", "hipsparse"),
    ("HIPSPARSELT", "hipsparselt"),
    ("HIPTENSOR", "hiptensor"),
    ("MIOPEN", "MIOpen"),
    ("RCCL", "rccl"),
    ("ROCBLAS", "rocblas"),
    ("ROCSOLVER", "rocsolver"),
    ("ROCSPARSE", "rocsparse"),
    ("COMGR", "amd_comgr"),
    ("ROCTX", "rocprofiler-sdk-roctx"),
    ("AMDSMI", "amd_smi"),
];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=ROCM_PATH");
    // docs.rs has no ROCm, and rustdoc does not link.
    if env::var_os("DOCS_RS").is_some() {
        return;
    }

    let rocm = PathBuf::from(env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()));
    let lib = rocm.join("lib");
    if !lib.is_dir() {
        println!(
            "cargo::error=ROCm not found at {}; set ROCM_PATH",
            rocm.display()
        );
        return;
    }
    let version_file = rocm.join(".info/version");
    println!("cargo::rerun-if-changed={}", version_file.display());
    if let Ok(v) = fs::read_to_string(&version_file) {
        let v = v.trim();
        if !v.starts_with(&format!("{BINDINGS_ROCM}.")) {
            println!(
                "cargo::warning=bindings are for ROCm {BINDINGS_ROCM}, found {v}; \
                 struct layouts may differ, consider `cargo run -p rocm-bindgen`"
            );
        }
    }

    let on = |f: &str| env::var_os(format!("CARGO_FEATURE_{f}")).is_some();
    if on("RCCL") && on("AMDSMI") {
        println!(
            "cargo::warning=`rccl` and `amdsmi` in one process can abort at exit: \
             librocm_smi64 and libamd_smi define the same C++ globals"
        );
    }

    println!("cargo::rustc-link-search=native={}", lib.display());
    println!("cargo::metadata=root={}", rocm.display());
    for (feature, name) in LIBS {
        if on(feature) {
            println!("cargo::rustc-link-lib=dylib={name}");
        }
    }
}
