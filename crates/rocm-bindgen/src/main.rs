//! Regenerates `crates/rocm-sys/src/bindings/*.rs` from an installed ROCm.
//!
//! ```text
//! cargo run -p rocm-bindgen              # every library
//! cargo run -p rocm-bindgen -- miopen    # only the named ones
//! ```
//!
//! Set `ROCM_PATH` if ROCm is not in `/opt/rocm`.

use bindgen::callbacks::{DeriveTrait, ImplementsTrait, ParseCallbacks};
use std::{env, path::Path, path::PathBuf, process::ExitCode};

struct Lib {
    /// Output module name in rocm-sys.
    name: &'static str,
    /// Headers to include, in order.
    headers: &'static [&'static str],
    /// Header directories (or files) under `include/` whose items we emit.
    own: &'static [&'static str],
    /// Modules of rocm-sys that supply shared types. Their headers are blocked
    /// here, so e.g. `hipStream_t` is one type across the whole crate.
    uses: &'static [&'static str],
    /// Some "C" headers only parse as C++.
    cpp: bool,
}

const LIBS: &[Lib] = &[
    Lib {
        name: "hip",
        headers: &[
            "hip/hip_runtime_api.h",
            "hip/hip_complex.h",
            "hip/library_types.h",
            "hip/hip_bfloat16.h",
        ],
        own: &["hip/"],
        uses: &[],
        cpp: false,
    },
    Lib {
        name: "hiprtc",
        headers: &["hip/hiprtc.h"],
        own: &["hip/hiprtc.h"],
        uses: &["hip"],
        cpp: false,
    },
    Lib {
        name: "hipblas",
        headers: &["hipblas/hipblas.h"],
        own: &["hipblas/", "hipblas-common/"],
        uses: &["hip"],
        cpp: false,
    },
    Lib {
        name: "hipblaslt",
        headers: &["hipblaslt/hipblaslt.h"],
        own: &["hipblaslt/"],
        uses: &["hip", "hipblas"],
        cpp: true,
    },
    Lib {
        name: "hipfft",
        headers: &["hipfft/hipfft.h", "hipfft/hipfftXt.h"],
        own: &["hipfft/"],
        uses: &["hip"],
        cpp: true,
    },
    Lib {
        name: "hiprand",
        headers: &["hiprand/hiprand.h"],
        own: &["hiprand/"],
        uses: &["hip"],
        cpp: true,
    },
    Lib {
        name: "hipsolver",
        headers: &["hipsolver/hipsolver.h"],
        own: &["hipsolver/"],
        uses: &["hip"],
        cpp: false,
    },
    Lib {
        name: "hipsparse",
        headers: &["hipsparse/hipsparse.h"],
        own: &["hipsparse/"],
        uses: &["hip"],
        cpp: false,
    },
    Lib {
        name: "hipsparselt",
        headers: &["hipsparselt/hipsparselt.h"],
        own: &["hipsparselt/"],
        uses: &["hip", "hipsparse"],
        cpp: true,
    },
    Lib {
        name: "hiptensor",
        headers: &["hiptensor/hiptensor.hpp"],
        own: &["hiptensor/"],
        uses: &["hip"],
        cpp: true,
    },
    Lib {
        name: "miopen",
        headers: &["miopen/miopen.h"],
        own: &["miopen/"],
        uses: &["hip"],
        cpp: true,
    },
    Lib {
        name: "rccl",
        headers: &["rccl/rccl.h"],
        own: &["rccl/"],
        uses: &["hip"],
        cpp: false,
    },
    Lib {
        name: "rocblas",
        headers: &["rocblas/rocblas.h"],
        own: &["rocblas/"],
        uses: &["hip"],
        cpp: false,
    },
    Lib {
        name: "rocsolver",
        headers: &["rocsolver/rocsolver.h"],
        own: &["rocsolver/"],
        uses: &["hip", "rocblas"],
        cpp: false,
    },
    Lib {
        name: "rocsparse",
        headers: &["rocsparse/rocsparse.h"],
        own: &["rocsparse/"],
        uses: &["hip"],
        cpp: false,
    },
    Lib {
        name: "comgr",
        headers: &["amd_comgr/amd_comgr.h"],
        own: &["amd_comgr/"],
        uses: &[],
        cpp: false,
    },
    Lib {
        name: "roctx",
        headers: &["rocprofiler-sdk-roctx/roctx.h"],
        own: &["rocprofiler-sdk-roctx/"],
        uses: &[],
        cpp: false,
    },
    Lib {
        name: "amdsmi",
        headers: &["amd_smi/amdsmi.h"],
        own: &["amd_smi/"],
        uses: &[],
        cpp: false,
    },
];

/// Types from blocked headers live in sibling modules and are plain C data.
#[derive(Debug)]
struct SharedTypes;

impl ParseCallbacks for SharedTypes {
    fn blocklisted_type_implements_trait(
        &self,
        _: &str,
        t: DeriveTrait,
    ) -> Option<ImplementsTrait> {
        Some(match t {
            DeriveTrait::Copy | DeriveTrait::Debug => ImplementsTrait::Yes,
            _ => ImplementsTrait::No,
        })
    }
}

fn generate(lib: &Lib, rocm: &Path, out: &Path) -> Result<(), String> {
    let inc = rocm.join("include");
    // Match on "/include/<own>" so symlinked roots (/opt/rocm-7.1.0) work too.
    let pattern = |p: &str| {
        let p = p.replace('.', r"\.");
        if p.ends_with('/') {
            format!(".*/include/{p}.*")
        } else {
            format!(".*/include/{p}")
        }
    };

    let includes: String = lib
        .headers
        .iter()
        .map(|h| format!("#include <{h}>\n"))
        .collect();
    let mut b = bindgen::Builder::default()
        .header_contents(if lib.cpp { "wrapper.hpp" } else { "wrapper.h" }, &includes)
        .clang_arg(format!("-I{}", inc.display()))
        .clang_arg("-D__HIP_PLATFORM_AMD__")
        .rust_target(bindgen::RustTarget::stable(85, 0).expect("valid Rust version"))
        .rust_edition(bindgen::RustEdition::Edition2024)
        // Newtypes, not Rust enums: a newer library may return values we do not know.
        .default_enum_style(bindgen::EnumVariation::NewType {
            is_bitfield: false,
            is_global: false,
        })
        .derive_default(true)
        .derive_eq(false)
        .layout_tests(true)
        .generate_comments(false)
        .parse_callbacks(Box::new(SharedTypes))
        .raw_line("#[allow(unused_imports)]\nuse core::ffi::*;");
    b = if lib.cpp {
        b.clang_args(["-x", "c++", "-std=c++17", "-Wno-c++11-narrowing"])
            .opaque_type("std::.*")
    } else {
        b.clang_args(["-x", "c", "-std=c11"])
    };
    if lib.cpp {
        // Only extern/free functions are usable; class methods are not.
        b = b.with_codegen_config(
            bindgen::CodegenConfig::FUNCTIONS
                | bindgen::CodegenConfig::TYPES
                | bindgen::CodegenConfig::VARS,
        );
    }
    for p in lib.own {
        b = b.allowlist_file(pattern(p));
    }
    for used in lib.uses {
        let dep = LIBS
            .iter()
            .find(|l| l.name == *used)
            .expect("unknown `uses` entry");
        for p in dep.own {
            // hiprtc.h itself lives in hip/, so only block what it shares with hip.
            let p = if lib.name == "hiprtc" {
                "hip/linker_types.h"
            } else {
                *p
            };
            b = b.blocklist_file(pattern(p));
        }
        b = b.raw_line(format!(
            "#[allow(unused_imports)]\npub use super::{used}::*;"
        ));
    }

    if lib.uses.contains(&"hip") {
        // Some headers forward-declare this themselves.
        b = b.blocklist_type("i?hip(Stream|Event)_t");
    }

    if lib.name == "rocblas" {
        // Lists the kernels that can compute a product.
        b = b.clang_arg("-DROCBLAS_BETA_FEATURES_API");
    }
    if lib.name == "miopen" {
        // Group/layer norm, fused Adam, RoPE, ... are exported but hidden by default.
        b = b.clang_arg("-DMIOPEN_BETA_API");
    }
    if lib.name == "hip" {
        // Declared in the header, but libamdhip64 does not export it.
        b = b.blocklist_function("hipExternalMemoryGetMappedMipmappedArray");
        // The headers rename these with macros, which bindgen cannot follow.
        b = b.raw_line(
            "pub use self::{hipChooseDeviceR0600 as hipChooseDevice, hipDeviceProp_tR0600 as hipDeviceProp_t, hipGetDevicePropertiesR0600 as hipGetDeviceProperties};",
        );
    }
    if lib.name == "rccl" {
        // Declared for profilers, but librccl does not export them.
        b = b.blocklist_function("p(nccl|mscclpp|msccl).*");
    }
    if lib.name == "hiprand" {
        // `half` is hip's C++ `__half` class: 2 bytes, trivially copyable, and
        // passed in an integer register because of its `unsigned short` member.
        b = b.blocklist_type("half").raw_line(
            "/// IEEE binary16, stored as raw bits.\n#[repr(C)]\n#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]\npub struct half {\n    pub bits: u16,\n}",
        );
    }

    let bindings = b.generate().map_err(|e| e.to_string())?;
    bindings
        .write_to_file(out.join(format!("{}.rs", lib.name)))
        .map_err(|e| e.to_string())
}

fn main() -> ExitCode {
    let rocm = PathBuf::from(env::var_os("ROCM_PATH").unwrap_or_else(|| "/opt/rocm".into()));
    // ROCm headers rely on extensions of ROCm's own clang; use it unless overridden.
    // SAFETY: single-threaded, before libclang is loaded.
    unsafe {
        if env::var_os("LIBCLANG_PATH").is_none() {
            env::set_var("LIBCLANG_PATH", rocm.join("llvm/lib"));
        }
        if env::var_os("CLANG_PATH").is_none() {
            env::set_var("CLANG_PATH", rocm.join("llvm/bin/clang"));
        }
    }
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../rocm-sys/src/bindings");

    let wanted: Vec<String> = env::args().skip(1).collect();
    if let Some(bad) = wanted.iter().find(|w| !LIBS.iter().any(|l| l.name == **w)) {
        eprintln!("unknown library `{bad}`");
        return ExitCode::FAILURE;
    }
    let mut ok = true;
    for lib in LIBS
        .iter()
        .filter(|l| wanted.is_empty() || wanted.iter().any(|w| w == l.name))
    {
        match generate(lib, &rocm, &out) {
            Ok(()) => println!("ok    {}", lib.name),
            Err(e) => {
                ok = false;
                eprintln!("FAIL  {}: {e}", lib.name);
            }
        }
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
