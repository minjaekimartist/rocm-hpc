//! Checks that need no GPU, for types of GPU that nobody has run this on.
//!
//! They use the compilers of ROCm and GCC, and are skipped without them.

use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
    thread,
};

/// From the MI100 to the MI350 series, and from Radeon RX 6000 to 9000. Those from `gfx1030` on
/// run 32 threads in lockstep, and the others 64.
const GPUS: [&str; 11] = [
    "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1036", "gfx1100", "gfx1102", "gfx1151",
    "gfx1200", "gfx1201",
];

/// The variants that the library compiles: a file in `src` and its options.
fn variants() -> Vec<(&'static str, Vec<&'static str>)> {
    let mut all = Vec::new();
    for real in ["-DREAL=float", "-DREAL=double"] {
        for complex in [None, Some("-DCOMPLEX")] {
            let with = |options: &[&'static str]| {
                let options = options.iter().copied();
                options.chain([real]).chain(complex).collect()
            };
            all.push(("sparse.hip", with(&[])));
            all.push(("solver/lu.hip", with(&["-DWIDTH=32", "-DROWS=64"])));
            all.push(("solver/general.hip", with(&["-DWIDTH=32", "-DBLOCK=64"])));
        }
    }
    for options in [
        ["-DTYPE=0", "-DPER=1"],
        ["-DTYPE=1", "-DPER=2"],
        ["-DTYPE=2", "-DPER=2"],
    ] {
        let atomics = ["-munsafe-fp-atomics"];
        all.push(("nn.hip", options.into_iter().chain(atomics).collect()));
    }
    all
}

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// The output, if it fails.
fn run(command: &mut Command) -> Result<(), String> {
    let output = command.output().unwrap();
    if output.status.success() {
        return Ok(());
    }
    let text = [output.stdout, output.stderr].concat();
    let text: String = String::from_utf8_lossy(&text).chars().take(4000).collect();
    Err(format!("{command:?}: {text}"))
}

#[test]
fn kernels_compile_for_other_gpus() {
    let rocm = env::var_os("ROCM_PATH").map_or("/opt/rocm".into(), PathBuf::from);
    let compiler = rocm.join("llvm/bin/clang++");
    if !compiler.exists() {
        eprintln!("skipped: no {}", compiler.display());
        return;
    }
    let variants = variants();
    let compile = |gpu: &str| {
        for (file, options) in &variants {
            let mut command = Command::new(&compiler);
            command
                .args(["-x", "hip", "--offload-device-only", "-std=c++17", "-O3"])
                .args(["-include", "hip/hip_runtime.h", "-Wall", "-Werror"])
                .args(["-Wno-unused-function", "-o", "/dev/null", "-c"])
                .arg(format!("--rocm-path={}", rocm.display()))
                .arg(format!("--offload-arch={gpu}"))
                .args(options)
                .arg(root().join("src").join(file));
            run(&mut command).unwrap();
        }
    };
    thread::scope(|s| {
        for gpu in GPUS {
            s.spawn(move || compile(gpu));
        }
    });
}

/// A GPU that runs many threads in lockstep hides missing synchronization between them. Here,
/// each is a thread of the CPU, and ThreadSanitizer watches them.
#[test]
fn kernels_synchronize_their_threads() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let compile = |program: &Path, source: &Path, options: &[&str]| {
        let mut command = Command::new("g++");
        command
            .args(["-std=c++20", "-O1", "-g", "-fsanitize=thread", "-pthread"])
            .args(["-w", "-o"])
            .arg(program)
            .arg(format!("-I{}", root().join("src").display()))
            .arg(format!("-I{}", root().join("src/solver").display()))
            .args(options)
            .arg(source);
        command
    };
    // ThreadSanitizer does not work with every random layout of the memory.
    let start = |program: &Path| {
        let mut command = Command::new("setarch");
        command.arg("-R").arg(program);
        command
    };
    let (empty, program) = (dir.join("empty.cpp"), dir.join("empty"));
    std::fs::write(&empty, "int main() {}").unwrap();
    let works = compile(&program, &empty, &[])
        .output()
        .is_ok_and(|o| o.status.success());
    if !works || !start(&program).output().is_ok_and(|o| o.status.success()) {
        eprintln!("skipped: no g++ with ThreadSanitizer, or no setarch");
        return;
    }
    let programs: [(&str, &[&str]); 7] = [
        ("lu", &["-DREAL=double"]),
        ("lu", &["-DREAL=float", "-DCOMPLEX"]),
        ("general", &["-DREAL=double"]),
        ("general", &["-DREAL=double", "-DCOMPLEX"]),
        ("sparse", &["-DREAL=double"]),
        ("sparse", &["-DREAL=float", "-DCOMPLEX"]),
        ("nn", &[]),
    ];
    thread::scope(|s| {
        for (i, (name, options)) in programs.into_iter().enumerate() {
            s.spawn(move || {
                let program = dir.join(format!("races-{name}-{i}"));
                let source = root().join(format!("tests/races/{name}.cpp"));
                run(&mut compile(&program, &source, options)).unwrap();
                run(&mut start(&program)).unwrap();
            });
        }
    });
}
