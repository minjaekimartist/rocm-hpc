//! Compiled kernels on disk, see [`Module::compile_cached`](crate::Module::compile_cached).

use crate::{
    Device,
    error::{Result, check},
    sys::hip,
};
use std::{
    env, fs, io,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
};

/// Where this library keeps the kernels that it compiles for itself: `hpc` in the
/// user's cache directory, usually `~/.cache/hpc`.
///
/// The environment variable `HPC_CACHE_DIR` sets another directory. If it is empty,
/// nothing is cached and this returns `None`.
pub fn cache_dir() -> Option<PathBuf> {
    if let Some(dir) = env::var_os("HPC_CACHE_DIR") {
        return (!dir.is_empty()).then(|| dir.into());
    }
    let absolute = |name| {
        let path = PathBuf::from(env::var_os(name)?);
        path.is_absolute().then_some(path)
    };
    let base = absolute("XDG_CACHE_HOME").or_else(|| Some(absolute("HOME")?.join(".cache")))?;
    Some(base.join("hpc"))
}

/// The first bytes of each file. Has the version of the format.
const MAGIC: &[u8] = b"hpc kernel 1\n";

/// The file for one program.
///
/// It holds the magic bytes, the length of the key, the key, the code, and a checksum
/// of all that.
pub(crate) struct Entry {
    path: PathBuf,
    /// Everything that the code depends on. Compared in full, so that two programs
    /// whose file names happen to be the same are not mixed up.
    key: Vec<u8>,
}

impl Entry {
    pub fn new(dir: &Path, device: Device, source: &str, options: &[&str]) -> Result<Self> {
        let mut version = 0;
        // SAFETY: a valid destination.
        check("hipRuntimeGetVersion", unsafe {
            hip::hipRuntimeGetVersion(&mut version)
        })?;
        let mut key = Vec::new();
        let mut add = |part: &[u8]| {
            key.extend((part.len() as u64).to_le_bytes());
            key.extend(part);
        };
        add(&version.to_le_bytes());
        add(device.info()?.arch.as_bytes());
        // hipRTC adds these to the options.
        for name in [
            "HIPRTC_COMPILE_OPTIONS_APPEND",
            "HIPRTC_LINK_OPTIONS_APPEND",
        ] {
            add(env::var_os(name).unwrap_or_default().as_encoded_bytes());
        }
        add(source.as_bytes());
        for option in options {
            add(option.as_bytes());
        }
        let path = dir.join(format!("{:016x}.kernel", hash(&key)));
        Ok(Entry { path, key })
    }

    /// The code, if there is a complete file for exactly this program.
    pub fn read(&self) -> Option<Vec<u8>> {
        let mut file = fs::read(&self.path).ok()?;
        let sum = file.split_off(file.len().checked_sub(8)?);
        if hash(&file).to_le_bytes() != *sum {
            return None;
        }
        let rest = file.strip_prefix(MAGIC)?;
        let rest = rest.strip_prefix(&(self.key.len() as u64).to_le_bytes())?;
        let code = rest.strip_prefix(self.key.as_slice())?;
        Some(code.to_vec())
    }

    pub fn write(&self, code: &[u8]) -> io::Result<()> {
        let mut file = MAGIC.to_vec();
        file.extend((self.key.len() as u64).to_le_bytes());
        file.extend(&self.key);
        file.extend(code);
        file.extend(hash(&file).to_le_bytes());

        if let Some(dir) = self.path.parent() {
            // Private, because we run what is in there.
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)?;
        }
        // Under another name first, so that nobody reads half of it.
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let count = COUNT.fetch_add(1, Ordering::Relaxed);
        let partial = format!("{}.{count}.partial", process::id());
        let partial = self.path.with_extension(partial);
        fs::write(&partial, file)
            .and_then(|()| fs::rename(&partial, &self.path))
            .inspect_err(|_| {
                let _ = fs::remove_file(&partial);
            })
    }
}

/// 64-bit FNV-1a. Finds accidental damage, not manipulation.
fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}
