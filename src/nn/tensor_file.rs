//! Reading published weights.

use super::*;
use safetensors::{
    Dtype,
    tensor::{Metadata, TensorInfo},
};
use std::{
    fmt::Display,
    fs::File,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

/// A [safetensors](https://github.com/huggingface/safetensors) file that is read one
/// tensor at a time.
///
/// Good for large models: unlike with [`Checkpoint`], only the tensors you ask for
/// take memory, and in the type you need.
///
/// ```no_run
/// # use hpc::{*, nn::*};
/// # fn f(s: &Stream) -> Result<()> {
/// let file = TensorFile::open("model.safetensors")?;
/// println!("{:?}", file.shape("lm_head.weight")?);
/// let head: Vec<bf16> = file.read("lm_head.weight")?;
/// let head = Buffer::from_slice(s, &head)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct TensorFile {
    path: PathBuf,
    file: File,
    header: Metadata,
    /// Where the tensors start.
    start: u64,
}

impl TensorFile {
    /// Reads only the list of tensors. Do not change the file while it is open.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let error = |e: &dyn Display| Error::Checkpoint(format!("{}: {e}", path.display()));
        let file = File::open(path).map_err(|e| error(&e))?;
        let total = file.metadata().map_err(|e| error(&e))?.len();
        let mut len = [0; 8];
        file.read_exact_at(&mut len, 0).map_err(|e| error(&e))?;
        let len = u64::from_le_bytes(len);
        // Checked before making room for it.
        if len > total.saturating_sub(8) {
            return Err(error(&"not a complete safetensors file"));
        }
        let mut json = vec![0; len as usize];
        file.read_exact_at(&mut json, 8).map_err(|e| error(&e))?;
        // Also checks that the tensors follow each other and have the right sizes.
        let header: Metadata = serde_json::from_slice(&json).map_err(|e| error(&e))?;
        let start = 8 + len;
        if header.data_len() as u64 != total - start {
            return Err(error(&"not a complete safetensors file"));
        }
        Ok(TensorFile {
            path: path.into(),
            file,
            header,
            start,
        })
    }

    /// The names of all tensors, in the order of the file.
    pub fn names(&self) -> Vec<String> {
        self.header.offset_keys()
    }

    /// The shape of a tensor, in row-major order.
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        Ok(&self.info(name)?.shape)
    }

    /// Reads a tensor of `f32`, `f16` or `bf16` values. Rounds them if `T` is
    /// another type.
    pub fn read<T: Element>(&self, name: &str) -> Result<Vec<T>> {
        let info = self.info(name)?;
        match info.dtype {
            Dtype::F32 => self.read_as::<f32, T>(info),
            Dtype::F16 => self.read_as::<f16, T>(info),
            Dtype::BF16 => self.read_as::<bf16, T>(info),
            ty => Err(self.error(&format!("`{name}` has unexpected type {ty:?}"))),
        }
    }

    fn read_as<S: Element, T: Element>(&self, info: &TensorInfo) -> Result<Vec<T>> {
        let (from, to) = info.data_offsets;
        let count = (to - from) / size_of::<S>();
        let from = self.start + from as u64;
        let fill = |bytes: &mut [u8], at| {
            let read = self.file.read_exact_at(bytes, at);
            read.map_err(|e| self.error(&e))
        };
        let mut values = vec![T::zeroed(); count];
        if S::TYPE == T::TYPE {
            fill(bytemuck::cast_slice_mut(&mut values), from)?;
            return Ok(values);
        }
        // In pieces, to not have all of it twice.
        let mut piece = vec![S::zeroed(); count.min(1 << 16)];
        let mut wide = vec![0.0; piece.len()];
        for (i, values) in values.chunks_mut(1 << 16).enumerate() {
            let piece = &mut piece[..values.len()];
            let at = from + ((i << 16) * size_of::<S>()) as u64;
            fill(bytemuck::cast_slice_mut(piece), at)?;
            let wide = &mut wide[..values.len()];
            S::widen(piece, wide);
            T::round(wide, values);
        }
        Ok(values)
    }

    pub(super) fn info(&self, name: &str) -> Result<&TensorInfo> {
        let info = self.header.info(name);
        info.ok_or_else(|| self.error(&format!("there is no `{name}`")))
    }

    pub(super) fn settings(&self) -> HashMap<String, String> {
        self.header.metadata().clone().unwrap_or_default()
    }

    /// The bytes of a tensor with a single `i32`.
    pub(super) fn read_i32(&self, info: &TensorInfo) -> Result<i32> {
        let mut bytes = [0; 4];
        let at = self.start + info.data_offsets.0 as u64;
        let read = self.file.read_exact_at(&mut bytes, at);
        read.map_err(|e| self.error(&e))?;
        Ok(i32::from_le_bytes(bytes))
    }

    pub(super) fn error(&self, e: &dyn Display) -> Error {
        Error::Checkpoint(format!("{}: {e}", self.path.display()))
    }
}
