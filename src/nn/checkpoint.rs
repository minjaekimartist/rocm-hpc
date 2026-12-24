//! Saving and resuming training.

use super::{train::State, *};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::{
    collections::BTreeMap,
    fmt::Display,
    fs::{self, File},
    path::Path,
    str::FromStr,
};

/// Everything needed to continue training later, in host memory.
///
/// Files use the [safetensors](https://github.com/huggingface/safetensors) format,
/// which most machine learning tools can read. Values are always in full
/// precision, so a [`Param`] of one type can be loaded into one of another.
///
/// Published models in this format work as well. See
/// [`values`](Self::values) and [`shape`](Self::shape).
///
/// ```no_run
/// # use hpc::{*, nn::*};
/// # fn f(s: &Stream, w: &mut Param<bf16>, step: usize) -> Result<()> {
/// let mut c = Checkpoint::new();
/// c.save_param(s, "w", w)?;
/// c.set("step", step);
/// c.write("model.safetensors")?;
///
/// let c = Checkpoint::read("model.safetensors")?;
/// c.load_param(s, "w", w)?;
/// let step: usize = c.get("step")?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Checkpoint {
    values: BTreeMap<String, Vec<f32>>,
    /// For the names that have one other than the number of values.
    shapes: BTreeMap<String, Vec<usize>>,
    /// How many steps Adam has done, by the name of the parameter.
    steps: BTreeMap<String, i32>,
    settings: HashMap<String, String>,
}

// What follows the name of a parameter in the names of its optimizer state.
const VELOCITY: &str = "/sgd.velocity";
const MEAN: &str = "/adam.mean";
const SQUARE: &str = "/adam.square";
const STEPS: &str = "/adam.steps";

impl Checkpoint {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a parameter and the state of its optimizer. Blocks until they are
    /// copied from the GPU.
    pub fn save_param<T: Element>(
        &mut self,
        stream: &Stream,
        name: &str,
        param: &Param<T>,
    ) -> Result<()> {
        self.insert(name, param.read(stream)?)?;
        match &param.state {
            State::None => {}
            State::Sgd { velocity } => {
                self.insert(&format!("{name}{VELOCITY}"), stream.read(velocity)?)?;
            }
            State::Adam {
                mean,
                square,
                steps,
            } => {
                self.insert(&format!("{name}{MEAN}"), stream.read(mean)?)?;
                self.insert(&format!("{name}{SQUARE}"), stream.read(square)?)?;
                self.steps.insert(name.into(), *steps);
            }
        }
        Ok(())
    }

    /// Replaces the values of `param` and the state of its optimizer. The number
    /// of values has to be the same. After an error, `param` is unchanged.
    pub fn load_param<T: Element>(
        &self,
        stream: &Stream,
        name: &str,
        param: &mut Param<T>,
    ) -> Result<()> {
        let len = param.value().len();
        let values = |suffix: &str| {
            let name = format!("{name}{suffix}");
            let values = self.values(&name)?;
            if values.len() != len {
                return fail(format!(
                    "checkpoint: `{name}` has {} values, expected {len}",
                    values.len()
                ));
            }
            Ok(values)
        };
        let state = |suffix| Buffer::from_slice(stream, values(suffix)?);
        let mut new = Param::new(stream, values("")?)?;
        if let Some(&steps) = self.steps.get(name) {
            new.state = State::Adam {
                mean: state(MEAN)?,
                square: state(SQUARE)?,
                steps,
            };
        } else if self.values.contains_key(&format!("{name}{VELOCITY}")) {
            new.state = State::Sgd {
                velocity: state(VELOCITY)?,
            };
        }
        *param = new;
        Ok(())
    }

    /// Adds other values, such as the running statistics of batch norm. Names can
    /// be used once.
    pub fn insert(&mut self, name: &str, values: Vec<f32>) -> Result<()> {
        // The file format uses this name itself.
        if name == "__metadata__" || self.values.contains_key(name) {
            return fail(format!("checkpoint: the name `{name}` is taken"));
        }
        self.values.insert(name.into(), values);
        Ok(())
    }

    /// The values that were added under this name.
    pub fn values(&self, name: &str) -> Result<&[f32]> {
        match self.values.get(name) {
            Some(values) => Ok(values),
            None => fail(format!("checkpoint: there is no `{name}`")),
        }
    }

    /// The shape in the file, in row-major order. Values that did not come from a
    /// file of another tool have one dimension.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        let values = self.values(name)?;
        let shape = self.shapes.get(name).cloned();
        Ok(shape.unwrap_or_else(|| vec![values.len()]))
    }

    /// Stores a setting as text, such as the number of steps so far. Replaces the
    /// previous one.
    pub fn set(&mut self, key: &str, value: impl Display) {
        self.settings.insert(key.into(), value.to_string());
    }

    /// Reads a setting back.
    pub fn get<V: FromStr>(&self, key: &str) -> Result<V> {
        let Some(text) = self.settings.get(key) else {
            return fail(format!("checkpoint: there is no setting `{key}`"));
        };
        text.parse()
            .or_else(|_| fail(format!("checkpoint: cannot parse setting `{key}`: {text}")))
    }

    /// Writes a file. If this fails or is interrupted, a previous file at `path`
    /// is still intact.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let error = |e: &dyn Display| Error::Checkpoint(format!("{}: {e}", path.display()));
        let mut tensors = Vec::new();
        for (name, v) in &self.values {
            let view = TensorView::new(Dtype::F32, self.shape(name)?, bytemuck::cast_slice(v));
            tensors.push((name.clone(), view.map_err(|e| error(&e))?));
        }
        for (name, steps) in &self.steps {
            let view = TensorView::new(Dtype::I32, vec![1], bytemuck::bytes_of(steps));
            tensors.push((format!("{name}{STEPS}"), view.map_err(|e| error(&e))?));
        }
        let mut partial = path.as_os_str().to_owned();
        partial.push(".partial");
        let partial = Path::new(&partial);
        safetensors::serialize_to_file(tensors, Some(self.settings.clone()), partial)
            .map_err(|e| error(&e))
            // On disk before it replaces the old one.
            .and_then(|()| {
                File::open(partial)
                    .and_then(|f| f.sync_all())
                    .and_then(|()| fs::rename(partial, path))
                    .map_err(|e| error(&e))
            })
            .inspect_err(|_| {
                let _ = fs::remove_file(partial);
            })
    }

    /// Reads a file that [`write`](Self::write) or another tool made. Values can be
    /// `f32`, `f16` or `bf16`.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let error = |e: &dyn Display| Error::Checkpoint(format!("{}: {e}", path.display()));
        let bytes = fs::read(path).map_err(|e| error(&e))?;
        let (_, header) = SafeTensors::read_metadata(&bytes).map_err(|e| error(&e))?;
        let file = SafeTensors::deserialize(&bytes).map_err(|e| error(&e))?;
        let mut checkpoint = Checkpoint {
            settings: header.metadata().clone().unwrap_or_default(),
            ..Default::default()
        };
        for (name, tensor) in file.iter() {
            // The data may not be aligned.
            let data = tensor.data();
            let values = match (tensor.dtype(), name.strip_suffix(STEPS)) {
                (Dtype::F32, _) => bytemuck::pod_collect_to_vec(data),
                (Dtype::F16, _) => widen::<f16>(data),
                (Dtype::BF16, _) => widen::<bf16>(data),
                (Dtype::I32, Some(param)) if data.len() == 4 => {
                    let steps = bytemuck::pod_read_unaligned(data);
                    // Adam divides by zero if there were none.
                    if steps < 1 {
                        return Err(error(&format!("`{name}` is {steps}")));
                    }
                    checkpoint.steps.insert(param.into(), steps);
                    continue;
                }
                (ty, _) => return Err(error(&format!("`{name}` has unexpected type {ty:?}"))),
            };
            if tensor.shape() != [values.len()] {
                let shape = tensor.shape().to_vec();
                checkpoint.shapes.insert(name.into(), shape);
            }
            checkpoint.values.insert(name.into(), values);
        }
        Ok(checkpoint)
    }
}

fn widen<T: Element>(data: &[u8]) -> Vec<f32> {
    let values: Vec<T> = bytemuck::pod_collect_to_vec(data);
    values.into_iter().map(T::to_f32).collect()
}

fn fail<R>(reason: String) -> Result<R> {
    Err(Error::Checkpoint(reason))
}
