//! New values for products and transposes, without looking for the elements again.

use super::{Field, Sparse, invalid};
use crate::{
    Buffer, Device, Stream,
    error::{Error, Result, check_rocsparse},
    sys::rocsparse as rs,
};
use std::{
    ffi::c_void,
    ptr::{null, null_mut},
    sync::atomic::{AtomicU64, Ordering},
};

/// Says where the elements of a matrix are. These never change, so a number is enough.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Pattern(u64);

impl Pattern {
    /// Different from all others.
    pub(super) fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Pattern(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// What a matrix was made from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Origin {
    Elements,
    Product(Pattern, Pattern),
    Transposed { of: Pattern, conjugate: bool },
}

/// What rocSPARSE found out about a product, for computing only its values.
///
/// This does not go through hipSPARSE, which would keep two more copies of the result.
#[derive(Debug)]
pub(super) struct Update {
    device: Device,
    handle: rs::rocsparse_handle,
    /// The two factors, the result, and an empty one that rocSPARSE wants to add.
    matrices: [rs::rocsparse_spmat_descr; 4],
    work: Option<Buffer<u8>>,
}

impl Drop for Update {
    fn drop(&mut self) {
        let _ = self.device.with_current(|| {
            // SAFETY: created by rocSPARSE and destroyed once. The owner waits for the GPU before.
            unsafe {
                for matrix in self.matrices {
                    if !matrix.is_null() {
                        let code = rs::rocsparse_destroy_spmat_descr(matrix.cast_const());
                        check_rocsparse("rocsparse_destroy_spmat_descr", code)?;
                    }
                }
                if !self.handle.is_null() {
                    let code = rs::rocsparse_destroy_handle(self.handle);
                    check_rocsparse("rocsparse_destroy_handle", code)?;
                }
            }
            Ok::<_, Error>(())
        });
    }
}

impl Update {
    /// # Safety
    /// The arrays of the matrices must be valid for the stage, and stay until the GPU is done.
    unsafe fn run<T: Field>(
        &self,
        stage: rs::rocsparse_spgemm_stage,
        size: &mut usize,
    ) -> Result<()> {
        let plain = rs::rocsparse_operation::rocsparse_operation_none;
        let one = T::new(1.0);
        let [a, b, result, nothing] = self.matrices;
        let work = self.work.as_ref().map_or(null_mut(), |w| w.raw().cast());
        self.device.with_current(|| {
            // SAFETY: guaranteed by the caller. `one` is read before this returns.
            let code = unsafe {
                rs::rocsparse_spgemm(
                    self.handle,
                    plain,
                    plain,
                    (&raw const one).cast(),
                    a.cast_const(),
                    b.cast_const(),
                    null(),
                    nothing.cast_const(),
                    result,
                    data_type::<T>(),
                    rs::rocsparse_spgemm_alg::rocsparse_spgemm_alg_default,
                    stage,
                    size,
                    work,
                )
            };
            check_rocsparse("rocsparse_spgemm", code)
        })
    }
}

fn data_type<T: Field>() -> rs::rocsparse_datatype {
    type Type = rs::rocsparse_datatype;
    match (T::PARTS, size_of::<T>()) {
        (1, 4) => Type::rocsparse_datatype_f32_r,
        (1, _) => Type::rocsparse_datatype_f64_r,
        (_, 8) => Type::rocsparse_datatype_f32_c,
        _ => Type::rocsparse_datatype_f64_c,
    }
}

/// The caller destroys the result.
fn describe<T: Field>(
    shape: [usize; 2],
    len: usize,
    offsets: *mut i32,
    columns: *mut i32,
    values: *mut T,
) -> Result<rs::rocsparse_spmat_descr> {
    let int = rs::rocsparse_indextype::rocsparse_indextype_i32;
    let mut matrix = null_mut();
    // SAFETY: a valid destination. This only stores the pointers.
    let code = unsafe {
        rs::rocsparse_create_csr_descr(
            &mut matrix,
            shape[0] as i64,
            shape[1] as i64,
            len as i64,
            offsets.cast(),
            columns.cast(),
            values.cast::<c_void>(),
            int,
            int,
            rs::rocsparse_index_base::rocsparse_index_base_zero,
            data_type::<T>(),
        )
    };
    check_rocsparse("rocsparse_create_csr_descr", code)?;
    Ok(matrix)
}

impl<T: Field> Sparse<'_, T> {
    /// Computes the values of `a * b` again, for a matrix from [`a.product(&b)`](Self::product).
    /// Use this after changing values of `a` or `b`. It is faster than a new product, and like
    /// after [`set_values`](Self::set_values), [`refresh`](Self::refresh) brings a preconditioner
    /// up to date.
    ///
    /// The first call prepares this, which takes about as long as a new product. If the matrices
    /// are all on one stream, later calls only queue most of the work.
    ///
    /// Returns [`Error::InvalidSystem`] if this matrix was not made from these two. Others are not
    /// accepted even if their elements are at the same places.
    ///
    /// ```no_run
    /// # use hpc::{*, sparse::*};
    /// # fn steps(a: &mut Sparse<'_, f64>, new: &[Buffer<f64>]) -> Result<()> {
    /// let mut t = a.transposed()?;
    /// let mut square = t.product(a)?;
    /// for values in new {
    ///     a.set_values_from(values)?;
    ///     t.set_transposed(a)?;
    ///     square.set_product(&t, a)?;
    ///     // ... solve with `square`
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn set_product(&mut self, a: &Sparse<'_, T>, b: &Sparse<'_, T>) -> Result<()> {
        if self.origin != Origin::Product(a.pattern, b.pattern) {
            return Err(invalid(
                "set_product: this matrix is not the product of these two".into(),
            ));
        }
        if self.is_empty() {
            return Ok(());
        }
        a.available_on(self.stream)?;
        b.available_on(self.stream)?;
        if self.update.is_none() {
            self.update = Some(self.prepare_update(a, b)?);
        }
        let update = self.update.as_ref().expect("made above");
        // SAFETY: all arrays are those from `prepare_update`: matrices never replace theirs, and
        // no other matrix has the same pattern.
        unsafe {
            let stage = rs::rocsparse_spgemm_stage::rocsparse_spgemm_stage_numeric;
            update.run::<T>(stage, &mut 0)?;
        }
        self.changed()?;
        self.release([a, b])
    }

    /// Copies the values of `a` again, for a matrix from [`a.transposed()`](Self::transposed) or
    /// [`a.conjugate_transposed()`](Self::conjugate_transposed), which conjugates them again. Use
    /// this after changing values of `a`.
    ///
    /// Returns [`Error::InvalidSystem`] if this matrix was not made from `a`.
    pub fn set_transposed(&mut self, a: &Sparse<'_, T>) -> Result<()> {
        let conjugate = match self.origin {
            Origin::Transposed { of, conjugate } if of == a.pattern => conjugate,
            _ => {
                return Err(invalid(
                    "set_transposed: this matrix is not the transpose of that one".into(),
                ));
            }
        };
        if self.is_empty() {
            return Ok(());
        }
        a.available_on(self.stream)?;
        self.fill_transposed(a, conjugate)?;
        self.changed()?;
        self.release([a])
    }

    /// Waits if one of these is on another stream, which could change its values too early.
    fn release<const N: usize>(&self, used: [&Sparse<'_, T>; N]) -> Result<()> {
        let other = |m: &Sparse<'_, T>| m.stream.as_raw() != self.stream.as_raw();
        match used.into_iter().any(other) {
            true => self.stream.synchronize(),
            false => Ok(()),
        }
    }

    fn prepare_update(&self, a: &Sparse<'_, T>, b: &Sparse<'_, T>) -> Result<Update> {
        type Stage = rs::rocsparse_spgemm_stage;
        let (stream, device): (&Stream, _) = (self.stream, self.stream.device());
        let mut update = Update {
            device,
            handle: null_mut(),
            matrices: [null_mut(); 4],
            work: None,
        };
        // These get the same offsets and columns again. If anything fails, the matrix still has
        // its own.
        let offsets = Buffer::<i32>::zeroed(stream, self.offsets.len())?;
        let columns = Buffer::<i32>::zeroed(stream, self.len)?;
        // SAFETY of all calls: valid destinations, a valid stream, and matrices with valid arrays
        // on this device.
        device.with_current(|| unsafe {
            let code = rs::rocsparse_create_handle(&mut update.handle);
            check_rocsparse("rocsparse_create_handle", code)?;
            let code = rs::rocsparse_set_stream(update.handle, stream.as_raw());
            check_rocsparse("rocsparse_set_stream", code)?;
            for (to, m) in update.matrices.iter_mut().zip([a, b]) {
                let (offsets, columns) = (m.offsets.raw(), m.columns.raw());
                *to = describe(m.shape, m.len, offsets, columns, m.values.raw())?;
            }
            let values = self.values.raw();
            update.matrices[2] = describe(self.shape, 0, offsets.raw(), columns.raw(), values)?;
            update.matrices[3] = describe::<T>([0, 0], 0, null_mut(), null_mut(), null_mut())?;
            Ok::<_, Error>(())
        })?;
        let mut size = 0;
        // SAFETY: as above, and the work memory has the size that was asked for.
        unsafe {
            update.run::<T>(Stage::rocsparse_spgemm_stage_buffer_size, &mut size)?;
            update.work = Some(Buffer::zeroed(stream, size.max(16))?);
            update.run::<T>(Stage::rocsparse_spgemm_stage_nnz, &mut size)?;
            // This also needs the number of elements, which is there now.
            update.run::<T>(Stage::rocsparse_spgemm_stage_symbolic, &mut size)?;
        }
        stream.synchronize()?;
        device.with_current(|| {
            // SAFETY: the matrix has the same shape and number of elements.
            check_rocsparse("rocsparse_csr_set_pointers", unsafe {
                rs::rocsparse_csr_set_pointers(
                    update.matrices[2],
                    self.offsets.raw().cast(),
                    self.columns.raw().cast(),
                    self.values.raw().cast(),
                )
            })
        })?;
        Ok(update)
    }
}
