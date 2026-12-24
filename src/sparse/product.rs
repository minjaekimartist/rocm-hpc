//! Products of two sparse matrices, and transposes.

use super::update::{Origin, Pattern};
use super::{BLOCK, Field, Helper, Kernels, MOST_BLOCKS, Sparse, check_shape, invalid};
use crate::{
    Buffer, Device, Grid, Stream,
    error::{Error, Result, check_sparse},
    sys::hipsparse as hs,
};
use std::{ffi::c_void, ptr::null_mut};

/// What hipSPARSE needs to know for a product. Nothing of this is used after it is done.
struct Product {
    device: Device,
    /// The two factors and the result.
    matrices: [hs::hipsparseSpMatDescr_t; 3],
    state: hs::hipsparseSpGEMMDescr_t,
}

impl Drop for Product {
    fn drop(&mut self) {
        let _ = self.device.with_current(|| {
            // SAFETY: created by hipSPARSE and destroyed once.
            unsafe {
                if !self.state.is_null() {
                    let code = hs::hipsparseSpGEMM_destroyDescr(self.state);
                    check_sparse("hipsparseSpGEMM_destroyDescr", code)?;
                }
                for matrix in self.matrices {
                    if !matrix.is_null() {
                        let code = hs::hipsparseDestroySpMat(matrix.cast_const());
                        check_sparse("hipsparseDestroySpMat", code)?;
                    }
                }
            }
            Ok::<_, Error>(())
        });
    }
}

impl<'s, T: Field> Sparse<'s, T> {
    /// The product `self * other` as a new matrix. Waits for the GPU.
    ///
    /// It stores an element wherever one of the factors has a row and the other one a column that
    /// share a place, also if the sum there is 0.
    ///
    /// The result can have many more elements than both factors, up to a full matrix. Returns
    /// [`Error::SizeOverflow`] if there could be more than 2^31. This counts what each row gets
    /// from the rows of `other`, so it can also refuse a product where much of that is in the same
    /// places.
    ///
    /// ```no_run
    /// # use hpc::{*, sparse::*};
    /// # fn normal(a: &Sparse<'_, f64>) -> Result<()> {
    /// // For least squares: a^T * a
    /// let square = a.transposed()?.product(a)?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn product(&self, other: &Sparse<'_, T>) -> Result<Sparse<'s, T>> {
        let ([rows, inner], [other_rows, cols]) = (self.shape, other.shape);
        if inner != other_rows {
            return Err(invalid(format!(
                "a {rows}x{inner} matrix can not be multiplied by a {other_rows}x{cols} one"
            )));
        }
        let stream = self.stream;
        other.available_on(stream)?;
        let mut result = Self::empty(stream, rows, cols)?;
        result.origin = Origin::Product(self.pattern, other.pattern);
        if self.is_empty() || other.is_empty() {
            result.complete()?;
            return Ok(result);
        }
        // With too many, rocSPARSE 4.1 writes outside of its memory instead of returning an error.
        if self.most_elements(other, &result.kernels()?)? >= f64::from(i32::MAX) {
            return Err(Error::SizeOverflow);
        }
        let device = stream.device();
        let mut product = Product {
            device,
            matrices: [null_mut(); 3],
            state: null_mut(),
        };
        let (one, zero) = (T::new(1.0), T::zeroed());
        let (one, zero): (*const c_void, *const c_void) =
            ((&raw const one).cast(), (&raw const zero).cast());
        let plain = hs::hipsparseOperation_t::HIPSPARSE_OPERATION_NON_TRANSPOSE;
        let method = hs::hipsparseSpGEMMAlg_t::HIPSPARSE_SPGEMM_DEFAULT;
        let handle = result.handle;
        // SAFETY of all calls: valid destinations, and matrices with valid arrays on this device
        // that live until the end. The work memory has the sizes that were asked for, and stays
        // until the last step is done.
        device.with_current(|| unsafe {
            product.matrices[0] = self.describe()?;
            product.matrices[1] = other.describe()?;
            product.matrices[2] = result.describe()?;
            let code = hs::hipsparseSpGEMM_createDescr(&mut product.state);
            check_sparse("hipsparseSpGEMM_createDescr", code)
        })?;
        let [a, b, c] = product.matrices;
        let estimate = |size: &mut usize, work: *mut c_void| {
            device.with_current(|| {
                check_sparse("hipsparseSpGEMM_workEstimation", unsafe {
                    hs::hipsparseSpGEMM_workEstimation(
                        handle,
                        plain,
                        plain,
                        one,
                        a.cast_const(),
                        b.cast_const(),
                        zero,
                        c,
                        T::DATA_TYPE,
                        method,
                        product.state,
                        size,
                        work,
                    )
                })
            })
        };
        let compute = |size: &mut usize, work: *mut c_void| {
            device.with_current(|| {
                check_sparse("hipsparseSpGEMM_compute", unsafe {
                    hs::hipsparseSpGEMM_compute(
                        handle,
                        plain,
                        plain,
                        one,
                        a.cast_const(),
                        b.cast_const(),
                        zero,
                        c,
                        T::DATA_TYPE,
                        method,
                        product.state,
                        size,
                        work,
                    )
                })
            })
        };
        let mut sizes = [0; 2];
        estimate(&mut sizes[0], null_mut())?;
        // It takes null as the question for the size, so there has to be some memory.
        let first = Buffer::<u8>::zeroed(stream, sizes[0].max(16))?;
        estimate(&mut sizes[0], first.raw().cast())?;
        compute(&mut sizes[1], null_mut())?;
        let second = Buffer::<u8>::zeroed(stream, sizes[1].max(16))?;
        compute(&mut sizes[1], second.raw().cast())?;

        let [mut m, mut n, mut len] = [0i64; 3];
        device.with_current(|| {
            check_sparse("hipsparseSpMatGetSize", unsafe {
                hs::hipsparseSpMatGetSize(c.cast_const(), &mut m, &mut n, &mut len)
            })
        })?;
        let len = usize::try_from(len).map_err(|_| Error::SizeOverflow)?;
        check_shape(rows, cols, len)?;
        result.columns = Buffer::zeroed(stream, len)?;
        result.values = Buffer::zeroed(stream, len)?;
        result.len = len;
        device.with_current(|| unsafe {
            let code = hs::hipsparseCsrSetPointers(
                c,
                result.offsets.raw().cast(),
                result.columns.raw().cast(),
                result.values.raw().cast(),
            );
            check_sparse("hipsparseCsrSetPointers", code)?;
            let code = hs::hipsparseSpGEMM_copy(
                handle,
                plain,
                plain,
                one,
                a.cast_const(),
                b.cast_const(),
                zero,
                c,
                T::DATA_TYPE,
                method,
                product.state,
            );
            check_sparse("hipsparseSpGEMM_copy", code)
        })?;
        result.complete()?;
        stream.synchronize()?;
        Ok(result)
    }

    /// The transpose as a new matrix. This does not conjugate complex numbers. Waits for the GPU.
    pub fn transposed(&self) -> Result<Sparse<'s, T>> {
        self.transpose(false)
    }

    /// The conjugate transpose as a new matrix. For real numbers, this is the transpose. Waits
    /// for the GPU.
    pub fn conjugate_transposed(&self) -> Result<Sparse<'s, T>> {
        self.transpose(T::PARTS == 2)
    }

    fn transpose(&self, conjugate: bool) -> Result<Sparse<'s, T>> {
        let ([rows, cols], stream) = (self.shape, self.stream);
        let mut result = Self::empty(stream, cols, rows)?;
        result.origin = Origin::Transposed {
            of: self.pattern,
            conjugate,
        };
        if self.is_empty() {
            result.complete()?;
            return Ok(result);
        }
        result.columns = Buffer::zeroed(stream, self.len)?;
        result.values = Buffer::zeroed(stream, self.len)?;
        result.len = self.len;
        result.fill_transposed(self, conjugate)?;
        result.complete()?;
        stream.synchronize()?;
        Ok(result)
    }

    /// Queues computing all arrays, which must have the right sizes, from those of `from`, which
    /// must be available on this stream and have elements.
    pub(super) fn fill_transposed(&mut self, from: &Sparse<'_, T>, conjugate: bool) -> Result<()> {
        let ([rows, cols], stream) = (from.shape, self.stream);
        let numeric = hs::hipsparseAction_t::HIPSPARSE_ACTION_NUMERIC;
        let base = hs::hipsparseIndexBase_t::HIPSPARSE_INDEX_BASE_ZERO;
        let method = hs::hipsparseCsr2CscAlg_t::HIPSPARSE_CSR2CSC_ALG_DEFAULT;
        let (handle, device) = (self.handle, stream.device());
        let mut size = 0;
        // SAFETY of both calls: a valid matrix, room for as many elements and an offset for each
        // column, and work memory of the size that was asked for.
        device.with_current(|| {
            check_sparse("hipsparseCsr2cscEx2_bufferSize", unsafe {
                hs::hipsparseCsr2cscEx2_bufferSize(
                    handle,
                    rows as i32,
                    cols as i32,
                    from.len as i32,
                    from.values.raw().cast(),
                    from.offsets.raw(),
                    from.columns.raw(),
                    self.values.raw().cast(),
                    self.offsets.raw(),
                    self.columns.raw(),
                    T::DATA_TYPE,
                    numeric,
                    base,
                    method,
                    &mut size,
                )
            })
        })?;
        let work = Buffer::<u8>::zeroed(stream, size.max(16))?;
        device.with_current(|| {
            check_sparse("hipsparseCsr2cscEx2", unsafe {
                hs::hipsparseCsr2cscEx2(
                    handle,
                    rows as i32,
                    cols as i32,
                    from.len as i32,
                    from.values.raw().cast(),
                    from.offsets.raw(),
                    from.columns.raw(),
                    self.values.raw().cast(),
                    self.offsets.raw(),
                    self.columns.raw(),
                    T::DATA_TYPE,
                    numeric,
                    base,
                    method,
                    work.raw().cast(),
                )
            })
        })?;
        if conjugate {
            let (kernels, n) = (self.kernels()?, from.len as u32);
            // SAFETY: there are this many values.
            unsafe {
                let args = (&mut self.values, n);
                stream.launch(&kernels.conjugate, Grid::covering(n, BLOCK), args)?;
            }
        }
        // For the work memory.
        stream.synchronize()
    }

    /// Waits for what may still change this matrix, if that is on another stream.
    pub(super) fn available_on(&self, stream: &Stream) -> Result<()> {
        for memory in [
            self.offsets.memory(),
            self.columns.memory(),
            self.values.memory(),
        ] {
            memory.use_on(stream)?;
        }
        if self.stream.as_raw() != stream.as_raw() {
            self.stream.synchronize()?;
        }
        Ok(())
    }

    /// A matrix without elements, or one that gets its arrays later. That needs `complete` at the
    /// end.
    pub(super) fn empty(stream: &'s Stream, rows: usize, cols: usize) -> Result<Self> {
        let helper = if rows == cols {
            Some(Helper {
                scale: Buffer::zeroed(stream, rows)?,
                diagonal: Buffer::zeroed(stream, rows)?,
                positive: None,
                bad: Buffer::zeroed(stream, 1)?,
                better: None,
            })
        } else {
            None
        };
        let mut matrix = Sparse {
            stream,
            shape: [rows, cols],
            len: 0,
            handle: null_mut(),
            plans: [None, None, None],
            offsets: Buffer::zeroed(stream, rows + 1)?,
            columns: Buffer::zeroed(stream, 0)?,
            values: Buffer::zeroed(stream, 0)?,
            helper,
            kernels: None,
            pattern: Pattern::new(),
            origin: Origin::Elements,
            update: None,
        };
        matrix.connect()?;
        Ok(matrix)
    }

    /// Queues finding the diagonal.
    fn complete(&mut self) -> Result<()> {
        let kernels = self.kernels()?;
        let n = self.shape[0] as u32;
        if let Some(helper) = &mut self.helper {
            let args = (&mut helper.diagonal, &self.offsets, &self.columns, n);
            // SAFETY: a valid matrix, and an element for each row.
            unsafe {
                let grid = Grid::covering(n, BLOCK);
                self.stream.launch(&kernels.find_diagonal, grid, args)?;
            }
        }
        self.changed()
    }

    /// At most how many elements the product with `other` has.
    fn most_elements(&self, other: &Sparse<'_, T>, kernels: &Kernels) -> Result<f64> {
        let n = self.shape[0] as u32;
        let per_block = n.div_ceil(MOST_BLOCKS as u32).next_multiple_of(BLOCK);
        let blocks = n.div_ceil(per_block);
        let mut sums = Buffer::<f64>::zeroed(self.stream, 3 * blocks as usize)?;
        let args = (
            &mut sums,
            &self.offsets,
            &self.columns,
            &other.offsets,
            other.shape[1] as u32,
            n,
            per_block,
        );
        // SAFETY: valid matrices, where the rows of `other` match the columns of this one, and
        // three sums for each block.
        unsafe {
            let grid = Grid::new(blocks, BLOCK);
            self.stream.launch(&kernels.most_elements, grid, args)?;
        }
        Ok(self.stream.read(&sums)?.iter().step_by(3).sum())
    }

    /// Describes the matrix for hipSPARSE. The caller destroys that.
    fn describe(&self) -> Result<hs::hipsparseSpMatDescr_t> {
        let int = hs::hipsparseIndexType_t::HIPSPARSE_INDEX_32I;
        let mut matrix = null_mut();
        // SAFETY: a valid destination, and arrays that match the size.
        let code = unsafe {
            hs::hipsparseCreateCsr(
                &mut matrix,
                self.shape[0] as i64,
                self.shape[1] as i64,
                self.len as i64,
                self.offsets.raw().cast(),
                self.columns.raw().cast(),
                self.values.raw().cast(),
                int,
                int,
                hs::hipsparseIndexBase_t::HIPSPARSE_INDEX_BASE_ZERO,
                T::DATA_TYPE,
            )
        };
        check_sparse("hipsparseCreateCsr", code)?;
        Ok(matrix)
    }
}
