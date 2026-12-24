//! Reads and writes Matrix Market files.

use super::{Field, Sparse, multigrid::in_parallel, multigrid::threads};
use crate::{
    Stream,
    error::{Error, Result},
};
use std::{fmt::Display, fs, io::Write, path::Path};

/// Which elements a file leaves out, because they follow from others.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Symmetry {
    General,
    Symmetric,
    Skew,
    Hermitian,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Values {
    /// All elements are 1.
    Pattern,
    Real,
    Complex,
}

/// What a file has, with rows and columns from 0.
#[derive(Debug)]
struct Contents<T> {
    rows: usize,
    cols: usize,
    elements: Vec<(usize, usize, T)>,
}

impl<'s, T: Field> Sparse<'s, T> {
    /// Reads a matrix from a Matrix Market file (`.mtx`), the usual format for sharing sparse
    /// matrices, such as in the [SuiteSparse collection](https://sparse.tamu.edu).
    ///
    /// For symmetric matrices, these files only have the elements on one side of the diagonal. The
    /// result has both. Elements at the same place are added up. Complex files need complex `T`.
    /// Files with dense matrices (`array`) are not supported.
    ///
    /// Returns [`Error::MatrixFile`] if the file can not be read or is not valid.
    pub fn read_matrix_market(stream: &'s Stream, path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let error = |why: &dyn Display| Error::MatrixFile(format!("{}: {why}", path.display()));
        let text = fs::read(path).map_err(|e| error(&e))?;
        let found = parse(&text).map_err(|why| error(&why))?;
        Self::from_triplets(stream, found.rows, found.cols, &found.elements)
    }

    /// Writes the matrix to a Matrix Market file, with all of its elements, and exactly. This
    /// waits for the GPU, and replaces the file if there is one.
    pub fn write_matrix_market(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let offsets = self.stream.read(&self.offsets)?;
        let columns = self.stream.read(&self.columns)?;
        let values = self.stream.read(&self.values)?;
        let write = || {
            let mut to = std::io::BufWriter::new(fs::File::create(path)?);
            let kind = if T::PARTS == 2 { "complex" } else { "real" };
            writeln!(to, "%%MatrixMarket matrix coordinate {kind} general")?;
            writeln!(to, "{} {} {}", self.shape[0], self.shape[1], self.len)?;
            for (r, row) in offsets.windows(2).enumerate() {
                for k in row[0] as usize..row[1] as usize {
                    let (c, v) = (columns[k], values[k]);
                    write!(to, "{} {} {:e}", r + 1, c + 1, v.real())?;
                    if T::PARTS == 2 {
                        write!(to, " {:e}", v.imaginary())?;
                    }
                    writeln!(to)?;
                }
            }
            to.flush()
        };
        write().map_err(|e: std::io::Error| Error::MatrixFile(format!("{}: {e}", path.display())))
    }
}

/// Returns what is wrong if that fails.
fn parse<T: Field>(text: &[u8]) -> std::result::Result<Contents<T>, String> {
    // Lines from here on, and where the next one starts.
    let line = |at: usize| {
        let end = text[at..].iter().position(|&b| b == b'\n');
        let end = end.map_or(text.len(), |len| at + len);
        (text[at..end].trim_ascii(), (end + 1).min(text.len()))
    };
    let (first, mut at) = line(0);
    let first = String::from_utf8_lossy(first).to_lowercase();
    let words: Vec<_> = first.split_whitespace().collect();
    let &["%%matrixmarket", "matrix", layout, values, symmetry] = &words[..] else {
        return Err("does not start like a Matrix Market file".into());
    };
    if layout != "coordinate" {
        return Err(format!("the layout {layout:?} is not supported"));
    }
    let values = match values {
        "real" | "double" | "integer" => Values::Real,
        "pattern" => Values::Pattern,
        "complex" if T::PARTS == 2 => Values::Complex,
        "complex" => return Err("has complex numbers, but the matrix is for real ones".into()),
        _ => return Err(format!("unknown type of values {values:?}")),
    };
    let symmetry = match symmetry {
        "general" => Symmetry::General,
        "symmetric" => Symmetry::Symmetric,
        "skew-symmetric" => Symmetry::Skew,
        "hermitian" => Symmetry::Hermitian,
        _ => return Err(format!("unknown symmetry {symmetry:?}")),
    };
    // Comments, and then the sizes.
    let sizes = loop {
        if at >= text.len() {
            return Err("ends before the sizes".into());
        }
        let (line, next) = line(at);
        at = next;
        if !line.is_empty() && line[0] != b'%' {
            break line;
        }
    };
    let sizes: Option<Vec<usize>> = words_of(sizes).map(number).collect();
    let Some(&[rows, cols, len]) = sizes.as_deref() else {
        return Err("the line with the sizes needs three numbers".into());
    };
    if symmetry != Symmetry::General && rows != cols {
        return Err(format!("a {rows}x{cols} matrix can not be symmetric"));
    }

    // Each thread takes whole lines.
    let mut parts = Vec::new();
    let each = (text.len() - at).div_ceil(threads()).max(1 << 16);
    while at < text.len() {
        let end = line((at + each).min(text.len())).1;
        parts.push(at..end);
        at = end;
    }
    let parts = in_parallel(parts, |part| {
        let mut elements = Vec::new();
        let mut at = part.start;
        while at < part.end {
            let (line, next) = line(at);
            if !line.is_empty() && line[0] != b'%' {
                let Some((r, c, value)) = element::<T>(line, values) else {
                    let line = String::from_utf8_lossy(&line[..line.len().min(80)]).into_owned();
                    return Err((at, format!("this is not an element: {line:?}")));
                };
                if !(1..=rows).contains(&r) || !(1..=cols).contains(&c) {
                    return Err((at, format!("({r}, {c}) is outside of the matrix")));
                }
                elements.push((r - 1, c - 1, value));
            }
            at = next;
        }
        Ok(elements)
    });
    let mut elements = Vec::new();
    for part in parts {
        let part = part.map_err(|(at, why)| {
            let number = text[..at].iter().filter(|&&b| b == b'\n').count() + 1;
            format!("line {number}: {why}")
        })?;
        elements.extend(part);
    }
    if elements.len() != len {
        let found = elements.len();
        return Err(format!("has {found} elements instead of {len}"));
    }
    if symmetry != Symmetry::General {
        let below = elements.iter().any(|&(r, c, _)| r > c);
        if below && elements.iter().any(|&(r, c, _)| r < c) {
            return Err("is symmetric, but has elements on both sides of the diagonal".into());
        }
        let others = elements.iter().filter(|e| e.0 != e.1);
        let others: Vec<_> = others
            .map(|&(r, c, v)| {
                let (re, im) = match symmetry {
                    Symmetry::Skew => (-v.real(), -v.imaginary()),
                    Symmetry::Hermitian => (v.real(), -v.imaginary()),
                    _ => (v.real(), v.imaginary()),
                };
                (c, r, T::from_parts(re, im))
            })
            .collect();
        elements.extend(others);
    }
    Ok(Contents {
        rows,
        cols,
        elements,
    })
}

fn words_of(line: &[u8]) -> impl Iterator<Item = &[u8]> {
    let words = line.split(|b| b.is_ascii_whitespace());
    words.filter(|word| !word.is_empty())
}

fn number<N: std::str::FromStr>(word: &[u8]) -> Option<N> {
    str::from_utf8(word).ok()?.parse().ok()
}

fn element<T: Field>(line: &[u8], values: Values) -> Option<(usize, usize, T)> {
    let mut words = words_of(line);
    let (r, c) = (number(words.next()?)?, number(words.next()?)?);
    let mut value = || number::<f64>(words.next()?);
    let value = match values {
        Values::Pattern => T::new(1.0),
        Values::Real => T::new(value()?),
        Values::Complex => T::from_parts(value()?, value()?),
    };
    words.next().is_none().then_some((r, c, value))
}

#[cfg(test)]
mod tests {
    use super::super::Complex;
    use super::*;

    type C = Complex<f64>;

    fn read<T: Field>(text: &str) -> std::result::Result<Vec<(usize, usize, T)>, String> {
        parse(text.as_bytes()).map(|c| c.elements)
    }

    #[test]
    fn reads_every_kind() {
        let text = "%%MatrixMarket matrix coordinate real general\n% a comment\n\n 2 3  3\n\
                    1 1 2.5\r\n2 3 -1e-3\n% another\n\n2\t1 4";
        let found = parse::<f64>(text.as_bytes()).unwrap();
        assert_eq!((found.rows, found.cols), (2, 3));
        assert_eq!(found.elements, [(0, 0, 2.5), (1, 2, -1e-3), (1, 0, 4.0)]);
        let of = |kind: &str, line: &str| {
            format!("%%matrixmarket MATRIX coordinate {kind}\n2 2 2\n1 1 {line}\n2 1 {line}\n")
        };
        let ones = read::<f32>(&of("pattern symmetric", "")).unwrap();
        assert_eq!(ones, [(0, 0, 1.0), (1, 0, 1.0), (0, 1, 1.0)]);
        let skew = read::<f64>(&of("integer skew-symmetric", "7")).unwrap();
        assert_eq!(skew[1..], [(1, 0, 7.0), (0, 1, -7.0)]);
        let v = C::new(1.0, 2.0);
        let mirrored = |kind| read::<C>(&of(kind, "1 2")).unwrap()[2];
        assert_eq!(mirrored("complex hermitian"), (0, 1, v.conj()));
        assert_eq!(mirrored("complex symmetric"), (0, 1, v));
        // Real files are fine for complex matrices.
        let real = read::<C>(&of("real general", "3")).unwrap();
        assert_eq!(real[0], (0, 0, C::from(3.0)));
    }

    /// Enough lines for several threads.
    #[test]
    fn reads_long_files_in_order() {
        let n = 200_000;
        let mut text = format!("%%MatrixMarket matrix coordinate real general\n{n} 9 {n}\n");
        for i in 0..n {
            text += &format!("{} {} {}\n", i + 1, i % 9 + 1, i as f64 / 8.0);
        }
        let found = read::<f64>(&text).unwrap();
        assert_eq!(found.len(), n);
        let right = |(i, e): (usize, &(usize, usize, f64))| *e == (i, i % 9, i as f64 / 8.0);
        assert!(found.iter().enumerate().all(right));
        let broken = text.replace("\n150000 ", "\n15000x ");
        assert!(read::<f64>(&broken).unwrap_err().contains("line 150002:"));
    }

    #[test]
    fn says_what_is_wrong() {
        let start = "%%MatrixMarket matrix coordinate real";
        for (text, part) in [
            ("".into(), "does not start"),
            ("1 1 1\n".into(), "does not start"),
            (
                "%%MatrixMarket matrix array real general\n1 1\n1".into(),
                "array",
            ),
            (start.replace("real", "text general"), "text"),
            (format!("{start} crooked\n"), "crooked"),
            (start.replace("real", "complex general"), "complex"),
            (format!("{start} general\n% only this"), "before the sizes"),
            (format!("{start} general\n2 2\n"), "three numbers"),
            (format!("{start} general\n2 -2 1\n"), "three numbers"),
            (
                format!("{start} general\n2 2 2\n1 1 1\n"),
                "1 elements instead of 2",
            ),
            (format!("{start} general\n2 2 1\n3 1 1\n"), "line 3: (3, 1)"),
            (format!("{start} general\n2 2 1\n0 1 1\n"), "(0, 1)"),
            (format!("{start} general\n2 2 1\n1 1\n"), "line 3"),
            (format!("{start} general\n2 2 1\n1 1 1 1\n"), "line 3"),
            (format!("{start} symmetric\n2 3 0\n"), "2x3"),
            (
                format!("{start} symmetric\n2 2 2\n1 2 1\n2 1 1\n"),
                "both sides",
            ),
        ] {
            let why = read::<f64>(&text).unwrap_err();
            assert!(why.contains(part), "{text:?}: {why}");
        }
    }
}
