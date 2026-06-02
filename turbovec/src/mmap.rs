//! Mmap-backed `.tvi` search indexes.
//!
//! `.tvi` is the runtime layout for search: packed codes are already
//! repacked for the current backend, so loading can mmap the code table
//! and skip the per-process blocked-cache allocation. The mapping is
//! read-only; callers must not mutate the file while an index is alive.
//!
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use memmap2::{Mmap, MmapOptions};

use crate::{codebook, first_invalid_coord, pack, rotation, search, SearchResults, TurboQuantIndex, BLOCK};

// ---- format constants ----------------------------------------------------

const TVI_MAGIC: &[u8; 4] = b"TVIX";
const TVI_VERSION: u8 = 1;

#[cfg(target_arch = "x86_64")]
const LAYOUT_X86_PERM0: u8 = 1;
#[cfg(not(target_arch = "x86_64"))]
const LAYOUT_SEQUENTIAL: u8 = 2;

#[cfg(target_arch = "x86_64")]
const EXPECTED_LAYOUT: u8 = LAYOUT_X86_PERM0;
#[cfg(not(target_arch = "x86_64"))]
const EXPECTED_LAYOUT: u8 = LAYOUT_SEQUENTIAL;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const EXPECTED_LAYOUT: u8 = LAYOUT_SEQUENTIAL;

#[cfg(target_arch = "x86_64")]
const PACK_BACKEND_SUFFIX: &str = "x86_64-perm0-v1";
#[cfg(not(target_arch = "x86_64"))]
const PACK_BACKEND_SUFFIX: &str = "sequential-v1";

const HEADER_LEN: usize = 28;

/// Read-only positional index backed by a `.tvi` mmap.
pub struct MmapTurboQuantIndex {
    mmap: Mmap,

    dim: usize,
    bit_width: usize,
    n_vectors: usize,
    n_blocks: usize,

    blocked_range: Range<usize>,

    // Copy small f32 sections out of the byte stream. The mmap itself is
    // only byte-aligned, so borrowing `&[f32]` from it would be unsound.
    scales: Vec<f32>,
    tqplus_shift: Vec<f32>,
    tqplus_scale: Vec<f32>,

    rotation: OnceLock<Vec<f32>>,
    centroids: OnceLock<Vec<f32>>,
}

impl MmapTurboQuantIndex {
    pub fn load(path: impl AsRef<Path>) -> Result<MmapTurboQuantIndex, std::io::Error> {
        let tvi_path = tvi_path(path);
        let file = File::open(&tvi_path)?;

        // SAFETY: the mapping is read-only. The caller must not mutate the
        // file while this index is alive.
        let mmap: Mmap = unsafe { MmapOptions::new().map(&file) }?;

        let (pos, dim, bit_width, n_vectors, n_blocks, blocked_range, scales, tqplus_shift, tqplus_scale) =
            read_tvi_core(&mmap)?;

        if pos != mmap.len() {
            return Err(invalid_data(format!(
                "trailing bytes after .tvi payload: {}",
                mmap.len() - pos
            )));
        }

        Ok(MmapTurboQuantIndex {
            mmap,
            dim,
            bit_width,
            n_vectors,
            n_blocks,
            blocked_range,
            scales,
            tqplus_shift,
            tqplus_scale,
            rotation: OnceLock::new(),
            centroids: OnceLock::new(),
        })
    }

    pub(crate) fn blocked_codes(&self) -> &[u8] {
        &self.mmap[self.blocked_range.clone()]
    }

    pub(crate) fn scales(&self) -> &[f32] {
        &self.scales
    }

    pub(crate) fn tqplus_shift(&self) -> &[f32] {
        &self.tqplus_shift
    }

    pub(crate) fn tqplus_scale(&self) -> &[f32] {
        &self.tqplus_scale
    }

    /// Search the mmap-backed positional index.
    ///
    /// Takes `&self` and is safe to call concurrently. The first caller
    /// on a fresh index initialises the rotation matrix and centroids;
    /// [`Self::prepare`] does that work up front.
    ///
    /// # Panics
    ///
    /// Panics if `queries.len()` is not a multiple of `dim`, or if any
    /// query coordinate is non-finite or has magnitude `>= 1e16`.
    pub fn search(&self, queries: &[f32], k: usize) -> SearchResults {
        self.search_with_mask(queries, k, None)
    }

    /// Search restricted to slots whose `mask` entry is `true`.
    ///
    /// `mask`, when `Some`, must have length equal to [`Self::len`]. Only
    /// slots with `mask[i] == true` contribute to the returned top-`k`. The
    /// effective result count per query is `min(k, n_allowed)` where
    /// `n_allowed` is the number of `true` entries in `mask`.
    ///
    /// Passing `mask = None` is equivalent to [`Self::search`].
    ///
    /// # Panics
    ///
    /// - If `mask.len() != self.len()` (when `mask` is `Some`).
    /// - If `queries.len()` is not a multiple of `dim`.
    /// - If any query coordinate is non-finite or has magnitude `>= 1e16`.
    pub fn search_with_mask(&self, queries: &[f32], k: usize, mask: Option<&[bool]>) -> SearchResults {
        let packed_mask = mask.map(|m| {
            assert_eq!(
                m.len(),
                self.n_vectors,
                "mask length {} does not match index size {}",
                m.len(),
                self.n_vectors,
            );

            let n_words = (self.n_vectors + 63) / 64;
            let mut buf = vec![0u64; n_words];

            for (i, &allowed) in m.iter().enumerate() {
                if allowed {
                    buf[i >> 6] |= 1u64 << (i & 63);
                }
            }

            buf
        });

        self.search_with_packed_mask(queries, k, packed_mask.as_deref())
    }

    /// Search restricted by a packed bit mask.
    ///
    /// `packed_mask`, when `Some`, uses one bit per vector. Set bits
    /// are allowed slots; clear bits are skipped. Bits beyond `self.len()`
    /// in the last word are ignored.
    pub fn search_with_packed_mask(&self, queries: &[f32], k: usize, packed_mask: Option<&[u64]>) -> SearchResults {
        let nq = queries.len() / self.dim;
        assert_eq!(queries.len(), nq * self.dim);

        if let Some((vi, ci, value)) = first_invalid_coord(queries, self.dim) {
            panic!(
                "invalid query value at query {vi}, coord {ci}: {value} \
             (must be finite and |value| < 1e16 to avoid f32 overflow)",
            );
        }

        let n_words = (self.n_vectors + 63) / 64;

        if let Some(mask) = packed_mask {
            assert_eq!(
                mask.len(),
                n_words,
                "packed mask length {} does not match expected length {} for index size {}",
                mask.len(),
                n_words,
                self.n_vectors,
            );
        }

        let n_allowed = packed_mask.map_or(self.n_vectors, |mask| count_allowed_bits(mask, self.n_vectors));

        let effective_k = k.min(self.n_vectors).min(n_allowed);

        if nq == 0 || effective_k == 0 {
            return SearchResults {
                scores: Vec::new(),
                indices: Vec::new(),
                nq,
                k: effective_k,
            };
        }

        let rotation = self.rotation.get_or_init(|| rotation::make_rotation_matrix(self.dim));

        let centroids = self.centroids.get_or_init(|| {
            let (_, c) = codebook::codebook(self.bit_width, self.dim);
            c
        });

        let (scores, indices) = search::search(
            queries,
            nq,
            rotation,
            self.blocked_codes(),
            centroids,
            self.scales(),
            self.tqplus_shift(),
            self.tqplus_scale(),
            self.bit_width,
            self.dim,
            self.n_vectors,
            self.n_blocks,
            effective_k,
            packed_mask,
        );

        SearchResults {
            scores,
            indices,
            nq,
            k: effective_k,
        }
    }

    /// Eagerly populate the search caches (rotation matrix, centroids).
    ///
    /// Calling `prepare` is optional — `search` will materialise the
    /// caches on its first call if needed.
    ///
    /// Safe to call multiple times and from multiple threads.
    pub fn prepare(&self) {
        self.rotation.get_or_init(|| rotation::make_rotation_matrix(self.dim));

        self.centroids.get_or_init(|| {
            let (_, c) = codebook::codebook(self.bit_width, self.dim);
            c
        });
    }

    pub fn len(&self) -> usize {
        self.n_vectors
    }

    pub fn is_empty(&self) -> bool {
        self.n_vectors == 0
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn bit_width(&self) -> usize {
        self.bit_width
    }
}

// ---- public IO API ----------------------------------------------------

/// Write the backend-specific `.tvi` next to a `.tv` source file.
pub fn write_tvi_from_tv(path: impl AsRef<Path>) -> io::Result<PathBuf> {
    let path = path.as_ref();

    if path.extension().is_some_and(|ext| ext == "tvi") {
        return Err(invalid_input("write_tvi_from_tv expects a .tv source path, got .tvi"));
    }

    let (bit_width, dim, n_vectors, packed_codes, scales, tqplus_shift, tqplus_scale) = crate::io::load(path)?;

    if dim == 0 {
        return Err(invalid_data("cannot write .tvi from lazy .tv index with unknown dim"));
    }

    write_tvi_parts(
        path,
        bit_width,
        dim,
        n_vectors,
        &packed_codes,
        &scales,
        &tqplus_shift,
        &tqplus_scale,
    )
}

/// Default backend-specific `.tvi` path for a source path.
///
/// Example: `index.tv` -> `index.tv.x86_64-perm0-v1.tvi` on x86_64.
pub fn tvi_path(path: impl AsRef<Path>) -> PathBuf {
    if let Some(ext) = path.as_ref().extension() {
        if ext == "tvi" {
            return path.as_ref().to_path_buf();
        }
    }

    let mut path: OsString = path.as_ref().as_os_str().to_owned();
    path.push(format!(".{PACK_BACKEND_SUFFIX}.tvi"));
    PathBuf::from(path)
}

/// Write a runtime-layout `.tvi` file from [`TurboQuantIndex`].
pub fn write_tvi_index(path: impl AsRef<Path>, index: &TurboQuantIndex) -> io::Result<PathBuf> {
    let dim = index.dim();

    if dim == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cannot write .tvi for lazy index with unknown dim",
        ));
    }

    write_tvi_parts(
        path,
        index.bit_width(),
        dim,
        index.len(),
        index.packed_codes(),
        index.scales(),
        index.tqplus_shift(),
        index.tqplus_scale(),
    )
}

/// Write a runtime-layout `.tvi` file from raw in-memory index parts.
pub fn write_tvi_parts(
    path: impl AsRef<Path>,
    bit_width: usize,
    dim: usize,
    n_vectors: usize,
    packed_codes: &[u8],
    scales: &[f32],
    tqplus_shift: &[f32],
    tqplus_scale: &[f32],
) -> io::Result<PathBuf> {
    let output_path = tvi_path(path);
    let tmp_path = temp_tvi_path(&output_path)?;

    let result = (|| -> io::Result<()> {
        let file = OpenOptions::new().write(true).create_new(true).open(&tmp_path)?;

        let mut writer = BufWriter::new(file);

        write_tvi_file(
            &mut writer,
            bit_width,
            dim,
            n_vectors,
            packed_codes,
            scales,
            tqplus_shift,
            tqplus_scale,
        )?;

        writer.flush()?;

        // Ensure bytes reach the file before rename.
        writer.get_ref().sync_all()?;

        // Drop BufWriter/File before rename, especially important on Windows.
        drop(writer);

        replace_file(&tmp_path, &output_path)?;

        sync_parent_dir(&output_path)?;

        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }

    result?;

    Ok(output_path)
}

type TviCore = (
    usize,        // pos
    usize,        // dim
    usize,        // bit_width
    usize,        // n_vectors
    usize,        // n_blocks
    Range<usize>, // blocked_range
    Vec<f32>,     // scales
    Vec<f32>,     // tqplus_shift
    Vec<f32>,     // tqplus_scale
);

fn read_tvi_core(mmap: &Mmap) -> io::Result<TviCore> {
    let mut pos = 0usize;

    let magic = read_bytes(mmap, &mut pos, 4)?;
    if magic != TVI_MAGIC {
        return Err(invalid_data("not a .tvi file: wrong magic"));
    }

    let version = read_u8(mmap, &mut pos)?;
    if version != TVI_VERSION {
        return Err(invalid_data(format!("unsupported .tvi format version: {version}")));
    }

    let layout = read_u8(mmap, &mut pos)?;
    if layout != EXPECTED_LAYOUT {
        return Err(invalid_data(format!(
            "unsupported .tvi blocked layout: file={layout}, runtime={EXPECTED_LAYOUT}"
        )));
    }

    let bit_width = read_u8(mmap, &mut pos)? as usize;
    if !(2..=4).contains(&bit_width) {
        return Err(invalid_data(format!("invalid bit_width: {bit_width}")));
    }

    let _reserved = read_u8(mmap, &mut pos)?;

    let dim = read_u32_le(mmap, &mut pos)? as usize;
    if dim == 0 || dim % 8 != 0 {
        return Err(invalid_data(format!("dim must be a positive multiple of 8: {dim}")));
    }

    let n_vectors =
        usize::try_from(read_u64_le(mmap, &mut pos)?).map_err(|_| invalid_data("n_vectors does not fit usize"))?;
    let n_blocks =
        usize::try_from(read_u64_le(mmap, &mut pos)?).map_err(|_| invalid_data("n_blocks does not fit usize"))?;

    debug_assert_eq!(pos, HEADER_LEN);

    let expected_n_blocks = (n_vectors + BLOCK - 1) / BLOCK;
    if n_blocks != expected_n_blocks {
        return Err(invalid_data(format!(
            "invalid n_blocks: file={n_blocks}, expected={expected_n_blocks}"
        )));
    }

    let codes_per_byte = 8 / bit_width;
    let n_byte_groups = dim / codes_per_byte;

    let blocked_len = checked_mul(checked_mul(n_blocks, n_byte_groups)?, BLOCK)?;
    let blocked_start = pos;
    let blocked_end = checked_add(blocked_start, blocked_len)?;
    ensure_len(mmap, blocked_end)?;
    pos = blocked_end;

    let scales = read_f32_vec(mmap, &mut pos, n_vectors)?;

    let n_calib = read_u32_le(mmap, &mut pos)? as usize;
    if n_calib != 0 && n_calib != dim {
        return Err(invalid_data(format!(
            "invalid TQ+ n_calib {n_calib}: must be 0 or dim {dim}"
        )));
    }

    let mut tqplus_shift = read_f32_vec(mmap, &mut pos, n_calib)?;
    let mut tqplus_scale = read_f32_vec(mmap, &mut pos, n_calib)?;

    if n_calib == 0 && n_vectors > 0 {
        tqplus_shift = vec![0.0; dim];
        tqplus_scale = vec![1.0; dim];
    }

    Ok((
        pos,
        dim,
        bit_width,
        n_vectors,
        n_blocks,
        blocked_start..blocked_end,
        scales,
        tqplus_shift,
        tqplus_scale,
    ))
}

// ----  helpers ---------------------------------------------------------
fn write_tvi_file<W: Write>(
    writer: &mut W,
    bit_width: usize,
    dim: usize,
    n_vectors: usize,
    packed_codes: &[u8],
    scales: &[f32],
    tqplus_shift: &[f32],
    tqplus_scale: &[f32],
) -> io::Result<()> {
    if !(2..=4).contains(&bit_width) {
        return Err(invalid_input(format!("invalid bit_width: {bit_width}")));
    }

    if dim == 0 || dim % 8 != 0 {
        return Err(invalid_input(format!("dim must be a positive multiple of 8: {dim}")));
    }

    if dim > u32::MAX as usize {
        return Err(invalid_input(format!("dim {dim} exceeds .tvi v1 u32 header field")));
    }

    let expected_packed =
        expected_packed_len(n_vectors, dim, bit_width).ok_or_else(|| invalid_input("packed length overflow"))?;

    if packed_codes.len() != expected_packed {
        return Err(invalid_input(format!(
            "packed_codes.len()={} != expected {}",
            packed_codes.len(),
            expected_packed
        )));
    }

    if scales.len() != n_vectors {
        return Err(invalid_input(format!(
            "scales.len()={} != n_vectors={}",
            scales.len(),
            n_vectors
        )));
    }

    if tqplus_shift.len() != tqplus_scale.len() {
        return Err(invalid_input(format!(
            "tqplus_shift.len()={} != tqplus_scale.len()={}",
            tqplus_shift.len(),
            tqplus_scale.len()
        )));
    }

    if !tqplus_shift.is_empty() && tqplus_shift.len() != dim {
        return Err(invalid_input(format!(
            "TQ+ calibration length {} must be empty or equal to dim {}",
            tqplus_shift.len(),
            dim
        )));
    }

    if tqplus_shift.len() > u32::MAX as usize {
        return Err(invalid_input(format!(
            "TQ+ calibration length {} exceeds .tvi v1 u32 field",
            tqplus_shift.len()
        )));
    }

    let (blocked_codes, n_blocks) = pack::repack(packed_codes, n_vectors, bit_width, dim);

    let codes_per_byte = 8 / bit_width;
    let n_byte_groups = dim / codes_per_byte;

    let expected_blocked_len = n_blocks
        .checked_mul(n_byte_groups)
        .and_then(|x| x.checked_mul(BLOCK))
        .ok_or_else(|| invalid_input("blocked code length overflow"))?;

    if blocked_codes.len() != expected_blocked_len {
        return Err(invalid_input(format!(
            "blocked_codes.len()={} != expected {}",
            blocked_codes.len(),
            expected_blocked_len
        )));
    }

    writer.write_all(TVI_MAGIC)?;
    writer.write_all(&[TVI_VERSION])?;
    writer.write_all(&[EXPECTED_LAYOUT])?;
    writer.write_all(&[bit_width as u8])?;
    writer.write_all(&[0u8])?;

    writer.write_all(&(dim as u32).to_le_bytes())?;
    writer.write_all(&(n_vectors as u64).to_le_bytes())?;
    writer.write_all(&(n_blocks as u64).to_le_bytes())?;

    writer.write_all(&blocked_codes)?;

    for &s in scales {
        writer.write_all(&s.to_le_bytes())?;
    }

    let n_calib = tqplus_shift.len() as u32;
    writer.write_all(&n_calib.to_le_bytes())?;

    for &x in tqplus_shift {
        writer.write_all(&x.to_le_bytes())?;
    }

    for &x in tqplus_scale {
        writer.write_all(&x.to_le_bytes())?;
    }

    Ok(())
}

fn temp_tvi_path(output_path: &Path) -> io::Result<PathBuf> {
    let file_name = output_path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "output path has no file name"))?;

    let mut tmp_name = file_name.to_os_string();
    tmp_name.push(format!(".tmp.{}.{}", std::process::id(), unique_suffix()));

    Ok(output_path.with_file_name(tmp_name))
}

fn unique_suffix() -> u128 {
    use std::time::{SystemTime, UNIX_EPOCH};

    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
}

fn read_u8(buf: &[u8], pos: &mut usize) -> io::Result<u8> {
    Ok(read_bytes(buf, pos, 1)?[0])
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> io::Result<u32> {
    let b = read_bytes(buf, pos, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_u64_le(buf: &[u8], pos: &mut usize) -> io::Result<u64> {
    let b = read_bytes(buf, pos, 8)?;
    Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
}

fn read_f32_vec(buf: &[u8], pos: &mut usize, n: usize) -> io::Result<Vec<f32>> {
    let byte_len = checked_mul(n, 4)?;
    let bytes = read_bytes(buf, pos, byte_len)?;

    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize, len: usize) -> io::Result<&'a [u8]> {
    let end = checked_add(*pos, len)?;
    ensure_len(buf, end)?;

    let out = &buf[*pos..end];
    *pos = end;
    Ok(out)
}

fn ensure_len(buf: &[u8], need: usize) -> io::Result<()> {
    if need > buf.len() {
        Err(invalid_data("unexpected EOF while reading .tvi index"))
    } else {
        Ok(())
    }
}

fn expected_packed_len(n_vectors: usize, dim: usize, bit_width: usize) -> Option<usize> {
    n_vectors.checked_mul(dim)?.checked_mul(bit_width)?.checked_div(8)
}

fn checked_add(a: usize, b: usize) -> io::Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| invalid_data("integer overflow while parsing .tvi index"))
}

fn checked_mul(a: usize, b: usize) -> io::Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| invalid_data("integer overflow while parsing .tvi index"))
}

fn invalid_data(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

fn invalid_input(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

#[cfg(unix)]
fn replace_file(tmp_path: &Path, output_path: &Path) -> io::Result<()> {
    fs::rename(tmp_path, output_path)?;
    Ok(())
}

#[cfg(not(unix))]
fn replace_file(tmp_path: &Path, output_path: &Path) -> io::Result<()> {
    match fs::rename(tmp_path, output_path) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            fs::remove_file(output_path)?;
            fs::rename(tmp_path, output_path)?;
            Ok(())
        }
        Err(err) => Err(io::Error::new(io::ErrorKind::Other, err)),
    }
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let dir = File::open(parent)?;
    dir.sync_all()?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_parent_dir(_path: &Path) -> io::Result<()> {
    Ok(())
}

fn count_allowed_bits(mask: &[u64], n_vectors: usize) -> usize {
    if n_vectors == 0 {
        return 0;
    }

    let full_words = n_vectors / 64;
    let tail_bits = n_vectors % 64;

    let mut count = mask[..full_words]
        .iter()
        .map(|w| w.count_ones() as usize)
        .sum::<usize>();

    if tail_bits != 0 {
        let tail_mask = (1u64 << tail_bits) - 1;
        count += (mask[full_words] & tail_mask).count_ones() as usize;
    }

    count
}
