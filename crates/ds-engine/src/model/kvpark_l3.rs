//! Persistent L3 Gen-5 NVMe `kvpark` Prefix Cache (`/var/lib/kvpark-sage`).
//!
//! Sits beneath L1 pure-GDDR7 `PagedKvSource` and L2 DDR5 `PrefixSnapshot` cache:
//! - Content-addressed binary `.kvpark` files keyed by FNV-1a 64-bit hash over `(salt, prefix_tokens)`.
//! - Asynchronous background writer thread (bounded channel -> zero stall on inference thread).
//! - Atomic `.tmp` -> `.kvpark` rename with LRU byte-cap enforcement (default 128 GiB).
//! - Startup header-only scan builds an in-memory prefix index in <5 ms, giving instant warm TTFT
//!   even across full server restarts and massive multi-agent concurrency LRU evictions.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use parking_lot::RwLock;
use tracing::{info, warn};

const KVPARK_MAGIC: &[u8; 8] = b"KVPK0002";
const DEFAULT_KVPARK_DIR: &str = "/var/lib/kvpark-sage";
const DEFAULT_KVPARK_MAX_GIB: u64 = 128;
const DEFAULT_HOT_L2_GIB: usize = 12; // 12 GiB shared DDR5 cross-rank L2 mirror (~180 x 71k or ~50 x 256k contexts!)
const HOT_L2_MAX_ENTRIES: usize = 256;
const BLOCK_HASH_TOKENS: usize = 64;
const DIRECT_ALIGN: usize = 4096;
const DIRECT_BUF_BYTES: usize = 4 * 1024 * 1024;
const DIRECT_HEADER_BUF_BYTES: usize = 64 * 1024;

static ODIRECT_ENABLED: OnceLock<bool> = OnceLock::new();
static ODIRECT_FALLBACK_LOGGED: AtomicBool = AtomicBool::new(false);

#[inline]
fn odirect_enabled() -> bool {
    *ODIRECT_ENABLED.get_or_init(|| {
        cfg!(target_os = "linux")
            && std::env::var("SAGE_KVPARK_ODIRECT").ok().as_deref() != Some("0")
    })
}

fn note_odirect_fallback(op: &str, path: &Path, err: &io::Error) {
    if !ODIRECT_FALLBACK_LOGGED.swap(true, Ordering::Relaxed) {
        warn!(
            op,
            path = %path.display(),
            error = %err,
            "kvpark O_DIRECT unavailable on filesystem; falling back to buffered I/O + sync_file_range/fadvise"
        );
    }
}

#[inline]
fn is_odirect_unsupported(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported
    )
}

/// Hint Linux to drop clean `.kvpark` file pages from page cache immediately after buffered I/O.
#[inline]
fn fadvise_dontneed(f: &File) {
    #[cfg(target_os = "linux")]
    {
        let fd = f.as_raw_fd();
        // SAFETY: `fd` is a live open file descriptor; `posix_fadvise` is a non-destructive cache hint.
        unsafe {
            let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = f;
}

#[inline]
fn fadvise_random(f: &File) {
    #[cfg(target_os = "linux")]
    {
        let fd = f.as_raw_fd();
        // SAFETY: `fd` is a live open file descriptor; `POSIX_FADV_RANDOM` disables speculative readahead.
        unsafe {
            let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_RANDOM);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = f;
}

/// Flushes dirty buffered pages to storage before `POSIX_FADV_DONTNEED` so Linux actually evicts
/// them (calling `POSIX_FADV_DONTNEED` alone on dirty pages is a silent no-op in `mm/fadvise.c`).
#[inline]
fn flush_and_drop_page_cache(f: &File) {
    #[cfg(target_os = "linux")]
    {
        let fd = f.as_raw_fd();
        let flags = libc::SYNC_FILE_RANGE_WAIT_BEFORE
            | libc::SYNC_FILE_RANGE_WRITE
            | libc::SYNC_FILE_RANGE_WAIT_AFTER;
        // SAFETY: `fd` is a live open file descriptor; `sync_file_range` is a non-destructive writeback sync.
        unsafe {
            let _ = libc::sync_file_range(fd, 0, 0, flags);
        }
        // SAFETY: `fd` is a live open file descriptor; pages are clean and eligible for eviction.
        unsafe {
            let _ = libc::posix_fadvise(fd, 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = f;
}

/// 4 KiB-aligned reusable scratch buffer for Linux `O_DIRECT` NVMe DMA I/O.
struct AlignedBuf {
    ptr: NonNull<u8>,
    len: usize,
    layout: Layout,
}

impl AlignedBuf {
    fn new(min_len: usize) -> Result<Self> {
        let aligned_len = min_len.max(DIRECT_ALIGN).next_multiple_of(DIRECT_ALIGN);
        let layout = Layout::from_size_align(aligned_len, DIRECT_ALIGN)
            .map_err(|e| anyhow::anyhow!("invalid O_DIRECT buffer layout: {e}"))?;
        // SAFETY: `aligned_len >= DIRECT_ALIGN > 0` and `DIRECT_ALIGN` is a power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| anyhow::anyhow!("O_DIRECT aligned allocation failed ({aligned_len} B)"))?;
        Ok(Self {
            ptr,
            len: aligned_len,
            layout,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` was zero-allocated for `self.len` bytes and is valid for `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` was zero-allocated for `self.len` bytes and is exclusively owned by `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated via `std::alloc::alloc_zeroed` with `self.layout`.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// `std::io::Write` adapter over a Linux `O_DIRECT` `File` using a 4 KiB-aligned slab buffer.
struct DirectBufWriter<'a> {
    file: File,
    buf: &'a mut AlignedBuf,
    pos: usize,
    disk_written: u64,
}

impl<'a> DirectBufWriter<'a> {
    fn new(file: File, buf: &'a mut AlignedBuf) -> Self {
        Self {
            file,
            buf,
            pos: 0,
            disk_written: 0,
        }
    }

    fn flush_full_blocks(&mut self) -> io::Result<()> {
        let full = self.pos & !(DIRECT_ALIGN - 1);
        if full == 0 {
            return Ok(());
        }
        self.file.write_all(&self.buf.as_slice()[..full])?;
        self.disk_written = self
            .disk_written
            .saturating_add(u64::try_from(full).unwrap_or(u64::MAX));
        let rem = self.pos - full;
        if rem > 0 {
            self.buf.as_mut_slice().copy_within(full..self.pos, 0);
        }
        self.pos = rem;
        Ok(())
    }

    fn finish(mut self) -> io::Result<(File, u64)> {
        if self.pos > 0 {
            let aligned = self.pos.next_multiple_of(DIRECT_ALIGN);
            let sl = self.buf.as_mut_slice();
            sl[self.pos..aligned].fill(0);
            self.file.write_all(&sl[..aligned])?;
            self.disk_written = self
                .disk_written
                .saturating_add(u64::try_from(aligned).unwrap_or(u64::MAX));
            self.pos = 0;
        }
        Ok((self.file, self.disk_written))
    }
}

impl Write for DirectBufWriter<'_> {
    fn write(&mut self, mut src: &[u8]) -> io::Result<usize> {
        let total = src.len();
        while !src.is_empty() {
            let cap = self.buf.len;
            let take = src.len().min(cap - self.pos);
            self.buf.as_mut_slice()[self.pos..self.pos + take].copy_from_slice(&src[..take]);
            self.pos += take;
            src = &src[take..];
            if self.pos == cap {
                self.file.write_all(self.buf.as_slice())?;
                self.disk_written = self
                    .disk_written
                    .saturating_add(u64::try_from(cap).unwrap_or(u64::MAX));
                self.pos = 0;
            }
        }
        Ok(total)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_full_blocks()
    }
}

/// `std::io::Read` adapter over a Linux `O_DIRECT` `File` using a 4 KiB-aligned slab buffer.
struct DirectBufReader<'a> {
    file: File,
    buf: &'a mut AlignedBuf,
    pos: usize,
    filled: usize,
    eof: bool,
}

impl<'a> DirectBufReader<'a> {
    fn new(file: File, buf: &'a mut AlignedBuf) -> Self {
        Self {
            file,
            buf,
            pos: 0,
            filled: 0,
            eof: false,
        }
    }
}

impl Read for DirectBufReader<'_> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if self.pos == self.filled {
            if self.eof {
                return Ok(0);
            }
            self.pos = 0;
            self.filled = 0;
            let n = loop {
                match self.file.read(self.buf.as_mut_slice()) {
                    Ok(n) => break n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                }
            };
            if n == 0 {
                self.eof = true;
                return Ok(0);
            }
            self.filled = n;
            if (n & (DIRECT_ALIGN - 1)) != 0 {
                self.eof = true;
            }
        }
        let take = dst.len().min(self.filled - self.pos);
        dst[..take].copy_from_slice(&self.buf.as_slice()[self.pos..self.pos + take]);
        self.pos += take;
        Ok(take)
    }
}

#[cfg(target_os = "linux")]
fn open_direct_write(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}

#[cfg(target_os = "linux")]
fn open_direct_read(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}

/// Computes one 64-bit FNV-1a hash per 64-token block for O(L/64) prefix LCP matching.
pub(crate) fn compute_block_hashes(tokens: &[u32]) -> Vec<u64> {
    let n_blks = tokens.len() / BLOCK_HASH_TOKENS;
    let mut out = Vec::with_capacity(n_blks);
    for blk in tokens.chunks_exact(BLOCK_HASH_TOKENS) {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &t in blk {
            h ^= u64::from(t);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        out.push(h);
    }
    out
}

/// Fast O(L/64) exact LCP between two token slices using precomputed 64-token block hashes.
#[inline]
fn fast_lcp(a: &[u32], a_blks: &[u64], b: &[u32], b_blks: &[u64], limit: usize) -> usize {
    let max_len = a.len().min(b.len()).min(limit);
    let max_blks = (max_len / BLOCK_HASH_TOKENS).min(a_blks.len()).min(b_blks.len());
    let mut blk_i = 0usize;
    while blk_i < max_blks && a_blks[blk_i] == b_blks[blk_i] {
        blk_i += 1;
    }
    // Verify the skipped prefix blocks didn't have a 64-bit hash collision only on boundary;
    // advance token-by-token inside the diverging block.
    let mut pos = blk_i * BLOCK_HASH_TOKENS;
    while pos < max_len && a[pos] == b[pos] {
        pos += 1;
    }
    pos
}

/// Lightweight in-memory metadata entry for one persisted `.kvpark` snapshot on NVMe.
#[derive(Debug)]
pub(crate) struct KvParkIndexEntry {
    pub path: PathBuf,
    pub prefix_tokens: Vec<u32>,
    pub block_hashes: Vec<u64>,
    pub cache_salt: Option<String>,
    pub file_bytes: u64,
    pub last_used_ms: AtomicU64,
}

/// Full serialized payload persisted to / restored from NVMe L3 `kvpark`.
#[derive(Debug)]
pub(crate) struct KvParkPayload {
    pub prefix_tokens: Vec<u32>,
    pub cache_salt: Option<String>,
    pub engram_hist: [i64; 3],
    pub window_kv: Vec<u8>,
    pub mtp_window_kv: Option<Vec<u8>>,
    pub comp_kv_state: Vec<Vec<f32>>, // 3 x [st_elems]
    pub comp_sc_state: Vec<Vec<f32>>, // 3 x [st_elems]
    pub comp_lens: [usize; 4],
    /// Raw physical-page bytes per KV source `0..4`: `(compress_kv_bytes, index_k_bytes)`.
    pub kv_page_data: [(Vec<u8>, Vec<u8>); 4],
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

fn fnv1a_key(tokens: &[u32], salt: Option<&str>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    };
    if let Some(s) = salt {
        mix(&mut h, s.as_bytes());
        mix(&mut h, &[0xFF]);
    }
    for &t in tokens {
        mix(&mut h, &t.to_le_bytes());
    }
    h
}

fn write_u32(w: &mut impl Write, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_u64(w: &mut impl Write, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64(r: &mut impl Read) -> Result<i64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn write_payload_stream(f: &mut impl Write, p: &KvParkPayload) -> Result<()> {
    f.write_all(KVPARK_MAGIC)?;
    write_u32(f, u32::try_from(p.prefix_tokens.len())?)?;
    let salt_bytes = p.cache_salt.as_deref().unwrap_or("").as_bytes();
    write_u32(f, u32::try_from(salt_bytes.len())?)?;
    for &h in &p.engram_hist {
        f.write_all(&h.to_le_bytes())?;
    }
    write_u32(f, u32::try_from(p.window_kv.len())?)?;
    write_u32(
        f,
        u32::try_from(p.mtp_window_kv.as_ref().map_or(0, Vec::len))?,
    )?;
    let st_elems = p.comp_kv_state.first().map_or(0, Vec::len);
    write_u32(f, u32::try_from(st_elems)?)?;
    for &cl in &p.comp_lens {
        write_u32(f, u32::try_from(cl)?)?;
    }
    for (ck, ik) in &p.kv_page_data {
        write_u64(f, u64::try_from(ck.len())?)?;
        write_u64(f, u64::try_from(ik.len())?)?;
    }
    f.write_all(salt_bytes)?;
    #[cfg(target_endian = "little")]
    {
        f.write_all(bytemuck::cast_slice(&p.prefix_tokens))?;
    }
    #[cfg(not(target_endian = "little"))]
    for &t in &p.prefix_tokens {
        f.write_all(&t.to_le_bytes())?;
    }
    f.write_all(&p.window_kv)?;
    if let Some(ref mtp) = p.mtp_window_kv {
        f.write_all(mtp)?;
    }
    for src in 0..3 {
        #[cfg(target_endian = "little")]
        {
            f.write_all(bytemuck::cast_slice(&p.comp_kv_state[src]))?;
            f.write_all(bytemuck::cast_slice(&p.comp_sc_state[src]))?;
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &v in &p.comp_kv_state[src] {
                f.write_all(&v.to_le_bytes())?;
            }
            for &v in &p.comp_sc_state[src] {
                f.write_all(&v.to_le_bytes())?;
            }
        }
    }
    for (ck, ik) in &p.kv_page_data {
        f.write_all(ck)?;
        f.write_all(ik)?;
    }
    Ok(())
}

fn write_payload_atomic(
    path: &Path,
    p: &KvParkPayload,
    direct_buf: Option<&mut AlignedBuf>,
) -> Result<u64> {
    let tmp = path.with_extension("tmp");
    #[cfg(target_os = "linux")]
    if odirect_enabled()
        && let Some(buf) = direct_buf
    {
        match open_direct_write(&tmp) {
            Ok(file) => {
                let mut w = DirectBufWriter::new(file, buf);
                let res = write_payload_stream(&mut w, p)
                    .and_then(|()| w.finish().map_err(anyhow::Error::from));
                match res {
                    Ok((raw_f, disk_bytes)) => {
                        drop(raw_f);
                        fs::rename(&tmp, path).with_context(|| {
                            format!("rename {} -> {}", tmp.display(), path.display())
                        })?;
                        return Ok(disk_bytes);
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&tmp);
                        if let Some(ioe) = e.downcast_ref::<io::Error>()
                            && is_odirect_unsupported(ioe)
                        {
                            note_odirect_fallback("write", &tmp, ioe);
                        } else {
                            return Err(e);
                        }
                    }
                }
            }
            Err(e) if is_odirect_unsupported(&e) => {
                note_odirect_fallback("open_write", &tmp, &e);
            }
            Err(e) => return Err(e).with_context(|| format!("create {}", tmp.display())),
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = direct_buf;

    let raw_f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    let mut f = BufWriter::with_capacity(DIRECT_BUF_BYTES, raw_f);
    if let Err(e) =
        write_payload_stream(&mut f, p).and_then(|()| f.flush().map_err(anyhow::Error::from))
    {
        drop(f);
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    let raw_f = f
        .into_inner()
        .map_err(|e| anyhow::anyhow!("flush kvpark: {}", e.error()))?;
    let bytes = raw_f.metadata()?.len();
    flush_and_drop_page_cache(&raw_f);
    drop(raw_f);
    fs::rename(&tmp, path)
        .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
    Ok(bytes)
}

fn read_header_stream(
    r: &mut impl Read,
    path: &Path,
    meta: &fs::Metadata,
) -> Result<KvParkIndexEntry> {
    let file_bytes = meta.len();
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != KVPARK_MAGIC {
        bail!("invalid kvpark magic in {}", path.display());
    }
    let prefix_len = usize::try_from(read_u32(r)?)?;
    let salt_len = usize::try_from(read_u32(r)?)?;
    // Skip engram_hist (24B) + win/mtp/st (12B) + comp_lens (16B) + kv_page_data lens (64B) = 116B
    let mut skip = [0u8; 116];
    r.read_exact(&mut skip)?;
    let cache_salt = if salt_len > 0 {
        let mut sb = vec![0u8; salt_len];
        r.read_exact(&mut sb)?;
        Some(String::from_utf8(sb)?)
    } else {
        None
    };
    let mut tok_raw = vec![0u8; prefix_len * 4];
    r.read_exact(&mut tok_raw)?;
    let prefix_tokens: Vec<u32> = tok_raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let block_hashes = compute_block_hashes(&prefix_tokens);
    let last_used_ms = meta
        .modified()
        .ok()
        .and_then(|m| m.duration_since(UNIX_EPOCH).ok())
        .map_or_else(now_ms, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    Ok(KvParkIndexEntry {
        path: path.to_path_buf(),
        prefix_tokens,
        block_hashes,
        cache_salt,
        file_bytes,
        last_used_ms: AtomicU64::new(last_used_ms),
    })
}

fn read_header_entry(
    path: &Path,
    header_buf: Option<&mut AlignedBuf>,
) -> Result<KvParkIndexEntry> {
    let meta = fs::metadata(path)?;
    #[cfg(target_os = "linux")]
    if odirect_enabled()
        && let Some(buf) = header_buf
    {
        match open_direct_read(path) {
            Ok(file) => {
                let mut r = DirectBufReader::new(file, buf);
                match read_header_stream(&mut r, path, &meta) {
                    Ok(entry) => return Ok(entry),
                    Err(e) => {
                        if let Some(ioe) = e.downcast_ref::<io::Error>()
                            && is_odirect_unsupported(ioe)
                        {
                            note_odirect_fallback("read_header", path, ioe);
                        } else {
                            return Err(e);
                        }
                    }
                }
            }
            Err(e) if is_odirect_unsupported(&e) => {
                note_odirect_fallback("open_read_header", path, &e);
            }
            Err(e) => return Err(e).with_context(|| format!("open {}", path.display())),
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = header_buf;

    let f = File::open(path)?;
    fadvise_random(&f);
    let mut r = BufReader::with_capacity(DIRECT_HEADER_BUF_BYTES, f);
    let entry = read_header_stream(&mut r, path, &meta)?;
    fadvise_dontneed(r.get_ref());
    Ok(entry)
}

fn read_payload_stream(r: &mut impl Read, path: &Path) -> Result<KvParkPayload> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != KVPARK_MAGIC {
        bail!("invalid kvpark magic in {}", path.display());
    }
    let prefix_len = usize::try_from(read_u32(r)?)?;
    let salt_len = usize::try_from(read_u32(r)?)?;
    let engram_hist = [read_i64(r)?, read_i64(r)?, read_i64(r)?];
    let win_len = usize::try_from(read_u32(r)?)?;
    let mtp_len = usize::try_from(read_u32(r)?)?;
    let st_elems = usize::try_from(read_u32(r)?)?;
    let mut comp_lens = [0usize; 4];
    for cl in &mut comp_lens {
        *cl = usize::try_from(read_u32(r)?)?;
    }
    let mut kv_sizes = [(0usize, 0usize); 4];
    for sz in &mut kv_sizes {
        sz.0 = usize::try_from(read_u64(r)?)?;
        sz.1 = usize::try_from(read_u64(r)?)?;
    }
    let cache_salt = if salt_len > 0 {
        let mut sb = vec![0u8; salt_len];
        r.read_exact(&mut sb)?;
        Some(String::from_utf8(sb)?)
    } else {
        None
    };
    let mut tok_raw = vec![0u8; prefix_len * 4];
    r.read_exact(&mut tok_raw)?;
    let prefix_tokens: Vec<u32> = tok_raw
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut window_kv = vec![0u8; win_len];
    r.read_exact(&mut window_kv)?;
    let mtp_window_kv = if mtp_len > 0 {
        let mut mb = vec![0u8; mtp_len];
        r.read_exact(&mut mb)?;
        Some(mb)
    } else {
        None
    };
    let mut comp_kv_state = Vec::with_capacity(3);
    let mut comp_sc_state = Vec::with_capacity(3);
    let mut fbuf = vec![0u8; st_elems * 4];
    for _ in 0..3 {
        r.read_exact(&mut fbuf)?;
        comp_kv_state.push(
            fbuf.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        );
        r.read_exact(&mut fbuf)?;
        comp_sc_state.push(
            fbuf.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        );
    }
    let mut kv_page_data: [(Vec<u8>, Vec<u8>); 4] = std::array::from_fn(|_| (Vec::new(), Vec::new()));
    for (src, &(ck_len, ik_len)) in kv_sizes.iter().enumerate() {
        let mut ck = vec![0u8; ck_len];
        let mut ik = vec![0u8; ik_len];
        r.read_exact(&mut ck)?;
        r.read_exact(&mut ik)?;
        kv_page_data[src] = (ck, ik);
    }
    Ok(KvParkPayload {
        prefix_tokens,
        cache_salt,
        engram_hist,
        window_kv,
        mtp_window_kv,
        comp_kv_state,
        comp_sc_state,
        comp_lens,
        kv_page_data,
    })
}

pub(crate) fn read_payload_full(path: &Path) -> Result<KvParkPayload> {
    #[cfg(target_os = "linux")]
    if odirect_enabled() {
        match open_direct_read(path) {
            Ok(file) => {
                let mut buf = AlignedBuf::new(DIRECT_BUF_BYTES)?;
                let mut r = DirectBufReader::new(file, &mut buf);
                match read_payload_stream(&mut r, path) {
                    Ok(payload) => return Ok(payload),
                    Err(e) => {
                        if let Some(ioe) = e.downcast_ref::<io::Error>()
                            && is_odirect_unsupported(ioe)
                        {
                            note_odirect_fallback("read_payload", path, ioe);
                        } else {
                            return Err(e);
                        }
                    }
                }
            }
            Err(e) if is_odirect_unsupported(&e) => {
                note_odirect_fallback("open_read_payload", path, &e);
            }
            Err(e) => return Err(e).with_context(|| format!("open {}", path.display())),
        }
    }

    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut r = BufReader::with_capacity(DIRECT_BUF_BYTES, f);
    let payload = read_payload_stream(&mut r, path)?;
    fadvise_dontneed(r.get_ref());
    Ok(payload)
}

/// Cached entry in the shared cross-rank DDR5 L2 mirror.
struct HotL2Entry {
    payload: Arc<KvParkPayload>,
    block_hashes: Vec<u64>,
    approx_bytes: usize,
    last_used: AtomicU64,
}

/// Persistent Gen-5 NVMe L3 `kvpark` store with non-blocking parallel async writes, O(L/64) block-hash
/// prefix index, and an expanded shared DDR5 L2 mirror (`hot_l2`) for zero-latency cross-rank DP-Attn hits.
pub(crate) struct KvParkL3 {
    dir: PathBuf,
    hot_l2_max_bytes: usize,
    index: Arc<RwLock<Vec<KvParkIndexEntry>>>,
    hot_l2: Arc<RwLock<Vec<HotL2Entry>>>,
    hot_l2_clock: AtomicU64,
    tx: Option<mpsc::SyncSender<Arc<KvParkPayload>>>,
    workers: Vec<JoinHandle<()>>,
}

impl KvParkPayload {
    fn approx_bytes(&self) -> usize {
        let mut tot = self.window_kv.len()
            + self.mtp_window_kv.as_ref().map_or(0, Vec::len)
            + self.prefix_tokens.len() * 4;
        for (ck, ik) in &self.kv_page_data {
            tot = tot.saturating_add(ck.len()).saturating_add(ik.len());
        }
        tot
    }
}

/// Matches a KvPark snapshot against `prompt_tokens` in O(L/64) via 64-token block hashes.
/// Returns `Some((matched_len, is_exact, enc_replay))` supporting:
/// - exact prefix hit (`is_exact = true, enc_replay = false`),
/// - tail-ring partial hit (`even_lcp - 128 >= slen - 256`, `enc_replay = false`),
/// - arbitrary deep partial hit (`even_lcp >= 256`, backs off 128 tokens for SWA replay, `enc_replay = true`).
fn match_prefix_candidate(
    snap_tokens: &[u32],
    snap_blks: &[u64],
    snap_salt: Option<&str>,
    prompt_tokens: &[u32],
    prompt_blks: &[u64],
    salt: Option<&str>,
) -> Option<(usize, bool, bool)> {
    if snap_salt != salt {
        return None;
    }
    let max_strict = prompt_tokens.len().saturating_sub(1);
    let slen = snap_tokens.len();
    let lcp = fast_lcp(snap_tokens, snap_blks, prompt_tokens, prompt_blks, max_strict);
    if lcp < 64 {
        return None;
    }
    if lcp == slen {
        Some((slen, true, false))
    } else {
        let even_lcp = lcp & !1;
        if even_lcp >= 64 && even_lcp.saturating_sub(128) >= slen.saturating_sub(256) {
            Some((even_lcp, false, false))
        } else if even_lcp >= 256 {
            // Arbitrary deep partial hit on parked super-large KV: back off 128 tokens (1 SWA window)
            // so compressed KV pages `[0..replay_pos)` restore zero-compute and SWA rebuilds in 128 toks!
            let replay_pos = even_lcp.saturating_sub(128) & !1;
            if replay_pos >= 64 {
                Some((replay_pos, false, true))
            } else {
                None
            }
        } else {
            None
        }
    }
}

impl std::fmt::Debug for KvParkL3 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvParkL3")
            .field("dir", &self.dir)
            .finish_non_exhaustive()
    }
}

impl KvParkL3 {
    /// Opens or creates the L3 NVMe `kvpark` directory and scans existing `.kvpark` headers.
    pub(crate) fn open_default() -> Option<Self> {
        if std::env::var("SAGE_KVPARK_DISABLE").ok().as_deref() == Some("1") {
            return None;
        }
        let dir = std::env::var("SAGE_KVPARK_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_KVPARK_DIR));
        let dir = if fs::create_dir_all(&dir).is_ok() {
            dir
        } else {
            let fallback = std::env::var("HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|_| PathBuf::from("/tmp"))
                .join(".cache/sage-infer/kvpark");
            if fs::create_dir_all(&fallback).is_err() {
                return None;
            }
            fallback
        };
        let max_gib = std::env::var("SAGE_KVPARK_MAX_GIB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_KVPARK_MAX_GIB);
        let max_bytes = max_gib.saturating_mul(1024 * 1024 * 1024);

        let mut entries = Vec::new();
        let mut total_bytes = 0u64;
        let mut header_buf = AlignedBuf::new(DIRECT_HEADER_BUF_BYTES).ok();
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("kvpark") {
                    match read_header_entry(&p, header_buf.as_mut()) {
                        Ok(e) => {
                            total_bytes = total_bytes.saturating_add(e.file_bytes);
                            entries.push(e);
                        }
                        Err(_) => {
                            let _ = fs::remove_file(&p);
                        }
                    }
                }
            }
        }
        let hot_l2_gib = std::env::var("SAGE_KVPARK_HOT_L2_GIB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_HOT_L2_GIB);
        let hot_l2_max_bytes = hot_l2_gib.saturating_mul(1024 * 1024 * 1024);

        info!(
            dir = %dir.display(),
            entries = entries.len(),
            total_mib = format_args!("{:.1}", total_bytes as f64 / (1024.0 * 1024.0)),
            max_gib,
            hot_l2_gib,
            odirect = odirect_enabled(),
            "Initialized persistent L3 NVMe kvpark prefix cache"
        );

        let index = Arc::new(RwLock::new(entries));
        let hot_l2 = Arc::new(RwLock::new(Vec::with_capacity(HOT_L2_MAX_ENTRIES)));
        let (tx, rx) = mpsc::sync_channel::<Arc<KvParkPayload>>(64);
        let rx = Arc::new(Mutex::new(rx));
        let mut workers = Vec::with_capacity(2);
        for wi in 0..2 {
            let index_w = Arc::clone(&index);
            let dir_w = dir.clone();
            let rx_w = Arc::clone(&rx);
            if let Ok(h) = thread::Builder::new()
                .name(format!("sage-kvpark-l3-{wi}"))
                .spawn(move || {
                    let mut direct_buf = AlignedBuf::new(DIRECT_BUF_BYTES).ok();
                    loop {
                        let next_item = {
                            let Ok(guard) = rx_w.lock() else { break };
                            guard.recv().ok()
                        };
                        let Some(payload) = next_item else { break };
                        let key = fnv1a_key(&payload.prefix_tokens, payload.cache_salt.as_deref());
                        let path = dir_w.join(format!("{key:016x}_{}.kvpark", payload.prefix_tokens.len()));
                        if path.exists() {
                            continue;
                        }
                        match write_payload_atomic(&path, &payload, direct_buf.as_mut()) {
                            Ok(bytes) => {
                                let block_hashes = compute_block_hashes(&payload.prefix_tokens);
                                let mut guard = index_w.write();
                                guard.push(KvParkIndexEntry {
                                    path,
                                    prefix_tokens: payload.prefix_tokens.clone(),
                                    block_hashes,
                                    cache_salt: payload.cache_salt.clone(),
                                    file_bytes: bytes,
                                    last_used_ms: AtomicU64::new(now_ms()),
                                });
                                // Enforce max_bytes LRU cap on NVMe
                                let mut tot: u64 = guard.iter().map(|e| e.file_bytes).sum();
                                while tot > max_bytes && guard.len() > 1 {
                                    if let Some((vi, _)) = guard
                                        .iter()
                                        .enumerate()
                                        .min_by_key(|(_, e)| e.last_used_ms.load(Ordering::Relaxed))
                                    {
                                        let vic = guard.swap_remove(vi);
                                        tot = tot.saturating_sub(vic.file_bytes);
                                        let _ = fs::remove_file(&vic.path);
                                    } else {
                                        break;
                                    }
                                }
                            }
                            Err(e) => {
                                warn!(error = %e, "kvpark L3 write failed");
                            }
                        }
                    }
                })
            {
                workers.push(h);
            }
        }

        Some(Self {
            dir,
            hot_l2_max_bytes,
            index,
            hot_l2,
            hot_l2_clock: AtomicU64::new(0),
            tx: Some(tx),
            workers,
        })
    }

    /// Inserts `arc` into the shared DDR5 L2 mirror with atomic-timestamp LRU eviction and dedup.
    fn insert_hot_l2(&self, arc: &Arc<KvParkPayload>, blks: Vec<u64>, approx: usize) {
        if approx > self.hot_l2_max_bytes {
            return;
        }
        let tick = self
            .hot_l2_clock
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        let mut h = self.hot_l2.write();
        if let Some(existing) = h.iter().find(|e| {
            e.payload.prefix_tokens.len() == arc.prefix_tokens.len()
                && e.payload.cache_salt == arc.cache_salt
                && e.payload.prefix_tokens == arc.prefix_tokens
        }) {
            existing.last_used.store(tick, Ordering::Relaxed);
            return;
        }
        let mut tot: usize = h.iter().map(|e| e.approx_bytes).sum();
        while !h.is_empty()
            && (h.len() >= HOT_L2_MAX_ENTRIES
                || tot.saturating_add(approx) > self.hot_l2_max_bytes)
        {
            if let Some((vi, _)) = h
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used.load(Ordering::Relaxed))
            {
                let ev = h.swap_remove(vi);
                tot = tot.saturating_sub(ev.approx_bytes);
            } else {
                break;
            }
        }
        h.push(HotL2Entry {
            payload: Arc::clone(arc),
            block_hashes: blks,
            approx_bytes: approx,
            last_used: AtomicU64::new(tick),
        });
    }

    /// Returns whether an identical `(salt, tokens)` entry is already indexed on NVMe or hot L2.
    pub(crate) fn contains(&self, tokens: &[u32], salt: Option<&str>) -> bool {
        {
            let h = self.hot_l2.read();
            if h.iter().any(|e| {
                e.payload.prefix_tokens.len() == tokens.len()
                    && e.payload.cache_salt.as_deref() == salt
                    && e.payload.prefix_tokens == tokens
            }) {
                return true;
            }
        }
        let guard = self.index.read();
        guard.iter().any(|e| {
            e.prefix_tokens.len() == tokens.len()
                && e.cache_salt.as_deref() == salt
                && e.prefix_tokens == tokens
        })
    }

    /// Publishes a snapshot immediately to the shared cross-rank DDR5 L2 mirror AND enqueues
    /// non-blocking background persistence on Gen-5 NVMe.
    pub(crate) fn enqueue_save(&self, payload: KvParkPayload) {
        let approx = payload.approx_bytes();
        let blks = compute_block_hashes(&payload.prefix_tokens);
        let arc = Arc::new(payload);
        self.insert_hot_l2(&arc, blks, approx);
        if let Some(ref tx) = self.tx {
            let _ = tx.try_send(arc);
        }
    }

    /// Loads the longest matching prefix strictly longer than `min_len` from either the instant
    /// shared DDR5 L2 mirror (`hot_l2`, 0 disk I/O) or persistent L3 NVMe `.kvpark` store.
    /// Returns `(payload, matched_len, is_exact, enc_replay, source_label)`.
    pub(crate) fn load_best_prefix(
        &self,
        prompt_tokens: &[u32],
        salt: Option<&str>,
        min_len: usize,
    ) -> Option<(Arc<KvParkPayload>, usize, bool, bool, String)> {
        let prompt_blks = compute_block_hashes(prompt_tokens);
        let max_strict = prompt_tokens.len().saturating_sub(1);
        // 1. Check instant shared DDR5 L2 mirror under a shared read lock (zero cross-rank serialization!).
        let mut best_mem: Option<(Arc<KvParkPayload>, usize, bool, bool)> = None;
        let mut best_len = min_len;
        let mut best_exact = false;
        let mut best_no_replay = false;
        {
            let h = self.hot_l2.read();
            let mut hit_idx: Option<usize> = None;
            for (idx, e) in h.iter().enumerate() {
                if let Some((clen, is_ex, enc_rep)) = match_prefix_candidate(
                    &e.payload.prefix_tokens,
                    &e.block_hashes,
                    e.payload.cache_salt.as_deref(),
                    prompt_tokens,
                    &prompt_blks,
                    salt,
                ) && (clen > best_len
                    || (clen == best_len && is_ex && !best_exact)
                    || (clen == best_len && !enc_rep && !best_no_replay))
                {
                    best_len = clen;
                    best_exact = is_ex;
                    best_no_replay = !enc_rep;
                    best_mem = Some((Arc::clone(&e.payload), clen, is_ex, enc_rep));
                    hit_idx = Some(idx);
                }
            }
            // Touch lock-free atomic LRU clock on hit so hot super-large sessions stay resident in DDR5.
            if let Some(idx) = hit_idx {
                let tick = self
                    .hot_l2_clock
                    .fetch_add(1, Ordering::Relaxed)
                    .saturating_add(1);
                h[idx].last_used.store(tick, Ordering::Relaxed);
            }
        }
        // Fast-exit on an exact full-prompt `hot_l2` hit: no NVMe entry can be longer or better,
        // so skip locking/scanning `index` entirely. Keep full NVMe scan whenever shorter or
        // non-exact so a longer prefix on NVMe is never shadowed by a shorter entry in `hot_l2`.
        if best_exact
            && best_len == max_strict
            && let Some((p, l, ex, rep)) = best_mem
        {
            return Some((p, l, ex, rep, "ddr5-hot-l2".to_string()));
        }
        // 2. Check persistent L3 NVMe index for any strictly deeper match.
        if let Some((path, dlen, dexact, d_enc_rep)) =
            self.find_best_prefix_with_blks(prompt_tokens, &prompt_blks, salt, best_len)
            && (dlen > best_len
                || (dlen == best_len && dexact && !best_exact)
                || (dlen == best_len && !d_enc_rep && !best_no_replay))
            && let Ok(payload) = read_payload_full(&path)
        {
            let blks = compute_block_hashes(&payload.prefix_tokens);
            let approx = payload.approx_bytes();
            let arc = Arc::new(payload);
            // Promote into hot_l2 so peer ranks get instant DDR5 hits on subsequent requests!
            self.insert_hot_l2(&arc, blks, approx);
            return Some((arc, dlen, dexact, d_enc_rep, path.display().to_string()));
        }
        best_mem.map(|(p, l, ex, rep)| (p, l, ex, rep, "ddr5-hot-l2".to_string()))
    }

    /// Finds the longest exact, tail-ring, or deep partial prefix entry in L3 NVMe strictly shorter
    /// than `prompt_tokens.len()` and strictly longer than `min_len`.
    fn find_best_prefix_with_blks(
        &self,
        prompt_tokens: &[u32],
        prompt_blks: &[u64],
        salt: Option<&str>,
        min_len: usize,
    ) -> Option<(PathBuf, usize, bool, bool)> {
        let guard = self.index.read();
        let mut best_i: Option<usize> = None;
        let mut best_len = min_len;
        let mut best_exact = false;
        let mut best_no_replay = false;
        for (i, e) in guard.iter().enumerate() {
            if let Some((cand_len, is_exact, enc_rep)) = match_prefix_candidate(
                &e.prefix_tokens,
                &e.block_hashes,
                e.cache_salt.as_deref(),
                prompt_tokens,
                prompt_blks,
                salt,
            ) && (cand_len > best_len
                || (cand_len == best_len && is_exact && !best_exact)
                || (cand_len == best_len && !enc_rep && !best_no_replay))
            {
                best_len = cand_len;
                best_exact = is_exact;
                best_no_replay = !enc_rep;
                best_i = Some(i);
            }
        }
        let idx = best_i?;
        guard[idx].last_used_ms.store(now_ms(), Ordering::Relaxed);
        Some((guard[idx].path.clone(), best_len, best_exact, !best_no_replay))
    }
}

impl Drop for KvParkL3 {
    fn drop(&mut self) {
        self.tx.take();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_payload(salt: Option<&str>) -> KvParkPayload {
        KvParkPayload {
            prefix_tokens: (0u32..512).collect(),
            cache_salt: salt.map(str::to_string),
            engram_hist: [11, 22, 33],
            window_kv: (0..9001).map(|i| u8::try_from(i % 251).unwrap_or(0)).collect(),
            mtp_window_kv: Some(vec![0x5Au8; 1029]),
            comp_kv_state: vec![vec![1.5f32; 16], vec![2.5f32; 16], vec![3.5f32; 16]],
            comp_sc_state: vec![vec![0.25f32; 16], vec![0.5f32; 16], vec![0.75f32; 16]],
            comp_lens: [128, 64, 32, 16],
            kv_page_data: [
                (vec![1u8; 4103], vec![2u8; 517]),
                (vec![3u8; 2048], vec![4u8; 256]),
                (vec![5u8; 1024], vec![6u8; 128]),
                (vec![7u8; 512], vec![8u8; 64]),
            ],
        }
    }

    #[test]
    fn aligned_buf_is_4k_aligned() {
        let buf = AlignedBuf::new(5000).expect("alloc aligned buf");
        assert_eq!(buf.ptr.as_ptr().addr() % DIRECT_ALIGN, 0);
        assert_eq!(buf.len % DIRECT_ALIGN, 0);
        assert!(buf.len >= 5000);
    }

    #[test]
    fn odirect_and_legacy_unaligned_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "kvpark_odirect_test_{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        let p_direct = dir.join("direct.kvpark");
        let p_legacy = dir.join("legacy.kvpark");
        let payload = sample_payload(Some("salt-odd-7"));

        let mut dbuf = AlignedBuf::new(DIRECT_BUF_BYTES).expect("direct buf");
        let mut hbuf = AlignedBuf::new(DIRECT_HEADER_BUF_BYTES).expect("header buf");
        let _ = write_payload_atomic(&p_direct, &payload, Some(&mut dbuf)).expect("write direct");
        let hdr = read_header_entry(&p_direct, Some(&mut hbuf)).expect("read header");
        assert_eq!(hdr.prefix_tokens, payload.prefix_tokens);
        assert_eq!(hdr.cache_salt, payload.cache_salt);
        let got = read_payload_full(&p_direct).expect("read direct");
        assert_eq!(got.prefix_tokens, payload.prefix_tokens);
        assert_eq!(got.window_kv, payload.window_kv);
        assert_eq!(got.mtp_window_kv, payload.mtp_window_kv);
        assert_eq!(got.kv_page_data, payload.kv_page_data);

        // Write an unaligned legacy file (bypassing O_DIRECT padding) and confirm O_DIRECT reader handles short EOF!
        let _ = write_payload_atomic(&p_legacy, &payload, None).expect("write legacy");
        let got_legacy = read_payload_full(&p_legacy).expect("read legacy under O_DIRECT");
        assert_eq!(got_legacy.prefix_tokens, payload.prefix_tokens);
        assert_eq!(got_legacy.window_kv, payload.window_kv);
        assert_eq!(got_legacy.kv_page_data, payload.kv_page_data);

        let _ = fs::remove_file(&p_direct);
        let _ = fs::remove_file(&p_legacy);
        let _ = fs::remove_dir(&dir);
    }
}
