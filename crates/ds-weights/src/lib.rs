//! Zero-copy `mmap` safetensors loader and GB300 `HBM3e` / Grace `LPDDR5x` tiered residency planner.
//!
//! DeepSeek-V4.1-Flash-1214 ships as 48 safetensors shards (475.24 GiB, 96,085 tensors):
//! - Dense / attention / shared experts / norms / HC / embed / head (~8.2 GiB) -> `HBM3e` pinned
//! - Hot routed MXFP4 experts (`hw::DEFAULT_HOT_EXPERTS_PER_LAYER` = 330/384 per layer,
//!   231.1 GiB at `18,800,640 B`/expert) -> `HBM3e` pinned
//! - Cold routed MXFP4 experts (54/384 per layer, ~37.8 GiB) -> Grace `LPDDR5x` UVA (NVLink-C2C coherent)
//! - DSpark-5 MTP experts (up to 128/128, ~7.2 GiB) -> `HBM3e` as far as free HBM allows at load
//! - Engram tables (layers 1 & 14, 189.1 GiB) -> Grace `LPDDR5x` mmap/host (0 HBM!)
//!
//! MLA KV is *not* tiered here: it is one ATS-coherent Grace UVA allocation per slot
//! (`ds-engine` `ScratchBuffers::alloc`), 3.12 GiB per 1,048,576-token request, with only the
//! first 8,192 tokens/slot GPU-first-touched into `HBM3e`. See
//! `docs/knowledge/memory-and-expert-residency.md`.

use std::collections::{HashMap, HashSet};
use std::fmt::{self, Debug};
use std::fs::File;
#[cfg(target_os = "linux")]
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(target_os = "linux")]
use std::time::Instant;

unsafe extern "C" {
    fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: i32) -> i32;
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    fn pread(fd: i32, buf: *mut std::ffi::c_void, count: usize, offset: i64) -> isize;
    fn sysconf(name: i32) -> isize;
    fn mincore(addr: *mut std::ffi::c_void, length: usize, vec: *mut u8) -> i32;
}
const MADV_RANDOM: i32 = 1;
const MADV_DONTNEED: i32 = 4;
const SC_PAGESIZE: i32 = 30;
const POSIX_FADV_RANDOM: i32 = 1;
const POSIX_FADV_WILLNEED: i32 = 3;
const POSIX_FADV_DONTNEED: i32 = 4;
/// Only evict non-Engram shard page cache when Grace `MemAvailable` falls below 64 GiB.
/// Preserves warm Linux page cache across reloads (~18-22s saved) while protecting Engram residency.
const PAGE_CACHE_DROP_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024 * 1024;
/// Minimum host `MemAvailable` headroom (`16 GiB`) required above total Engram shard bytes before
/// warming Engram shards into DDR5 page cache so lower-RAM workstations never OOM or thrash swap.
#[cfg(target_os = "linux")]
const ENGRAM_WARM_HEADROOM_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// Read Linux `/proc/meminfo` `MemAvailable:` in bytes (`None` on non-Linux or read error).
#[cfg(target_os = "linux")]
pub fn host_mem_available_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Read Linux `/proc/meminfo` `MemAvailable:` in bytes (`None` on non-Linux targets).
#[cfg(not(target_os = "linux"))]
pub fn host_mem_available_bytes() -> Option<u64> {
    None
}

/// Read Linux `/proc/meminfo` `MemTotal:` in bytes (`None` on non-Linux or read error).
#[cfg(target_os = "linux")]
pub fn host_mem_total_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

/// Read Linux `/proc/meminfo` `MemTotal:` in bytes (`None` on non-Linux targets).
#[cfg(not(target_os = "linux"))]
pub fn host_mem_total_bytes() -> Option<u64> {
    None
}

#[expect(
    clippy::exhaustive_enums,
    reason = "SAGE_PIN_ENGRAM_RAM is a fixed three-state boot policy"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Boot-time DDR5 Engram page-cache warming policy controlled by `SAGE_PIN_ENGRAM_RAM`.
pub enum EngramRamWarmMode {
    /// Disabled (`0`, `false`, `off`, `no`).
    Disabled,
    /// Warm Engram shards on a background thread right after model load (default / `1` / `async`).
    Async,
    /// Block model load until Engram shards are warmed into host RAM (`sync`).
    Sync,
}

fn parse_engram_ram_warm_mode(raw: Option<&str>) -> EngramRamWarmMode {
    match raw {
        Some(v) => {
            let val = v.trim();
            if val == "0"
                || val.eq_ignore_ascii_case("false")
                || val.eq_ignore_ascii_case("off")
                || val.eq_ignore_ascii_case("no")
            {
                EngramRamWarmMode::Disabled
            } else if val.eq_ignore_ascii_case("sync") {
                EngramRamWarmMode::Sync
            } else {
                EngramRamWarmMode::Async
            }
        }
        None => EngramRamWarmMode::Async,
    }
}

/// Parse `SAGE_PIN_ENGRAM_RAM` (default [`EngramRamWarmMode::Async`]).
pub fn engram_ram_warm_mode() -> EngramRamWarmMode {
    let val = std::env::var("SAGE_PIN_ENGRAM_RAM").ok();
    parse_engram_ram_warm_mode(val.as_deref())
}

/// Maximum parallel worker threads for sequential Engram shard warming.
#[cfg(target_os = "linux")]
const ENGRAM_WARM_MAX_WORKERS: usize = 8;
/// Byte granularity (`1 GiB`) used to split Engram shards into parallel sequential ranges.
#[cfg(target_os = "linux")]
const ENGRAM_WARM_CHUNK_BYTES: u64 = 1024 * 1024 * 1024;
/// Per-worker read buffer size (`8 MiB`) for sequential `FileExt::read_at` warming.
#[cfg(target_os = "linux")]
const ENGRAM_WARM_READ_BUF_BYTES: usize = 8 * 1024 * 1024;

#[cfg(target_os = "linux")]
fn warm_engram_chunk_slice(paths: &[(PathBuf, u64)], chunks: &[(usize, u64, u64)]) -> u64 {
    let mut buf = vec![0u8; ENGRAM_WARM_READ_BUF_BYTES];
    let mut local_read = 0u64;
    for &(file_idx, chunk_start, chunk_len) in chunks {
        // Open and close a fresh fd per 1 GiB chunk with `POSIX_FADV_RANDOM` so Linux 7.0
        // MGLRU does not treat a 24 GiB single-fd sequential stream as drop-behind cache.
        let Ok(file) = File::open(&paths[file_idx].0) else {
            continue;
        };
        // SAFETY: `file` is a live open file descriptor; `POSIX_FADV_RANDOM` is an advisory hint.
        unsafe {
            posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
        }
        let mut pos = chunk_start;
        let chunk_end = chunk_start.saturating_add(chunk_len);
        while pos < chunk_end {
            let remaining = chunk_end - pos;
            let to_read = usize::try_from(remaining)
                .unwrap_or(ENGRAM_WARM_READ_BUF_BYTES)
                .min(ENGRAM_WARM_READ_BUF_BYTES);
            match file.read_at(&mut buf[..to_read], pos) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let n_u64 = u64::try_from(n).unwrap_or(0);
                    pos = pos.saturating_add(n_u64);
                    local_read = local_read.saturating_add(n_u64);
                }
            }
        }
    }
    local_read
}

#[cfg(target_os = "linux")]
fn find_missing_engram_chunks(
    paths: &[(PathBuf, u64)],
    chunks: &[(usize, u64, u64)],
) -> Vec<(usize, u64, u64)> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` returns the positive OS page size.
    let ps_raw = unsafe { sysconf(SC_PAGESIZE) };
    let Ok(page_size) = usize::try_from(ps_raw) else {
        return Vec::new();
    };
    if page_size == 0 {
        return Vec::new();
    }
    let mmaps: Vec<Option<Mmap>> = paths
        .iter()
        .map(|(p, _)| {
            let f = File::open(p).ok()?;
            // SAFETY: read-only mapping of immutable safetensors shard file.
            unsafe { Mmap::map(&f).ok() }
        })
        .collect();
    let mut missing = Vec::new();
    let mut vec_buf: Vec<u8> = Vec::new();
    for &(file_idx, chunk_start, chunk_len) in chunks {
        let Some(ref mm) = mmaps[file_idx] else {
            continue;
        };
        let Ok(off) = usize::try_from(chunk_start) else {
            continue;
        };
        let Ok(len) = usize::try_from(chunk_len) else {
            continue;
        };
        if off >= mm.len() || len == 0 {
            continue;
        }
        let clamped_len = len.min(mm.len() - off);
        let n_pages = clamped_len.div_ceil(page_size);
        vec_buf.resize(n_pages, 0);
        // SAFETY: `off <= mm.len()`, so `mm[off..]` is in bounds of the live `Mmap`.
        let base_ptr = mm[off..].as_ptr().cast::<std::ffi::c_void>().cast_mut();
        // SAFETY: `[base_ptr, +clamped_len)` is page-aligned (`chunk_start` is 1 GiB aligned)
        // within the live `Mmap`, and `vec_buf` has `n_pages` bytes.
        let rc = unsafe { mincore(base_ptr, clamped_len, vec_buf.as_mut_ptr()) };
        if rc == 0 {
            let res_pages = vec_buf.iter().filter(|&&b| (b & 1) != 0).count();
            if res_pages.saturating_mul(100) < n_pages.saturating_mul(99) {
                missing.push((file_idx, chunk_start, chunk_len));
            }
        }
    }
    missing
}

/// Sequentially warm Engram safetensors shards into host DDR5 page cache in parallel.
///
/// On Linux, checks `/proc/meminfo` `MemAvailable:` and only warms when
/// `mem_available_bytes >= total_engram_bytes + 16 GiB`, preventing OOM or swap thrashing on
/// lower-RAM machines. Splits large shard files into `1 GiB` byte ranges across up to `8` worker
/// threads, each opening its own per-thread file descriptor (avoiding shared `file_ra_state`
/// contention on Linux 7.0 MGLRU) and using plain `FileExt::read_at` (`8 MiB` buffer), then
/// verifies residency via `mincore` and tops up any missing chunks (up to 2 passes).
///
/// Respects `SAGE_PIN_ENGRAM_RAM` (`0`/`false` disables and returns `(0, 0.0)`).
/// Returns `(bytes_read, elapsed_secs)`.
#[cfg(target_os = "linux")]
pub fn warm_engram_shards_into_ram(paths: &[(PathBuf, u64)]) -> (u64, f64) {
    if engram_ram_warm_mode() == EngramRamWarmMode::Disabled || paths.is_empty() {
        return (0, 0.0);
    }
    let total_engram_bytes = paths
        .iter()
        .map(|(_, sz)| *sz)
        .fold(0u64, u64::saturating_add);
    if total_engram_bytes == 0 {
        return (0, 0.0);
    }
    let Some(mem_avail) = host_mem_available_bytes() else {
        return (0, 0.0);
    };
    if mem_avail < total_engram_bytes.saturating_add(ENGRAM_WARM_HEADROOM_BYTES) {
        return (0, 0.0);
    }

    let mut resolved: Vec<(PathBuf, u64)> = Vec::with_capacity(paths.len());
    for (path, hint_len) in paths {
        let Ok(meta) = std::fs::metadata(path) else {
            continue;
        };
        let actual_len = meta.len();
        let len = if *hint_len > 0 {
            (*hint_len).min(actual_len)
        } else {
            actual_len
        };
        if len == 0 {
            continue;
        }
        resolved.push((path.clone(), len));
    }
    if resolved.is_empty() {
        return (0, 0.0);
    }

    let mut chunks: Vec<(usize, u64, u64)> = Vec::new();
    for (file_idx, (_, len)) in resolved.iter().enumerate() {
        let mut off = 0u64;
        while off < *len {
            let chunk_len = (*len - off).min(ENGRAM_WARM_CHUNK_BYTES);
            chunks.push((file_idx, off, chunk_len));
            off = off.saturating_add(chunk_len);
        }
    }
    if chunks.is_empty() {
        return (0, 0.0);
    }

    let t0 = Instant::now();
    let total_read = AtomicU64::new(0);
    let run_pass = |pass_chunks: &[(usize, u64, u64)]| {
        if pass_chunks.is_empty() {
            return;
        }
        let num_workers = pass_chunks.len().min(ENGRAM_WARM_MAX_WORKERS);
        let base = pass_chunks.len() / num_workers;
        let rem = pass_chunks.len() % num_workers;
        std::thread::scope(|scope| {
            let mut start_idx = 0usize;
            for worker_idx in 0..num_workers {
                let count = base + usize::from(worker_idx < rem);
                let slice = &pass_chunks[start_idx..start_idx + count];
                start_idx += count;
                let resolved_ref = &resolved;
                let total_ref = &total_read;
                let _ = std::thread::Builder::new()
                    .name(format!("engram-warm-{worker_idx}"))
                    .spawn_scoped(scope, move || {
                        let local_read = warm_engram_chunk_slice(resolved_ref, slice);
                        total_ref.fetch_add(local_read, Ordering::Relaxed);
                    });
            }
        });
    };

    run_pass(&chunks);
    // Verify via `mincore` and re-warm any chunks evicted during concurrent boot activity.
    // Pause briefly between missing-only top-up passes so Linux MGLRU settles before filling gaps.
    for _ in 0..4 {
        let missing = find_missing_engram_chunks(&resolved, &chunks);
        if missing.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1_500));
        run_pass(&missing);
    }

    (total_read.load(Ordering::Relaxed), t0.elapsed().as_secs_f64())
}

/// Measure the percentage (`0.0..=100.0`) of Engram shard pages currently resident in host RAM
/// via Linux `mincore`.
#[cfg(target_os = "linux")]
pub fn engram_residency_pct(paths: &[(PathBuf, u64)]) -> f64 {
    // SAFETY: `sysconf(_SC_PAGESIZE)` returns the positive OS page size.
    let ps_raw = unsafe { sysconf(SC_PAGESIZE) };
    let Ok(page_size) = usize::try_from(ps_raw) else {
        return 0.0;
    };
    if page_size == 0 {
        return 0.0;
    }
    let mut resident = 0u64;
    let mut total = 0u64;
    let mut vec_buf: Vec<u8> = Vec::new();
    for (path, _) in paths {
        let Ok(file) = File::open(path) else {
            continue;
        };
        // SAFETY: read-only mapping of immutable safetensors shard file.
        let Ok(mm) = (unsafe { Mmap::map(&file) }) else {
            continue;
        };
        let mut off = 0usize;
        let step = usize::try_from(ENGRAM_WARM_CHUNK_BYTES).unwrap_or(1024 * 1024 * 1024);
        while off < mm.len() {
            let clamped_len = (mm.len() - off).min(step);
            let n_pages = clamped_len.div_ceil(page_size);
            vec_buf.resize(n_pages, 0);
            let base_ptr = mm[off..].as_ptr().cast::<std::ffi::c_void>().cast_mut();
            // SAFETY: `[base_ptr, +clamped_len)` is page-aligned within `mm`.
            let rc = unsafe { mincore(base_ptr, clamped_len, vec_buf.as_mut_ptr()) };
            if rc == 0 {
                let res = vec_buf.iter().filter(|&&b| (b & 1) != 0).count();
                resident = resident.saturating_add(u64::try_from(res).unwrap_or(0));
                total = total.saturating_add(u64::try_from(n_pages).unwrap_or(0));
            }
            off = off.saturating_add(clamped_len);
        }
    }
    if total == 0 {
        return 0.0;
    }
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "residency percentage display only"
    )]
    let pct = 100.0 * (resident as f64) / (total as f64);
    pct
}

/// No-op on non-Linux targets; returns `0.0`.
#[cfg(not(target_os = "linux"))]
pub fn engram_residency_pct(_paths: &[(PathBuf, u64)]) -> f64 {
    0.0
}

/// No-op on non-Linux targets; returns `(0, 0.0)`.
#[cfg(not(target_os = "linux"))]
pub fn warm_engram_shards_into_ram(_paths: &[(PathBuf, u64)]) -> (u64, f64) {
    (0, 0.0)
}

use anyhow::{Context, Result, bail};
use ds_config::hw;
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Deserialize;

#[expect(
    clippy::exhaustive_enums,
    reason = "the dtype set is fixed by the checkpoint; a new variant must break every match"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
/// Safetensors on-disk element formats used by the DeepSeek-V4.1-Flash-1214 shards.
pub enum DType {
    /// BF16 brain-float (8 exponent + 8 mantissa bits): dense, attention, embeddings, head.
    BF16,
    /// IEEE F16 half precision.
    F16,
    /// IEEE F32 single precision (norms, routers, HC).
    F32,
    /// FP8 E4M3 block-scaled expert weights.
    F8E4M3,
    /// FP8 E8M0 block exponent scales.
    F8E8M0,
    /// Signed 8-bit integers.
    I8,
    /// Unsigned 8-bit integers.
    U8,
    /// Signed 32-bit integers.
    I32,
    /// Signed 64-bit integers.
    I64,
}

impl DType {
    /// Parse the safetensors `dtype` header string into a [`DType`].
    ///
    /// # Errors
    ///
    /// Returns an error naming the unsupported format for any other safetensors dtype.
    pub fn from_safetensors(s: &str) -> Result<Self> {
        match s {
            "BF16" => Ok(Self::BF16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E8M0" => Ok(Self::F8E8M0),
            "I8" => Ok(Self::I8),
            "U8" => Ok(Self::U8),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            other => bail!("unsupported safetensors dtype: {other}"),
        }
    }

    /// Storage size of one element of this dtype in bytes.
    pub fn elem_size(self) -> usize {
        match self {
            Self::BF16 | Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F8E4M3 | Self::F8E8M0 | Self::I8 | Self::U8 => 1,
            Self::I64 => 8,
        }
    }
}

#[expect(
    clippy::exhaustive_enums,
    reason = "the residency tiers are the fixed GB300 memory contract; matches must stay exhautive"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Planned GB300 residency tier of one safetensors tensor.
pub enum MemoryTier {
    /// Pinned directly in GB300 `HBM3e` (256.7 GiB total).
    HbmPinned,
    /// Pinned in coherent Grace `LPDDR5x` accessible via NVLink-C2C UVA from SM103 kernels.
    GraceUva,
    /// Kept in Grace host RAM / mmap for CPU-side parallel gather (Engram 189 GiB tables).
    GraceHostCpu,
    /// Skipped when text-only coding mode is active (vision encoder).
    Skip,
}

/// One safetensors tensor: name, source shard, on-disk geometry and planned GB300 tier.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    /// Safetensors tensor name, e.g. `layers.0.attn.attn_sink`.
    pub name: String,
    /// Index of the shard file holding this tensor.
    pub shard_idx: usize,
    /// On-disk element format.
    pub dtype: DType,
    /// Logical element shape as recorded in the shard header.
    pub shape: Vec<usize>,
    /// Byte offset inside the mmap'd shard file (already includes header offset).
    pub file_offset: usize,
    /// Payload length of this tensor in bytes.
    pub byte_len: usize,
    /// Planned residency tier on this DGX Station GB300.
    pub tier: MemoryTier,
}

#[derive(Debug, Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Zero-copy mmap view across all safetensors shards of DeepSeek-V4.1-Flash-1214.
pub struct SafetensorsStore {
    model_dir: PathBuf,
    shards: Vec<Mmap>,
    shard_files: Vec<File>,
    shard_paths: Vec<PathBuf>,
    is_engram_shard: Vec<bool>,
    tensors: HashMap<String, TensorMeta>,
}

impl Debug for SafetensorsStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SafetensorsStore")
            .field("model_dir", &self.model_dir)
            .field("shards", &self.shards.len())
            .field("tensors", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

/// Aggregate byte footprint of a [`SafetensorsStore`] split by planned residency tier.
#[derive(Debug, Clone, Default)]
pub struct ResidencySummary {
    /// Number of tensors in the store.
    pub total_tensors: usize,
    /// Bytes planned to be pinned in GB300 `HBM3e`.
    pub hbm_bytes: usize,
    /// Bytes planned for coherent Grace `LPDDR5x` UVA access from SM103 kernels.
    pub grace_uva_bytes: usize,
    /// Bytes kept in Grace host RAM / mmap for Grace CPU gather (Engram tables).
    pub grace_host_bytes: usize,
    /// Bytes skipped because they are not resident for this machine (vision encoder).
    pub skipped_bytes: usize,
}

/// One parsed safetensors shard: zero-copy view, owning file, path, Engram flag, and its tensors.
type ParsedShard = (Mmap, File, PathBuf, bool, Vec<TensorMeta>);

impl SafetensorsStore {
    /// Open and parse headers of all safetensors shards in parallel using Rayon across Grace cores.
    ///
    /// # Errors
    ///
    /// Returns an error when a shard cannot be opened or mmap'd, when a shard header is truncasted
    /// or malformed, or when a tensor header carries an unsupported dtype.
    ///
    /// # Panics
    ///
    /// Panics when a shard header is shorter than its declared 8-byte length prefix.
    pub fn open(model_dir: impl AsRef<Path>, hot_experts_per_layer: usize) -> Result<Self> {
        let model_dir = model_dir.as_ref().to_path_buf();
        let index = ds_config::SafetensorsIndex::load_from_dir(&model_dir)?;
        let shard_files = index.shard_files();

        let parsed: Result<Vec<ParsedShard>> = shard_files
            .par_iter()
            .enumerate()
            .map(|(shard_idx, fname)| {
                let path = model_dir.join(fname);
                let file = File::open(&path)
                    .with_context(|| format!("open shard {}", path.display()))?;
                // SAFETY: Safetensors checkpoint files are immutable on disk.
                let mmap = unsafe { Mmap::map(&file) }
                    .with_context(|| format!("mmap shard {}", path.display()))?;
                if mmap.len() < 8 {
                    bail!("truncated safetensors header in {}", path.display());
                }
                let header_len = usize::try_from(u64::from_le_bytes(
                    mmap[..8].try_into().expect("8-byte safetensors header length"),
                ))
                .with_context(|| "safetensors header length exceeds usize")?;
                let data_start = 8 + header_len;
                if data_start > mmap.len() {
                    bail!("invalid header length {header_len} in {}", path.display());
                }
                let raw_map: HashMap<String, serde_json::Value> =
                    serde_json::from_slice(&mmap[8..data_start])
                        .with_context(|| format!("parse header JSON in {}", path.display()))?;

                let mut metas = Vec::with_capacity(raw_map.len());
                let mut has_engram_embed = false;
                for (name, val) in raw_map {
                    if name == "__metadata__" {
                        continue;
                    }
                    if name.contains("engram.embed") {
                        has_engram_embed = true;
                    }
                    let info: RawTensorInfo = serde_json::from_value(val)
                        .with_context(|| format!("parse tensor meta for {name}"))?;
                    let dtype = DType::from_safetensors(&info.dtype)?;
                    let byte_len = info.data_offsets[1] - info.data_offsets[0];
                    let tier = classify_tensor_tier(&name, hot_experts_per_layer);
                    metas.push(TensorMeta {
                        name,
                        shard_idx,
                        dtype,
                        shape: info.shape,
                        file_offset: data_start + info.data_offsets[0],
                        byte_len,
                        tier,
                    });
                }
                Ok((mmap, file, path, has_engram_embed, metas))
            })
            .collect();

        let parsed = parsed?;
        let total_tensors: usize = parsed.iter().map(|(_, _, _, _, m)| m.len()).sum();
        let mut shards = Vec::with_capacity(parsed.len());
        let mut shard_files_out = Vec::with_capacity(parsed.len());
        let mut shard_paths = Vec::with_capacity(parsed.len());
        let mut is_engram_shard = Vec::with_capacity(parsed.len());
        let mut tensors = HashMap::with_capacity(total_tensors);
        for (mmap, file, path, is_eng, metas) in parsed {
            if is_eng {
                // Advise MADV_RANDOM on the 189 GiB random-access Engram tables so cold n-gram
                // lookups never trigger 128 KiB / 2 MiB sequential/THP NVMe read amplification!
                // SAFETY: `mmap` is a live mapping of `mmap.len()` bytes; advisory kernel hint.
                unsafe {
                    madvise(
                        mmap.as_ptr().cast::<std::ffi::c_void>().cast_mut(),
                        mmap.len(),
                        MADV_RANDOM,
                    );
                }
            }
            shards.push(mmap);
            shard_files_out.push(file);
            shard_paths.push(path);
            is_engram_shard.push(is_eng);
            for meta in metas {
                tensors.insert(meta.name.clone(), meta);
            }
        }

        Ok(Self {
            model_dir,
            shards,
            shard_files: shard_files_out,
            shard_paths,
            is_engram_shard,
            tensors,
        })
    }

    /// Open the `./models/deepseek-4.1-flash-1214` store with the hardcoded GB300 resident-expert split.
    ///
    /// # Errors
    ///
    /// Returns an error when the module symlink is missing/broken or a shard cannot be parsed.
    pub fn open_default() -> Result<Self> {
        Self::open(
            ds_config::require_model_dir()?,
            hw::DEFAULT_HOT_EXPERTS_PER_LAYER,
        )
    }

    /// Hint Linux VM to disable sequential readahead on random-access Engram shards.
    pub fn advise_engram_random(&self) {
        for (idx, mmap) in self.shards.iter().enumerate() {
            if self.is_engram_shard[idx] {
                let _ = mmap.advise(memmap2::Advice::Random);
            }
        }
    }

    /// Warm non-resident Engram scale pages without delaying server boot.
    /// A scale page covers 32 times as many random rows as a weight page.
    /// Once the model is packed, the complete checkpoint file cache does
    /// not fit alongside Grace slabs and KV: a full sequential scan churns
    /// recently used rows. Leave the weight pages demand-mapped instead.
    ///
    /// # Panics
    ///
    /// Panics only if an Engram shard exceeds 2^64 bytes of mappable range, which cannot happen
    /// for the 189 GiB Engram tables on this machine.
    pub fn warm_engram_page_cache_bg(&self) {
        let mut jobs = Vec::new();
        for (name, meta) in &self.tensors {
            if name.ends_with(".engram.embed.scale")
                && let Ok(file) = self.shard_files[meta.shard_idx].try_clone()
            {
                jobs.push((meta.shard_idx, file, meta.file_offset, meta.file_offset + meta.byte_len));
            }
        }
        jobs.sort_unstable_by_key(|job| job.0);
        if jobs.is_empty() {
            return;
        }
        let _ = std::thread::Builder::new()
            .name("engram-page-warmer".to_string())
            .spawn(move || {
                const CHUNK_BYTES: usize = 64 * 1024 * 1024;
                const READ_BUF_BYTES: usize = 4 * 1024 * 1024;
                // SAFETY: `sysconf` is a pure libc query for the Grace page size and takes no pointers.
                let page_sz = unsafe { sysconf(SC_PAGESIZE) }.max(4096).cast_unsigned();
                let mut buf = vec![0u8; READ_BUF_BYTES];
                let mut vec_buf = vec![0u8; CHUNK_BYTES / page_sz + 2];

                for (_, file, start, len) in jobs {
                    let fd = file.as_raw_fd();
                    // mincore requires page-aligned probe addresses.
                    let mut off = start - start % page_sz;
                    while off < len {
                        if let Some(avail) = host_mem_available_bytes()
                            && avail < PAGE_CACHE_DROP_THRESHOLD_BYTES {
                                return;
                            }
                        let chunk = (len - off).min(CHUNK_BYTES);
                        let mut need_read = true;
                        // SAFETY: `file` outlives `probe_mm` (same scope) and stays open for the loop.
                        if let Ok(probe_mm) = unsafe {
                            memmap2::MmapOptions::new()
                                .offset(u64::try_from(off).expect("mmap offset fits u64"))
                                .len(chunk)
                                .map(&file)
                        } {
                            let npages = chunk.div_ceil(page_sz);
                            if vec_buf.len() < npages {
                                vec_buf.resize(npages, 0);
                            }
                            let rc = unsafe {
                                // SAFETY: `probe_mm` is a live mmap of `chunk` bytes and `vec_buf` was
                                // grown to hold `npages` residency bits.
                                mincore(
                                    probe_mm.as_ptr().cast::<std::ffi::c_void>().cast_mut(),
                                    chunk,
                                    vec_buf.as_mut_ptr(),
                                )
                            };
                            if rc == 0 && vec_buf[..npages].iter().all(|&b| (b & 1) != 0) {
                                need_read = false;
                            }
                        }
                        if need_read {
                            // SAFETY: `fd` is the open shard file and `[off, off+chunk)` lies inside
                            // the mmap'd file length, so the readahead hint is in bounds.
                            unsafe {
                                posix_fadvise(
                                    fd,
                                    i64::try_from(off).expect("file offset fits i64"),
                                    i64::try_from(chunk).expect("ferred length fits i64"),
                                    POSIX_FADV_WILLNEED,
                                );
                            }
                            let mut sub = 0usize;
                            while sub < chunk {
                                let n = (chunk - sub).min(READ_BUF_BYTES);
                                // SAFETY: `buf` holds `n` writable bytes, the file offset is in
                                // bounds, and `fd` is the open shard file.
                                let got = unsafe {
                                    pread(
                                        fd,
                                        buf.as_mut_ptr().cast::<std::ffi::c_void>(),
                                        n,
                                        i64::try_from(off + sub).expect("file offset fits i64"),
                                    )
                                };
                                if got <= 0 {
                                    break;
                                }
                                sub += got.cast_unsigned();
                            }
                        }
                        off += chunk;
                    }
                }
            });
    }

    /// Unconditionally evict all non-Engram weight shards from the Linux page cache.
    ///
    /// Intended for 100% VRAM-resident deployments (`loaded_uva_experts == 0`) where non-Engram
    /// model weight shards are never read again after upload, reclaiming ~270 GB of Linux page
    /// cache so DDR5-resident Engram tables stay hot in host RAM.
    /// Returns `(n_shards_evicted, total_bytes_evicted)`.
    #[cfg(target_os = "linux")]
    pub fn evict_non_engram_page_cache(&self) -> (usize, u64) {
        let mut n_evicted = 0usize;
        let mut total_bytes = 0u64;
        for idx in 0..self.shards.len() {
            if !self.is_engram_shard[idx] {
                let mmap = &self.shards[idx];
                // SAFETY: `mmap` is a live mapping of `mmap.len()` bytes owned by this store;
                // `MADV_DONTNEED` unmaps clean file-backed PTEs.
                unsafe {
                    madvise(
                        mmap.as_ptr().cast::<std::ffi::c_void>().cast_mut(),
                        mmap.len(),
                        MADV_DONTNEED,
                    );
                }
                // SAFETY: `shard_files[idx]` is the open file `mmap` was mapped from;
                // `POSIX_FADV_DONTNEED` drops clean page-cache pages across the full shard.
                unsafe {
                    posix_fadvise(
                        self.shard_files[idx].as_raw_fd(),
                        0,
                        0,
                        POSIX_FADV_DONTNEED,
                    );
                }
                n_evicted += 1;
                total_bytes = total_bytes
                    .saturating_add(u64::try_from(mmap.len()).unwrap_or(u64::MAX));
            }
        }
        (n_evicted, total_bytes)
    }

    /// No-op on non-Linux targets; returns `(0, 0)`.
    #[cfg(not(target_os = "linux"))]
    pub fn evict_non_engram_page_cache(&self) -> (usize, u64) {
        (0, 0)
    }

    /// Return the distinct shard file paths containing `"engram.embed"` tensors and their byte sizes.
    pub fn engram_embed_shard_paths(&self) -> Vec<(PathBuf, u64)> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (idx, &is_eng) in self.is_engram_shard.iter().enumerate() {
            if is_eng {
                let path = &self.shard_paths[idx];
                if seen.insert(path.clone()) {
                    let size_bytes = u64::try_from(self.shards[idx].len()).unwrap_or(u64::MAX);
                    out.push((path.clone(), size_bytes));
                }
            }
        }
        out
    }

    /// Two-stage eviction (`MADV_DONTNEED` unmaps PTEs, then `posix_fadvise` drops file page cache)
    /// on non-Engram shards, gated on Grace `MemAvailable < 64 GiB` so warm reloads reuse the
    /// Linux page cache when RAM is plentiful while never risking Engram `NVMe` faults under pressure.
    pub fn drop_non_engram_page_cache(&self) {
        if let Some(avail) = host_mem_available_bytes()
            && avail >= PAGE_CACHE_DROP_THRESHOLD_BYTES {
                return;
            }
        for idx in 0..self.shards.len() {
            if !self.is_engram_shard[idx] {
                let mmap = &self.shards[idx];
                // SAFETY: `mmap` is a live anonymous mapping of `mmap.len()` bytes owned by this store.
                unsafe {
                    madvise(
                        mmap.as_ptr().cast::<std::ffi::c_void>().cast_mut(),
                        mmap.len(),
                        MADV_DONTNEED,
                    );
                }
                // SAFETY: `shard_files[idx]` is the open file `mmap` was mapped from; advisory hint.
                unsafe {
                    posix_fadvise(
                        self.shard_files[idx].as_raw_fd(),
                        0,
                        0,
                        POSIX_FADV_DONTNEED,
                    );
                }
            }
        }
    }

    /// Disk location `(shard_idx, file_offset)` of a tensor for sequential NVMe-order packing.
    #[inline]
    pub fn tensor_disk_order(&self, name: &str) -> (usize, usize) {
        self.tensors
            .get(name)
            .map_or((usize::MAX, usize::MAX), |m| (m.shard_idx, m.file_offset))
    }

    /// Issue asynchronous `POSIX_FADV_WILLNEED` readahead on all non-Engram byte ranges of `layer_id`.
    ///
    /// # Panics
    ///
    /// Panics only if a shard byte offset exceeds `i64::MAX`, which cannot happen for this
    /// checkpoint's shard sizes on this machine.
    pub fn prefetch_layer(&self, layer_id: usize) {
        let prefix = format!("layers.{layer_id}.");
        let mut ranges: HashMap<usize, (usize, usize)> = HashMap::new();
        for (name, meta) in &self.tensors {
            if !self.is_engram_shard[meta.shard_idx] && name.starts_with(&prefix) {
                let end = meta.file_offset.saturating_add(meta.byte_len);
                ranges
                    .entry(meta.shard_idx)
                    .and_modify(|(lo, hi)| {
                        *lo = (*lo).min(meta.file_offset);
                        *hi = (*hi).max(end);
                    })
                    .or_insert((meta.file_offset, end));
            }
        }
        for (shard_idx, (lo, hi)) in ranges {
            if hi > lo {
                // SAFETY: `[lo, hi)` lies inside the mmap'd shard file and `shard_idx` belongs to
                // tensors of that shard, so both the fd and the range are valid.
                unsafe {
                    posix_fadvise(
                        self.shard_files[shard_idx].as_raw_fd(),
                        i64::try_from(lo).expect("file offset fits i64"),
                        i64::try_from(hi - lo).expect("ferred length fits i64"),
                        POSIX_FADV_WILLNEED,
                    );
                }
            }
        }
    }

    /// Directory holding the safetensors shards.
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Number of tensors in the store.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the checkpoint declared no tensors at all.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Metadata of `name`, when the checkpoint carries such a tensor.
    pub fn get_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    /// Zero-copy raw byte slice of a tensor directly from the mmap'd safetensors shard.
    ///
    /// # Errors
    ///
    /// Returns an error when no tensor named `name` exists in this checkpoint.
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let meta = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor: {name}"))?;
        let shard = &self.shards[meta.shard_idx];
        Ok(&shard[meta.file_offset..meta.file_offset + meta.byte_len])
    }

    /// Iterate every tensor's metadata in unspecified order.
    pub fn iter_metas(&self) -> impl Iterator<Item = &TensorMeta> {
        self.tensors.values()
    }

    /// Sum the planned byte footprint per residency tier.
    pub fn residency_summary(&self) -> ResidencySummary {
        let mut s = ResidencySummary {
            total_tensors: self.tensors.len(),
            ..Default::default()
        };
        for m in self.tensors.values() {
            match m.tier {
                MemoryTier::HbmPinned => s.hbm_bytes += m.byte_len,
                MemoryTier::GraceUva => s.grace_uva_bytes += m.byte_len,
                MemoryTier::GraceHostCpu => s.grace_host_bytes += m.byte_len,
                MemoryTier::Skip => s.skipped_bytes += m.byte_len,
            }
        }
        s
    }
}

/// Deterministic initial placement policy for GB300 (256.7 GiB `HBM3e` + 488 GiB Grace `LPDDR5x`).
///
/// At runtime the adaptive residency manager can hot-swap expert slots between `HbmPinned` and
/// `GraceUva` based on live coding-agent routing frequencies.
pub fn classify_tensor_tier(name: &str, hot_experts_per_layer: usize) -> MemoryTier {
    if name.starts_with("vision.") || name.starts_with("aligner.") {
        return MemoryTier::Skip;
    }
    if name.contains(".engram.embed.") {
        return MemoryTier::GraceHostCpu;
    }
    if name == "embed.weight" {
        return MemoryTier::GraceUva;
    }
    if let Some(rest) = name.strip_prefix("layers.")
        && let Some(exp_pos) = rest.find(".ffn.experts.") {
            let after = &rest[exp_pos + ".ffn.experts.".len()..];
            if let Some(dot) = after.find('.')
                && let Ok(expert_id) = after[..dot].parse::<usize>() {
                    return if expert_id < hot_experts_per_layer {
                        MemoryTier::HbmPinned
                    } else {
                        MemoryTier::GraceUva
                    };
                }
        }
    MemoryTier::HbmPinned
}

#[cfg(test)]
mod tests {
    use super::*;

    // Residency assertions only compare GiB magnitudes of a 475 GiB checkpoint, so neither the
    // usise->f64 mantissa round nor its narrowing on another pointer width can change the outcome.
    #[expect(
        clippy::as_conversions,
        reason = "assertion-only GiB convort of byte counts; the round is irrelevant at 1e-12 relative"
    )]
    #[expect(
        clippy::cast_precision_loss,
        reason = "assertion-only GiB convort of byte counts; f64 mantissa convors 225..252 exactly enough"
    )]
    fn gibi(bytes: usize) -> f64 {
        bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    #[test]
    fn opens_real_checkpoint_and_plans_gb300_residency() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(ds_config::DEFAULT_MODEL_DIR);
        if !dir.join("model.safetensors.index.json").exists() {
            return;
        }
        let store = SafetensorsStore::open(&dir, 330)
            .expect("open real safetensors store");
        let summary = store.residency_summary();
        assert!(summary.total_tensors > 90_000);
        // Verify HBM footprint fits comfortably inside 250 GiB HBM3e leaving room for KV cache!
        let hbm_gib = gibi(summary.hbm_bytes);
        let uva_gib = gibi(summary.grace_uva_bytes);
        let engram_gib = gibi(summary.grace_host_bytes);
        assert!(hbm_gib > 225.0 && hbm_gib < 252.0, "unexpected hbm_gib={hbm_gib:.2}");
        assert!(uva_gib > 30.0 && uva_gib < 55.0, "unexpected uva_gib={uva_gib:.2}");
        assert!(engram_gib > 185.0 && engram_gib < 192.0, "unexpected engram_gib={engram_gib:.2}");
        // Verify zero-copy access to a real weight tensor.
        let sink = store.tensor_bytes("layers.0.attn.attn_sink").unwrap();
        assert_eq!(sink.len(), 64 * 4);
    }

    #[test]
    fn parses_engram_ram_warm_mode_env_values() {
        assert_eq!(parse_engram_ram_warm_mode(None), EngramRamWarmMode::Async);
        assert_eq!(parse_engram_ram_warm_mode(Some("1")), EngramRamWarmMode::Async);
        assert_eq!(parse_engram_ram_warm_mode(Some("async")), EngramRamWarmMode::Async);
        assert_eq!(parse_engram_ram_warm_mode(Some("SYNC")), EngramRamWarmMode::Sync);
        assert_eq!(parse_engram_ram_warm_mode(Some("0")), EngramRamWarmMode::Disabled);
        assert_eq!(parse_engram_ram_warm_mode(Some("false")), EngramRamWarmMode::Disabled);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn warms_small_shards_and_skips_when_exceeding_ram() {
        use std::io::Write;

        assert_eq!(warm_engram_shards_into_ram(&[]), (0, 0.0));
        let huge = vec![(PathBuf::from("/dev/null"), u64::MAX / 2)];
        assert_eq!(warm_engram_shards_into_ram(&huge), (0, 0.0));

        let tmp_dir = std::env::temp_dir().join(format!(
            "ds-weights-warm-test-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let p0 = tmp_dir.join("engram0.bin");
        let p1 = tmp_dir.join("engram1.bin");
        let payload = vec![0x5Au8; 2 * 1024 * 1024];
        for p in [&p0, &p1] {
            let mut f = File::create(p).expect("create temp engram shard");
            f.write_all(&payload).expect("write temp engram shard");
        }

        let expected = u64::try_from(payload.len() * 2).expect("payload fits u64");
        let (read_bytes, elapsed_s) = warm_engram_shards_into_ram(&[
            (p0.clone(), u64::try_from(payload.len()).expect("len fits u64")),
            (p1.clone(), u64::try_from(payload.len()).expect("len fits u64")),
        ]);
        let _ = std::fs::remove_file(&p0);
        let _ = std::fs::remove_file(&p1);
        let _ = std::fs::remove_dir(&tmp_dir);

        if host_mem_available_bytes()
            .is_some_and(|avail| avail >= expected.saturating_add(ENGRAM_WARM_HEADROOM_BYTES))
        {
            assert_eq!(read_bytes, expected, "should read all bytes of both shards");
            assert!(elapsed_s >= 0.0, "elapsed time must be non-negative");
        }
    }
}
