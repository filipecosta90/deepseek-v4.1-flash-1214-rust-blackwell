//! Zero-copy shared paged KV prefix blocks (fork-on-write) for `compress_kv` & `index_k`.
//!
//! Each of the 4 DeepSeek-V4.1 compressed KV sources (`src` in `0..4`) owns one `PagedKvSource`:
//! - `compress_kv_pool`: `[num_phys_pages, 256, 288]` FP4-E4M3 in Grace ATS/UVA (`UvaAtsBuf<u8>`)
//! - `index_k_pool`:     `[num_phys_pages, 256, 68]`  MXFP4    in Grace ATS/UVA (`UvaAtsBuf<u8>`)
//! - `page_table`:       `[max_batch, max_pages]`     `i32`    in pinned UVA (`UvaPinnedBuf<i32>`)
//!
//! Invariants:
//! 1. **Page Conservation**: `free_hbm.len() + free_grace.len() + count(refcounts > 0) == num_phys_pages`,
//!    with no duplicate page IDs in either free list.
//! 2. **Exact Refcounts**: `refcounts[p]` equals the exact number of live mappings of physical page `p`
//!    across active slots, resident snapshots and any pins held by an undrained fork.
//! 3. **Shared Immutability (`CoW`)**: Any physical page with `refcounts[p] > 1` is strictly immutable.
//!    Before any GPU kernel appends to `(slot, comp_slot)`, `ensure_writable_*` allocates a fresh
//!    page if unmapped or forks-on-write ONLY that single partial tail page (`<= 89 KiB`) if shared.
//! 4. **CUDA Graph Compatibility**: `page_table` lives at a fixed device-accessible UVA address;
//!    updating entries on CPU + `Release` fence before launch requires zero CUDA Graph re-capture.

use anyhow::{Result, ensure};
use ds_cuda::{CudaStream, DeviceBuf, UvaPinnedBuf, ffi};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering, fence};

use super::{COMP_KV_BYTES, INDEX_K_BYTES, check_cuda};
use crate::nums::count_i32;

/// Compressed entries per physical KV page (`256 = 1 << 8`).
/// Matches `DS_KV_PAGE_SIZE` in `crates/ds-cuda/csrc/ds_kernels.h`.
pub const KV_PAGE_SIZE: usize = 256;
/// Bit shift for `comp_idx >> KV_PAGE_SHIFT`.
pub const KV_PAGE_SHIFT: usize = 8;
/// Bit mask for `comp_idx & KV_PAGE_MASK`.
pub const KV_PAGE_MASK: usize = KV_PAGE_SIZE - 1;

/// Bytes per physical page in `compress_kv_pool` (`256 * 288 = 73,728 B = 72 KiB`).
pub(super) const COMP_KV_PAGE_BYTES: usize = KV_PAGE_SIZE * COMP_KV_BYTES;
/// Bytes per physical page in `index_k_pool` (`256 * 68 = 17,408 B = 17 KiB`).
pub(super) const INDEX_K_PAGE_BYTES: usize = KV_PAGE_SIZE * INDEX_K_BYTES;

#[inline]
fn phys_usize(phys: u32) -> usize {
    usize::try_from(phys).expect("u32 physical page fits usize")
}

/// Outcome of ensuring a logical page is mapped and exclusively writable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageEnsureResult {
    /// Logical page is ready; carries `(newly_allocated, cow_forked, cow_src_phys, cow_dst_phys)`.
    Ready {
        allocated: bool,
        cow_forked: Option<(u32, u32)>,
    },
    /// Physical pool has zero free pages; caller should evict a `PrefixSnapshot` and retry.
    OutOfPages,
}

/// Pure-CPU refcounted page-table and free-list manager (separately unit-testable without GPU).
#[derive(Debug)]
pub struct KvPageTableCore {
    /// Maximum concurrent sequence slots.
    pub max_batch: usize,
    /// Maximum logical KV pages per sequence slot.
    pub max_pages: usize,
    /// Total physical KV pages in the pool.
    pub num_phys_pages: usize,
    /// Number of leading physical pages prefaulted in `HBM3e`.
    pub hbm_hot_pages: usize,
    // If even draining the stream fails, both pages may still be in use.
    // Pin that pair until teardown and refuse further writes on this source.
    quarantined_fork: Option<(u32, u32)>,
    refcounts: Vec<u32>,
    free_hbm: Vec<u32>,
    free_grace: Vec<u32>,
    /// High-water mark of mapped logical pages per slot (upper bound on non-`-1` entries).
    slot_mapped_len: Vec<usize>,
    /// Cumulative `CoW` fork count (for diagnostics/tests).
    pub total_cow_forks: u64,
    /// Cumulative zero-copy page shares on save/restore (for diagnostics/tests).
    pub total_zero_copy_shares: u64,
}

impl KvPageTableCore {
    /// Creates a fresh page-table manager with all `num_phys_pages` free.
    ///
    /// # Errors
    ///
    /// Fails if `max_batch == 0`, `max_pages == 0`, or `num_phys_pages == 0`.
    pub fn new(
        max_batch: usize,
        max_pages: usize,
        num_phys_pages: usize,
        hbm_hot_pages: usize,
    ) -> Result<Self> {
        ensure!(max_batch > 0 && max_pages > 0 && num_phys_pages > 0);
        let hbm_hot = hbm_hot_pages.min(num_phys_pages);
        // Push in reverse so `pop()` hands out lowest physical page IDs first (best spatial locality).
        let mut free_hbm = Vec::with_capacity(hbm_hot);
        for p in (0..hbm_hot).rev() {
            free_hbm.push(u32::try_from(p).expect("phys page fits u32"));
        }
        let mut free_grace = Vec::with_capacity(num_phys_pages - hbm_hot);
        for p in (hbm_hot..num_phys_pages).rev() {
            free_grace.push(u32::try_from(p).expect("phys page fits u32"));
        }
        Ok(Self {
            max_batch,
            max_pages,
            num_phys_pages,
            hbm_hot_pages: hbm_hot,
            quarantined_fork: None,
            refcounts: vec![0; num_phys_pages],
            free_hbm,
            free_grace,
            slot_mapped_len: vec![0; max_batch],
            total_cow_forks: 0,
            total_zero_copy_shares: 0,
        })
    }

    #[inline]
    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.free_hbm.len() + self.free_grace.len()
    }

    #[inline]
    #[must_use]
    pub fn used_pages(&self) -> usize {
        self.num_phys_pages - self.free_pages()
    }

    #[inline]
    #[must_use]
    pub fn refcount(&self, phys: u32) -> u32 {
        self.refcounts[phys_usize(phys)]
    }

    #[inline]
    #[must_use]
    pub fn slot_has_pages(&self, slot: usize) -> bool {
        self.slot_mapped_len.get(slot).is_some_and(|&len| len > 0)
    }

    #[inline]
    fn alloc_page(&mut self) -> Option<u32> {
        let p = self.free_hbm.pop().or_else(|| self.free_grace.pop())?;
        let idx = phys_usize(p);
        debug_assert_eq!(self.refcounts[idx], 0, "free-list page must have refcount 0");
        self.refcounts[idx] = 1;
        Some(p)
    }

    #[inline]
    fn retain_page(&mut self, phys: u32) {
        let rc = &mut self.refcounts[phys_usize(phys)];
        debug_assert!(*rc > 0, "retaining unallocated physical KV page {phys}");
        *rc = rc.checked_add(1).expect("KV page refcount overflow");
    }

    /// Increments the refcount of a live physical page (`refcount > 0`), pinning it against
    /// reclamation across eviction loops (e.g., Wave 25 `CacheSlide` suffix materialization).
    #[inline]
    pub(super) fn retain_page_pub(&mut self, phys: u32) {
        self.retain_page(phys);
    }

    #[inline]
    fn release_page(&mut self, phys: u32) {
        let idx = phys_usize(phys);
        let rc = &mut self.refcounts[idx];
        debug_assert!(*rc > 0, "double-free of physical KV page {phys}");
        *rc -= 1;
        if *rc == 0 {
            if idx < self.hbm_hot_pages {
                self.free_hbm.push(phys);
            } else {
                self.free_grace.push(phys);
            }
        }
    }

    /// Ensures `(slot, logical_page)` is mapped and exclusively owned (`refcount == 1`) without
    /// device transfers (CPU fixture / unit tests).
    ///
    /// # Panics
    ///
    /// Panics if `(slot, logical_page)` is out of bounds or the source is quarantined.
    pub fn ensure_writable_page(
        &mut self,
        page_table: &mut [i32],
        slot: usize,
        logical_page: usize,
    ) -> PageEnsureResult {
        self.try_ensure_writable_page(page_table, slot, logical_page, |_, _| Ok(()), || Ok(()))
            .expect("infallible CPU page fork")
    }

    /// Enqueue any required fork before committing the new mapping. If submission
    /// fails, drain earlier work before returning either page to the allocator.
    fn try_ensure_writable_page(
        &mut self,
        page_table: &mut [i32],
        slot: usize,
        logical_page: usize,
        enqueue: impl FnOnce(u32, u32) -> Result<()>,
        drain: impl FnOnce() -> Result<()>,
    ) -> Result<PageEnsureResult> {
        ensure!(
            self.quarantined_fork.is_none(),
            "KV source requires teardown after a failed stream drain"
        );
        ensure!(
            slot < self.max_batch && logical_page < self.max_pages,
            "page-table index out of bounds: slot={slot} max_batch={} logical_page={logical_page} max_pages={}",
            self.max_batch,
            self.max_pages
        );
        let pt_idx = slot * self.max_pages + logical_page;
        ensure!(
            pt_idx < page_table.len(),
            "page-table index {pt_idx} out of bounds for len {}",
            page_table.len()
        );
        let cur = page_table[pt_idx];
        Ok(if cur < 0 {
            let Some(new_p) = self.alloc_page() else {
                return Ok(PageEnsureResult::OutOfPages);
            };
            page_table[pt_idx] = i32::try_from(new_p).expect("phys page fits i32");
            self.slot_mapped_len[slot] = self.slot_mapped_len[slot].max(logical_page + 1);
            PageEnsureResult::Ready {
                allocated: true,
                cow_forked: None,
            }
        } else {
            let cur_u = u32::try_from(cur).expect("mapped page is non-negative");
            if self.refcounts[phys_usize(cur_u)] == 1 {
                PageEnsureResult::Ready {
                    allocated: false,
                    cow_forked: None,
                }
            } else {
                let Some(new_p) = self.alloc_page() else {
                    return Ok(PageEnsureResult::OutOfPages);
                };
                // Keep the original mapping and both references until both
                // copies are queued. Only the failure path synchronizes.
                if let Err(copy_error) = enqueue(cur_u, new_p) {
                    if let Err(sync_error) = drain() {
                        self.retain_page(cur_u);
                        self.quarantined_fork = Some((cur_u, new_p));
                        return Err(copy_error.context(format!(
                            "KV fork drain failed ({sync_error:#}), source quarantined"
                        )));
                    }
                    self.release_page(new_p);
                    return Err(copy_error);
                }
                self.release_page(cur_u);
                page_table[pt_idx] = i32::try_from(new_p).expect("phys page fits i32");
                self.total_cow_forks = self.total_cow_forks.saturating_add(1);
                PageEnsureResult::Ready {
                    allocated: false,
                    cow_forked: Some((cur_u, new_p)),
                }
            }
        })
    }

    /// Zero-copy snapshot save: retains refcounts for all logical pages `[0 .. ceil(comp_len / 256))`.
    ///
    /// # Errors
    ///
    /// Fails if any required logical page in `[0 .. n_pages)` is unmapped.
    pub fn save_snapshot_pages(
        &mut self,
        page_table: &[i32],
        slot: usize,
        comp_len: usize,
    ) -> Result<Vec<u32>> {
        ensure!(
            slot < self.max_batch,
            "save_snapshot_pages slot ({slot}) >= max_batch ({})",
            self.max_batch
        );
        let n_pages = comp_len.div_ceil(KV_PAGE_SIZE);
        ensure!(
            n_pages <= self.max_pages,
            "save_snapshot_pages n_pages ({n_pages}) > max_pages ({})",
            self.max_pages
        );
        let row_start = slot.saturating_mul(self.max_pages);
        let row_end = row_start.saturating_add(n_pages);
        ensure!(
            row_end <= page_table.len(),
            "save_snapshot_pages slice [{row_start}..{row_end}] out of bounds for page_table len {}",
            page_table.len()
        );
        let row = &page_table[row_start..row_end];
        // A failed save returns no page list for the caller to release. Check the
        // entire span before acquiring the first reference or updating statistics.
        if let Some(lp) = row.iter().position(|&phys| phys < 0) {
            anyhow::bail!(
                "save_snapshot_pages: slot {slot} logical page {lp} is unmapped (comp_len={comp_len})"
            );
        }
        let mut out = Vec::with_capacity(n_pages);
        for &phys_i in row {
            let phys = u32::try_from(phys_i).expect("checked non-negative");
            self.retain_page(phys);
            self.total_zero_copy_shares = self.total_zero_copy_shares.saturating_add(1);
            out.push(phys);
        }
        Ok(out)
    }

    /// Zero-copy snapshot restore: releases `slot`'s existing pages, then binds `slot`'s page table
    /// directly to `snap_pages[0 .. ceil(comp_len / 256))` and increments their refcounts.
    ///
    /// # Errors
    ///
    /// Fails if `snap_pages` has fewer pages than `ceil(comp_len / 256)`.
    pub fn restore_snapshot_pages(
        &mut self,
        page_table: &mut [i32],
        slot: usize,
        snap_pages: &[u32],
        comp_len: usize,
    ) -> Result<()> {
        ensure!(
            self.quarantined_fork.is_none(),
            "KV source requires teardown after a failed stream drain"
        );
        ensure!(
            slot < self.max_batch,
            "restore_snapshot_pages: slot {slot} >= max_batch {}",
            self.max_batch
        );
        let n_pages = comp_len.div_ceil(KV_PAGE_SIZE);
        ensure!(
            n_pages <= snap_pages.len() && n_pages <= self.max_pages,
            "restore_snapshot_pages: need {n_pages} pages, snap has {}, max_pages {}",
            snap_pages.len(),
            self.max_pages
        );
        self.release_slot(page_table, slot);
        let row = &mut page_table[slot * self.max_pages..slot * self.max_pages + n_pages];
        for (dst, &phys) in row.iter_mut().zip(snap_pages.iter().take(n_pages)) {
            self.retain_page(phys);
            *dst = i32::try_from(phys).expect("phys page fits i32");
            self.total_zero_copy_shares = self.total_zero_copy_shares.saturating_add(1);
        }
        self.slot_mapped_len[slot] = n_pages;
        Ok(())
    }

    /// Releases all physical pages currently mapped by `slot` and resets its page table row to `-1`.
    pub fn release_slot(&mut self, page_table: &mut [i32], slot: usize) {
        if slot >= self.max_batch {
            return;
        }
        let hi = self.slot_mapped_len[slot];
        if hi == 0 {
            return;
        }
        let row = &mut page_table[slot * self.max_pages..slot * self.max_pages + hi];
        for entry in row.iter_mut() {
            if *entry >= 0 {
                let phys = u32::try_from(*entry).expect("checked non-negative");
                *entry = -1;
                self.release_page(phys);
            }
        }
        self.slot_mapped_len[slot] = 0;
    }

    /// Releases all physical pages held by an evicted `PrefixSnapshot`.
    pub fn release_snapshot_pages(&mut self, pages: &[u32]) {
        for &phys in pages {
            self.release_page(phys);
        }
    }
}

/// Pure GDDR7-backed paged KV pool for one DeepSeek-V4.1 compressed KV source (`src` in `0..4`).
#[derive(Debug)]
pub struct PagedKvSource {
    /// Physical `compress_kv` pool `[num_phys_pages, 256, 288]` FP4-E4M3 in 1.8 TB/s GDDR7.
    pub compress_kv_pool: DeviceBuf<u8>,
    /// Physical `index_k` pool `[num_phys_pages, 256, 68]` MXFP4 in 1.8 TB/s GDDR7.
    pub index_k_pool: DeviceBuf<u8>,
    /// Device-accessible portable pinned page table `[max_batch, max_pages]` (`-1` = unmapped).
    pub page_table: UvaPinnedBuf<i32>,
    /// Refcounting, free-list, and `CoW` page-table manager.
    pub core: KvPageTableCore,
    /// Lazy 16 MiB pinned host DMA staging buffer for full-speed 50 GB/s PCIe 5.0 KvPark D2H/H2D.
    dma_stage: Option<UvaPinnedBuf<u8>>,
    /// Optional DP-Attention cross-rank lock-free mirror of logical page 0 (`(table, ep_rank, ep_size)`).
    /// Indexed by `global_slot = local_slot * ep_size + ep_rank`. Stores `0` when unmapped, or
    /// `((ep_rank as u64) << 32) | (phys0 as u64 + 1)` for O(1) zero-IPC `slot_prefix_group_id`.
    shared_slot_phys0: Option<(Arc<[AtomicU64]>, usize, usize)>,
}

const KVPARK_DMA_STAGE_BYTES: usize = 16 * 1024 * 1024;

impl PagedKvSource {
    /// Allocates the pure-GDDR7 physical pools and portable pinned page table.
    ///
    /// # Errors
    ///
    /// Propagates GDDR7/UVA allocation errors or invalid dimensions.
    pub fn alloc(
        max_batch: usize,
        max_comp_len: usize,
        num_phys_pages: usize,
        hbm_hot_pages: usize,
    ) -> Result<Self> {
        let max_pages = max_comp_len.div_ceil(KV_PAGE_SIZE);
        let core = KvPageTableCore::new(max_batch, max_pages, num_phys_pages, hbm_hot_pages.min(num_phys_pages))?;
        let compress_kv_pool = DeviceBuf::alloc(num_phys_pages * COMP_KV_PAGE_BYTES)?;
        let index_k_pool = DeviceBuf::alloc(num_phys_pages * INDEX_K_PAGE_BYTES)?;
        let mut page_table = UvaPinnedBuf::alloc(max_batch * max_pages)?;
        page_table.as_mut_slice().fill(-1);
        fence(Ordering::Release);
        Ok(Self {
            compress_kv_pool,
            index_k_pool,
            page_table,
            core,
            dma_stage: None,
            shared_slot_phys0: None,
        })
    }

    /// Returns the physical page ID of logical page `0` for `local_slot`, or `None` if unmapped.
    /// O(1), zero allocation, zero GPU sync.
    #[inline]
    #[must_use]
    pub fn slot_first_phys_page(&self, local_slot: usize) -> Option<u32> {
        if local_slot >= self.core.max_batch || self.core.max_pages == 0 {
            return None;
        }
        let p = self.page_table.as_slice()[local_slot * self.core.max_pages];
        if p >= 0 {
            u32::try_from(p).ok()
        } else {
            None
        }
    }

    /// Binds a shared cross-rank atomic page-0 mirror table (used on `paged_kv[0]` in DP-Attention).
    #[inline]
    pub(super) fn attach_shared_slot_phys0(
        &mut self,
        table: Arc<[AtomicU64]>,
        ep_rank: usize,
        ep_size: usize,
    ) {
        self.shared_slot_phys0 = Some((table, ep_rank, ep_size));
        for slot in 0..self.core.max_batch {
            self.publish_slot_phys0(slot);
        }
    }

    #[inline]
    fn publish_slot_phys0(&self, slot: usize) {
        if let Some((ref table, ep_rank, ep_size)) = self.shared_slot_phys0 {
            let gslot = slot * ep_size + ep_rank;
            if let Some(cell) = table.get(gslot) {
                let rank_hi = u64::try_from(ep_rank).expect("ep_rank fits u64");
                let val = self.slot_first_phys_page(slot).map_or(0, |p| {
                    (rank_hi << 32) | (u64::from(p) + 1)
                });
                cell.store(val, Ordering::Release);
            }
        }
    }

    /// Maximum logical pages per sequence slot for this KV source.
    #[inline]
    #[must_use]
    pub fn max_pages(&self) -> usize {
        self.core.max_pages
    }

    /// Zero-initializes the pure-GDDR7 physical KV pools asynchronously on `stream`.
    ///
    /// Returns `0` overflow bytes (100% resident in GDDR7).
    ///
    /// # Errors
    ///
    /// Propagates CUDA errors from `cudaMemsetAsync`.
    pub fn prefault_hbm_and_bind_grace(&mut self, stream: &CudaStream) -> Result<usize> {
        self.compress_kv_pool.zero_async(stream)?;
        self.index_k_pool.zero_async(stream)?;
        Ok(0)
    }

    /// Ensures `(slot, logical_page)` is mapped and exclusively owned, performing GPU-side
    /// single-page fork-on-write D2D copy (`<= 89 KiB` at 1.8 TB/s) on `stream` when
    /// `refcount > 1` and `copy_existing_entries > 0`.
    ///
    /// Returns `Ok(true)` if ready and `Ok(false)` only for pool exhaustion.
    ///
    /// # Errors
    ///
    /// A failed copy leaves the old mapping intact. A failed drain additionally
    /// quarantines the affected pages until the source is torn down.
    pub fn ensure_writable_page(
        &mut self,
        slot: usize,
        logical_page: usize,
        copy_existing_entries: usize,
        stream: &CudaStream,
    ) -> Result<bool> {
        let result = self.core.try_ensure_writable_page(
            self.page_table.as_mut_slice(),
            slot,
            logical_page,
            |old_p, new_p| {
                let n_copy = copy_existing_entries.min(KV_PAGE_SIZE);
                if n_copy > 0 {
                    let c_len = n_copy * COMP_KV_BYTES;
                    let i_len = n_copy * INDEX_K_BYTES;
                    let c_src = phys_usize(old_p) * COMP_KV_PAGE_BYTES;
                    let c_dst = phys_usize(new_p) * COMP_KV_PAGE_BYTES;
                    let i_src = phys_usize(old_p) * INDEX_K_PAGE_BYTES;
                    let i_dst = phys_usize(new_p) * INDEX_K_PAGE_BYTES;
                    // SAFETY: `old_p` and `new_p` are distinct valid physical page indices inside
                    // the live GDDR7 pools; copies execute stream-ordered before any writer kernel.
                    check_cuda(
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                self.compress_kv_pool.as_mut_ptr().add(c_dst).cast(),
                                self.compress_kv_pool.as_ptr().add(c_src).cast(),
                                c_len,
                                stream.raw(),
                            )
                        },
                        "paged_kv_cow_comp_d2d",
                    )?;
                    // SAFETY: distinct physical page indices inside `index_k_pool`.
                    check_cuda(
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                self.index_k_pool.as_mut_ptr().add(i_dst).cast(),
                                self.index_k_pool.as_ptr().add(i_src).cast(),
                                i_len,
                                stream.raw(),
                            )
                        },
                        "paged_kv_cow_idx_d2d",
                    )?;
                }
                Ok(())
            },
            || stream.sync(),
        )?;
        let PageEnsureResult::Ready { allocated, cow_forked } = result else {
            return Ok(false);
        };
        if allocated || cow_forked.is_some() {
            fence(Ordering::Release);
            if logical_page == 0 {
                self.publish_slot_phys0(slot);
            }
        }
        Ok(true)
    }

    /// Zero-copy snapshot save for `slot`'s `[0..comp_len)`.
    ///
    /// # Errors
    ///
    /// Fails if any required page is unmapped.
    pub fn save_snapshot_pages(&mut self, slot: usize, comp_len: usize) -> Result<Vec<u32>> {
        self.core
            .save_snapshot_pages(self.page_table.as_slice(), slot, comp_len)
    }

    /// Zero-copy snapshot restore into `slot` for `[0..comp_len)`.
    ///
    /// # Errors
    ///
    /// Fails if `snap_pages` does not cover `comp_len`.
    pub fn restore_snapshot_pages(
        &mut self,
        slot: usize,
        snap_pages: &[u32],
        comp_len: usize,
    ) -> Result<()> {
        self.core
            .restore_snapshot_pages(self.page_table.as_mut_slice(), slot, snap_pages, comp_len)?;
        fence(Ordering::Release);
        self.publish_slot_phys0(slot);
        Ok(())
    }

    /// Releases all physical pages held by `slot`.
    pub fn release_slot(&mut self, slot: usize) {
        self.core.release_slot(self.page_table.as_mut_slice(), slot);
        fence(Ordering::Release);
        self.publish_slot_phys0(slot);
    }

    /// Pins a slice of live physical snapshot pages by incrementing their refcounts.
    ///
    /// Caller must pair every pin with [`Self::release_snapshot_pages`] even on error paths.
    #[inline]
    pub(super) fn retain_snapshot_pages(&mut self, pages: &[u32]) {
        for &phys in pages {
            self.core.retain_page_pub(phys);
        }
    }

    /// Releases all physical pages held by an evicted snapshot.
    pub fn release_snapshot_pages(&mut self, pages: &[u32]) {
        self.core.release_snapshot_pages(pages);
    }

    /// Exports physical KV pages (`compress_kv` and `index_k`) from GDDR7 to host RAM on `stream`
    /// using coalesced contiguous runs + pinned PCIe 5.0 DMA staging (~5-6x faster than pagewise pageable copies!).
    ///
    /// # Errors
    ///
    /// Propagates CUDA memcpy or stream synchronization errors.
    pub(super) fn export_pages_d2h(
        &mut self,
        pages: &[u32],
        stream: &CudaStream,
    ) -> Result<(Vec<u8>, Vec<u8>)> {
        let n = pages.len();
        let mut comp_out = vec![0u8; n * COMP_KV_PAGE_BYTES];
        let mut idx_out = vec![0u8; n * INDEX_K_PAGE_BYTES];
        if n == 0 {
            return Ok((comp_out, idx_out));
        }
        for &phys in pages {
            let p = phys_usize(phys);
            ensure!(
                p < self.core.num_phys_pages,
                "export_pages_d2h: phys page {p} out of bounds ({})",
                self.core.num_phys_pages
            );
        }
        if self.dma_stage.is_none() {
            self.dma_stage = Some(UvaPinnedBuf::alloc(KVPARK_DMA_STAGE_BYTES)?);
        }
        let stage = self.dma_stage.as_mut().expect("just initialized");
        let max_chunk_pages = (stage.len() / (COMP_KV_PAGE_BYTES + INDEX_K_PAGE_BYTES)).max(1);
        let s = stream.raw();

        let mut base = 0usize;
        while base < n {
            let chunk = (n - base).min(max_chunk_pages);
            let comp_stage_bytes = chunk * COMP_KV_PAGE_BYTES;
            let stage_ptr = stage.as_mut_ptr();
            let mut off = 0usize;
            while off < chunk {
                let p0 = phys_usize(pages[base + off]);
                let mut run = 1usize;
                while off + run < chunk && phys_usize(pages[base + off + run]) == p0 + run {
                    run += 1;
                }
                // SAFETY: `p0 + run <= num_phys_pages`, `off + run <= chunk <= max_chunk_pages`.
                if let Err(e) = check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            stage_ptr.add(off * COMP_KV_PAGE_BYTES).cast(),
                            self.compress_kv_pool.as_ptr().add(p0 * COMP_KV_PAGE_BYTES).cast(),
                            run * COMP_KV_PAGE_BYTES,
                            s,
                        )
                    },
                    "kvpark_export_comp_d2h",
                ) {
                    if off > 0 {
                        let _ = stream.sync();
                    }
                    return Err(e);
                }
                // SAFETY: index_k staging lives directly after `comp_stage_bytes`.
                if let Err(e) = check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            stage_ptr.add(comp_stage_bytes + off * INDEX_K_PAGE_BYTES).cast(),
                            self.index_k_pool.as_ptr().add(p0 * INDEX_K_PAGE_BYTES).cast(),
                            run * INDEX_K_PAGE_BYTES,
                            s,
                        )
                    },
                    "kvpark_export_idx_d2h",
                ) {
                    let _ = stream.sync();
                    return Err(e);
                }
                off += run;
            }
            stream.sync()?;
            let sl = stage.as_slice();
            super::par_copy_u8(
                &mut comp_out[base * COMP_KV_PAGE_BYTES..(base + chunk) * COMP_KV_PAGE_BYTES],
                &sl[..comp_stage_bytes],
            );
            super::par_copy_u8(
                &mut idx_out[base * INDEX_K_PAGE_BYTES..(base + chunk) * INDEX_K_PAGE_BYTES],
                &sl[comp_stage_bytes..comp_stage_bytes + chunk * INDEX_K_PAGE_BYTES],
            );
            base += chunk;
        }
        Ok((comp_out, idx_out))
    }

    /// Allocates `n_pages` fresh physical KV pages (`refcount == 1`, owned by a promoted
    /// `PrefixSnapshot`) and uploads `compress_kv` & `index_k` bytes from host RAM on `stream`
    /// using coalesced contiguous runs + pinned PCIe 5.0 DMA staging!
    /// Returns `Ok(None)` without mutating state if fewer than `n_pages` physical pages are free.
    ///
    /// # Errors
    ///
    /// Propagates CUDA H2D memcpy errors.
    pub(super) fn alloc_and_upload_pages_h2d(
        &mut self,
        comp_ptr: *const u8,
        idx_ptr: *const u8,
        n_pages: usize,
        stream: &CudaStream,
    ) -> Result<Option<Vec<u32>>> {
        ensure!(
            self.core.quarantined_fork.is_none(),
            "KV source requires teardown after a failed stream drain"
        );
        if n_pages == 0 {
            return Ok(Some(Vec::new()));
        }
        if self.core.free_pages() < n_pages {
            return Ok(None);
        }
        let mut allocated = Vec::with_capacity(n_pages);
        for _ in 0..n_pages {
            let Some(p) = self.core.alloc_page() else {
                self.core.release_snapshot_pages(&allocated);
                return Ok(None);
            };
            allocated.push(p);
        }
        if self.dma_stage.is_none() {
            match UvaPinnedBuf::alloc(KVPARK_DMA_STAGE_BYTES) {
                Ok(buf) => self.dma_stage = Some(buf),
                Err(e) => {
                    self.core.release_snapshot_pages(&allocated);
                    return Err(e);
                }
            }
        }
        let stage = self.dma_stage.as_mut().expect("just initialized");
        let max_chunk_pages = (stage.len() / (COMP_KV_PAGE_BYTES + INDEX_K_PAGE_BYTES)).max(1);
        let s = stream.raw();

        let mut base = 0usize;
        while base < n_pages {
            let chunk = (n_pages - base).min(max_chunk_pages);
            let comp_bytes = chunk * COMP_KV_PAGE_BYTES;
            let idx_bytes = chunk * INDEX_K_PAGE_BYTES;
            let sl = stage.as_mut_slice();
            // SAFETY: caller guarantees `comp_ptr` / `idx_ptr` cover `n_pages` contiguous pages.
            let (src_comp, src_idx) = unsafe {
                (
                    std::slice::from_raw_parts(comp_ptr.add(base * COMP_KV_PAGE_BYTES), comp_bytes),
                    std::slice::from_raw_parts(idx_ptr.add(base * INDEX_K_PAGE_BYTES), idx_bytes),
                )
            };
            super::par_copy_u8(&mut sl[..comp_bytes], src_comp);
            super::par_copy_u8(&mut sl[comp_bytes..comp_bytes + idx_bytes], src_idx);

            let stage_ptr = stage.as_ptr();
            let mut off = 0usize;
            while off < chunk {
                let p0 = phys_usize(allocated[base + off]);
                let mut run = 1usize;
                while off + run < chunk && phys_usize(allocated[base + off + run]) == p0 + run {
                    run += 1;
                }
                // SAFETY: `p0 + run <= num_phys_pages` and `off + run <= chunk`.
                let r1 = check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            self.compress_kv_pool.as_mut_ptr().add(p0 * COMP_KV_PAGE_BYTES).cast(),
                            stage_ptr.add(off * COMP_KV_PAGE_BYTES).cast(),
                            run * COMP_KV_PAGE_BYTES,
                            s,
                        )
                    },
                    "kvpark_upload_comp_h2d",
                );
                if let Err(e) = r1 {
                    if base == 0 && off == 0 || stream.sync().is_ok() {
                        self.core.release_snapshot_pages(&allocated);
                    }
                    return Err(e);
                }
                let r2 = check_cuda(
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            self.index_k_pool.as_mut_ptr().add(p0 * INDEX_K_PAGE_BYTES).cast(),
                            stage_ptr.add(comp_bytes + off * INDEX_K_PAGE_BYTES).cast(),
                            run * INDEX_K_PAGE_BYTES,
                            s,
                        )
                    },
                    "kvpark_upload_idx_h2d",
                );
                if let Err(e) = r2 {
                    // At least `r1` was already enqueued on `stream`; drain before freeing pages.
                    if stream.sync().is_ok() {
                        self.core.release_snapshot_pages(&allocated);
                    }
                    return Err(e);
                }
                off += run;
            }
            if base + chunk < n_pages {
                if let Err(e) = stream.sync() {
                    // Stream drain failed: keep `allocated` pinned off the free list so no later
                    // allocation can alias in-flight H2D writes.
                    return Err(e);
                }
            }
            base += chunk;
        }
        Ok(Some(allocated))
    }

    /// Device-accessible page table pointer for `slot` (pre-offset row `&page_table[slot * max_pages]`).
    #[inline]
    #[must_use]
    pub fn slot_page_table_ptr(&self, slot: usize) -> *const i32 {
        // SAFETY: `slot < max_batch` and `page_table` has `max_batch * max_pages` elements.
        unsafe { self.page_table.as_ptr().add(slot * self.core.max_pages) }
    }

    /// Maximum logical pages per slot as `i32` for CUDA kernel arguments.
    #[inline]
    #[must_use]
    pub fn max_pages_i32(&self) -> i32 {
        count_i32(self.core.max_pages)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_conservation(core: &KvPageTableCore, page_table: &[i32], snaps: &[Vec<u32>]) {
        let mut expected_rc = vec![0u32; core.num_phys_pages];
        for &e in page_table {
            if e >= 0 {
                expected_rc[usize::try_from(e).unwrap()] += 1;
            }
        }
        for sn in snaps {
            for &p in sn {
                expected_rc[phys_usize(p)] += 1;
            }
        }
        let mut active = 0usize;
        for (p, &exp) in expected_rc.iter().enumerate() {
            assert_eq!(core.refcount(u32::try_from(p).unwrap()), exp, "refcount mismatch on page {p}");
            if exp > 0 {
                active += 1;
            }
        }
        assert_eq!(core.used_pages(), active);
        assert_eq!(core.free_pages() + active, core.num_phys_pages);
    }

    #[test]
    fn failed_snapshot_save_leaves_no_partial_references() {
        for hole in 0..4 {
            let mut core = KvPageTableCore::new(2, 4, 4, 4).unwrap();
            let mut table = [-1; 8];
            for lp in 0..4 {
                if lp != hole {
                    core.ensure_writable_page(&mut table, 1, lp);
                }
            }
            let len = 3 * KV_PAGE_SIZE + 1;
            let before = table;
            assert!(
                core.save_snapshot_pages(&table, 1, len).is_err(),
                "snapshot save with unmapped hole={hole} must fail"
            );
            assert_eq!(
                table, before,
                "failed snapshot save must not mutate page table (hole={hole})"
            );
            assert_conservation(&core, &table, &[]);
            assert_eq!(
                core.total_zero_copy_shares, 0,
                "failed snapshot save must not increment share counter (hole={hole})"
            );

            core.ensure_writable_page(&mut table, 1, hole);
            let pages = core.save_snapshot_pages(&table, 1, len).unwrap();
            assert_eq!(
                pages.len(),
                4,
                "complete snapshot save must return all 4 pages (hole={hole})"
            );
            core.release_slot(&mut table, 1);
            assert_conservation(&core, &table, std::slice::from_ref(&pages));
            core.release_snapshot_pages(&pages);
            assert_eq!(
                core.free_pages(),
                4,
                "all 4 pages must be reclaimed after slot + snapshot release (hole={hole})"
            );
        }
    }

    #[test]
    fn paged_kv_refcount_share_cow_and_reclaim() {
        let max_batch = 4;
        let max_pages = 8;
        let num_phys = 16;
        let hbm_hot = 4;
        let mut core = KvPageTableCore::new(max_batch, max_pages, num_phys, hbm_hot).unwrap();
        let mut pt = vec![-1i32; max_batch * max_pages];
        let mut pool_data = vec![0u8; num_phys * KV_PAGE_SIZE];

        // Slot 0 writes 300 entries (page 0 full [0..256), page 1 partial [0..44)).
        for lp in 0..2 {
            let res = core.ensure_writable_page(&mut pt, 0, lp);
            assert!(matches!(res, PageEnsureResult::Ready { allocated: true, cow_forked: None }));
        }
        // HBM-hot pages allocated first (0, 1).
        assert_eq!(pt[0], 0);
        assert_eq!(pt[1], 1);
        for i in 0..300usize {
            let phys = usize::try_from(pt[i >> KV_PAGE_SHIFT]).unwrap();
            pool_data[phys * KV_PAGE_SIZE + (i & KV_PAGE_MASK)] = u8::try_from(i % 251).unwrap();
        }

        // Zero-copy save snapshot at comp_len = 300 (retains pages 0 and 1).
        let snap = core.save_snapshot_pages(&pt, 0, 300).unwrap();
        assert_eq!(snap, vec![0, 1]);
        assert_eq!(core.refcount(0), 2);
        assert_eq!(core.refcount(1), 2);
        assert_conservation(&core, &pt, std::slice::from_ref(&snap));

        // Slots 1 and 2 restore the exact same snapshot (zero-copy!).
        core.restore_snapshot_pages(&mut pt, 1, &snap, 300).unwrap();
        core.restore_snapshot_pages(&mut pt, 2, &snap, 300).unwrap();
        assert_eq!(core.refcount(0), 4);
        assert_eq!(core.refcount(1), 4);
        assert_conservation(&core, &pt, std::slice::from_ref(&snap));

        // Slot 1 appends at comp_slot = 300 (logical page 1, offset 44) -> CoW forks ONLY page 1!
        let r1 = core.ensure_writable_page(&mut pt, 1, 1);
        let PageEnsureResult::Ready { cow_forked: Some((old1, new1)), .. } = r1 else {
            panic!("expected CoW fork on shared tail page for slot 1, got {r1:?}");
        };
        assert_eq!(old1, 1);
        assert_ne!(new1, 1);
        let old1_u = phys_usize(old1);
        let new1_u = phys_usize(new1);
        let tail_off = 300 % KV_PAGE_SIZE;
        pool_data.copy_within(
            old1_u * KV_PAGE_SIZE..(old1_u + 1) * KV_PAGE_SIZE,
            new1_u * KV_PAGE_SIZE,
        );
        pool_data[new1_u * KV_PAGE_SIZE + tail_off] = 0xAA;

        // Slot 2 ALSO appends at comp_slot = 300 -> CoW forks its own exclusive page 1!
        let r2 = core.ensure_writable_page(&mut pt, 2, 1);
        let PageEnsureResult::Ready { cow_forked: Some((old2, new2)), .. } = r2 else {
            panic!("expected CoW fork on shared tail page for slot 2, got {r2:?}");
        };
        assert_eq!(old2, 1);
        assert_ne!(new2, new1);
        let old2_u = phys_usize(old2);
        let new2_u = phys_usize(new2);
        pool_data.copy_within(
            old2_u * KV_PAGE_SIZE..(old2_u + 1) * KV_PAGE_SIZE,
            new2_u * KV_PAGE_SIZE,
        );
        pool_data[new2_u * KV_PAGE_SIZE + tail_off] = 0xBB;

        // Verify: page 0 is STILL shared across slot 0, 1, 2, and snap!
        assert_eq!(pt[0], 0);
        assert_eq!(pt[max_pages], 0);
        assert_eq!(pt[2 * max_pages], 0);
        assert_eq!(core.refcount(0), 4);
        // Verify: slot 1, slot 2, and snapshot have isolated tail pages with intact [0..300) prefix!
        assert_eq!(pool_data[new1_u * KV_PAGE_SIZE + 44], 0xAA);
        assert_eq!(pool_data[new2_u * KV_PAGE_SIZE + 44], 0xBB);
        assert_eq!(pool_data[KV_PAGE_SIZE + 44], 0); // original snapshot tail untouched!
        for i in 256..300 {
            let exp = u8::try_from(i % 251).unwrap();
            assert_eq!(pool_data[new1_u * KV_PAGE_SIZE + (i & KV_PAGE_MASK)], exp);
            assert_eq!(pool_data[new2_u * KV_PAGE_SIZE + (i & KV_PAGE_MASK)], exp);
        }

        // Release all slots and evict snapshot -> 100% deterministic reclamation, 0 leaks!
        core.release_slot(&mut pt, 0);
        core.release_slot(&mut pt, 1);
        core.release_slot(&mut pt, 2);
        assert_conservation(&core, &pt, std::slice::from_ref(&snap));
        assert_eq!(core.used_pages(), 2); // only snap holds pages 0 and 1

        core.release_snapshot_pages(&snap);
        assert_conservation(&core, &pt, &[]);
        assert_eq!(core.used_pages(), 0);
        assert_eq!(core.free_pages(), num_phys);
    }

    #[test]
    fn cow_errors_preserve_mappings_and_hold_pages_until_drained() {
        for drain_fails in [false, true] {
            let mut core = KvPageTableCore::new(1, 1, 2, 2).unwrap();
            let mut table = [-1];
            core.ensure_writable_page(&mut table, 0, 0);
            let snap = core.save_snapshot_pages(&table, 0, 1).unwrap();
            let mut drained = false;
            let result = core.try_ensure_writable_page(
                &mut table,
                0,
                0,
                |old, new| {
                    assert_eq!((old, new), (0, 1), "fork must pair existing page 0 with fresh page 1");
                    anyhow::bail!("index copy rejected after main copy")
                },
                || {
                    drained = true;
                    ensure!(!drain_fails, "stream sync failed");
                    Ok(())
                },
            );
            assert!(result.is_err(), "failed D2D fork copy must return Err (drain_fails={drain_fails})");
            assert!(drained, "failed D2D fork copy must drain stream (drain_fails={drain_fails})");
            assert_eq!(table, [0], "failed D2D fork copy must preserve original page mapping");
            assert_eq!(core.total_cow_forks, 0, "failed D2D fork copy must not increment cow counter");
            if drain_fails {
                assert_eq!(
                    core.quarantined_fork,
                    Some((0, 1)),
                    "failed drain must quarantine both physical pages"
                );
                assert!(
                    core.try_ensure_writable_page(&mut table, 0, 0, |_, _| Ok(()), || Ok(()))
                        .is_err(),
                    "quarantined KV source must reject subsequent writes"
                );
                core.release_slot(&mut table, 0);
                core.release_snapshot_pages(&snap);
                assert_eq!(core.free_pages(), 0, "quarantined pages must stay off free list");
                assert_eq!(
                    (core.refcount(0), core.refcount(1)),
                    (1, 1),
                    "quarantined pages must remain pinned with refcount 1"
                );
            } else {
                assert_conservation(&core, &table, std::slice::from_ref(&snap));
                assert_eq!(core.free_pages(), 1, "drained failed fork must reclaim new page");
                let retry = core
                    .try_ensure_writable_page(&mut table, 0, 0, |_, _| Ok(()), || {
                        panic!("unexpected drain")
                    })
                    .unwrap();
                assert!(
                    matches!(retry, PageEnsureResult::Ready { cow_forked: Some((0, 1)), .. }),
                    "subsequent fork after clean drain must succeed"
                );
                assert_conservation(&core, &table, &[snap]);
            }
        }
    }

    #[test]
    fn paged_kv_out_of_pages_and_eviction_recovery() {
        let mut core = KvPageTableCore::new(2, 4, 2, 1).unwrap();
        let mut pt = vec![-1i32; 8];
        // Slot 0 takes both physical pages.
        assert!(matches!(
            core.ensure_writable_page(&mut pt, 0, 0),
            PageEnsureResult::Ready { allocated: true, .. }
        ));
        assert!(matches!(
            core.ensure_writable_page(&mut pt, 0, 1),
            PageEnsureResult::Ready { allocated: true, .. }
        ));
        let snap = core.save_snapshot_pages(&pt, 0, 300).unwrap();
        core.release_slot(&mut pt, 0);
        // Both pages are still held by `snap`; slot 1 cannot allocate a new page until `snap` is evicted.
        assert_eq!(core.ensure_writable_page(&mut pt, 1, 0), PageEnsureResult::OutOfPages);
        core.release_snapshot_pages(&snap);
        assert!(matches!(
            core.ensure_writable_page(&mut pt, 1, 0),
            PageEnsureResult::Ready { allocated: true, .. }
        ));
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "end-to-end GB300 GPU test for PagedKvSource zero-copy share, CoW tail isolation, and reclamation")]
    fn gb300_paged_kv_source_cow_gpu_isolation() {
        let dev = ds_cuda::Gb300Device::init().expect("init GB300 SM103");
        let stream = dev.create_stream().expect("stream");

        let max_batch = 4usize;
        let max_comp_len = 768usize; // 3 pages of 256
        let num_phys_pages = 12usize;
        let hbm_hot_pages = 4usize;
        let mut pkv =
            PagedKvSource::alloc(max_batch, max_comp_len, num_phys_pages, hbm_hot_pages).unwrap();
        let _ = pkv.prefault_hbm_and_bind_grace(&stream).unwrap();
        stream.sync().unwrap();

        let head_dim = 512usize;
        let idx_dim = 128usize;
        let rope_dim = 64usize;
        let cos_sin_host: Vec<f32> = (0..1024 * rope_dim)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let cos_sin_d = ds_cuda::DeviceBuf::from_slice(&cos_sin_host, &stream).unwrap();
        let kn_d = ds_cuda::DeviceBuf::from_slice(&vec![0x3F80u16; idx_dim], &stream).unwrap();

        // Helper to append `n` tokens for `slot` starting at `start_c` with distinct fill `val`.
        let append_tokens = |pkv: &mut PagedKvSource, slot: usize, start_c: usize, n: usize, val: f32| {
            for c in start_c..start_c + n {
                let lp = c >> KV_PAGE_SHIFT;
                let copy_n = if (c & KV_PAGE_MASK) == 0 { 0 } else { KV_PAGE_SIZE };
                assert!(
                    pkv.ensure_writable_page(slot, lp, copy_n, &stream).unwrap(),
                    "ensure writable KV page for slot={slot} lp={lp}"
                );
            }
            let raw_k = ds_cuda::DeviceBuf::from_slice(&vec![val; n * idx_dim], &stream).unwrap();
            let lat_bits = half::bf16::from_f32(val).to_bits();
            let lat_d = ds_cuda::DeviceBuf::from_slice(&vec![lat_bits; n * head_dim], &stream).unwrap();
            let pos_h: Vec<i32> = (start_c..start_c + n).map(count_i32).collect();
            let slots_h = vec![count_i32(slot); n];
            let pos_d = ds_cuda::DeviceBuf::from_slice(&pos_h, &stream).unwrap();
            let slots_d = ds_cuda::DeviceBuf::from_slice(&slots_h, &stream).unwrap();
            check_cuda(
                // SAFETY: all buffers sized for `n` tokens on `stream`.
                unsafe {
                    ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                        raw_k.as_ptr(),
                        kn_d.as_ptr(),
                        lat_d.as_ptr(),
                        cos_sin_d.as_ptr(),
                        pos_d.as_ptr(),
                        slots_d.as_ptr(),
                        pkv.index_k_pool.as_mut_ptr(),
                        pkv.compress_kv_pool.as_mut_ptr(),
                        pkv.page_table.as_ptr(),
                        pkv.max_pages_i32(),
                        count_i32(max_comp_len),
                        count_i32(n),
                        1,
                        count_i32(head_dim),
                        count_i32(idx_dim),
                        count_i32(rope_dim),
                        1e-20,
                        stream.raw(),
                    )
                },
                "gpu_cow_append",
            )
            .unwrap();
            stream.sync().unwrap();
        };

        // 1. Slot 0 writes 300 prefix entries (page 0 full [0..256), page 1 partial [0..44)).
        append_tokens(&mut pkv, 0, 0, 300, 1.0);
        assert_eq!(pkv.core.used_pages(), 2);
        assert_eq!(pkv.core.total_cow_forks, 0);

        // 2. Zero-copy save snapshot at comp_len = 300 and restore into slots 1 & 2.
        let snap = pkv.save_snapshot_pages(0, 300).unwrap();
        pkv.restore_snapshot_pages(1, &snap, 300).unwrap();
        pkv.restore_snapshot_pages(2, &snap, 300).unwrap();
        assert_eq!(pkv.core.used_pages(), 2); // ZERO duplicate physical pages!
        assert_eq!(pkv.core.refcount(snap[0]), 4);
        assert_eq!(pkv.core.refcount(snap[1]), 4);

        // Snapshot of original tail entry 299 bytes before any fork.
        let mut pool_host = vec![0u8; num_phys_pages * COMP_KV_PAGE_BYTES];
        pkv.compress_kv_pool.copy_to_host(&mut pool_host, &stream).unwrap();
        stream.sync().unwrap();
        let orig_299 = {
            let off = (phys_usize(snap[1]) * KV_PAGE_SIZE + (299 % KV_PAGE_SIZE)) * COMP_KV_BYTES;
            pool_host[off..off + COMP_KV_BYTES].to_vec()
        };

        // 3. Slots 1 and 2 append divergent tokens at [300..308) -> CoW forks ONLY page 1!
        append_tokens(&mut pkv, 1, 300, 8, 2.0);
        append_tokens(&mut pkv, 2, 300, 8, -3.0);
        assert_eq!(pkv.core.total_cow_forks, 2);
        assert_eq!(pkv.core.used_pages(), 4); // shared page 0 + snap/slot0 page 1 + slot1 page 1 + slot2 page 1
        assert_eq!(pkv.core.refcount(snap[0]), 4); // full page 0 STILL shared across all 4!

        let pt = pkv.page_table.as_slice();
        let mp = pkv.max_pages();
        assert_eq!(pt[0], pt[mp]);
        assert_eq!(pt[0], pt[2 * mp]);
        let s1_p1 = usize::try_from(pt[mp + 1]).unwrap();
        let s2_p1 = usize::try_from(pt[2 * mp + 1]).unwrap();
        assert_ne!(s1_p1, phys_usize(snap[1]));
        assert_ne!(s2_p1, phys_usize(snap[1]));
        assert_ne!(s1_p1, s2_p1);

        // Prefix entry 299 preserved identically on both forked pages; entry 300 diverged cleanly!
        pkv.compress_kv_pool.copy_to_host(&mut pool_host, &stream).unwrap();
        stream.sync().unwrap();
        let s1_299_off = (s1_p1 * KV_PAGE_SIZE + (299 % KV_PAGE_SIZE)) * COMP_KV_BYTES;
        let s2_299_off = (s2_p1 * KV_PAGE_SIZE + (299 % KV_PAGE_SIZE)) * COMP_KV_BYTES;
        assert_eq!(&pool_host[s1_299_off..s1_299_off + COMP_KV_BYTES], orig_299.as_slice());
        assert_eq!(&pool_host[s2_299_off..s2_299_off + COMP_KV_BYTES], orig_299.as_slice());
        let s1_300_off = (s1_p1 * KV_PAGE_SIZE + (300 % KV_PAGE_SIZE)) * COMP_KV_BYTES;
        let s2_300_off = (s2_p1 * KV_PAGE_SIZE + (300 % KV_PAGE_SIZE)) * COMP_KV_BYTES;
        assert_ne!(
            &pool_host[s1_300_off..s1_300_off + COMP_KV_BYTES],
            &pool_host[s2_300_off..s2_300_off + COMP_KV_BYTES]
        );

        // 4. Deterministic leak-free reclamation.
        pkv.release_slot(0);
        pkv.release_slot(1);
        pkv.release_slot(2);
        pkv.release_snapshot_pages(&snap);
        assert_eq!(pkv.core.used_pages(), 0);
        assert_eq!(pkv.core.free_pages(), num_phys_pages);
    }

    #[test]
    fn paged_kv_slot_first_phys_page_and_shared_mirror() {
        let dev = ds_cuda::Gb300Device::init().expect("init GPU");
        let stream = dev.create_stream().expect("stream");
        let mut pkv = PagedKvSource::alloc(4, 512, 8, 4).expect("alloc paged kv");
        let table: Arc<[AtomicU64]> =
            Arc::from((0..16).map(|_| AtomicU64::new(0)).collect::<Vec<_>>());
        let ep_rank = 2usize;
        let ep_size = 4usize;
        pkv.attach_shared_slot_phys0(Arc::clone(&table), ep_rank, ep_size);

        assert_eq!(pkv.slot_first_phys_page(0), None, "fresh slot 0 unmapped");
        assert_eq!(pkv.slot_first_phys_page(99), None, "oob slot returns None");
        assert_eq!(table[ep_rank].load(Ordering::Acquire), 0, "fresh mirror is 0");

        assert!(pkv.ensure_writable_page(0, 0, 0, &stream).unwrap(), "alloc page 0");
        let p0 = pkv.slot_first_phys_page(0).expect("page 0 mapped");
        let exp0 = (u64::try_from(ep_rank).expect("rank fits u64") << 32) | (u64::from(p0) + 1);
        assert_eq!(table[ep_rank].load(Ordering::Acquire), exp0, "mirror reflects phys0");

        // Zero-copy restore into local slot 1 shares the exact same physical page 0 & group ID!
        let snap = pkv.save_snapshot_pages(0, 16).expect("save snap");
        pkv.restore_snapshot_pages(1, &snap, 16).expect("restore snap");
        assert_eq!(pkv.slot_first_phys_page(1), Some(p0), "restored slot shares phys0");
        assert_eq!(
            table[ep_size + ep_rank].load(Ordering::Acquire),
            exp0,
            "shared mirror matches across slots sharing prefix"
        );

        // Release slot 1 resets its mirror back to 0 without affecting slot 0.
        pkv.release_slot(1);
        assert_eq!(pkv.slot_first_phys_page(1), None, "released slot 1 unmapped");
        assert_eq!(table[ep_size + ep_rank].load(Ordering::Acquire), 0, "released mirror is 0");
        assert_eq!(table[ep_rank].load(Ordering::Acquire), exp0, "slot 0 unaffected");

        pkv.release_slot(0);
        pkv.release_snapshot_pages(&snap);
        assert_eq!(table[ep_rank].load(Ordering::Acquire), 0, "slot 0 mirror cleared");
    }
}
