/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Kai Krakow
 * SPDX-License-Identifier: MIT
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

/*
 * Diagnostic counters for video memory pressure, shown in
 * /proc/driver/nvidia/vram_pressure. Each event counts how often a path
 * that only runs when memory is short was taken, the bytes involved and
 * when it last happened (CLOCK_MONOTONIC), so a sampler can tell when a
 * workload ran out of video memory without tracing every RM call.
 *
 * This header has two identical copies: src/common/sdk/nvidia/inc for RM
 * and kernel-open/common/inc for the kernel modules.
 */

#ifndef _NV_VRAM_PRESSURE_H_
#define _NV_VRAM_PRESSURE_H_

#include <nvtypes.h>
#include <nv-kernel-interface-api.h>

typedef enum
{
    /* RM: a video memory allocation failed for lack of memory. */
    NV_VRAM_PRESSURE_VIDMEM_ALLOC_FAIL = 0,
    /* RM: a system memory allocation was retried with smaller pages. */
    NV_VRAM_PRESSURE_SYSMEM_PAGE_RETRY,
    /* RM: NV_ESC_RM_MAP_MEMORY_DMA returned an error. */
    NV_VRAM_PRESSURE_DMA_MAP_FAIL,
    /* RM: NV_ESC_RM_UNMAP_MEMORY_DMA returned an error. */
    NV_VRAM_PRESSURE_DMA_UNMAP_FAIL,
    /* nvidia-drm: a compressible GEM allocation was retried without compression. */
    NV_VRAM_PRESSURE_GEM_NO_COMPRESSION,
    /* nvidia-drm: an offscreen GEM allocation fell back to system memory. */
    NV_VRAM_PRESSURE_GEM_SYSMEM_FALLBACK,
    /* nvidia-drm: a GEM allocation failed. */
    NV_VRAM_PRESSURE_GEM_ALLOC_FAIL,
    /* nvidia-drm: a GEM allocation was refused by the allocation back-off. */
    NV_VRAM_PRESSURE_GEM_BACKOFF,
    /* RM: an unmap found no DMA mapping in its range and was ignored. */
    NV_VRAM_PRESSURE_DMA_UNMAP_UNREGISTERED,
    /* kernel: order-0 system memory taken as whole pageblocks. */
    NV_VRAM_PRESSURE_SYSMEM_BLOCK,
    /* kernel: order-0 system memory left to single pages for lack of free pageblocks, rests of two pageblocks or more. */
    NV_VRAM_PRESSURE_SYSMEM_BLOCK_FALLBACK,
    /* kernel: order-0 system memory taken from the reserve of free pageblocks. */
    NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE,
    /* kernel: idle page pools given back to the buddy allocator. */
    NV_VRAM_PRESSURE_PAGE_POOL_TRIM,
    /* kernel: order-0 system memory taken from reserve blocks that came from CMA. */
    NV_VRAM_PRESSURE_SYSMEM_BLOCK_CMA,
    /* kernel: a rest of one to two pageblocks left to single pages, no buddy pair in the reserve. */
    NV_VRAM_PRESSURE_SYSMEM_BLOCK_TAIL,
    /* kernel: order-0 system memory of less than a pageblock taken from the small-page arena. */
    NV_VRAM_PRESSURE_SYSMEM_ARENA,
    /* kernel: a pageblock added to the small-page arena. */
    NV_VRAM_PRESSURE_SYSMEM_ARENA_BLOCK,
    /* kernel: order-0 system memory of less than a pageblock left to single pages, the arena was full or got no pageblock. */
    NV_VRAM_PRESSURE_SYSMEM_ARENA_FALLBACK,
    /* RM: a PMA video memory allocation failed with NV_ERR_NO_MEMORY. */
    NV_VRAM_PRESSURE_PMA_ALLOC_FAIL,
    /* RM: a contiguous PMA video memory allocation failed with NV_ERR_NO_MEMORY. */
    NV_VRAM_PRESSURE_PMA_CONTIG_FAIL,
    /* kernel: the shrinker gave blocks of the pageblock reserve back (bytes given back). */
    NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_SHRINK,
    /* kernel: a block added to the pageblock reserve. */
    NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_REFILL,
    /* kernel: a refill of the pageblock reserve got no block and waits for a retry. */
    NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_REFILL_FAIL,
    /* kernel: a refill of the pageblock reserve held a buddy block back for low free memory and found none in CMA. */
    NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_REFILL_LOW,
    /* nvidia-drm: the system memory fallback of an offscreen GEM allocation succeeded. */
    NV_VRAM_PRESSURE_GEM_SYSMEM_ALLOC_OK,
    NV_VRAM_PRESSURE_EVENT_COUNT
} nv_vram_pressure_event_t;

/* Count one event of the given kind involving the given number of bytes. */
void NV_API_CALL os_vram_pressure_event(NvU32 event, NvU64 bytes);

/* Read one counter: events, bytes and the time of the last event in ns. */
void NV_API_CALL os_vram_pressure_get(NvU32 event, NvU64 *count, NvU64 *bytes,
                                      NvU64 *last_ns);

/*
 * Failed PMA allocations made cheaper: the steps skipped because they could
 * not change the result.
 */
typedef enum
{
    /* the wait for the scrubber after the last pass, with no pass after it */
    NV_PMA_CHEAP_SCRUB2_SKIPPED = 0,
    /*
     * the first wait for the scrubber, after a pass without eviction: the
     * free memory, pages being scrubbed included, is short of the request
     */
    NV_PMA_CHEAP_SCRUB1_SKIPPED_SHORT,
    /* ... or the scrubber holds no work */
    NV_PMA_CHEAP_SCRUB1_SKIPPED_IDLE,
    /*
     * A check found the scrubber's list empty while a free had frames
     * marked as being scrubbed that it had not handed to the scrubber yet,
     * and did not call the scrubber idle
     */
    NV_PMA_CHEAP_SCRUB_PENDING,
    /*
     * the first wait for the scrubber, after a pass without eviction: a
     * contiguous allocation finds no run even with the pages being
     * scrubbed counted as free
     */
    NV_PMA_CHEAP_SCRUB1_SKIPPED_NORUN,
    /* the retry after the first wait, with no frame freed since the first pass */
    NV_PMA_CHEAP_SCAN2_SKIPPED,
    /* a contiguous allocation failed from the negative cache, without a scan */
    NV_PMA_CHEAP_NEG_CACHE_HIT,
    /* a failed contiguous allocation entered into the negative cache */
    NV_PMA_CHEAP_NEG_CACHE_STORE,
    NV_PMA_CHEAP_EVENT_COUNT
} nv_pma_cheap_event_t;

/*
 * Why nv_pma_large_from_top left a large contiguous allocation at the
 * bottom of the region: unpinned (UVM), persistent as asked for by the
 * allocation, partial results allowed, or a placement of its own (a
 * direction, an address range, a region, a minimum speed, localized or
 * protected memory, the blacklist off).
 */
typedef enum
{
    NV_PMA_FROM_TOP_SKIP_UNPINNED = 0,
    NV_PMA_FROM_TOP_SKIP_PERSIST,
    NV_PMA_FROM_TOP_SKIP_PARTIAL,
    NV_PMA_FROM_TOP_SKIP_PLACEMENT,
    NV_PMA_FROM_TOP_SKIP_COUNT
} nv_pma_from_top_skip_t;

/*
 * Small allocations and nv_pma_small_best_fit: placed in the smallest free
 * runs they fit in, placed by the first fit instead (too few free pages
 * for best fit, or none at all: the allocation failed or took evictable
 * pages) or left to a placement of their own (a direction, an address
 * range, a region, a minimum speed, localized or protected memory, the
 * blacklist off).
 */
typedef enum
{
    NV_PMA_BEST_FIT_PLACED = 0,
    NV_PMA_BEST_FIT_FALLBACK,
    NV_PMA_BEST_FIT_SKIP,
    NV_PMA_BEST_FIT_EVENT_COUNT
} nv_pma_best_fit_event_t;

/*
 * The reserve at the bottom of the region (nv_pma_small_reserve_mb):
 * small allocations (up to nv_pma_small_max_kb) placed within it, placed
 * above it (because it was full, or with nv_pma_small_best_fit in a
 * smaller run above it), the others held above it and placed, and those
 * held that failed for any reason (no memory above the reserve, a hit of
 * the negative cache, too little memory at all), and allocations with a
 * placement of their own, which are not held (see
 * nv_pma_best_fit_event_t); and the held ones that got pages within the
 * reserve by eviction, which looks at the whole region.
 */
typedef enum
{
    NV_PMA_RESERVE_SMALL = 0,
    NV_PMA_RESERVE_OVERFLOW,
    NV_PMA_RESERVE_HELD,
    NV_PMA_RESERVE_HELD_FAIL,
    NV_PMA_RESERVE_SKIP,
    NV_PMA_RESERVE_EVICT_INTRUSION,
    NV_PMA_RESERVE_EVENT_COUNT
} nv_pma_reserve_event_t;

/*
 * Details of the failed contiguous PMA allocations, read by
 * /proc/driver/nvidia/pma_contig_fail. The last_* fields of one failure are
 * written one by one, so two failures at once can mix them.
 */
typedef struct
{
    NvU64 count;
    NvU64 last_ns;
    NvU64 last_bytes;
    NvU64 max_bytes;
    NvU64 last_page_size;
    NvU64 last_flags;
    NvU64 last_largest_free;
    NvU64 min_largest_free;
    NvU64 last_free_bytes;
    /* failures with a PMA eviction callback registered (only nvidia-uvm registers one) */
    NvU64 evict_cb;
    /* failures with a free run at least as large as the request */
    NvU64 largest_fits;
    /* failures with at least as much free memory as the request in total */
    NvU64 total_fits;
    /* failures with enough free memory in total but no run large enough */
    NvU64 frag_fail;
    /* time from entering pmaAllocatePages() to the failed return, in ns */
    NvU64 fail_ns_total;
    NvU64 fail_ns_max;
    NvU64 last_fail_ns;
    /* the same for every NV_ERR_NO_MEMORY failure, contiguous or not */
    NvU64 nomem_ns_total;
    NvU64 nomem_ns_max;
    /* eviction attempts inside pmaAllocatePages(), for any allocation */
    NvU64 evict_attempts;
    NvU64 evict_success;
    NvU64 evict_ns_total;
    NvU64 evict_ns_max;
    /* entries into the eviction helpers and their callback invocations */
    NvU64 contig_entries;
    NvU64 contig_cb_calls;
    NvU64 pages_entries;
    NvU64 pages_cb_calls;
    /* failed contiguous allocations that called no eviction helper */
    NvU64 fail_no_helper;
    /* ... that called one, and the last call failed */
    NvU64 fail_helper_failed;
    /* ... that waited for the scrubber and retried with eviction turned off */
    NvU64 fail_scrub_retired;
    /* the last failed contiguous allocation */
    NvU64 last_helper_calls;
    NvU64 last_helper_status;
    NvU64 last_scrub_waited;
    NvU64 last_free_frames_before_scrub;
    NvU64 last_free_frames_after_scrub;
    NvU64 last_scrub_retired;
    /*
     * Where the time of the failed contiguous allocations goes: waiting for
     * the allocation mutex, the scan before and after the first wait for the
     * scrubber, the two waits for the scrubber, and the free memory and
     * largest free run that pmaAllocatePages() reads for these statistics
     * after the failure (diag_*). scrubN_items counts the waits that
     * collected finished scrub work. in_flight_* counts the other
     * allocations inside pmaAllocatePages() when the failed one entered.
     */
    NvU64 lock_wait_ns_total;
    NvU64 lock_wait_ns_max;
    NvU64 scan1_ns_total;
    NvU64 scan1_ns_max;
    NvU64 scrub1_ns_total;
    NvU64 scrub1_ns_max;
    NvU64 scrub1_items;
    NvU64 scan2_ns_total;
    NvU64 scan2_ns_max;
    NvU64 scrub2_ns_total;
    NvU64 scrub2_ns_max;
    NvU64 scrub2_items;
    NvU64 diag_ns_total;
    NvU64 diag_ns_max;
    /* the scans with the pages being scrubbed counted as free, part of scan1 */
    NvU64 precheck_ns_total;
    NvU64 precheck_ns_max;
    NvU64 in_flight_total;
    NvU64 in_flight_max;
    NvU64 last_lock_wait_ns;
    NvU64 last_scan1_ns;
    NvU64 last_scrub1_ns;
    NvU64 last_scan2_ns;
    NvU64 last_scrub2_ns;
    NvU64 last_in_flight;
    /* every allocation that took the allocation mutex, failed or not */
    NvU64 alloc_lock_count;
    NvU64 alloc_lock_wait_ns_total;
    NvU64 alloc_lock_wait_ns_max;
    /*
     * The failed contiguous video memory allocations (vidmem) by what the
     * client asked for: NVOS32_ATTR_PHYSICALITY (default, noncontiguous,
     * contiguous, allow noncontiguous), NVOS32_ATTR_FORMAT (pitch, swizzled,
     * block linear, other), NVOS32_ATTR2_ISO and NVOS32_TYPE (types above
     * NV_PMA_VIDMEM_TYPES - 1 count in the last one). vidmem_plain counts
     * those with default physicality that are neither swizzled, nor ISO,
     * nor a primary surface or a cursor.
     */
    NvU64 vidmem_fail;
    NvU64 vidmem_phys[4];
    NvU64 vidmem_format[4];
    NvU64 vidmem_iso;
    NvU64 vidmem_plain;
#define NV_PMA_VIDMEM_TYPES 32
    NvU64 vidmem_type[NV_PMA_VIDMEM_TYPES];
    NvU64 last_vidmem_attr;
    NvU64 last_vidmem_attr2;
    NvU64 last_vidmem_owner;
    NvU64 last_vidmem_type;
    NvU64 last_vidmem_bytes;
    /* steps of failed allocations skipped, by nv_pma_cheap_event_t */
    NvU64 cheap[NV_PMA_CHEAP_EVENT_COUNT];
    /*
     * large contiguous allocations placed from the top of the region
     * (nv_pma_large_from_top), and those of them that failed
     */
    NvU64 from_top;
    NvU64 from_top_fail;
    /*
     * large contiguous allocations that nv_pma_large_from_top left at the
     * bottom, by nv_pma_from_top_skip_t
     */
    NvU64 from_top_skip[NV_PMA_FROM_TOP_SKIP_COUNT];
    /* small allocations and nv_pma_small_best_fit, by nv_pma_best_fit_event_t */
    NvU64 best_fit[NV_PMA_BEST_FIT_EVENT_COUNT];
    /* the reserve of nv_pma_small_reserve_mb, by nv_pma_reserve_event_t */
    NvU64 reserve[NV_PMA_RESERVE_EVENT_COUNT];
    /*
     * bytes in use in the reserve, sampled after the scan of the last
     * allocation that counted it, in the region it scanned last, and the
     * most seen (see nv_procfs_read_pma_contig_fail())
     */
    NvU64 reserve_used_bytes;
    NvU64 reserve_peak_bytes;
    /* reserve_held_fail that would have fit without the reserve, and their bytes */
    NvU64 reserve_held_would_fit;
    NvU64 reserve_held_would_fit_bytes;
} nv_pma_contig_fail_t;

typedef enum
{
    NV_PMA_EVICT_CONTIG_ENTRY = 0,
    NV_PMA_EVICT_CONTIG_CB,
    NV_PMA_EVICT_PAGES_ENTRY,
    NV_PMA_EVICT_PAGES_CB,
    NV_PMA_EVICT_HELPER_EVENT_COUNT
} nv_pma_evict_helper_event_t;

typedef struct
{
    NvU32 helper_calls;
    NvU32 helper_status;
    NvBool scrub_waited;
    NvBool scrub_retired;
    NvU64 free_frames_before_scrub;
    NvU64 free_frames_after_scrub;
    /* waiting for the allocation mutex and the scrubber valid lock */
    NvU64 lock_wait_ns;
    /* the scans before [0] and after [1] the first wait for the scrubber */
    NvU64 scan_ns[2];
    /* the waits for the scrubber after these scans, and the scrub work they collected */
    NvU64 scrub_ns[2];
    NvU64 scrub_items[2];
    /* reading the free memory and the largest free run after the failure */
    NvU64 diag_ns;
    /*
     * scanning again with the pages being scrubbed counted as free, to see
     * whether the first wait for the scrubber can help; part of scan_ns[0]
     */
    NvU64 precheck_ns;
    /* other allocations inside pmaAllocatePages() at entry */
    NvU32 in_flight;
    /* failed from the negative cache, without a scan */
    NvBool neg_cache_hit;
    /* took the allocation mutex (lock_wait_ns is valid) */
    NvBool locked;
    /* passes whose scan was timed, and waits for the scrubber that ran */
    NvU32 passes;
    NvU32 scrub_calls;
    /* placed from the top of the region (nv_pma_large_from_top) */
    NvBool from_top;
    /* small, to be placed by best fit (nv_pma_small_best_fit), and whether it was */
    NvBool best_fit;
    NvBool best_fit_used;
    /*
     * the reserve (nv_pma_small_reserve_mb): held above it, a small one
     * placed above it, and whether the bytes in use in it were counted
     */
    NvBool reserve_held;
    NvBool reserve_overflow;
    NvBool reserve_counted;
    NvBool reserve_evict_intrusion;
    NvU64  reserve_used_bytes;
    /* frames of the reserve a held one was kept above, before the cap */
    NvU64  reserve_frames;
    /* bytes of a failed held one that would have fit without the reserve */
    NvU64  reserve_would_fit_bytes;
} nv_pma_alloc_trace_t;

/*
 * Latency histograms of all PMA allocations, in log2 buckets of
 * NV_PMA_LATENCY_BOUND_NS(0) << k: bucket 0 holds times below 1 us, bucket k
 * times from 1 us << (k - 1) up to below 1 us << k, the last one 16.384 ms
 * and more. lock_wait and scan count the allocations that took the mutex or
 * scanned; scrub_* those that waited for the scrubber; total_* every
 * allocation that succeeded or failed for lack of memory, the failures from
 * the negative cache included.
 */
#define NV_PMA_LATENCY_BUCKETS 16
#define NV_PMA_LATENCY_BOUND_NS(k) (1000ULL << (k))

typedef enum
{
    NV_PMA_LATENCY_LOCK_WAIT = 0,
    NV_PMA_LATENCY_SCAN,
    NV_PMA_LATENCY_SCRUB_OK,
    NV_PMA_LATENCY_SCRUB_FAIL,
    NV_PMA_LATENCY_TOTAL_OK,
    NV_PMA_LATENCY_TOTAL_FAIL,
    NV_PMA_LATENCY_PHASES
} nv_pma_latency_phase_t;

/* Count one failed contiguous PMA allocation that took fail_ns. */
void NV_API_CALL os_pma_contig_fail_event(NvU64 bytes, NvU64 page_size,
                                          NvU32 flags, NvU64 largest_free,
                                          NvU64 free_bytes, NvBool evict_cb,
                                          NvU64 fail_ns);

/* Record the duration of one PMA allocation that failed for lack of memory. */
void NV_API_CALL os_pma_nomem_event(NvU64 fail_ns);

/* Record one eviction attempt of PMA, its duration and whether it succeeded. */
void NV_API_CALL os_pma_evict_event(NvU64 evict_ns, NvBool success);

void NV_API_CALL os_pma_evict_helper_event(NvU32 event);

void NV_API_CALL os_pma_contig_fail_trace(const nv_pma_alloc_trace_t *trace);

/* Record how long one PMA allocation waited for the allocation mutex. */
void NV_API_CALL os_pma_lock_wait_event(NvU64 wait_ns);

/* Count one step of a failed PMA allocation skipped (nv_pma_cheap_event_t). */
void NV_API_CALL os_pma_cheap_event(NvU32 event);

/*
 * Count one failed contiguous video memory allocation by the attributes the
 * client asked for. phys and format are the NVOS32_ATTR_PHYSICALITY and
 * NVOS32_ATTR_FORMAT values, plain as described in nv_pma_contig_fail_t.
 */
void NV_API_CALL os_pma_vidmem_fail_event(NvU32 attr, NvU32 attr2, NvU32 owner,
                                          NvU32 type, NvU32 phys, NvU32 format,
                                          NvBool iso, NvBool plain, NvU64 bytes);

/* Read the details of the failed contiguous PMA allocations. */
void NV_API_CALL os_pma_contig_fail_get(nv_pma_contig_fail_t *stats);

/*
 * Whether a contiguous allocation of bytes that leaves its placement to PMA
 * is placed from the top of the region: the module parameters
 * nv_pma_large_from_top and nv_pma_large_threshold_kb.
 */
NvBool NV_API_CALL os_pma_from_top(NvU64 bytes);

/* Count one allocation placed from the top, and whether it failed. */
void NV_API_CALL os_pma_from_top_event(NvBool failed);

/* Count one large contiguous allocation left at the bottom, and why. */
void NV_API_CALL os_pma_from_top_skip_event(NvU32 reason);

/*
 * Whether an allocation of bytes, below nv_pma_large_threshold_kb, is placed
 * in the smallest free run it fits in: the module parameter
 * nv_pma_small_best_fit.
 */
NvBool NV_API_CALL os_pma_small_best_fit(NvU64 bytes);

/* Count one small allocation by nv_pma_best_fit_event_t. */
void NV_API_CALL os_pma_best_fit_event(NvU32 event);

/*
 * The reserve at the bottom of the region for an allocation of bytes:
 * NV_TRUE if it is on (nv_pma_small_reserve_mb), with its size in
 * *pReserveBytes and in *pSmall whether the allocation may be placed in it
 * (up to nv_pma_small_max_kb).
 */
NvBool NV_API_CALL os_pma_small_reserve(NvU64 bytes, NvU64 *pReserveBytes, NvBool *pSmall);

/* Count one allocation by nv_pma_reserve_event_t. */
void NV_API_CALL os_pma_reserve_event(NvU32 event);

/* Note the bytes in use in the reserve after an allocation. */
void NV_API_CALL os_pma_reserve_usage(NvU64 bytes);

/*
 * Add one PMA allocation to the latency histograms: its trace, its whole
 * time and whether it succeeded (otherwise it failed for lack of memory).
 */
void NV_API_CALL os_pma_alloc_latency(const nv_pma_alloc_trace_t *trace,
                                      NvU64 total_ns, NvBool ok);

/* Read the latency histograms, NV_PMA_LATENCY_PHASES rows. */
void NV_API_CALL os_pma_latency_get(NvU64 counts[][NV_PMA_LATENCY_BUCKETS]);

#endif /* _NV_VRAM_PRESSURE_H_ */
