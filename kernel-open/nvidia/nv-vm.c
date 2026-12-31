/*
 * SPDX-FileCopyrightText: Copyright (c) 1999-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "os-interface.h"
#include "nv.h"
#include "nv-linux.h"
#include "nv-reg.h"

#include <linux/sort.h>

#if defined(NV_CMA_DEFAULT_AREA_PRESENT)
#include <linux/cma.h>
#include <linux/xarray.h>
#define NV_BLOCK_RESERVE_CMA_SUPPORTED 1
#else
#define NV_BLOCK_RESERVE_CMA_SUPPORTED 0
#endif

extern NvU32 NVreg_EnableSystemMemoryPools;

/*
 * Uncached and write-combined allocations change the page attributes of the
 * kernel mapping on alloc and free, a TLB shootdown on every CPU each time.
 * Keep their pages in separate pools that leave them uncached, so reuse
 * skips both changes.
 */
#if defined(NV_SET_PAGES_ARRAY_UC_PRESENT) && !defined(NV_SET_MEMORY_ARRAY_UC_PRESENT)
#define NV_UNCACHED_POOL_SUPPORTED 1
#else
#define NV_UNCACHED_POOL_SUPPORTED 0
#endif

static unsigned int uncached_pool_max_mb = 256;
module_param(uncached_pool_max_mb, uint, 0644);
MODULE_PARM_DESC(uncached_pool_max_mb,
                 "MiB of uncached and write-combined system memory kept uncached "
                 "for reuse after free (0 disables).");

static atomic_long_t nv_uncached_pool_pages = ATOMIC_LONG_INIT(0);

/*
 * Large order-0 allocations take whole pageblocks first and split them into
 * order-0 pages. The pages stay together for their lifetime and merge back
 * into a free pageblock when the allocation is freed, instead of pinning
 * single unmovable pages into many movable pageblocks.
 */
#define NV_SYSMEM_BLOCK_ORDER pageblock_order
#define NV_SYSMEM_BLOCK_PAGES (1U << NV_SYSMEM_BLOCK_ORDER)

static inline int nv_set_page_range_memory_type(
    struct page *page,
    NvU32 num_pages,
    NvBool bCached
)
{
#if defined(NV_SET_MEMORY_UC_PRESENT)
    unsigned long addr = (unsigned long)page_address(page);
    if (bCached)
    {
        return set_memory_wb(addr, num_pages);
    }
    else
    {
        return set_memory_uc(addr, num_pages);
    }
#elif defined(NV_SET_PAGES_UC_PRESENT)
    if (bCached)
    {
        return set_pages_wb(page, num_pages);
    }
    else
    {
        return set_pages_uc(page, num_pages);
    }
#else
    return -ENOSYS;
#endif
}

// Returns 0 or the error of the kernel, which leaves the pages as they were
static inline int nv_set_contig_memory_type(
    nvidia_pte_t *page_ptr,
    NvU32 num_pages,
    NvBool bCached
)
{
    return nv_set_page_range_memory_type(NV_GET_PAGE_STRUCT(page_ptr->phys_addr),
                                         num_pages, bCached);
}

//
// Set the caching type of page_table[first..] page by page. Returns 0, or
// the first error of the kernel: pages may then have kept their type.
//
static int nv_set_memory_type_pages(
    nv_alloc_t *at,
    NvU32 first,
    NvU32 num_pages,
    NvBool bCached
)
{
    NvU32 i;
    NV_STATUS status = NV_OK;
#if defined(NV_SET_MEMORY_ARRAY_UC_PRESENT)
    unsigned long *pages = NULL;
#elif defined(NV_SET_PAGES_ARRAY_UC_PRESENT)
    struct page **pages = NULL;
#else
    unsigned long *pages = NULL;
#endif

    nvidia_pte_t *page_ptr;
    struct page *page;
    int ret = 0;

    if (num_pages == 0)
        return 0;

    status = os_alloc_mem((void **)&pages,
                num_pages * sizeof(pages[0]));

    if (status != NV_OK)
        pages = NULL;

    //
    // If the set_{memory,page}_array_* functions are in the kernel interface,
    // it's faster to use them since they work on non-contiguous memory,
    // whereas the set_{memory,page}_*  functions do not.
    //
    if (pages)
    {
        for (i = 0; i < num_pages; i++)
        {
            page_ptr = &at->page_table[first + i];
            page = NV_GET_PAGE_STRUCT(page_ptr->phys_addr);
#if defined(NV_SET_MEMORY_ARRAY_UC_PRESENT)
            pages[i] = (unsigned long)page_address(page);
#elif defined(NV_SET_PAGES_ARRAY_UC_PRESENT)
            pages[i] = page;
#endif
        }
#if defined(NV_SET_MEMORY_ARRAY_UC_PRESENT)
        if (bCached)
        {
            ret = set_memory_array_wb(pages, num_pages);
        }
        else
        {
            ret = set_memory_array_uc(pages, num_pages);
        }
#elif defined(NV_SET_PAGES_ARRAY_UC_PRESENT)
        if (bCached)
        {
            ret = set_pages_array_wb(pages, num_pages);
        }
        else
        {
            ret = set_pages_array_uc(pages, num_pages);
        }
#endif
        os_free_mem(pages);
    }

    //
    // If the set_{memory,page}_array_* functions aren't present in the kernel
    // interface, each page has to be set individually, which has been measured
    // to be ~10x slower than using the set_{memory,page}_array_* functions.
    //
    else
    {
        for (i = 0; i < num_pages; i++)
        {
            int err = nv_set_contig_memory_type(&at->page_table[first + i], 1, bCached);

            if (ret == 0)
                ret = err;
        }
    }

    return ret;
}

/*
 * The pages of an allocation with blocks come from whole pageblocks, see
 * NV_SYSMEM_BLOCK_ORDER, so most of them lie in physically contiguous,
 * aligned runs. Setting the caching type page by page splits each 2 MiB
 * page of the kernel's direct map into 4 KiB pages, also when every page
 * of it changes: change_page_attr() only keeps a large page if one range
 * covers all of it. The split is permanent, set_memory_wb() does not
 * collapse the page table again. So set such runs with one range call
 * each: a run that covers a whole aligned 2 MiB page changes the large
 * mapping in place on the way to uncached and back to write-back.
 *
 * Pages outside of runs (from the page pools or from the fallback to single
 * pages) still take the page by page path. Both directions look for runs
 * the same way. Only the free also sees the pages from the uncached pool,
 * which may form a run by chance. That is harmless: on x86, the PAT memtype
 * of RAM is kept per page, so a range call reserves and frees exactly what
 * the array calls do.
 */
#if defined(NV_SET_MEMORY_UC_PRESENT) || defined(NV_SET_PAGES_UC_PRESENT)
#define NV_SET_BLOCK_MEMORY_TYPE_SUPPORTED 1
#else
#define NV_SET_BLOCK_MEMORY_TYPE_SUPPORTED 0
#endif

#if NV_SET_BLOCK_MEMORY_TYPE_SUPPORTED
// Number of pages in whole aligned pageblocks contiguous from page_table[i]
static NvU32 nv_block_run_pages(nv_alloc_t *at, NvU32 i, NvU32 end)
{
    const NvU64 block_size = (NvU64)NV_SYSMEM_BLOCK_PAGES << PAGE_SHIFT;
    NvU64 phys_addr = at->page_table[i].phys_addr;
    NvU32 run = 0;

    if (phys_addr & (block_size - 1))
        return 0;

    while (end - (i + run) >= NV_SYSMEM_BLOCK_PAGES)
    {
        NvU32 j;

        for (j = 0; j < NV_SYSMEM_BLOCK_PAGES; j++)
        {
            if (at->page_table[i + run + j].phys_addr !=
                phys_addr + ((NvU64)(run + j) << PAGE_SHIFT))
                return run;
        }

        run += NV_SYSMEM_BLOCK_PAGES;
    }

    return run;
}

// Returns 0, or the first error of the kernel
static int nv_set_block_memory_type(
    nv_alloc_t *at,
    NvU32 first,
    NvU32 num_pages,
    NvBool bCached
)
{
    NvU32 end = first + num_pages;
    NvU32 pages_start = first;
    NvU32 i = first;
    int ret = 0, err;

    while (i < end)
    {
        NvU32 run = nv_block_run_pages(at, i, end);

        if (run == 0)
        {
            i++;
            continue;
        }

        err = nv_set_memory_type_pages(at, pages_start, i - pages_start, bCached);
        if (ret == 0)
            ret = err;
        err = nv_set_contig_memory_type(&at->page_table[i], run, bCached);
        if (ret == 0)
            ret = err;

        i += run;
        pages_start = i;
    }

    err = nv_set_memory_type_pages(at, pages_start, end - pages_start, bCached);
    return (ret != 0) ? ret : err;
}
#endif

// Returns 0, or the first error of the kernel: pages may then have kept their type
static inline int nv_set_memory_type(
    nv_alloc_t *at,
    NvU32 first,
    NvU32 num_pages,
    NvBool bCached
)
{
    if (num_pages == 0)
        return 0;

    if (at->flags.contig)
        return nv_set_contig_memory_type(&at->page_table[first], num_pages, bCached);

#if NV_SET_BLOCK_MEMORY_TYPE_SUPPORTED
    if (at->flags.blocks)
        return nv_set_block_memory_type(at, first, num_pages, bCached);
#endif

    return nv_set_memory_type_pages(at, first, num_pages, bCached);
}

static NvU64 nv_max_sysmem_address;

void nv_set_max_sysmem_address(void)
{
    NvU64 global_max_pfn = 0ULL;
    int node_id;
    struct zone *zone;
    struct pglist_data *pgdat;
    NvU32 zone_id;

    for_each_online_node(node_id)
    {
        pgdat = NODE_DATA(node_id);

        for (zone_id = 0; zone_id < MAX_NR_ZONES; zone_id++)
        {
#ifdef CONFIG_ZONE_DEVICE
            if (zone_id == ZONE_DEVICE)
                continue;
#endif
            zone = &(pgdat->node_zones[zone_id]);
            if (!managed_zone(zone))
                continue;

            global_max_pfn = max(global_max_pfn, (NvU64)zone_end_pfn(zone));
        }
    }

    nv_max_sysmem_address = (global_max_pfn << PAGE_SHIFT) - 1;
}

static unsigned int nv_compute_gfp_mask(
    nv_state_t *nv,
    nv_alloc_t *at
)
{
    unsigned int gfp_mask = NV_GFP_KERNEL;
    struct device *dev = at->dev;

    /*
     * If we know that SWIOTLB is enabled (and therefore we avoid calling the
     * kernel to DMA-remap the pages), or if we are using dma_direct (which may
     * transparently use the SWIOTLB for pages that are unaddressable by the
     * device, in kernel versions 5.0 and later), limit our allocation pool
     * to the first 4GB to avoid allocating pages outside of our device's
     * addressable limit.
     * Also, limit the allocation to the first 4GB if explicitly requested by
     * setting the "nv->force_dma32_alloc" variable.
     */
    if (!nv || !nv_requires_dma_remap(nv) || nv_is_dma_direct(dev) || nv->force_dma32_alloc)
    {
        if ((dev && dev->dma_mask && (*(dev->dma_mask) < nv_max_sysmem_address)) ||
            (nv && nv->force_dma32_alloc))
        {
            gfp_mask = NV_GFP_KERNEL | NV_GFP_DMA32;
        }
    }

    /*
     * The caller of a fail_fast allocation retries with smaller pages, so
     * don't stall in direct reclaim and compaction for high-order pages.
     */
    if (at->flags.fail_fast && (at->order > 0))
        gfp_mask |= __GFP_NORETRY;
    else
        gfp_mask |= __GFP_RETRY_MAYFAIL;

    /*
     * __GFP_ACCOUNT is used to track/account for allocations with cgroups. The first attempt
     * at adding this flag caused crashes in some tests using CentOS and old kernels (4.18).
     * UVM has a similar guard against older versions, so we're using one here to be at-or-later
     * than the versions we support for vidmem cgroup tracking (5.14+)
     */
#if LINUX_VERSION_CODE >= KERNEL_VERSION(5, 14, 0)
    gfp_mask |= __GFP_ACCOUNT;
#endif

    if (at->flags.zeroed)
        gfp_mask |= __GFP_ZERO;

    if (at->flags.node)
        gfp_mask |= __GFP_THISNODE;

    // Compound pages are required by vm_insert_page for high-order page
    // allocations
    if (at->order > 0)
        gfp_mask |= __GFP_COMP;

    return gfp_mask;
}

// set subpages describing page
static void
nv_alloc_set_page
(
    nv_alloc_t *at,
    unsigned int page_idx,
    unsigned long virt_addr
)
{
    unsigned long phys_addr = nv_get_kern_phys_address(virt_addr);
    unsigned int os_pages_in_page = 1 << at->order;
    unsigned int base_os_page = page_idx * os_pages_in_page;
    unsigned int num_os_pages = NV_MIN(at->num_pages - base_os_page, os_pages_in_page);
    unsigned int i;

    for (i = 0; i < num_os_pages; i++)
    {
        at->page_table[base_os_page + i].virt_addr = virt_addr + i * PAGE_SIZE;
        at->page_table[base_os_page + i].phys_addr = phys_addr + i * PAGE_SIZE;
    }
}

/*
 * This function is needed for allocating contiguous physical memory in xen
 * dom0. Because of the use of xen sw iotlb in xen dom0, memory allocated by
 * NV_GET_FREE_PAGES may not be machine contiguous when size is more than
 * 1 page. nv_alloc_coherent_pages() will give us machine contiguous memory.
 * Even though we get dma_address directly in this function, we will
 * still call pci_map_page() later to get dma address. This is fine as it
 * will return the same machine address.
 */
static NV_STATUS nv_alloc_coherent_pages(
    nv_state_t *nv,
    nv_alloc_t *at
)
{
    nvidia_pte_t *page_ptr;
    NvU32 i;
    unsigned int gfp_mask;
    unsigned long virt_addr = 0;
    nv_linux_state_t *nvl;
    struct device *dev;

    if (!nv)
    {
        nv_printf(NV_DBG_MEMINFO,
            "NVRM: VM: %s: coherent page alloc on nvidiactl not supported\n", __FUNCTION__);
        return NV_ERR_NOT_SUPPORTED;
    }

    nvl = NV_GET_NVL_FROM_NV_STATE(nv);
    dev = nvl->dev;

    gfp_mask = nv_compute_gfp_mask(nv, at);

    virt_addr = (unsigned long)dma_alloc_coherent(dev,
                                                  at->num_pages * PAGE_SIZE,
                                                  &at->dma_handle,
                                                  gfp_mask);
    if (!virt_addr)
    {
        nv_printf(NV_DBG_MEMINFO,
            "NVRM: VM: %s: failed to allocate memory\n", __FUNCTION__);
        return NV_ERR_NO_MEMORY;
    }

    for (i = 0; i < at->num_pages; i++)
    {
        page_ptr = &at->page_table[i];

        page_ptr->virt_addr = virt_addr + i * PAGE_SIZE;
        page_ptr->phys_addr = virt_to_phys((void *)page_ptr->virt_addr);
    }

    if (at->cache_type != NV_MEMORY_CACHED)
    {
        nv_set_memory_type(at, 0, at->num_pages, NV_FALSE);
    }

    at->flags.coherent = NV_TRUE;
    return NV_OK;
}

static void nv_free_coherent_pages(
    nv_alloc_t *at
)
{
    nvidia_pte_t *page_ptr;
    struct device *dev = at->dev;

    page_ptr = &at->page_table[0];

    if (at->cache_type != NV_MEMORY_CACHED)
    {
        nv_set_memory_type(at, 0, at->num_pages, NV_TRUE);
    }

    dma_free_coherent(dev, at->num_pages * PAGE_SIZE,
                      (void *)page_ptr->virt_addr, at->dma_handle);
}

typedef struct
{
    unsigned long virt_addr;
    struct list_head list_node;
} nv_page_pool_entry_t;

#define NV_MEM_POOL_LIST_HEAD(list) list_first_entry_or_null(list, nv_page_pool_entry_t, list_node)

typedef struct nv_page_pool_t
{
    struct list_head clean_list;
    struct list_head dirty_list;
    nv_kthread_q_t scrubber_queue;
    nv_kthread_q_item_t scrubber_queue_item;
    int node_id;
    unsigned int order;
    unsigned long pages_owned;
    void *lock;
    struct shrinker *shrinker;
    NvBool uncached;                    /* pages stay uncached in the pool */
    unsigned long last_demand;          /* jiffies of the last take or put */

#ifndef NV_SHRINKER_ALLOC_PRESENT
    struct shrinker _shrinker;
#endif
} nv_page_pool_t;

nv_page_pool_t *sysmem_page_pools[MAX_NUMNODES][NV_MAX_PAGE_ORDER + 1];
nv_page_pool_t *uncached_page_pools[MAX_NUMNODES][NV_MAX_PAGE_ORDER + 1];

/*
 * Serializes nv_show_page_pools() against creating and destroying the pools:
 * the procfs file exists before the pools are created and after they are
 * destroyed. The allocation paths do not need it, they cannot run then.
 */
static DEFINE_MUTEX(nv_page_pools_lock);

/*
 * OS pages allocated through nv_alloc_system_pages() and not freed yet, by
 * their caching type, for /proc/driver/nvidia/sysmem. Pages held by the
 * page pools are not in use and not counted here.
 */
typedef enum
{
    NV_SYSMEM_CACHED,
    NV_SYSMEM_WC,
    NV_SYSMEM_UC,
    NV_SYSMEM_KINDS
} nv_sysmem_kind_t;

static atomic_long_t nv_sysmem_used_pages[NV_SYSMEM_KINDS];

#ifdef NV_SHRINKER_ALLOC_PRESENT
static nv_page_pool_t *nv_mem_pool_get_from_shrinker(struct shrinker *shrinker)
{
    return shrinker->private_data;
}

static void nv_mem_pool_shrinker_free(nv_page_pool_t *mem_pool)
{
    if (mem_pool->shrinker != NULL)
    {
        shrinker_free(mem_pool->shrinker);
    }
}

static struct shrinker *nv_mem_pool_shrinker_alloc(nv_page_pool_t *mem_pool)
{
    return shrinker_alloc(SHRINKER_NUMA_AWARE, "nv-sysmem-alloc-node-%d-order-%u%s", mem_pool->node_id, mem_pool->order,
                          mem_pool->uncached ? "-uc" : "");
}

static void nv_mem_pool_shrinker_register(nv_page_pool_t *mem_pool, struct shrinker *shrinker)
{
     shrinker->private_data = mem_pool;
     shrinker_register(shrinker);
}
#else

static nv_page_pool_t *nv_mem_pool_get_from_shrinker(struct shrinker *shrinker)
{
    return container_of(shrinker, nv_page_pool_t, _shrinker);
}

static void nv_mem_pool_shrinker_free(nv_page_pool_t *mem_pool)
{
    if (mem_pool->shrinker != NULL)
    {
        unregister_shrinker(mem_pool->shrinker);
    }
}

static struct shrinker *nv_mem_pool_shrinker_alloc(nv_page_pool_t *mem_pool)
{
    return &mem_pool->_shrinker;
}

static void nv_mem_pool_shrinker_register(nv_page_pool_t *mem_pool, struct shrinker *shrinker)
{
    shrinker->flags |= SHRINKER_NUMA_AWARE;
    register_shrinker(shrinker
#ifdef NV_REGISTER_SHRINKER_HAS_FMT_ARG
        , "nv-sysmem-alloc-node-%d-order-%u%s", mem_pool->node_id, mem_pool->order,
        mem_pool->uncached ? "-uc" : ""
#endif // NV_REGISTER_SHRINKER_HAS_FMT_ARG
    );
}
#endif // NV_SHRINKER_ALLOC_PRESENT

// Pages in the pool are reclaimable non-slab kernel memory.  Tracking them
// with NR_KERNEL_MISC_RECLAIMABLE lets si_mem_available() include them in
// MemAvailable (/proc/meminfo), giving the kernel an accurate picture of how
// much memory can be recovered under pressure via the registered shrinker.
static void nv_mem_pool_mod_node_reclaimable(nv_page_pool_t *mem_pool, long delta_compound_pages)
{
#if defined(NV_NR_KERNEL_MISC_RECLAIMABLE_PRESENT)
    if (delta_compound_pages != 0)
        mod_node_page_state(NODE_DATA(mem_pool->node_id),
                            NR_KERNEL_MISC_RECLAIMABLE,
                            delta_compound_pages * (1L << mem_pool->order));
#endif
}

static void nv_mem_pool_mod_misc_reclaimable(nv_page_pool_t *mem_pool, long delta_compound_pages)
{
    nv_mem_pool_mod_node_reclaimable(mem_pool, delta_compound_pages);
    if (mem_pool->uncached)
        atomic_long_add(delta_compound_pages * (1L << mem_pool->order), &nv_uncached_pool_pages);
}

static unsigned long
nv_mem_pool_move_pages
(
    struct list_head *dst_list,
    struct list_head *src_list,
    unsigned long max_entries_to_move
)
{
    while (max_entries_to_move > 0)
    {
        nv_page_pool_entry_t *pool_entry = NV_MEM_POOL_LIST_HEAD(src_list);
        if (pool_entry == NULL)
            break;

        list_del(&pool_entry->list_node);
        list_add(&pool_entry->list_node, dst_list);
        max_entries_to_move--;
    }

    return max_entries_to_move;
}

// Pages from an uncached pool must be write-back again before they're freed
static void
nv_mem_pool_set_list_wb
(
    struct list_head *list,
    unsigned int order
)
{
#if NV_UNCACHED_POOL_SUPPORTED
    struct page *pages[32];
    nv_page_pool_entry_t *pool_entry;
    unsigned int num_pages = 0;
    unsigned int i;

    list_for_each_entry(pool_entry, list, list_node)
    {
        struct page *page = virt_to_page((void *)pool_entry->virt_addr);

        for (i = 0; i < (1U << order); i++)
        {
            pages[num_pages++] = page + i;
            if (num_pages == ARRAY_SIZE(pages))
            {
                set_pages_array_wb(pages, num_pages);
                num_pages = 0;
            }
        }
    }

    if (num_pages != 0)
        set_pages_array_wb(pages, num_pages);
#endif
}

static void
nv_mem_pool_free_page_list
(
    nv_page_pool_t *mem_pool,
    struct list_head *free_list
)
{
    if (mem_pool->uncached)
        nv_mem_pool_set_list_wb(free_list, mem_pool->order);

    while (!list_empty(free_list))
    {
        nv_page_pool_entry_t *pool_entry = NV_MEM_POOL_LIST_HEAD(free_list);
        list_del(&pool_entry->list_node);
        NV_FREE_PAGES(pool_entry->virt_addr, mem_pool->order)
        NV_KFREE(pool_entry, sizeof(*pool_entry));
    }
}

// Give pages taken off a pool back to the buddy allocator, pages_owned already lowered
static void
nv_mem_pool_release_pages
(
    nv_page_pool_t *mem_pool,
    struct list_head *list,
    unsigned long num_pages
)
{
    nv_mem_pool_mod_misc_reclaimable(mem_pool, -(long)num_pages);
    nv_mem_pool_free_page_list(mem_pool, list);
}

static unsigned long
nv_mem_pool_shrinker_count
(
    struct shrinker *shrinker,
    struct shrink_control *sc
)
{
    nv_page_pool_t *mem_pool = nv_mem_pool_get_from_shrinker(shrinker);
    unsigned long pages_owned;

    if (sc->nid != mem_pool->node_id)
    {
        pages_owned = 0;
        goto done;
    }

    if (os_acquire_mutex(mem_pool->lock) != NV_OK)
        return 0;
    // Page that is being scrubbed by worker is also counted
    pages_owned = mem_pool->pages_owned;
    os_release_mutex(mem_pool->lock);

    nv_printf(NV_DBG_MEMINFO, "NVRM: VM: %s: node=%d order=%u: %lu pages in pool\n",
              __FUNCTION__, mem_pool->node_id, mem_pool->order, pages_owned);

done:
#ifdef SHRINK_EMPTY
    return (pages_owned == 0) ? SHRINK_EMPTY : pages_owned;
#else
    return pages_owned;
#endif
}

static unsigned long
nv_mem_pool_shrinker_scan
(
    struct shrinker *shrinker,
    struct shrink_control *sc
)
{
    nv_page_pool_t *mem_pool = nv_mem_pool_get_from_shrinker(shrinker);
    unsigned long pages_remaining;
    unsigned long pages_freed;
    struct list_head reclaim_list;

    if (sc->nid != mem_pool->node_id)
        return SHRINK_STOP;

    INIT_LIST_HEAD(&reclaim_list);

    if (os_acquire_mutex(mem_pool->lock) != NV_OK)
        return SHRINK_STOP;
    pages_remaining = sc->nr_to_scan;
    pages_remaining = nv_mem_pool_move_pages(&reclaim_list, &mem_pool->dirty_list, pages_remaining);
    pages_remaining = nv_mem_pool_move_pages(&reclaim_list, &mem_pool->clean_list, pages_remaining);
    pages_freed = sc->nr_to_scan - pages_remaining;
    mem_pool->pages_owned -= pages_freed;
    os_release_mutex(mem_pool->lock);

    nv_mem_pool_release_pages(mem_pool, &reclaim_list, pages_freed);

    nv_printf(NV_DBG_MEMINFO, "NVRM: VM: %s: node=%d order=%u: %lu/%lu pages freed\n",
              __FUNCTION__, mem_pool->node_id, mem_pool->order, pages_freed, sc->nr_to_scan);

    return (pages_freed == 0) ? SHRINK_STOP : pages_freed;
}

/*
 * Page pools without demand give their pages back over time. A delayed work
 * item looks at the pools every NV_MEM_POOL_TRIM_PERIOD while one of them
 * holds more than NV_MEM_POOL_TRIM_FLOOR_MB. A pool that saw no take and no
 * put for NV_MEM_POOL_TRIM_IDLE gives back a quarter of what it holds above
 * that floor each time, at least NV_MEM_POOL_TRIM_MIN_MB. The same work
 * shrinks a grown pageblock reserve back, see nv_block_reserve_idle_shrink(),
 * and gives idle empty blocks of the arena back, see nv_arena_idle_trim().
 *
 * The pages alone or nearly alone in their pageblock go first: what stays
 * in the pool then pins as few pageblocks as possible, and the pageblocks
 * of the freed pages can become free as a whole again. For the sort, the
 * clean list is taken out of the pool, so allocations do not wait for it;
 * one that comes in meanwhile finds fewer pages in the pool and allocates
 * the rest from the buddy allocator. The shrinker frees in small batches
 * under memory pressure and does not sort: it would sort the whole pool
 * for each batch.
 */
#define NV_MEM_POOL_TRIM_PERIOD     (30 * HZ)
#define NV_MEM_POOL_TRIM_IDLE       (60 * HZ)
#define NV_MEM_POOL_TRIM_FLOOR_MB   32
#define NV_MEM_POOL_TRIM_MIN_MB     2

static void nv_mem_pool_trim(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_mem_pool_trim_work, nv_mem_pool_trim);
static NvBool nv_block_reserve_idle_shrink(void);
static NvBool nv_arena_idle_trim(void);

// Changed under nv_page_pools_lock, the work does not take it
static NvBool nv_mem_pool_trim_enabled;

// In pages of the pool's order
static unsigned long nv_mem_pool_trim_floor(nv_page_pool_t *mem_pool)
{
    return ((unsigned long)NV_MEM_POOL_TRIM_FLOOR_MB << (20 - PAGE_SHIFT)) >> mem_pool->order;
}

static void nv_mem_pool_trim_arm(nv_page_pool_t *mem_pool, unsigned long pages_owned)
{
    // Does nothing if already queued
    if (pages_owned > nv_mem_pool_trim_floor(mem_pool) && READ_ONCE(nv_mem_pool_trim_enabled))
        queue_delayed_work(system_unbound_wq, &nv_mem_pool_trim_work, NV_MEM_POOL_TRIM_PERIOD);
}

static int nv_mem_pool_entry_cmp(const void *a, const void *b)
{
    unsigned long va = (*(nv_page_pool_entry_t * const *)a)->virt_addr;
    unsigned long vb = (*(nv_page_pool_entry_t * const *)b)->virt_addr;

    return (va > vb) - (va < vb);
}

static unsigned long nv_mem_pool_entry_block(nv_page_pool_entry_t *pool_entry)
{
    return page_to_pfn(virt_to_page((void *)pool_entry->virt_addr)) >> pageblock_order;
}

// End of the run of entries in the same pageblock as entries[start]
static unsigned long
nv_mem_pool_block_end(nv_page_pool_entry_t **entries, unsigned long num_entries, unsigned long start)
{
    unsigned long block = nv_mem_pool_entry_block(entries[start]);
    unsigned long end = start + 1;

    while (end < num_entries && nv_mem_pool_entry_block(entries[end]) == block)
        end++;

    return end;
}

/*
 * Move up to max_entries entries from list to reclaim_list, those of the
 * pageblocks with the fewest entries first. Without memory for the sort,
 * from the head of the list. Returns the number of entries moved.
 */
static unsigned long
nv_mem_pool_pick_sparse
(
    nv_page_pool_t *mem_pool,
    struct list_head *list,
    struct list_head *reclaim_list,
    unsigned long max_entries
)
{
    nv_page_pool_entry_t **entries = NULL;
    unsigned long *groups = NULL;       /* number of pageblocks by entries in them */
    unsigned long max_group = 1;
    unsigned long num_entries = 0;
    unsigned long below = 0;
    unsigned long moved = 0;
    unsigned long threshold;
    unsigned long i, end, k;
    nv_page_pool_entry_t *pool_entry;
    int pass;

    if (mem_pool->order < pageblock_order)
        max_group = 1UL << (pageblock_order - mem_pool->order);

    list_for_each_entry(pool_entry, list, list_node)
        num_entries++;

    if (max_group > 1 && max_entries < num_entries)
    {
        entries = kvmalloc_array(num_entries, sizeof(*entries), NV_GFP_KERNEL | __GFP_NOWARN);
        groups = kcalloc(max_group + 1, sizeof(*groups), NV_GFP_KERNEL | __GFP_NOWARN);
    }

    if (entries == NULL || groups == NULL)
    {
        moved = max_entries - nv_mem_pool_move_pages(reclaim_list, list, max_entries);
        goto done;
    }

    i = 0;
    list_for_each_entry(pool_entry, list, list_node)
        entries[i++] = pool_entry;

    sort(entries, num_entries, sizeof(*entries), nv_mem_pool_entry_cmp, NULL);

    for (i = 0; i < num_entries; i = end)
    {
        end = nv_mem_pool_block_end(entries, num_entries, i);
        groups[min(end - i, max_group)]++;
    }

    // Smallest group size up to which the groups hold max_entries together
    for (threshold = 1; threshold < max_group; threshold++)
    {
        if (below + groups[threshold] * threshold >= max_entries)
            break;
        below += groups[threshold] * threshold;
    }

    // Groups below the threshold all go, then those at it until enough
    for (pass = 0; pass < 2; pass++)
    {
        for (i = 0; i < num_entries && moved < max_entries; i = end)
        {
            unsigned long size;

            end = nv_mem_pool_block_end(entries, num_entries, i);
            size = min(end - i, max_group);

            if (pass == 0 ? size >= threshold : size != threshold)
                continue;

            for (k = i; k < end && moved < max_entries; k++)
            {
                list_move(&entries[k]->list_node, reclaim_list);
                moved++;
            }
        }
    }

done:
    kfree(groups);
    kvfree(entries);
    return moved;
}

// Returns whether the pool still holds more than the floor
static NvBool nv_mem_pool_trim_pool(nv_page_pool_t *mem_pool)
{
    unsigned long floor = nv_mem_pool_trim_floor(mem_pool);
    unsigned long min_entries =
        max(((unsigned long)NV_MEM_POOL_TRIM_MIN_MB << (20 - PAGE_SHIFT)) >> mem_pool->order, 1UL);
    unsigned long pages_owned = READ_ONCE(mem_pool->pages_owned);
    unsigned long max_entries;
    unsigned long freed;
    unsigned long keep;
    struct list_head list;
    struct list_head reclaim_list;
    NV_STATUS status;

    if (pages_owned <= floor)
        return NV_FALSE;

    if (time_before(jiffies, READ_ONCE(mem_pool->last_demand) + NV_MEM_POOL_TRIM_IDLE))
        return NV_TRUE;

    max_entries = min(max((pages_owned - floor) / 4, min_entries), pages_owned - floor);

    INIT_LIST_HEAD(&list);
    INIT_LIST_HEAD(&reclaim_list);

    //
    // Sort outside the lock, see above. pages_owned and last_demand were
    // read without it: take, put and the shrinker may have changed them
    // since, so check both again before the clean list is taken off, and
    // after the sort, when the picked entries go back as far as the pool
    // was in use meanwhile or would fall below the floor.
    //
    status = os_acquire_mutex(mem_pool->lock);
    WARN_ON(status != NV_OK);
    pages_owned = mem_pool->pages_owned;
    if (pages_owned <= floor ||
        time_before(jiffies, READ_ONCE(mem_pool->last_demand) + NV_MEM_POOL_TRIM_IDLE))
    {
        os_release_mutex(mem_pool->lock);
        return pages_owned > floor;
    }
    max_entries = min(max_entries, pages_owned - floor);
    list_splice_init(&mem_pool->clean_list, &list);
    os_release_mutex(mem_pool->lock);

    freed = nv_mem_pool_pick_sparse(mem_pool, &list, &reclaim_list, max_entries);

    status = os_acquire_mutex(mem_pool->lock);
    WARN_ON(status != NV_OK);
    pages_owned = mem_pool->pages_owned;
    if (time_before(jiffies, READ_ONCE(mem_pool->last_demand) + NV_MEM_POOL_TRIM_IDLE))
        keep = freed;
    else if (pages_owned < floor + freed)
        keep = min(freed, floor + freed - pages_owned);
    else
        keep = 0;
    for (; keep > 0; keep--, freed--)
        list_move(reclaim_list.next, &list);
    list_splice(&list, &mem_pool->clean_list);
    mem_pool->pages_owned -= freed;
    pages_owned = mem_pool->pages_owned;
    os_release_mutex(mem_pool->lock);

    if (freed == 0)
        return pages_owned > floor;

    nv_mem_pool_release_pages(mem_pool, &reclaim_list, freed);

    os_vram_pressure_event(NV_VRAM_PRESSURE_PAGE_POOL_TRIM,
                           (NvU64)freed << (mem_pool->order + PAGE_SHIFT));

    nv_printf(NV_DBG_MEMINFO, "NVRM: VM: %s: node=%d order=%u%s: %lu pages trimmed, %lu left\n",
              __FUNCTION__, mem_pool->node_id, mem_pool->order,
              mem_pool->uncached ? " uncached" : "", freed, pages_owned);

    return pages_owned > floor;
}

// Teardown cancels this work before it destroys the pools
static void nv_mem_pool_trim(struct work_struct *work)
{
    NvBool rearm = NV_FALSE;
    int node_id;
    unsigned int order;

    for_each_node_state(node_id, N_MEMORY)
    {
        for (order = 0; order <= NV_MAX_PAGE_ORDER; order++)
        {
            if (sysmem_page_pools[node_id][order] != NULL &&
                nv_mem_pool_trim_pool(sysmem_page_pools[node_id][order]))
                rearm = NV_TRUE;

            if (uncached_page_pools[node_id][order] != NULL &&
                nv_mem_pool_trim_pool(uncached_page_pools[node_id][order]))
                rearm = NV_TRUE;
        }
    }

    if (nv_block_reserve_idle_shrink())
        rearm = NV_TRUE;

    if (nv_arena_idle_trim())
        rearm = NV_TRUE;

    if (rearm && READ_ONCE(nv_mem_pool_trim_enabled))
        queue_delayed_work(system_unbound_wq, &nv_mem_pool_trim_work, NV_MEM_POOL_TRIM_PERIOD);
}

// Clear through a write-combined mapping, the kernel mapping is uncached
static void
nv_mem_pool_clear_uncached_page(unsigned long virt_addr, unsigned int order)
{
    unsigned int os_pages_in_page = 1 << order;
    struct page *page = virt_to_page((void *)virt_addr);
    struct page *single_page;
    struct page **pages = &single_page;
    void *ptr = NULL;
    unsigned int i;

    if (os_pages_in_page > 1)
        pages = kmalloc_array(os_pages_in_page, sizeof(*pages), NV_GFP_KERNEL);

    if (pages != NULL)
    {
        for (i = 0; i < os_pages_in_page; i++)
            pages[i] = page + i;

        ptr = vmap(pages, os_pages_in_page, VM_MAP, pgprot_writecombine(PAGE_KERNEL));
    }

    if (ptr != NULL)
    {
        memset(ptr, 0, PAGE_SIZE << order);
        wmb();
        vunmap(ptr);
    }
    else
    {
        memset((void *)virt_addr, 0, PAGE_SIZE << order);
    }

    if (pages != &single_page)
        kfree(pages);
}

static void
nv_mem_pool_clear_page(nv_page_pool_t *mem_pool, unsigned long virt_addr)
{
    unsigned int os_pages_in_page = 1 << mem_pool->order;
    unsigned int i;

    if (mem_pool->uncached)
    {
        nv_mem_pool_clear_uncached_page(virt_addr, mem_pool->order);
        return;
    }

    for (i = 0; i < os_pages_in_page; i++)
    {
        clear_page((void *)(virt_addr + i * PAGE_SIZE));
    }
}

// Fill pages first_page .. first_page + max_num_pages - 1 of at
static unsigned int
nv_mem_pool_alloc_pages
(
    nv_page_pool_t *mem_pool,
    nv_alloc_t *at,
    unsigned int first_page,
    unsigned int max_num_pages
)
{
    nv_page_pool_entry_t *pool_entry;
    unsigned int pages_remaining = max_num_pages;
    unsigned int pages_allocated;
    unsigned int pages_allocated_clean;
    unsigned long pages_owned;
    unsigned int i = first_page;
    struct list_head alloc_clean_pages;
    struct list_head alloc_dirty_pages;
    NV_STATUS status;

    if (!NV_MAY_SLEEP())
    {
        // can't wait for the mutex
        return 0;
    }

    INIT_LIST_HEAD(&alloc_clean_pages);
    INIT_LIST_HEAD(&alloc_dirty_pages);

    status = os_acquire_mutex(mem_pool->lock);
    WARN_ON(status != NV_OK);
    WRITE_ONCE(mem_pool->last_demand, jiffies);
    pages_remaining = nv_mem_pool_move_pages(&alloc_clean_pages, &mem_pool->clean_list, pages_remaining);
    pages_allocated_clean = (max_num_pages - pages_remaining);
    // Clearing uncached pages here would be slow, leave them to the scrubber
    if (!mem_pool->uncached)
        pages_remaining = nv_mem_pool_move_pages(&alloc_dirty_pages, &mem_pool->dirty_list, pages_remaining);
    pages_allocated = (max_num_pages - pages_remaining);
    mem_pool->pages_owned -= pages_allocated;
    pages_owned = mem_pool->pages_owned;
    os_release_mutex(mem_pool->lock);

    nv_mem_pool_mod_misc_reclaimable(mem_pool, -(long)pages_allocated);

    while ((pool_entry = NV_MEM_POOL_LIST_HEAD(&alloc_clean_pages)))
    {
        nv_alloc_set_page(at, i, pool_entry->virt_addr);
        list_del(&pool_entry->list_node);
        NV_KFREE(pool_entry, sizeof(*pool_entry));
        i++;
    }

    while ((pool_entry = NV_MEM_POOL_LIST_HEAD(&alloc_dirty_pages)))
    {
        nv_mem_pool_clear_page(mem_pool, pool_entry->virt_addr);

        nv_alloc_set_page(at, i, pool_entry->virt_addr);
        list_del(&pool_entry->list_node);
        NV_KFREE(pool_entry, sizeof(*pool_entry));
        i++;
    }

    if (i != first_page + pages_allocated)
    {
        os_dbg_breakpoint();
    }

    nv_printf(NV_DBG_MEMINFO,
              "NVRM: VM: %s: node=%d order=%u: %lu/%lu pages allocated (%lu already cleared, %lu left in pool)\n",
              __FUNCTION__, mem_pool->node_id, mem_pool->order, pages_allocated, max_num_pages, pages_allocated_clean,
              pages_owned);

    return pages_allocated;
}

static void
nv_mem_pool_queue_worker(nv_page_pool_t *mem_pool)
{
    nv_kthread_q_schedule_q_item(&mem_pool->scrubber_queue,
                                 &mem_pool->scrubber_queue_item);
}

static void
nv_mem_pool_worker(void *arg)
{
    nv_page_pool_t *mem_pool = arg;
    nv_page_pool_entry_t *pool_entry = NULL;
    NV_STATUS status;

    for (;;)
    {
        status = os_acquire_mutex(mem_pool->lock);
        WARN_ON(status != NV_OK);
        if (pool_entry != NULL)
        {
            // add the entry from the last pass, avoid getting the lock again
            list_add(&pool_entry->list_node, &mem_pool->clean_list);
        }

        pool_entry = NV_MEM_POOL_LIST_HEAD(&mem_pool->dirty_list);
        if (pool_entry == NULL)
        {
            os_release_mutex(mem_pool->lock);
            break;
        }
        list_del(&pool_entry->list_node);
        os_release_mutex(mem_pool->lock);

        nv_mem_pool_clear_page(mem_pool, pool_entry->virt_addr);
    }
}

static void
nv_mem_pool_destroy(nv_page_pool_t *mem_pool)
{
    NV_STATUS status;
    unsigned long saved_pages_owned;

    // Drain scans before taking the snapshot. Otherwise a scan can debit
    // clean pages again while we wait for the scrubber without the lock.
    nv_mem_pool_shrinker_free(mem_pool);

    status = os_acquire_mutex(mem_pool->lock);
    WARN_ON(status != NV_OK);
    // Snapshot before freeing: counts dirty + in-flight + clean pages.
    saved_pages_owned = mem_pool->pages_owned;
    nv_mem_pool_free_page_list(mem_pool, &mem_pool->dirty_list);
    os_release_mutex(mem_pool->lock);

    // All pages are freed, so scrubber won't attempt to requeue
    nv_kthread_q_stop(&mem_pool->scrubber_queue);

    status = os_acquire_mutex(mem_pool->lock);
    WARN_ON(status != NV_OK);
    // free clean pages after scrubber can't add any new
    nv_mem_pool_free_page_list(mem_pool, &mem_pool->clean_list);
    os_release_mutex(mem_pool->lock);

    nv_mem_pool_mod_misc_reclaimable(mem_pool, -(long)saved_pages_owned);

    os_free_mutex(mem_pool->lock);

    NV_KFREE(mem_pool, sizeof(*mem_pool));
}

static nv_page_pool_t* nv_mem_pool_init(int node_id, unsigned int order, NvBool uncached)
{
    struct shrinker *shrinker;
    nv_page_pool_t *mem_pool;

    NV_KZALLOC(mem_pool, sizeof(*mem_pool));
    if (mem_pool == NULL)
    {
        nv_printf(NV_DBG_SETUP, "NVRM: %s: failed allocating memory\n", __FUNCTION__);
        return NULL;
    }

    mem_pool->node_id = node_id;
    mem_pool->order = order;
    mem_pool->uncached = uncached;
    mem_pool->last_demand = jiffies;

    INIT_LIST_HEAD(&mem_pool->clean_list);
    INIT_LIST_HEAD(&mem_pool->dirty_list);

    if (os_alloc_mutex(&mem_pool->lock))
    {
        nv_printf(NV_DBG_SETUP, "NVRM: %s: failed allocating mutex for worker thread\n", __FUNCTION__);
        NV_KFREE(mem_pool, sizeof(*mem_pool));
        return NULL;
    }

    if (nv_kthread_q_init_on_node(&mem_pool->scrubber_queue, "nv_mem_pool_scrubber_queue", node_id))
    {
        nv_printf(NV_DBG_SETUP, "NVRM: %s: failed allocating worker thread\n", __FUNCTION__);
        goto failed;
    }
    nv_kthread_q_item_init(&mem_pool->scrubber_queue_item, nv_mem_pool_worker, mem_pool);

    shrinker = nv_mem_pool_shrinker_alloc(mem_pool);

    if (shrinker == NULL)
    {
        nv_printf(NV_DBG_SETUP, "NVRM: %s: failed allocating shrinker\n", __FUNCTION__);
        goto failed;
    }

     shrinker->count_objects = nv_mem_pool_shrinker_count;
     shrinker->scan_objects = nv_mem_pool_shrinker_scan;
     shrinker->seeks = 1;

     nv_mem_pool_shrinker_register(mem_pool, shrinker);

     mem_pool->shrinker = shrinker;
     return mem_pool;

failed:
    nv_mem_pool_destroy(mem_pool);
    return NULL;
}

static NV_STATUS
nv_mem_pool_free_pages
(
    nv_page_pool_t *mem_pool,
    nv_alloc_t *at
)
{
    unsigned int os_pages_in_page = 1 << at->order;
    unsigned int num_pages = NV_CEIL(at->num_pages, os_pages_in_page);
    NvBool queue_worker;
    nv_page_pool_entry_t *pool_entry;
    struct list_head freed_pages;
    unsigned int num_added_pages = 0;
    unsigned long pages_owned;
    unsigned int i;
    NV_STATUS status;

    if (!NV_MAY_SLEEP())
    {
        // can't wait for the mutex
        return NV_ERR_INVALID_ARGUMENT;
    }

    INIT_LIST_HEAD(&freed_pages);

    for (i = 0; i < num_pages; i++)
    {
        nvidia_pte_t *page_ptr = &at->page_table[i * os_pages_in_page];

        if (page_ptr->virt_addr == 0)
        {
            // alloc failed
            break;
        }

        if (page_to_nid(NV_GET_PAGE_STRUCT(page_ptr->phys_addr)) != mem_pool->node_id)
        {
            // Only accept pages from the right node
            NV_FREE_PAGES(page_ptr->virt_addr, mem_pool->order);
            continue;
        }

        NV_KZALLOC(pool_entry, sizeof(*pool_entry));
        if (pool_entry == NULL)
        {
            NV_FREE_PAGES(page_ptr->virt_addr, mem_pool->order);
            continue;
        }

        pool_entry->virt_addr = page_ptr->virt_addr;
        list_add(&pool_entry->list_node, &freed_pages);
        num_added_pages++;
    }

    if (num_added_pages == 0)
        return NV_OK;

    status = os_acquire_mutex(mem_pool->lock);
    WARN_ON(status != NV_OK);
    // Worker is already queued if list is not empty
    queue_worker = list_empty(&mem_pool->dirty_list);
    list_splice_init(&freed_pages, &mem_pool->dirty_list);
    mem_pool->pages_owned += num_added_pages;
    pages_owned = mem_pool->pages_owned;
    WRITE_ONCE(mem_pool->last_demand, jiffies);
    os_release_mutex(mem_pool->lock);

    nv_mem_pool_mod_misc_reclaimable(mem_pool, (long)num_added_pages);
    nv_mem_pool_trim_arm(mem_pool, pages_owned);

    nv_printf(NV_DBG_MEMINFO, "NVRM: VM: %s: at = %lx, at->order = %u, at->num_pages = %u, \
                pool_order = %u: %lu/%lu pages added to pool (%lu now in pool)\n", \
              __FUNCTION__, (long int) at, at->order, at->num_pages, mem_pool->order, \
              num_added_pages, num_pages, pages_owned);

    if (queue_worker)
    {
        nv_mem_pool_queue_worker(mem_pool);
    }

    return NV_OK;
}

/*
 * Reserve of free pageblocks for large order-0 allocations.
 *
 * The block path only takes pageblocks the buddy allocator has free right
 * now: it must not reclaim or compact in the allocating thread, often a
 * game's render thread. When most free memory has gone to the page cache,
 * there are no free pageblocks and such allocations fall back to single
 * pages. A worker keeps some pageblocks free in advance instead. It runs
 * outside the allocating thread and may wait, so it allocates with
 * __GFP_RETRY_MAYFAIL: synchronous reclaim and compaction, retried a
 * bounded number of times, then it fails without invoking the OOM killer.
 * __GFP_NORETRY would not do: since this is a costly order, the page
 * allocator then skips direct reclaim and compaction altogether and only
 * wakes kswapd, so the worker could not refill under load. It is started
 * at load time, after each take from the reserve and after each fallback,
 * and fills up to the target. After a failed allocation it tries again
 * later while the reserve is below the target: after 5 seconds, doubled
 * after each further failure up to 60 seconds. A run that adds a block
 * starts the backoff over.
 *
 * The blocks are held without __GFP_ACCOUNT: a module has no way to charge
 * pages it already holds to a memory cgroup. A taken block is given back to
 * the buddy allocator and allocated again right away with the caller's
 * flags, so it is charged like any other sysmem allocation. The reserve
 * holds pairs of pageblocks (pageblock_order + 1) for this: that order is
 * not cached on the per-CPU free lists, so the free puts it straight into
 * the buddy free lists, where the following allocation finds it. A freed
 * single pageblock would sit on a per-CPU list, which the watermark check
 * of the allocation does not see, and the allocation would fail. If
 * another block or none comes back, the caller falls back as without the
 * reserve.
 *
 * A rest of one to two pageblocks, the tail of most allocations, gets one
 * pageblock out of a pair: a buddy pair is freed the same way, and a single
 * pageblock is allocated in its place. The buddy allocator splits the pair
 * for that and keeps the other half as a free pageblock, in its free lists
 * or on the per-CPU list of the allocating CPU, which caches that order;
 * the next tail on that CPU takes it from there. A CMA pair cannot be split
 * this way: its pages must go back to the area as a whole. Without a buddy
 * pair, the tail falls back to single pages, counted as
 * NV_VRAM_PRESSURE_SYSMEM_BLOCK_TAIL instead of a fallback.
 *
 * Only on single-node systems, the reserve does not track nodes. The blocks
 * count as NR_KERNEL_MISC_RECLAIMABLE like the pages in the page pools. The
 * shrinker counts blocks, not pages, with DEFAULT_SEEKS: with few objects,
 * shrink_slab() only scans them at low reclaim priority, so the reserve is
 * given back under real memory pressure, but not to the routine balancing
 * of kswapd while the page cache fills memory. It is given back as a whole
 * before an OOM. After a shrink, the worker refills it once takes or
 * fallbacks kick it, but not before NV_BLOCK_RESERVE_SHRUNK_MS; without
 * them, after NV_BLOCK_RESERVE_SHRUNK_IDLE_MS. While the free memory of the
 * node outside CMA is below its high watermarks plus the blocks missing
 * from the target, a run adds one block only and the next run follows after
 * NV_BLOCK_RESERVE_RETRY_MIN_MS at the earliest, so the worker does not
 * reclaim back from the page cache faster than kswapd balances it.
 *
 * With CONFIG_CMA and a default CMA area (cma= on the kernel command line),
 * the worker takes blocks from that area when the buddy allocator has none.
 * A CMA area only holds movable pages, which cma_alloc() migrates away, so
 * it still yields whole blocks when free memory is scattered into single
 * pages. cma_alloc() migrates synchronously, so only the worker calls it.
 * The limit on the refill under low memory holds back buddy blocks only:
 * cma_alloc() drops the clean page cache in the area and migrates the
 * other pages to single free pages, it takes no free pageblock away.
 * Once the buddy allocator failed, the rest of the run takes from CMA only:
 * each further attempt would reclaim and compact again before it fails.
 * A CMA block is handed out as it is: freed, it would go back to the buddy
 * allocator as MIGRATE_CMA pages, which only movable allocations get, so
 * the swap above cannot work. These blocks are not charged to a memory
 * cgroup; takes prefer the buddy blocks of the reserve for that reason,
 * the shrinker gives the CMA blocks back first. The pages of a CMA block
 * must go back to the area as a whole with cma_release(): an allocation
 * with such blocks is marked, and on free its pages that lie in a block
 * the driver got from CMA (nv_block_cma_xa) skip NV_FREE_PAGES and are
 * released per block afterwards.
 *
 * A fixed target is too small for the bursts of a game loading: in one load
 * with a 1 GiB CMA area, the reserve handed out 1.24 GiB (1.11 GiB of it
 * from CMA in 27 refills), and still 0.87 GiB fell back to single pages,
 * because the allocations drained the 128 MiB faster than the worker
 * refilled them. With a CMA area, the target therefore grows during a
 * burst: an allocation the reserve could not serve, or that leaves it
 * empty, doubles it, up to half of the CMA pages of the node (all its CMA
 * areas; the size of the default area alone is not exported). The blocks
 * the driver holds from CMA, in the reserve and handed out, are limited to
 * the same half: devices that use dma-direct (no IOMMU, or iommu=pt) take
 * their coherent allocations from the default CMA area first, and fall
 * back to fragmented memory when the driver holds all of it. A rest of
 * less than a reserve block never asks the reserve and does not grow it.
 * Above the base target from sysmem_block_reserve_mb, the worker takes
 * blocks from CMA only: a buddy block would be memory held for good, while
 * the CMA area holds only page cache and other movable pages otherwise. Up
 * to the base target it takes from the buddy allocator first as before.
 * The trim work of the page pools halves a grown target again each time it
 * runs after NV_BLOCK_RESERVE_IDLE without a take or a shortage, down to
 * the base, and gives the blocks above the new target back, CMA blocks
 * first, like the shrinker. Without a CMA area, the target stays at the
 * base.
 */
#define NV_BLOCK_RESERVE_ORDER (NV_SYSMEM_BLOCK_ORDER + 1)
#define NV_BLOCK_RESERVE_PAGES (1U << NV_BLOCK_RESERVE_ORDER)

static unsigned int sysmem_block_reserve_mb = 128;
module_param(sysmem_block_reserve_mb, uint, 0444);
MODULE_PARM_DESC(sysmem_block_reserve_mb,
                 "MiB of free pageblocks kept in reserve for large system memory "
                 "allocations, refilled in the background (0 disables).");

static DEFINE_SPINLOCK(nv_block_reserve_lock);
static LIST_HEAD(nv_block_reserve_list);        /* blocks linked by page->lru */
static LIST_HEAD(nv_block_reserve_cma_list);    /* blocks from CMA, by page->lru */
static unsigned long nv_block_reserve_blocks;   /* both lists, under nv_block_reserve_lock */
static unsigned long nv_block_reserve_cma_blocks; /* the CMA list, under nv_block_reserve_lock */
static unsigned long nv_block_reserve_target;   /* in blocks, 0 if disabled, changed under nv_block_reserve_lock */
static unsigned long nv_block_reserve_base;     /* in blocks, from sysmem_block_reserve_mb */
static unsigned long nv_block_reserve_max;      /* in blocks, the target grows up to it */
static unsigned long nv_block_reserve_last_use; /* jiffies of the last take or shortage */
static struct shrinker *nv_block_reserve_shrinker;
#ifndef NV_SHRINKER_ALLOC_PRESENT
static struct shrinker nv_block_reserve_shrinker_storage;
#endif

#define NV_BLOCK_RESERVE_RETRY_MIN_MS  5000
#define NV_BLOCK_RESERVE_RETRY_MAX_MS  60000
#define NV_BLOCK_RESERVE_SHRUNK_MS     NV_BLOCK_RESERVE_RETRY_MIN_MS
#define NV_BLOCK_RESERVE_SHRUNK_IDLE_MS NV_BLOCK_RESERVE_RETRY_MAX_MS
#define NV_BLOCK_RESERVE_IDLE          (60 * HZ)

static unsigned int nv_block_reserve_retry_ms;  /* only used by the worker */
static unsigned long nv_block_reserve_shrunk_until; /* jiffies, end of the pause after a shrink */
static unsigned long nv_block_reserve_retry_not_before; /* jiffies, earliest kicked retry after a failed refill */

static void nv_block_reserve_refill(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_block_reserve_work, nv_block_reserve_refill);

static void nv_block_reserve_mod_reclaimable(struct page *block, long delta_blocks)
{
#if defined(NV_NR_KERNEL_MISC_RECLAIMABLE_PRESENT)
    mod_node_page_state(page_pgdat(block), NR_KERNEL_MISC_RECLAIMABLE,
                        delta_blocks * (1L << NV_BLOCK_RESERVE_ORDER));
#endif
}

#if NV_BLOCK_RESERVE_CMA_SUPPORTED
static struct cma *nv_block_cma;                /* default CMA area, NULL if none */

/*
 * Blocks the driver got from CMA, in the reserve or handed out, indexed by
 * PFN >> NV_BLOCK_RESERVE_ORDER. The free path may run with interrupts off.
 */
static DEFINE_XARRAY_FLAGS(nv_block_cma_xa, XA_FLAGS_LOCK_IRQ);

/*
 * Blocks the driver holds from CMA: in the reserve, handed out or pending.
 * nv_block_cma_alloc() takes no more than nv_block_cma_max of them.
 */
static atomic_long_t nv_block_cma_held = ATOMIC_LONG_INIT(0);
static unsigned long nv_block_cma_max = ULONG_MAX;

/*
 * Blocks freed while some of their pages had other references, by the same
 * index, see nv_block_cma_free(). The driver keeps its references to them.
 */
static DEFINE_XARRAY_FLAGS(nv_block_cma_pending_xa, XA_FLAGS_LOCK_IRQ);
static unsigned long nv_block_cma_pending_blocks;   /* under the lock of nv_block_cma_pending_xa */

#define NV_BLOCK_CMA_PENDING_PERIOD (30 * HZ)

static void nv_block_cma_pending_retry(struct work_struct *work);
static DECLARE_DELAYED_WORK(nv_block_cma_pending_work, nv_block_cma_pending_retry);

/*
 * Zeroed here, as the take hands the block out without the swap that would
 * apply the caller's __GFP_ZERO.
 */
static struct page *nv_block_cma_alloc(void)
{
    struct page *block;
    unsigned int i;

    if (nv_block_cma == NULL ||
        (unsigned long)atomic_long_read(&nv_block_cma_held) >= nv_block_cma_max)
        return NULL;

    block = cma_alloc(nv_block_cma, NV_BLOCK_RESERVE_PAGES, NV_BLOCK_RESERVE_ORDER, true);
    if (block == NULL)
        return NULL;

    for (i = 0; i < NV_BLOCK_RESERVE_PAGES; i++)
        clear_highpage(block + i);

    if (xa_err(xa_store_irq(&nv_block_cma_xa,
                            page_to_pfn(block) >> NV_BLOCK_RESERVE_ORDER,
                            xa_mk_value(0), GFP_KERNEL)) != 0)
    {
        cma_release(nv_block_cma, block, NV_BLOCK_RESERVE_PAGES);
        return NULL;
    }

    atomic_long_inc(&nv_block_cma_held);

    return block;
}

static NvBool nv_block_cma_owns(struct page *page)
{
    return xa_load(&nv_block_cma_xa, page_to_pfn(page) >> NV_BLOCK_RESERVE_ORDER) != NULL;
}

// cma_release() needs the only reference to each page
static NvBool nv_block_cma_try_release(struct page *block)
{
    unsigned int i;

    for (i = 0; i < NV_BLOCK_RESERVE_PAGES; i++)
    {
        if (page_ref_count(block + i) != 1)
            return NV_FALSE;
    }

    if (!cma_release(nv_block_cma, block, NV_BLOCK_RESERVE_PAGES))
        return NV_FALSE;

    atomic_long_dec(&nv_block_cma_held);
    return NV_TRUE;
}

/*
 * Put the pages of a block that cannot go back to the area: they go back to
 * the buddy allocator as free CMA pages once the other references are gone,
 * and only this block stays lost to cma_alloc().
 */
static void nv_block_cma_lose(struct page *block)
{
    unsigned int i;

    nv_printf(NV_DBG_ERRORS,
              "NVRM: VM: %s: CMA block at pfn 0x%lx still in use, not released\n",
              __FUNCTION__, page_to_pfn(block));

    for (i = 0; i < NV_BLOCK_RESERVE_PAGES; i++)
        put_page(block + i);

    atomic_long_dec(&nv_block_cma_held);
}

/*
 * Give a block back to the CMA area. With another reference to one of its
 * pages left (a pin or a mapping that outlives the allocation), the release
 * is deferred: the block keeps the driver's references and waits in
 * nv_block_cma_pending_xa, and a work item retries every
 * NV_BLOCK_CMA_PENDING_PERIOD until the others are gone. Putting the pages
 * at once would lose the block to cma_alloc() for good. Only if the pending
 * entry cannot be stored (no memory in atomic context) is it lost.
 */
static void nv_block_cma_free(struct page *block)
{
    unsigned long index = page_to_pfn(block) >> NV_BLOCK_RESERVE_ORDER;
    unsigned long flags;
    int err;

    xa_lock_irqsave(&nv_block_cma_xa, flags);
    __xa_erase(&nv_block_cma_xa, index);
    xa_unlock_irqrestore(&nv_block_cma_xa, flags);

    if (nv_block_cma_try_release(block))
        return;

    xa_lock_irqsave(&nv_block_cma_pending_xa, flags);
    err = xa_err(__xa_store(&nv_block_cma_pending_xa, index, xa_mk_value(0),
                            GFP_ATOMIC | __GFP_NOWARN));
    if (err == 0)
        nv_block_cma_pending_blocks++;
    xa_unlock_irqrestore(&nv_block_cma_pending_xa, flags);

    if (err != 0)
    {
        nv_block_cma_lose(block);
        return;
    }

    nv_printf(NV_DBG_INFO,
              "NVRM: VM: %s: CMA block at pfn 0x%lx still in use, release deferred\n",
              __FUNCTION__, page_to_pfn(block));

    // Does nothing if already queued
    queue_delayed_work(system_unbound_wq, &nv_block_cma_pending_work,
                       NV_BLOCK_CMA_PENDING_PERIOD);
}

/*
 * Release the pending blocks whose pages have no other references any more.
 * With final, at teardown, the others are lost. Only this work and the
 * teardown, after cancelling it, take entries out.
 */
static void nv_block_cma_pending_flush(NvBool final)
{
    NvBool left = NV_FALSE;
    unsigned long index;
    unsigned long flags;
    void *entry;

    xa_for_each(&nv_block_cma_pending_xa, index, entry)
    {
        struct page *block = pfn_to_page(index << NV_BLOCK_RESERVE_ORDER);
        NvBool released = nv_block_cma_try_release(block);

        if (!released && !final)
        {
            left = NV_TRUE;
            continue;
        }

        xa_lock_irqsave(&nv_block_cma_pending_xa, flags);
        __xa_erase(&nv_block_cma_pending_xa, index);
        nv_block_cma_pending_blocks--;
        xa_unlock_irqrestore(&nv_block_cma_pending_xa, flags);

        if (!released)
            nv_block_cma_lose(block);
    }

    if (left)
        queue_delayed_work(system_unbound_wq, &nv_block_cma_pending_work,
                           NV_BLOCK_CMA_PENDING_PERIOD);
}

static void nv_block_cma_pending_retry(struct work_struct *work)
{
    nv_block_cma_pending_flush(NV_FALSE);
}

// After the last free: no allocation holds a CMA block any more
static void nv_block_cma_destroy(void)
{
    cancel_delayed_work_sync(&nv_block_cma_pending_work);
    nv_block_cma_pending_flush(NV_TRUE);
}

// Release the CMA blocks among the first num_pages pages of at
static void nv_block_cma_free_pages(nv_alloc_t *at, unsigned int num_pages)
{
    unsigned int i;

    for (i = 0; i < num_pages; i++)
    {
        struct page *page = NV_GET_PAGE_STRUCT(at->page_table[i].phys_addr);

        if ((page_to_pfn(page) & (NV_BLOCK_RESERVE_PAGES - 1)) == 0 &&
            nv_block_cma_owns(page))
            nv_block_cma_free(page);
    }
}

static void nv_block_cma_init(void)
{
    nv_block_cma = dev_get_cma_area(NULL);
}

/*
 * CMA pages of the node, the reserve only runs on single-node systems.
 * Counts all CMA areas there: cma_get_size() of the default area and
 * totalcma_pages are not exported, zone_cma_pages() is inline.
 */
static unsigned long nv_block_cma_pages(void)
{
    unsigned long pages = 0;
#if defined(NV_ZONE_CMA_PAGES_PRESENT)
    pg_data_t *pgdat = NODE_DATA(first_online_node);
    int z;

    if (nv_block_cma == NULL)
        return 0;

    for (z = 0; z < MAX_NR_ZONES; z++)
        pages += zone_cma_pages(&pgdat->node_zones[z]);
#endif
    return pages;
}

static unsigned long nv_block_cma_held_pages(void)
{
    return (unsigned long)atomic_long_read(&nv_block_cma_held) << NV_BLOCK_RESERVE_ORDER;
}

static unsigned long nv_block_cma_pending_pages(void)
{
    return READ_ONCE(nv_block_cma_pending_blocks) << NV_BLOCK_RESERVE_ORDER;
}
#else
static inline unsigned long nv_block_cma_pages(void) { return 0; }
static inline unsigned long nv_block_cma_held_pages(void) { return 0; }
static inline unsigned long nv_block_cma_pending_pages(void) { return 0; }
static inline struct page *nv_block_cma_alloc(void) { return NULL; }
static inline NvBool nv_block_cma_owns(struct page *page) { return NV_FALSE; }
static inline void nv_block_cma_free(struct page *block) { }
static inline void nv_block_cma_free_pages(nv_alloc_t *at, unsigned int num_pages) { }
static inline void nv_block_cma_init(void) { }
static inline void nv_block_cma_destroy(void) { }
#endif

/*
 * Runs the worker now, also if it waits for a retry. Within
 * NV_BLOCK_RESERVE_SHRUNK_MS after the shrinker gave blocks back, it only
 * queues the worker for the end of that pause and keeps an earlier one: a
 * refill right away would take back what memory pressure just freed. After
 * a failed or throttled refill, it likewise brings the next run forward
 * only to NV_BLOCK_RESERVE_RETRY_MIN_MS after it, not to now: under
 * pressure each attempt reclaims and compacts, and takes come in bursts.
 * The later of the two points wins.
 */
static void nv_block_reserve_kick(void)
{
    unsigned long until = READ_ONCE(nv_block_reserve_shrunk_until);
    unsigned long retry = READ_ONCE(nv_block_reserve_retry_not_before);
    unsigned long now = jiffies;

    if (READ_ONCE(nv_block_reserve_target) == 0)
        return;

    if (time_after(retry, until))
        until = retry;

    if (time_before(now, until))
        queue_delayed_work(system_unbound_wq, &nv_block_reserve_work, until - now);
    else
        mod_delayed_work(system_unbound_wq, &nv_block_reserve_work, 0);
}

/*
 * Whether the free memory of the node outside CMA is short of its high
 * watermarks plus missing more pages. zone_watermark_ok() is not exported;
 * the reserve only runs on single-node systems.
 */
static NvBool nv_block_reserve_mem_low(unsigned long missing)
{
    pg_data_t *pgdat = NODE_DATA(first_online_node);
    unsigned long free = 0, high = 0;
    int z;

    for (z = 0; z < MAX_NR_ZONES; z++)
    {
        struct zone *zone = &pgdat->node_zones[z];
        unsigned long zfree = zone_page_state(zone, NR_FREE_PAGES);
        unsigned long zcma = zone_page_state(zone, NR_FREE_CMA_PAGES);

        free += (zfree > zcma) ? zfree - zcma : 0;
        high += high_wmark_pages(zone);
    }

    return free < high + missing;
}

// Only this worker adds blocks, and a work item never runs concurrently with itself
static void nv_block_reserve_refill(struct work_struct *work)
{
    const gfp_t gfp = GFP_KERNEL | __GFP_RETRY_MAYFAIL | __GFP_NOWARN | __GFP_NOMEMALLOC;
    NvBool added = NV_FALSE;
    NvBool buddy_added = NV_FALSE;
    NvBool buddy_failed = NV_FALSE;

    unsigned long blocks;

    while ((blocks = READ_ONCE(nv_block_reserve_blocks)) < READ_ONCE(nv_block_reserve_target))
    {
        struct page *block = NULL;
        NvBool cma = NV_FALSE;
        NvBool low = NV_FALSE;

        // Above the base target, a grown reserve is refilled from CMA only
        if (!buddy_failed && blocks < nv_block_reserve_base)
        {
            // Low on memory: one buddy block per run, CMA is not held back
            low = buddy_added &&
                  nv_block_reserve_mem_low((READ_ONCE(nv_block_reserve_target) - blocks) *
                                           NV_BLOCK_RESERVE_PAGES);
            if (!low)
            {
                block = alloc_pages(gfp, NV_BLOCK_RESERVE_ORDER);
                buddy_failed = (block == NULL);
                buddy_added = (block != NULL);
            }
        }

        if (block == NULL)
        {
            block = nv_block_cma_alloc();
            cma = (block != NULL);
        }

        // The next buddy block after a pause
        if (block == NULL && low)
        {
            os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_REFILL_LOW, 0);
            WRITE_ONCE(nv_block_reserve_retry_not_before,
                       jiffies + msecs_to_jiffies(NV_BLOCK_RESERVE_RETRY_MIN_MS));
            queue_delayed_work(system_unbound_wq, &nv_block_reserve_work,
                               msecs_to_jiffies(NV_BLOCK_RESERVE_RETRY_MIN_MS));
            break;
        }

        if (block == NULL)
        {
            // Teardown clears the target before it cancels the work
            if (READ_ONCE(nv_block_reserve_target) == 0)
                return;

            os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_REFILL_FAIL, 0);

            if (added || nv_block_reserve_retry_ms == 0)
                nv_block_reserve_retry_ms = NV_BLOCK_RESERVE_RETRY_MIN_MS;
            else
                nv_block_reserve_retry_ms = min(nv_block_reserve_retry_ms * 2,
                                                (unsigned int)NV_BLOCK_RESERVE_RETRY_MAX_MS);

            // A kick in the meantime runs the worker earlier, not before this
            WRITE_ONCE(nv_block_reserve_retry_not_before,
                       jiffies + msecs_to_jiffies(NV_BLOCK_RESERVE_RETRY_MIN_MS));
            queue_delayed_work(system_unbound_wq, &nv_block_reserve_work,
                               msecs_to_jiffies(nv_block_reserve_retry_ms));
            return;
        }

        nv_block_reserve_mod_reclaimable(block, 1);

        spin_lock(&nv_block_reserve_lock);
        if (cma)
        {
            list_add(&block->lru, &nv_block_reserve_cma_list);
            nv_block_reserve_cma_blocks++;
        }
        else
        {
            list_add(&block->lru, &nv_block_reserve_list);
        }
        nv_block_reserve_blocks++;
        spin_unlock(&nv_block_reserve_lock);

        os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_REFILL,
                               (NvU64)NV_BLOCK_RESERVE_PAGES << PAGE_SHIFT);
        added = NV_TRUE;
    }

    nv_block_reserve_retry_ms = 0;
}

// Takes a block from the list given first, else from the other one, while more than keep are left
static struct page *nv_block_reserve_pop(NvBool cma_first, unsigned long keep, NvBool *cma)
{
    struct list_head *lists[2] = { &nv_block_reserve_list, &nv_block_reserve_cma_list };
    struct page *block = NULL;
    unsigned int i;

    spin_lock(&nv_block_reserve_lock);
    for (i = 0; i < 2 && block == NULL && nv_block_reserve_blocks > keep; i++)
    {
        struct list_head *list = lists[i ^ (cma_first ? 1 : 0)];

        block = list_first_entry_or_null(list, struct page, lru);
        if (block != NULL)
        {
            list_del(&block->lru);
            nv_block_reserve_blocks--;
            *cma = (list == &nv_block_reserve_cma_list);
            if (*cma)
                nv_block_reserve_cma_blocks--;
        }
    }
    spin_unlock(&nv_block_reserve_lock);

    if (block != NULL)
        nv_block_reserve_mod_reclaimable(block, -1);

    return block;
}

/*
 * Swap a reserve block for one allocated with gfp, see above. gfp must not
 * allow direct reclaim. Returns NULL if the reserve is empty or no block
 * came back. A block from CMA is returned as it is, *cma is set then: its
 * pages are already split and must go back with nv_block_cma_free().
 */
static struct page *nv_block_reserve_take(int nid, gfp_t gfp, NvBool *cma)
{
    struct page *block = nv_block_reserve_pop(NV_FALSE, 0, cma);
    struct page *page;

    if (block == NULL)
        return NULL;

    if (*cma)
    {
        nv_block_reserve_kick();
        return block;
    }

    // Keep the window short in which another CPU could take the block
    preempt_disable();
    __free_pages(block, NV_BLOCK_RESERVE_ORDER);
    page = alloc_pages_node(nid, gfp, NV_BLOCK_RESERVE_ORDER);
    preempt_enable();

    nv_block_reserve_kick();

    return page;
}

/*
 * Swap a buddy pair of the reserve for a single pageblock allocated with
 * gfp, for the tail of an allocation, see above. Same rules as
 * nv_block_reserve_take(). Returns NULL if the reserve holds no buddy pair
 * or no pageblock came back.
 */
static struct page *nv_block_reserve_take_tail(int nid, gfp_t gfp)
{
    struct page *block = NULL;
    struct page *page;

    spin_lock(&nv_block_reserve_lock);
    block = list_first_entry_or_null(&nv_block_reserve_list, struct page, lru);
    if (block != NULL)
    {
        list_del(&block->lru);
        nv_block_reserve_blocks--;
    }
    spin_unlock(&nv_block_reserve_lock);

    if (block == NULL)
        return NULL;

    nv_block_reserve_mod_reclaimable(block, -1);

    preempt_disable();
    __free_pages(block, NV_BLOCK_RESERVE_ORDER);
    page = alloc_pages_node(nid, gfp, NV_SYSMEM_BLOCK_ORDER);
    preempt_enable();

    nv_block_reserve_kick();

    return page;
}

// Gives up to nr blocks back while more than keep are left, CMA blocks first
static unsigned long nv_block_reserve_release(unsigned long nr, unsigned long keep)
{
    unsigned long blocks_freed = 0;

    while (blocks_freed < nr)
    {
        NvBool cma;
        struct page *block = nv_block_reserve_pop(NV_TRUE, keep, &cma);

        if (block == NULL)
            break;

        if (cma)
            nv_block_cma_free(block);
        else
            __free_pages(block, NV_BLOCK_RESERVE_ORDER);
        blocks_freed++;
    }

    return blocks_freed;
}

/*
 * Called after an allocation took from the reserve or found it short.
 * short_of says the reserve was asked and served nothing, or was left empty:
 * then the target doubles, up to nv_block_reserve_max, and the trim work is
 * armed to shrink it again.
 */
static void nv_block_reserve_used(NvBool short_of)
{
    NvBool grown = NV_FALSE;

    WRITE_ONCE(nv_block_reserve_last_use, jiffies);

    if (!short_of)
        return;

    spin_lock(&nv_block_reserve_lock);
    if (nv_block_reserve_target != 0 && nv_block_reserve_target < nv_block_reserve_max)
    {
        WRITE_ONCE(nv_block_reserve_target,
                   min(nv_block_reserve_target * 2, nv_block_reserve_max));
        grown = NV_TRUE;
    }
    spin_unlock(&nv_block_reserve_lock);

    if (grown && READ_ONCE(nv_mem_pool_trim_enabled))
        queue_delayed_work(system_unbound_wq, &nv_mem_pool_trim_work, NV_MEM_POOL_TRIM_PERIOD);

    nv_block_reserve_kick();
}

/*
 * Run by the trim work: halves a grown target after NV_BLOCK_RESERVE_IDLE
 * without use, not below the base, and gives the blocks above it back.
 * Returns whether the target is still above the base.
 */
static NvBool nv_block_reserve_idle_shrink(void)
{
    unsigned long target;

    spin_lock(&nv_block_reserve_lock);
    target = nv_block_reserve_target;
    if (target <= nv_block_reserve_base)
    {
        spin_unlock(&nv_block_reserve_lock);
        return NV_FALSE;
    }

    if (time_before(jiffies, READ_ONCE(nv_block_reserve_last_use) + NV_BLOCK_RESERVE_IDLE))
    {
        spin_unlock(&nv_block_reserve_lock);
        return NV_TRUE;
    }

    target = max(target / 2, nv_block_reserve_base);
    WRITE_ONCE(nv_block_reserve_target, target);
    spin_unlock(&nv_block_reserve_lock);

    nv_block_reserve_release(ULONG_MAX, target);

    return target > nv_block_reserve_base;
}

static unsigned long
nv_block_reserve_shrinker_count
(
    struct shrinker *shrinker,
    struct shrink_control *sc
)
{
    unsigned long blocks = READ_ONCE(nv_block_reserve_blocks);

#ifdef SHRINK_EMPTY
    return (blocks == 0) ? SHRINK_EMPTY : blocks;
#else
    return blocks;
#endif
}

// Counts in blocks. The worker refills after a take or a fallback, or after a delay.
static unsigned long
nv_block_reserve_shrinker_scan
(
    struct shrinker *shrinker,
    struct shrink_control *sc
)
{
    unsigned long blocks_freed = nv_block_reserve_release(sc->nr_to_scan, 0);

    if (blocks_freed == 0)
        return SHRINK_STOP;

    os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_SHRINK,
                           (NvU64)blocks_freed * NV_BLOCK_RESERVE_PAGES << PAGE_SHIFT);

    // Kicks wait for this pause, see nv_block_reserve_kick()
    WRITE_ONCE(nv_block_reserve_shrunk_until,
               jiffies + msecs_to_jiffies(NV_BLOCK_RESERVE_SHRUNK_MS));

    // Does not move a retry that is already queued; teardown unregisters first
    if (READ_ONCE(nv_block_reserve_target) != 0)
        queue_delayed_work(system_unbound_wq, &nv_block_reserve_work,
                           msecs_to_jiffies(NV_BLOCK_RESERVE_SHRUNK_IDLE_MS));

    return blocks_freed;
}

static void nv_block_reserve_init(void)
{
    unsigned long target =
        ((unsigned long)sysmem_block_reserve_mb << (20 - PAGE_SHIFT)) >> NV_BLOCK_RESERVE_ORDER;
    struct shrinker *shrinker;

    if (target == 0 || NV_BLOCK_RESERVE_ORDER > NV_MAX_PAGE_ORDER ||
        num_online_nodes() > 1)
        return;

    nv_block_cma_init();

#ifdef NV_SHRINKER_ALLOC_PRESENT
    shrinker = shrinker_alloc(0, "nv-sysmem-block-reserve");
    if (shrinker == NULL)
    {
        nv_printf(NV_DBG_SETUP, "NVRM: %s: failed allocating shrinker\n", __FUNCTION__);
        return;
    }
#else
    shrinker = &nv_block_reserve_shrinker_storage;
#endif

    shrinker->count_objects = nv_block_reserve_shrinker_count;
    shrinker->scan_objects = nv_block_reserve_shrinker_scan;
    shrinker->seeks = DEFAULT_SEEKS;

#ifdef NV_SHRINKER_ALLOC_PRESENT
    shrinker_register(shrinker);
#else
    register_shrinker(shrinker
#ifdef NV_REGISTER_SHRINKER_HAS_FMT_ARG
        , "nv-sysmem-block-reserve"
#endif
    );
#endif

    nv_block_reserve_shrinker = shrinker;
    nv_block_reserve_base = target;
    nv_block_reserve_max = max(target, (nv_block_cma_pages() / 2) >> NV_BLOCK_RESERVE_ORDER);
#if NV_BLOCK_RESERVE_CMA_SUPPORTED
    // Unknown without zone_cma_pages(): then no limit, as before
    if (nv_block_cma_pages() != 0)
        nv_block_cma_max = (nv_block_cma_pages() / 2) >> NV_BLOCK_RESERVE_ORDER;
#endif
    WRITE_ONCE(nv_block_reserve_target, target);
    nv_block_reserve_kick();
}

// No allocation can take from the reserve any more, and the trim work is stopped
static void nv_block_reserve_destroy(void)
{
    // First, so that no scan queues the worker after the cancel below
    if (nv_block_reserve_shrinker != NULL)
    {
#ifdef NV_SHRINKER_ALLOC_PRESENT
        shrinker_free(nv_block_reserve_shrinker);
#else
        unregister_shrinker(nv_block_reserve_shrinker);
#endif
        nv_block_reserve_shrinker = NULL;
    }

    // Stops the worker loop, its retries, new kicks and growth
    spin_lock(&nv_block_reserve_lock);
    WRITE_ONCE(nv_block_reserve_target, 0);
    spin_unlock(&nv_block_reserve_lock);
    cancel_delayed_work_sync(&nv_block_reserve_work);

    nv_block_reserve_release(ULONG_MAX, 0);
    nv_block_cma_destroy();
}

/*
 * Arena of pageblocks for small order-0 allocations.
 *
 * An order-0 allocation of less than a pageblock, or the rest of a larger
 * one after its whole pageblocks, used to take its pages one by one from
 * the buddy allocator: unmovable pages scattered over many movable
 * pageblocks, which compaction can then no longer free. Such pages come
 * from an arena of whole pageblocks held by the driver instead.
 *
 * A block is a free pageblock taken like the block path takes one (no
 * direct reclaim or compaction), else one pageblock of a buddy pair of the
 * reserve, split into order-0 pages that each keep their own reference.
 * Each block tracks its free pages in a bitmap. An allocation takes from
 * the block with the fewest free pages first, so that the others run
 * empty. A freed page goes back to its block, found by its PFN in
 * nv_arena_xa, and is cleared when it is handed out again. When no block
 * has a free page, a new one is added, up to sysmem_arena_mb. Beyond that,
 * or without a free pageblock, the allocation falls back to single pages as
 * before.
 *
 * Each block has one caching type, write-back or uncached (UC-), set once
 * for the whole block with a range call, which keeps the 2 MiB page of the
 * direct map intact, see nv_set_block_memory_type(). Uncached and
 * write-combined allocations share the uncached blocks: both are UC- in
 * the kernel mapping, as in the uncached pools. Without set_memory_uc() or
 * set_pages_uc(), uncached allocations do not use the arena.
 *
 * The blocks are allocated without __GFP_ACCOUNT: the pages of one block go
 * to many processes, and a module cannot charge pages it already holds to a
 * memory cgroup one by one (the memcg charge functions are not exported).
 * sysmem_arena_mb bounds this memory instead. Only on single-node systems,
 * the arena does not track nodes.
 *
 * A page that comes back while someone else still holds a reference to it
 * cannot be handed out again: it is set write-back if needed and put, its
 * other holder frees it. Its slot in the block stays lost.
 *
 * Empty blocks stay for the next allocations. The trim work of the page
 * pools gives them back once a type saw no take and no free for
 * NV_ARENA_IDLE, all but NV_ARENA_KEEP of each type. A shrinker gives back
 * any empty block under memory pressure; it counts blocks, with
 * DEFAULT_SEEKS like the reserve. The free pages of empty blocks count as
 * NR_KERNEL_MISC_RECLAIMABLE, a block with pages out cannot be given back.
 */
static unsigned int sysmem_arena_mb = 256;
module_param(sysmem_arena_mb, uint, 0444);
MODULE_PARM_DESC(sysmem_arena_mb,
                 "MiB of pageblocks held to serve order-0 system memory allocations "
                 "of less than a pageblock, so that their pages do not scatter over "
                 "memory. Not charged to a memory cgroup (0 disables).");

typedef struct
{
    struct list_head list_node;
    struct page *page;          /* first page of the block */
    unsigned int free;          /* pages set in the free map */
    unsigned int lost;          /* pages put while still referenced elsewhere */
    NvBool uncached;
    unsigned long maps[];       /* free map, then dirty map (freed, not cleared yet) */
} nv_arena_block_t;

#define NV_ARENA_MAP_LONGS      BITS_TO_LONGS(NV_SYSMEM_BLOCK_PAGES)
#define NV_ARENA_FREE_MAP(b)    ((b)->maps)
#define NV_ARENA_DIRTY_MAP(b)   ((b)->maps + NV_ARENA_MAP_LONGS)

static DEFINE_SPINLOCK(nv_arena_lock);
static struct list_head nv_arena_lists[2] =     /* by uncached */
{
    LIST_HEAD_INIT(nv_arena_lists[0]),
    LIST_HEAD_INIT(nv_arena_lists[1]),
};
static unsigned long nv_arena_blocks[2];        /* in the lists, by uncached */
static unsigned long nv_arena_reserved;         /* in the lists or being added */
static unsigned long nv_arena_used;             /* pages handed out, not the lost ones */
static unsigned long nv_arena_limit;            /* in blocks, 0 if disabled */
static unsigned long nv_arena_empty[2];         /* blocks without pages out, by uncached */
static unsigned long nv_arena_last_demand[2];   /* jiffies of the last take or free, by uncached */
static struct shrinker *nv_arena_shrinker;
#ifndef NV_SHRINKER_ALLOC_PRESENT
static struct shrinker nv_arena_shrinker_storage;
#endif

#define NV_ARENA_IDLE   (60 * HZ)
#define NV_ARENA_KEEP   1

/* Blocks by PFN >> NV_SYSMEM_BLOCK_ORDER, looked up without nv_arena_lock on free */
static DEFINE_XARRAY(nv_arena_xa);

static nv_arena_block_t *nv_arena_block_of(struct page *page)
{
    return xa_load(&nv_arena_xa, page_to_pfn(page) >> NV_SYSMEM_BLOCK_ORDER);
}

static NvBool nv_arena_block_empty(nv_arena_block_t *block)
{
    return block->free + block->lost == NV_SYSMEM_BLOCK_PAGES;
}

// Under nv_arena_lock: an empty block became one with pages out (delta -1) or the reverse
static void nv_arena_mod_empty(nv_arena_block_t *block, int delta)
{
    nv_arena_empty[block->uncached] += delta;
#if defined(NV_NR_KERNEL_MISC_RECLAIMABLE_PRESENT)
    mod_node_page_state(page_pgdat(block->page), NR_KERNEL_MISC_RECLAIMABLE,
                        delta * (long)block->free);
#endif
}

// Under nv_arena_lock: the block with the fewest free pages that has any
static nv_arena_block_t *nv_arena_pick(NvBool uncached)
{
    nv_arena_block_t *block, *best = NULL;

    list_for_each_entry(block, &nv_arena_lists[uncached], list_node)
    {
        if (block->free != 0 && (best == NULL || block->free < best->free))
            best = block;
    }

    return best;
}

/*
 * Take up to max pages, max <= BITS_PER_LONG, into page_table[first..] of
 * at. Sets bit k of *dirty if page first + k must be cleared.
 */
static unsigned int nv_arena_take(
    nv_alloc_t *at,
    unsigned int first,
    unsigned int max,
    NvBool uncached,
    unsigned long *dirty
)
{
    unsigned long flags;
    unsigned int n = 0;

    spin_lock_irqsave(&nv_arena_lock, flags);
    while (n < max)
    {
        nv_arena_block_t *block = nv_arena_pick(uncached);

        if (block == NULL)
            break;

        if (nv_arena_block_empty(block))
            nv_arena_mod_empty(block, -1);

        while (n < max && block->free != 0)
        {
            unsigned int k = find_first_bit(NV_ARENA_FREE_MAP(block), NV_SYSMEM_BLOCK_PAGES);

            __clear_bit(k, NV_ARENA_FREE_MAP(block));
            if (__test_and_clear_bit(k, NV_ARENA_DIRTY_MAP(block)))
                *dirty |= 1UL << n;
            block->free--;

            nv_alloc_set_page(at, first + n, (unsigned long)page_address(block->page + k));
            n++;
        }
    }
    nv_arena_used += n;
    WRITE_ONCE(nv_arena_last_demand[uncached], jiffies);
    spin_unlock_irqrestore(&nv_arena_lock, flags);

    return n;
}

// Clear the pages first + k of at for each bit k set in dirty
static void nv_arena_clear_pages(
    nv_alloc_t *at,
    unsigned int first,
    unsigned long dirty,
    NvBool uncached
)
{
    struct page *pages[BITS_PER_LONG];
    unsigned int num_pages = 0;
    void *ptr = NULL;
    unsigned int k;

    if (!uncached)
    {
        for_each_set_bit(k, &dirty, BITS_PER_LONG)
            clear_page((void *)at->page_table[first + k].virt_addr);
        return;
    }

    // Through a write-combined mapping, the kernel mapping is uncached
    for_each_set_bit(k, &dirty, BITS_PER_LONG)
        pages[num_pages++] = NV_GET_PAGE_STRUCT(at->page_table[first + k].phys_addr);

    ptr = vmap(pages, num_pages, VM_MAP, pgprot_writecombine(PAGE_KERNEL));
    if (ptr != NULL)
    {
        memset(ptr, 0, (size_t)num_pages * PAGE_SIZE);
        wmb();
        vunmap(ptr);
        return;
    }

    for_each_set_bit(k, &dirty, BITS_PER_LONG)
        memset((void *)at->page_table[first + k].virt_addr, 0, PAGE_SIZE);
}

// Count a block that is about to be added against the limit
static NvBool nv_arena_grow_begin(void)
{
    unsigned long flags;
    NvBool ok;

    spin_lock_irqsave(&nv_arena_lock, flags);
    ok = nv_arena_reserved < nv_arena_limit;
    if (ok)
        nv_arena_reserved++;
    spin_unlock_irqrestore(&nv_arena_lock, flags);

    return ok;
}

static void nv_arena_grow_abort(void)
{
    unsigned long flags;

    spin_lock_irqsave(&nv_arena_lock, flags);
    nv_arena_reserved--;
    spin_unlock_irqrestore(&nv_arena_lock, flags);
}

/*
 * Add a block of the given caching type, after nv_arena_grow_begin(). gfp
 * must not allow direct reclaim and must not have __GFP_ACCOUNT, see above.
 * The block's bitmap and the xarray node do not reclaim either: when memory
 * is that short, the caller falls back to single pages, which reclaim.
 */
static NvBool nv_arena_add_block(int nid, gfp_t gfp, NvBool uncached)
{
    nv_arena_block_t *block;
    struct page *page;
    unsigned long flags;
    unsigned long index;

    block = kzalloc(sizeof(*block) + 2 * NV_ARENA_MAP_LONGS * sizeof(unsigned long),
                    GFP_NOWAIT | __GFP_NOWARN);
    if (block == NULL)
        return NV_FALSE;

    page = alloc_pages_node(nid, gfp, NV_SYSMEM_BLOCK_ORDER);
    if (page == NULL)
        page = nv_block_reserve_take_tail(nid, gfp);
    if (page == NULL)
        goto free_block;

    split_page(page, NV_SYSMEM_BLOCK_ORDER);

    index = page_to_pfn(page) >> NV_SYSMEM_BLOCK_ORDER;
    if (xa_err(xa_store(&nv_arena_xa, index, block, GFP_NOWAIT | __GFP_NOWARN)) != 0)
        goto free_pages;

    if (uncached &&
        nv_set_page_range_memory_type(page, NV_SYSMEM_BLOCK_PAGES, NV_FALSE) != 0)
    {
        // Undoes what may have changed before the failure
        nv_set_page_range_memory_type(page, NV_SYSMEM_BLOCK_PAGES, NV_TRUE);
        xa_erase(&nv_arena_xa, index);
        goto free_pages;
    }

    block->page = page;
    block->uncached = uncached;
    block->free = NV_SYSMEM_BLOCK_PAGES;
    bitmap_fill(NV_ARENA_FREE_MAP(block), NV_SYSMEM_BLOCK_PAGES);

    spin_lock_irqsave(&nv_arena_lock, flags);
    list_add(&block->list_node, &nv_arena_lists[uncached]);
    nv_arena_blocks[uncached]++;
    nv_arena_mod_empty(block, 1);
    spin_unlock_irqrestore(&nv_arena_lock, flags);

    os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_ARENA_BLOCK,
                           (NvU64)NV_SYSMEM_BLOCK_PAGES * PAGE_SIZE);

    return NV_TRUE;

free_pages:
    {
        unsigned int k;

        for (k = 0; k < NV_SYSMEM_BLOCK_PAGES; k++)
            __free_page(page + k);
    }
free_block:
    kfree(block);
    return NV_FALSE;
}

static NvBool nv_arena_usable(nv_alloc_t *at)
{
    return READ_ONCE(nv_arena_limit) != 0 &&
           NV_MAY_SLEEP() &&
           (at->cache_type == NV_MEMORY_CACHED ||
            (NV_SET_BLOCK_MEMORY_TYPE_SUPPORTED && !at->flags.aliased));
}

/*
 * Fill page_table[first..] of an order-0 allocation, less than a pageblock,
 * from the arena. Returns the number of pages set; the caller allocates the
 * rest as single pages.
 */
static unsigned int nv_arena_alloc(
    nv_alloc_t *at,
    unsigned int gfp_mask,
    unsigned int first
)
{
    gfp_t block_gfp = (gfp_mask & ~(__GFP_DIRECT_RECLAIM | __GFP_RETRY_MAYFAIL | __GFP_ACCOUNT)) |
                      __GFP_NORETRY | __GFP_NOWARN | __GFP_ZERO;
    int nid = at->flags.node ? at->node_id : numa_mem_id();
    NvBool uncached = (at->cache_type != NV_MEMORY_CACHED);
    unsigned int i = first;

    while (i < at->num_pages)
    {
        unsigned int max = min(at->num_pages - i, (unsigned int)BITS_PER_LONG);
        unsigned long dirty = 0;
        unsigned int n = nv_arena_take(at, i, max, uncached, &dirty);

        //
        // Also without at->flags.zeroed: a page of another process must not
        // be handed out as it is, the buddy allocator would clear it with
        // init_on_free or init_on_alloc. A new block comes cleared.
        //
        if (dirty != 0)
            nv_arena_clear_pages(at, i, dirty, uncached);
        i += n;

        if (n == max)
            continue;

        if (!nv_arena_grow_begin())
            break;

        if (!nv_arena_add_block(nid, block_gfp, uncached))
        {
            nv_arena_grow_abort();
            break;
        }
    }

    if (i != first)
        os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_ARENA,
                               (NvU64)(i - first) * PAGE_SIZE);

    if (i != at->num_pages)
        os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_ARENA_FALLBACK,
                               (NvU64)(at->num_pages - i) * PAGE_SIZE);

    return i - first;
}

// Give the arena pages of at back to their blocks
static void nv_arena_free_pages(nv_alloc_t *at)
{
    NvBool trim = NV_FALSE;
    unsigned int i;

    for (i = at->arena_first; i < at->arena_first + at->arena_pages; i++)
    {
        struct page *page = NV_GET_PAGE_STRUCT(at->page_table[i].phys_addr);
        nv_arena_block_t *block = nv_arena_block_of(page);
        unsigned int k = page_to_pfn(page) & (NV_SYSMEM_BLOCK_PAGES - 1);
        NvBool lost = (page_ref_count(page) != 1);
        unsigned long flags;

        // Cannot happen: the block is not released while it has pages out
        if (WARN_ON_ONCE(block == NULL))
            continue;

        // Its other holder frees it like any other page, so write-back
        if (lost && block->uncached)
            nv_set_page_range_memory_type(page, 1, NV_TRUE);

        spin_lock_irqsave(&nv_arena_lock, flags);
        if (lost)
        {
            block->lost++;
        }
        else
        {
            __set_bit(k, NV_ARENA_FREE_MAP(block));
            __set_bit(k, NV_ARENA_DIRTY_MAP(block));
            block->free++;
        }
        nv_arena_used--;
        WRITE_ONCE(nv_arena_last_demand[block->uncached], jiffies);
        if (nv_arena_block_empty(block))
        {
            nv_arena_mod_empty(block, 1);
            if (nv_arena_empty[block->uncached] > NV_ARENA_KEEP)
                trim = NV_TRUE;
        }
        spin_unlock_irqrestore(&nv_arena_lock, flags);

        if (lost)
            put_page(page);
    }

    at->flags.arena = NV_FALSE;

    if (trim && READ_ONCE(nv_mem_pool_trim_enabled))
        queue_delayed_work(system_unbound_wq, &nv_mem_pool_trim_work, NV_MEM_POOL_TRIM_PERIOD);
}

/*
 * Give a block back to the buddy allocator, taken out of the lists and
 * nv_arena_xa already. Its lost pages are freed by their other holders.
 */
static void nv_arena_release_block(nv_arena_block_t *block)
{
    unsigned long start = 0;
    unsigned long end, k;

    // In runs of free pages: one run of the whole block unless pages were lost
    while ((start = find_next_bit(NV_ARENA_FREE_MAP(block), NV_SYSMEM_BLOCK_PAGES, start)) <
           NV_SYSMEM_BLOCK_PAGES)
    {
        end = find_next_zero_bit(NV_ARENA_FREE_MAP(block), NV_SYSMEM_BLOCK_PAGES, start);

        if (block->uncached)
            nv_set_page_range_memory_type(block->page + start, end - start, NV_TRUE);

        for (k = start; k < end; k++)
            __free_page(block->page + k);

        start = end;
    }

    kfree(block);
}

/*
 * Give up to nr empty blocks of the given type back while more than keep
 * are left. Returns the number of blocks given back.
 */
static unsigned long nv_arena_release_empty(NvBool uncached, unsigned long nr, unsigned long keep)
{
    nv_arena_block_t *block, *next;
    unsigned long released = 0;
    unsigned long flags;
    LIST_HEAD(list);

    spin_lock_irqsave(&nv_arena_lock, flags);
    list_for_each_entry_safe(block, next, &nv_arena_lists[uncached], list_node)
    {
        if (released == nr || nv_arena_empty[uncached] <= keep)
            break;

        if (!nv_arena_block_empty(block))
            continue;

        nv_arena_mod_empty(block, -1);
        list_move(&block->list_node, &list);
        nv_arena_blocks[uncached]--;
        nv_arena_reserved--;
        released++;
    }
    spin_unlock_irqrestore(&nv_arena_lock, flags);

    // No page of these blocks is out, so no free looks them up
    list_for_each_entry_safe(block, next, &list, list_node)
    {
        list_del(&block->list_node);
        xa_erase(&nv_arena_xa, page_to_pfn(block->page) >> NV_SYSMEM_BLOCK_ORDER);
        nv_arena_release_block(block);
    }

    return released;
}

/*
 * Run by the trim work: gives back the empty blocks of a type idle for
 * NV_ARENA_IDLE, all but NV_ARENA_KEEP. Returns whether a type still holds
 * more empty blocks than that.
 */
static NvBool nv_arena_idle_trim(void)
{
    NvBool pending = NV_FALSE;
    unsigned int uncached;

    for (uncached = 0; uncached < 2; uncached++)
    {
        if (READ_ONCE(nv_arena_empty[uncached]) <= NV_ARENA_KEEP)
            continue;

        if (time_before(jiffies, READ_ONCE(nv_arena_last_demand[uncached]) + NV_ARENA_IDLE))
        {
            pending = NV_TRUE;
            continue;
        }

        nv_arena_release_empty(uncached, ULONG_MAX, NV_ARENA_KEEP);

        if (READ_ONCE(nv_arena_empty[uncached]) > NV_ARENA_KEEP)
            pending = NV_TRUE;
    }

    return pending;
}

static unsigned long
nv_arena_shrinker_count
(
    struct shrinker *shrinker,
    struct shrink_control *sc
)
{
    unsigned long blocks = READ_ONCE(nv_arena_empty[0]) + READ_ONCE(nv_arena_empty[1]);

#ifdef SHRINK_EMPTY
    return (blocks == 0) ? SHRINK_EMPTY : blocks;
#else
    return blocks;
#endif
}

// Counts in blocks, cached ones first: they need no change of the caching type
static unsigned long
nv_arena_shrinker_scan
(
    struct shrinker *shrinker,
    struct shrink_control *sc
)
{
    unsigned long released = nv_arena_release_empty(NV_FALSE, sc->nr_to_scan, 0);

    if (released < sc->nr_to_scan)
        released += nv_arena_release_empty(NV_TRUE, sc->nr_to_scan - released, 0);

    return (released == 0) ? SHRINK_STOP : released;
}

static void nv_arena_init(void)
{
    unsigned long limit =
        ((unsigned long)sysmem_arena_mb << (20 - PAGE_SHIFT)) >> NV_SYSMEM_BLOCK_ORDER;
    unsigned long flags;

    struct shrinker *shrinker;

    if (limit == 0 || num_online_nodes() > 1)
        return;

#ifdef NV_SHRINKER_ALLOC_PRESENT
    shrinker = shrinker_alloc(0, "nv-sysmem-arena");
    if (shrinker == NULL)
    {
        nv_printf(NV_DBG_SETUP, "NVRM: %s: failed allocating shrinker\n", __FUNCTION__);
        return;
    }
#else
    shrinker = &nv_arena_shrinker_storage;
#endif

    shrinker->count_objects = nv_arena_shrinker_count;
    shrinker->scan_objects = nv_arena_shrinker_scan;
    shrinker->seeks = DEFAULT_SEEKS;

#ifdef NV_SHRINKER_ALLOC_PRESENT
    shrinker_register(shrinker);
#else
    register_shrinker(shrinker
#ifdef NV_REGISTER_SHRINKER_HAS_FMT_ARG
        , "nv-sysmem-arena"
#endif
    );
#endif
    nv_arena_shrinker = shrinker;

    spin_lock_irqsave(&nv_arena_lock, flags);
    nv_arena_limit = limit;
    spin_unlock_irqrestore(&nv_arena_lock, flags);
}

// No allocation can run any more, all pages of the arena are back, the trim work is stopped
static void nv_arena_destroy(void)
{
    unsigned long flags;
    unsigned int uncached;

    if (nv_arena_shrinker != NULL)
    {
#ifdef NV_SHRINKER_ALLOC_PRESENT
        shrinker_free(nv_arena_shrinker);
#else
        unregister_shrinker(nv_arena_shrinker);
#endif
        nv_arena_shrinker = NULL;
    }

    spin_lock_irqsave(&nv_arena_lock, flags);
    nv_arena_limit = 0;
    spin_unlock_irqrestore(&nv_arena_lock, flags);

    for (uncached = 0; uncached < 2; uncached++)
    {
        nv_arena_block_t *block, *next;

        list_for_each_entry_safe(block, next, &nv_arena_lists[uncached], list_node)
        {
            // A page still out stays allocated, only the free ones go back
            if (!WARN_ON(!nv_arena_block_empty(block)))
                nv_arena_mod_empty(block, -1);

            list_del(&block->list_node);
            xa_erase(&nv_arena_xa, page_to_pfn(block->page) >> NV_SYSMEM_BLOCK_ORDER);
            nv_arena_release_block(block);
        }
        nv_arena_blocks[uncached] = 0;
        nv_arena_empty[uncached] = 0;
    }

    nv_arena_reserved = 0;
    nv_arena_used = 0;
}

/*
 * /proc/driver/nvidia/sysmem: the header gives the OS pages allocated by the
 * driver right now per caching type, the cap the uncached pools share and
 * the OS pages in the pageblock reserve with its current target, the part
 * of them that came from CMA and the most the target can grow to, and the
 * OS pages the small-page arena holds, of them handed out, and its limit.
 * Then one line per page pool with the OS pages it holds, and one per
 * caching type of the arena (order of its blocks). Read without the pool
 * and arena locks, so a value may lag one update behind.
 */
void nv_show_sysmem(struct seq_file *s)
{
    unsigned long limit_pages =
        (unsigned long)READ_ONCE(uncached_pool_max_mb) << (20 - PAGE_SHIFT);
    int node_id;
    unsigned int order;

    mutex_lock(&nv_page_pools_lock);

    seq_printf(s, "# pool node order pages uncached_limit_pages=%lu "
               "used_cached_pages=%ld used_wc_pages=%ld used_uc_pages=%ld "
               "reserve_pages=%lu reserve_target_pages=%lu reserve_cma_pages=%lu "
               "reserve_max_pages=%lu cma_held_pages=%lu cma_pending_pages=%lu "
               "arena_pages=%lu arena_used_pages=%lu arena_limit_pages=%lu\n",
               NV_UNCACHED_POOL_SUPPORTED ? limit_pages : 0UL,
               atomic_long_read(&nv_sysmem_used_pages[NV_SYSMEM_CACHED]),
               atomic_long_read(&nv_sysmem_used_pages[NV_SYSMEM_WC]),
               atomic_long_read(&nv_sysmem_used_pages[NV_SYSMEM_UC]),
               READ_ONCE(nv_block_reserve_blocks) << NV_BLOCK_RESERVE_ORDER,
               READ_ONCE(nv_block_reserve_target) << NV_BLOCK_RESERVE_ORDER,
               READ_ONCE(nv_block_reserve_cma_blocks) << NV_BLOCK_RESERVE_ORDER,
               READ_ONCE(nv_block_reserve_target) != 0 ?
                   nv_block_reserve_max << NV_BLOCK_RESERVE_ORDER : 0UL,
               nv_block_cma_held_pages(),
               nv_block_cma_pending_pages(),
               (READ_ONCE(nv_arena_blocks[0]) + READ_ONCE(nv_arena_blocks[1])) << NV_SYSMEM_BLOCK_ORDER,
               READ_ONCE(nv_arena_used),
               READ_ONCE(nv_arena_limit) << NV_SYSMEM_BLOCK_ORDER);

    for_each_node_state(node_id, N_MEMORY)
    {
        for (order = 0; order <= NV_MAX_PAGE_ORDER; order++)
        {
            nv_page_pool_t *cached = sysmem_page_pools[node_id][order];
            nv_page_pool_t *uncached = uncached_page_pools[node_id][order];

            if (cached != NULL)
                seq_printf(s, "cached %d %u %lu\n", node_id, order,
                           READ_ONCE(cached->pages_owned) << order);

            if (uncached != NULL)
                seq_printf(s, "uncached %d %u %lu\n", node_id, order,
                           READ_ONCE(uncached->pages_owned) << order);
        }
    }

    // Single-node only, see nv_arena_init()
    if (READ_ONCE(nv_arena_limit) != 0)
    {
        seq_printf(s, "arena_cached %d %u %lu\n", first_online_node, NV_SYSMEM_BLOCK_ORDER,
                   READ_ONCE(nv_arena_blocks[0]) << NV_SYSMEM_BLOCK_ORDER);
        seq_printf(s, "arena_uncached %d %u %lu\n", first_online_node, NV_SYSMEM_BLOCK_ORDER,
                   READ_ONCE(nv_arena_blocks[1]) << NV_SYSMEM_BLOCK_ORDER);
    }

    mutex_unlock(&nv_page_pools_lock);
}

int nv_init_page_pools(void)
{
    int node_id;
    unsigned int order;
    int rc = 0;

    mutex_lock(&nv_page_pools_lock);

    for_each_node_state(node_id, N_MEMORY)
    {
        for (order = 0; order <= NV_MAX_PAGE_ORDER; order++)
        {
            unsigned long page_size = PAGE_SIZE << order;

            if (!(NVreg_EnableSystemMemoryPools & (page_size >> NV_ENABLE_SYSTEM_MEMORY_POOLS_SHIFT)))
                continue;

            sysmem_page_pools[node_id][order] = nv_mem_pool_init(node_id, order, NV_FALSE);

            if (sysmem_page_pools[node_id][order] == NULL)
            {
                rc = -ENOMEM;
                goto done;
            }

            // Optional, uncached allocations convert pages without it
            if (NV_UNCACHED_POOL_SUPPORTED)
                uncached_page_pools[node_id][order] = nv_mem_pool_init(node_id, order, NV_TRUE);
        }
    }

done:
    // Independent of the pools, an allocation can use it without them
    if (rc == 0)
    {
        nv_block_reserve_init();
        nv_arena_init();
        WRITE_ONCE(nv_mem_pool_trim_enabled, NV_TRUE);
    }

    mutex_unlock(&nv_page_pools_lock);
    return rc;
}

void nv_destroy_page_pools(void)
{
    int node_id;
    unsigned int order;

    mutex_lock(&nv_page_pools_lock);

    // No new arming, then wait for a running trim, which also shrinks the reserve
    WRITE_ONCE(nv_mem_pool_trim_enabled, NV_FALSE);
    cancel_delayed_work_sync(&nv_mem_pool_trim_work);

    nv_arena_destroy();
    nv_block_reserve_destroy();

    for_each_node_state(node_id, N_MEMORY)
    {
        for (order = 0; order <= NV_MAX_PAGE_ORDER; order++)
        {
            if (sysmem_page_pools[node_id][order])
                nv_mem_pool_destroy(sysmem_page_pools[node_id][order]);
            if (uncached_page_pools[node_id][order])
                nv_mem_pool_destroy(uncached_page_pools[node_id][order]);
            sysmem_page_pools[node_id][order] = NULL;
            uncached_page_pools[node_id][order] = NULL;
        }
    }

    mutex_unlock(&nv_page_pools_lock);
}

static nv_page_pool_t *nv_mem_pool_get(int node_id, unsigned int order)
{

    if (node_id >= ARRAY_SIZE(sysmem_page_pools))
        return NULL;

    // get_order() is not limited by NV_MAX_PAGE_ORDER
    if (order >= ARRAY_SIZE(sysmem_page_pools[node_id]))
        return NULL;

    return sysmem_page_pools[node_id][order];
}

static nv_page_pool_t *nv_mem_pool_get_uncached(int node_id, unsigned int order)
{
    if (node_id >= ARRAY_SIZE(uncached_page_pools))
        return NULL;

    if (order >= ARRAY_SIZE(uncached_page_pools[node_id]))
        return NULL;

    return uncached_page_pools[node_id][order];
}

/*
 * Whether at may take pages from and give pages to an uncached pool. Every
 * OS page of every allocated page must be uncached, so no partial last page.
 */
static NvBool nv_uncached_pool_usable(nv_alloc_t *at)
{
    unsigned int os_pages_in_page = 1 << at->order;

    return NV_UNCACHED_POOL_SUPPORTED &&
           READ_ONCE(uncached_pool_max_mb) != 0 &&
           at->cache_type != NV_MEMORY_CACHED &&
           !at->flags.unencrypted &&
           !at->flags.aliased &&
           !at->flags.coherent &&
           (at->flags.contig ? (at->num_pages == 1) :
                               ((at->num_pages & (os_pages_in_page - 1)) == 0)) &&
           num_online_nodes() <= 1;
}

// Add the still uncached pages of at to an uncached pool, all or none
static NV_STATUS
nv_mem_pool_free_uncached_pages
(
    nv_page_pool_t *mem_pool,
    nv_alloc_t *at
)
{
    unsigned int os_pages_in_page = 1 << at->order;
    unsigned int num_pages = at->num_pages / os_pages_in_page;
    unsigned long max_os_pages = (unsigned long)READ_ONCE(uncached_pool_max_mb) << (20 - PAGE_SHIFT);
    nv_page_pool_entry_t *pool_entry, *next;
    struct list_head freed_pages;
    unsigned long pages_owned;
    NvBool queue_worker;
    unsigned int i;
    NV_STATUS status;

    if (!NV_MAY_SLEEP())
        return NV_ERR_NO_MEMORY;

    // Reserve the room first, so parallel frees can't overshoot the limit together
    if (atomic_long_add_return(at->num_pages, &nv_uncached_pool_pages) > max_os_pages)
    {
        atomic_long_sub(at->num_pages, &nv_uncached_pool_pages);
        return NV_ERR_NO_MEMORY;
    }

    INIT_LIST_HEAD(&freed_pages);

    for (i = 0; i < num_pages; i++)
    {
        nvidia_pte_t *page_ptr = &at->page_table[i * os_pages_in_page];

        if (page_ptr->virt_addr == 0 ||
            page_to_nid(NV_GET_PAGE_STRUCT(page_ptr->phys_addr)) != mem_pool->node_id)
        {
            goto failed;
        }

        NV_KZALLOC(pool_entry, sizeof(*pool_entry));
        if (pool_entry == NULL)
            goto failed;

        pool_entry->virt_addr = page_ptr->virt_addr;
        list_add_tail(&pool_entry->list_node, &freed_pages);
    }

    status = os_acquire_mutex(mem_pool->lock);
    WARN_ON(status != NV_OK);
    // Worker is already queued if list is not empty
    queue_worker = list_empty(&mem_pool->dirty_list);
    list_splice_tail_init(&freed_pages, &mem_pool->dirty_list);
    mem_pool->pages_owned += num_pages;
    pages_owned = mem_pool->pages_owned;
    WRITE_ONCE(mem_pool->last_demand, jiffies);
    os_release_mutex(mem_pool->lock);

    // The pool counter already holds the reservation
    nv_mem_pool_mod_node_reclaimable(mem_pool, (long)num_pages);
    nv_mem_pool_trim_arm(mem_pool, pages_owned);

    if (queue_worker)
    {
        nv_mem_pool_queue_worker(mem_pool);
    }

    return NV_OK;

failed:
    list_for_each_entry_safe(pool_entry, next, &freed_pages, list_node)
    {
        list_del(&pool_entry->list_node);
        NV_KFREE(pool_entry, sizeof(*pool_entry));
    }

    atomic_long_sub(at->num_pages, &nv_uncached_pool_pages);

    return NV_ERR_NO_MEMORY;
}

static void nv_account_mm_free_work(struct work_struct *work)
{
    nv_linux_mm_free_work_t *mm_work = container_of(work, nv_linux_mm_free_work_t, task);
    mmdrop(mm_work->mm);
    NV_KFREE(mm_work, sizeof(*mm_work));
}

static nv_linux_mm_free_work_t *nv_account_mm_alloc(NvU64 numPages)
{
    struct mm_struct *mm = current->mm;
    nv_linux_mm_free_work_t *mm_work;
    if (mm == NULL)
    {
        return NULL;
    }
#if defined(NV_PERCPU_MM_COUNTER)
    // This should never happen, but certain kernels are buggy so add this check
    if (mm->rss_stat[MM_SHMEMPAGES].counters == NULL)
    {
        return NULL;
    }
#endif

    NV_KMALLOC(mm_work, sizeof(*mm_work));
    if (mm_work == NULL)
    {
        return NULL;
    }
    INIT_WORK(&mm_work->task, nv_account_mm_free_work);
    mm_work->mm = mm;
    mm_work->num_pages = numPages;
    mmgrab(mm);
#if defined(NV_PERCPU_MM_COUNTER)
    percpu_counter_add(&mm->rss_stat[MM_SHMEMPAGES], numPages);
#else
    atomic_long_add_return(numPages, &mm->rss_stat.count[MM_SHMEMPAGES]);
#endif
    return mm_work;
}

static void nv_account_mm_free(nv_linux_mm_free_work_t *mm_work)
{
    if (mm_work == NULL)
    {
        return;
    }
#if defined(NV_PERCPU_MM_COUNTER)
    percpu_counter_add(&mm_work->mm->rss_stat[MM_SHMEMPAGES], -mm_work->num_pages);
#else
    atomic_long_add_return(-mm_work->num_pages, &mm_work->mm->rss_stat.count[MM_SHMEMPAGES]);
#endif

    queue_work(nv_account_mm_wq, &mm_work->task);
}

//
// Set the caching type of page_table[first..end), except the arena pages:
// their blocks keep theirs. Returns 0, or the first error of the kernel.
//
static int nv_set_memory_type_except_arena(
    nv_alloc_t *at,
    NvU32 first,
    NvU32 end,
    NvBool bCached
)
{
    NvU32 arena_end = at->arena_first + at->arena_pages;
    int ret = 0, err = 0;

    if (!at->flags.arena || arena_end <= first || at->arena_first >= end)
        return nv_set_memory_type(at, first, end - first, bCached);

    if (at->arena_first > first)
        ret = nv_set_memory_type(at, first, at->arena_first - first, bCached);
    if (end > arena_end)
        err = nv_set_memory_type(at, arena_end, end - arena_end, bCached);

    return (ret != 0) ? ret : err;
}

void
nv_free_system_pages
(
    nv_alloc_t *at
)
{
    nv_page_pool_t *page_pool = NULL;
    nv_page_pool_t *uncached_pool = NULL;
    unsigned int os_pages_in_page = 1 << at->order;
    unsigned int num_pages = NV_CEIL(at->num_pages, os_pages_in_page);
    unsigned int i;

    // Not counted if called from the failure path of the allocation
    if (at->sysmem_kind != 0)
    {
        atomic_long_sub(at->num_pages, &nv_sysmem_used_pages[at->sysmem_kind - 1]);
        at->sysmem_kind = 0;
    }

    if (at->page_table[0].virt_addr != 0)
    {
        // if low on memory, pages could be allocated from different nodes
        int likely_node_id = page_to_nid(NV_GET_PAGE_STRUCT(at->page_table[0].phys_addr));

        page_pool = nv_mem_pool_get(likely_node_id, at->order);

        if (nv_uncached_pool_usable(at) && !at->flags.blocks && !at->flags.arena)
            uncached_pool = nv_mem_pool_get_uncached(likely_node_id, at->order);
    }

    nv_account_mm_free(at->accounting_mm_work);

    if (at->cache_type != NV_MEMORY_CACHED)
    {
        //
        // Pages whose change to uncached failed are still write-back: they
        // must not go into the uncached pool, whose pages are handed out as
        // uncached already. Set the whole allocation back to write-back,
        // also the pages it took from the pool.
        //
        if (uncached_pool != NULL && !at->flags.uc_failed &&
            nv_mem_pool_free_uncached_pages(uncached_pool, at) == NV_OK)
        {
            nv_printf(NV_DBG_MEMINFO,
                    "NVRM: VM: %s: %u order0 pages to uncached pool\n", __FUNCTION__, at->num_pages);
            return;
        }

        nv_set_memory_type_except_arena(at, 0, at->num_pages, NV_TRUE);
    }

    for (i = 0; i < num_pages; i++)
    {
        nvidia_pte_t *page_ptr = &at->page_table[i * os_pages_in_page];

        if (page_ptr->virt_addr == 0)
        {
            // alloc failed
            break;
        }

        // For unprotected sysmem in CC, memory is marked as unencrypted during allocation.
        // NV_FREE_PAGES only deals with protected sysmem. Mark memory as encrypted and protected before free.
        nv_set_memory_encrypted(at->flags.unencrypted, page_ptr->virt_addr, 1 << at->order);
    }

    if (!at->flags.pool || page_pool == NULL ||
        nv_mem_pool_free_pages(page_pool, at) != NV_OK)
    {
        // nv_mem_pool_free_pages() fails if !NV_MAY_SLEEP()
        for (i = 0; i < num_pages; i++)
        {
            unsigned int base_os_page = i * os_pages_in_page;
            nvidia_pte_t *page_ptr = &at->page_table[base_os_page];

            if (page_ptr->virt_addr == 0)
            {
                // alloc failed
                break;
            }

            // Released per block below
            if (at->flags.cma && nv_block_cma_owns(NV_GET_PAGE_STRUCT(page_ptr->phys_addr)))
                continue;

            // Given back to the arena below
            if (at->flags.arena && base_os_page >= at->arena_first &&
                base_os_page < at->arena_first + at->arena_pages)
                continue;

            NV_FREE_PAGES(page_ptr->virt_addr, at->order);
        }

        if (at->flags.cma)
            nv_block_cma_free_pages(at, i);

        if (at->flags.arena)
            nv_arena_free_pages(at);
    }

    nv_printf(NV_DBG_MEMINFO,
            "NVRM: VM: %s: %u/%u order0 pages\n", __FUNCTION__, i * os_pages_in_page, at->num_pages);
}

static NvBool nv_sysmem_blocks_usable(nv_alloc_t *at, unsigned int gfp_mask)
{
    return at->order == 0 &&
           !at->flags.contig &&
           !at->flags.unencrypted &&
           !(gfp_mask & NV_GFP_DMA32);
}

/*
 * Fill page_table[first..] with order-0 pages split from free pageblocks.
 * Only takes blocks the buddy allocator has free right now: no direct reclaim
 * or compaction, kswapd is woken instead. When there are none, takes pairs of
 * pageblocks from the reserve, or one pageblock of a pair for a rest of one
 * to two pageblocks. Returns the number of pages set.
 */
static unsigned int nv_alloc_sysmem_blocks(
    nv_alloc_t *at,
    unsigned int gfp_mask,
    unsigned int first
)
{
    gfp_t block_gfp = (gfp_mask & ~(__GFP_DIRECT_RECLAIM | __GFP_RETRY_MAYFAIL)) |
                      __GFP_NORETRY | __GFP_NOWARN;
    int nid = at->flags.node ? at->node_id : numa_mem_id();
    NvBool buddy_empty = NV_FALSE;
    NvBool reserve_short = NV_FALSE;
    unsigned int reserve_pages = 0;
    unsigned int cma_pages = 0;
    unsigned int i = first;

    while (at->num_pages - i >= NV_SYSMEM_BLOCK_PAGES)
    {
        unsigned int order = NV_SYSMEM_BLOCK_ORDER;
        struct page *page = NULL;
        NvBool cma = NV_FALSE;
        unsigned int j;

        if (!buddy_empty)
        {
            page = alloc_pages_node(nid, block_gfp, order);
            buddy_empty = (page == NULL);
        }

        if (page == NULL && at->num_pages - i >= NV_BLOCK_RESERVE_PAGES)
        {
            order = NV_BLOCK_RESERVE_ORDER;
            page = nv_block_reserve_take(nid, block_gfp, &cma);
            if (page != NULL)
                reserve_pages += 1U << order;

            // Asked and came up empty, or left empty: grow the target
            if (page == NULL || READ_ONCE(nv_block_reserve_blocks) == 0)
                reserve_short = NV_TRUE;
        }
        else if (page == NULL)
        {
            page = nv_block_reserve_take_tail(nid, block_gfp);

            //
            // Only a reserve left empty grows the target: the worker refills
            // a grown one from CMA, which serves no tails.
            //
            if (page != NULL)
            {
                reserve_pages += 1U << order;
                if (READ_ONCE(nv_block_reserve_blocks) == 0)
                    reserve_short = NV_TRUE;
            }
        }

        if (page == NULL)
            break;

        // cma_alloc() hands out single pages already
        if (cma)
        {
            at->flags.cma = NV_TRUE;
            cma_pages += 1U << order;
        }
        else
        {
            split_page(page, order);
        }

        for (j = 0; j < (1U << order); j++, i++)
            nv_alloc_set_page(at, i, (unsigned long)page_address(page + j));
    }

    // Included in NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE below
    if (cma_pages != 0)
        os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_BLOCK_CMA,
                               (NvU64)cma_pages * PAGE_SIZE);

    // Included in NV_VRAM_PRESSURE_SYSMEM_BLOCK below
    if (reserve_pages != 0)
        os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE,
                               (NvU64)reserve_pages * PAGE_SIZE);

    if (i != first)
        os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_BLOCK,
                               (NvU64)(i - first) * PAGE_SIZE);

    // A tail the reserve had no buddy pair for is no shortage of the reserve
    if (at->num_pages - i >= NV_BLOCK_RESERVE_PAGES)
        os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_BLOCK_FALLBACK,
                               (NvU64)(at->num_pages - i) * PAGE_SIZE);
    else if (at->num_pages - i >= NV_SYSMEM_BLOCK_PAGES)
        os_vram_pressure_event(NV_VRAM_PRESSURE_SYSMEM_BLOCK_TAIL,
                               (NvU64)(at->num_pages - i) * PAGE_SIZE);

    //
    // Once per allocation: each one grows the target by one step at most.
    // Only a take or a reserve that could not serve one counts: a tail
    // without a buddy pair must not grow it, but still starts the worker
    // like any fallback.
    //
    if (reserve_pages != 0 || reserve_short)
        nv_block_reserve_used(reserve_short);
    else if (at->num_pages - i >= NV_SYSMEM_BLOCK_PAGES)
        nv_block_reserve_kick();

    return i - first;
}

NV_STATUS
nv_alloc_system_pages
(
    nv_state_t *nv,
    nv_alloc_t *at
)
{
    unsigned int gfp_mask = nv_compute_gfp_mask(nv, at);
    unsigned int i;
    unsigned int num_pool_allocated_pages = 0;
    unsigned int num_uncached_pool_pages = 0;
    unsigned int os_pages_in_page = 1 << at->order;
    unsigned int num_pages = NV_CEIL(at->num_pages, os_pages_in_page);
    // OS allocator tries CPU node first by default, mirror that
    int preferred_node_id = at->flags.node ? at->node_id : numa_mem_id();
    nv_page_pool_t *page_pool = nv_mem_pool_get(preferred_node_id, at->order);
    nv_page_pool_t *uncached_pool = NULL;
    NvU32 cache_type = at->cache_type;

    // Remember if pool allocation was attempted and use it on free to avoid hoarding memory
    // Avoid unwanted scrubbing, especially important for onlined FB
    // Cross-node cache invalidation at remap can be dramatically slower if memory is not cached locally
    at->flags.pool = !(gfp_mask & NV_GFP_DMA32) &&
                     at->flags.zeroed &&
                     (at->cache_type == NV_MEMORY_CACHED || num_online_nodes() <= 1);

    nv_printf(NV_DBG_MEMINFO,
            "NVRM: VM: %s: %u order0 pages, %u order\n", __FUNCTION__, at->num_pages, at->order);

    if (!(gfp_mask & NV_GFP_DMA32) && nv_uncached_pool_usable(at))
        uncached_pool = nv_mem_pool_get_uncached(preferred_node_id, at->order);

    // Pages from the uncached pool go first, they're already uncached
    if (uncached_pool != NULL)
    {
        num_uncached_pool_pages = nv_mem_pool_alloc_pages(uncached_pool, at, 0, num_pages);
        num_pool_allocated_pages = num_uncached_pool_pages;
    }

    if (page_pool != NULL && at->flags.pool && num_pool_allocated_pages < num_pages)
    {
        num_pool_allocated_pages += nv_mem_pool_alloc_pages(page_pool, at, num_pool_allocated_pages,
                                                            num_pages - num_pool_allocated_pages);
    }

    i = num_pool_allocated_pages;

    if (nv_sysmem_blocks_usable(at, gfp_mask))
    {
        unsigned int num_block_pages = nv_alloc_sysmem_blocks(at, gfp_mask, i);

        //
        // Keep the blocks together on free: the pools would hand their
        // pages out one by one to unrelated allocations.
        //
        if (num_block_pages != 0)
        {
            at->flags.blocks = NV_TRUE;
            at->flags.pool = NV_FALSE;
        }
        i += num_block_pages;

        //
        // A rest of less than a pageblock comes from the arena. Its pages
        // go back there on free, not to the pools.
        //
        if (i < num_pages && num_pages - i < NV_SYSMEM_BLOCK_PAGES && nv_arena_usable(at))
        {
            unsigned int num_arena_pages = nv_arena_alloc(at, gfp_mask, i);

            if (num_arena_pages != 0)
            {
                at->flags.arena = NV_TRUE;
                at->flags.pool = NV_FALSE;
                at->arena_first = i;
                at->arena_pages = num_arena_pages;
            }
            i += num_arena_pages;
        }
    }

    for (; i < num_pages; i++)
    {
        unsigned long virt_addr = 0;

        if (at->flags.node)
        {
            unsigned long ptr = 0ULL;
            NV_ALLOC_PAGES_NODE(ptr, at->node_id, at->order, gfp_mask);
            if (ptr != 0)
            {
               virt_addr = (unsigned long) page_address((void *)ptr);
            }
        }
        else
        {
            NV_GET_FREE_PAGES(virt_addr, at->order, gfp_mask);
        }

        if (virt_addr == 0)
        {
            goto failed;
        }

        nv_alloc_set_page(at, i, virt_addr);
    }

    at->accounting_mm_work = nv_account_mm_alloc(at->num_pages);

    for (i = 0; i < num_pages; i++)
    {
        unsigned int base_os_page = i * os_pages_in_page;
        nvidia_pte_t *page_ptr = &at->page_table[base_os_page];
        unsigned int num_os_pages = NV_MIN(at->num_pages - base_os_page, os_pages_in_page);

        // In CC, NV_GET_FREE_PAGES only allocates protected sysmem.
        // To get unprotected sysmem, this memory is marked as unencrypted.
        nv_set_memory_decrypted_zeroed(at->flags.unencrypted, page_ptr->virt_addr, 1 << at->order,
                                       num_os_pages * PAGE_SIZE);
    }

    if (at->cache_type != NV_MEMORY_CACHED)
    {
        NvU32 first = num_uncached_pool_pages * os_pages_in_page;

        if (nv_set_memory_type_except_arena(at, first, at->num_pages, NV_FALSE) != 0)
            at->flags.uc_failed = NV_TRUE;
    }

    switch (at->cache_type)
    {
        case NV_MEMORY_CACHED:
            at->sysmem_kind = 1 + NV_SYSMEM_CACHED;
            break;
        case NV_MEMORY_WRITECOMBINED:
            at->sysmem_kind = 1 + NV_SYSMEM_WC;
            break;
        default:
            at->sysmem_kind = 1 + NV_SYSMEM_UC;
            break;
    }
    atomic_long_add(at->num_pages, &nv_sysmem_used_pages[at->sysmem_kind - 1]);

    return NV_OK;

failed:
    nv_printf(NV_DBG_MEMINFO,
        "NVRM: VM: %s: failed to allocate memory\n", __FUNCTION__);
    // Only the pages from the uncached pool are uncached yet, free all as cached
    if (cache_type != NV_MEMORY_CACHED)
    {
        nv_set_memory_type(at, 0, num_uncached_pool_pages * os_pages_in_page,
                           NV_TRUE);
        at->cache_type = NV_MEMORY_CACHED;
    }
    nv_free_system_pages(at);
    at->cache_type = cache_type;
    return NV_ERR_NO_MEMORY;
}

NV_STATUS nv_alloc_contig_pages(
    nv_state_t *nv,
    nv_alloc_t *at
)
{
    NV_STATUS status;

    nv_printf(NV_DBG_MEMINFO,
            "NVRM: VM: %s: %u pages\n", __FUNCTION__, at->num_pages);

    if (os_is_xen_dom0())
        return nv_alloc_coherent_pages(nv, at);

    at->order = get_order(at->num_pages * PAGE_SIZE);

    status = nv_alloc_system_pages(nv, at);
    if (status != NV_OK)
    {
        if (os_is_vgx_hyper())
        {
            nv_printf(NV_DBG_MEMINFO,
                "NVRM: VM: %s: failed to allocate memory, trying coherent memory \n", __FUNCTION__);

            status = nv_alloc_coherent_pages(nv, at);
            return status;
        }

        nv_printf(NV_DBG_MEMINFO,
            "NVRM: VM: %s: failed to allocate memory\n", __FUNCTION__);
        return NV_ERR_NO_MEMORY;
    }

    return NV_OK;
}

void nv_free_contig_pages(
    nv_alloc_t *at
)
{
    nv_printf(NV_DBG_MEMINFO,
            "NVRM: VM: %s: %u pages\n", __FUNCTION__, at->num_pages);

    if (at->flags.coherent)
        return nv_free_coherent_pages(at);

    nv_free_system_pages(at);
}

static NvUPtr nv_vmap(struct page **pages, NvU32 page_count,
                      NvBool cached, NvBool unencrypted)
{
    void *ptr;
    pgprot_t prot = PAGE_KERNEL;
#if defined(NVCPU_X86_64)
    if (unencrypted)
    {
        prot = cached ? nv_adjust_pgprot(PAGE_KERNEL_NOENC) :
                        nv_adjust_pgprot(NV_PAGE_KERNEL_NOCACHE_NOENC);
    }
    else
    {
        prot = cached ? PAGE_KERNEL : PAGE_KERNEL_NOCACHE;
    }
#elif defined(NVCPU_AARCH64)
    if (unencrypted)
    {
        prot = cached ? nv_adjust_pgprot(PAGE_KERNEL) :
                        nv_adjust_pgprot(pgprot_noncached(PAGE_KERNEL));
    }
    else
    {
        prot = cached ? PAGE_KERNEL : pgprot_noncached(PAGE_KERNEL);
    }
#endif
    ptr = vmap(pages, page_count, VM_MAP, prot);
    NV_MEMDBG_ADD(ptr, page_count * PAGE_SIZE);

    return (NvUPtr)ptr;
}

NvU64 nv_get_reclaimable_memory_usage(void)
{
    int node_id;
    unsigned int order;
    NvU64 reclaimable_memory_bytes = 0;

    for_each_node_state(node_id, N_MEMORY)
    {
        for (order = 0; order <= NV_MAX_PAGE_ORDER; order++)
        {
            if (sysmem_page_pools[node_id][order])
            {
                nv_printf(NV_DBG_MEMINFO, "NVRM: VM: %s: node_id = %u, pool_order = %u: %lu pages in pool\n", \
                    __FUNCTION__, node_id, sysmem_page_pools[node_id][order]->order, \
                    sysmem_page_pools[node_id][order]->pages_owned);

                reclaimable_memory_bytes += (sysmem_page_pools[node_id][order]->pages_owned \
                                                << sysmem_page_pools[node_id][order]->order) \
                                                * PAGE_SIZE;

                nv_printf(NV_DBG_MEMINFO, "NVRM: VM: %s: reclaimable_memory_bytes = %d\n", \
                                            __FUNCTION__, reclaimable_memory_bytes);
            }

            if (uncached_page_pools[node_id][order])
            {
                reclaimable_memory_bytes += ((NvU64)uncached_page_pools[node_id][order]->pages_owned \
                                                << order) * PAGE_SIZE;
            }
        }
    }

    return reclaimable_memory_bytes;
}

static void nv_vunmap(NvUPtr vaddr, NvU32 page_count)
{
    vunmap((void *)vaddr);
    NV_MEMDBG_REMOVE((void *)vaddr, page_count * PAGE_SIZE);
}

NvUPtr nv_vm_map_pages(
    struct page **pages,
    NvU32 count,
    NvBool cached,
    NvBool unencrypted
)
{
    NvUPtr virt_addr = 0;

    if (!NV_MAY_SLEEP())
    {
        nv_printf(NV_DBG_ERRORS,
                  "NVRM: %s: can't map %d pages, invalid context!\n",
                  __FUNCTION__, count);
        os_dbg_breakpoint();
        return virt_addr;
    }

    virt_addr = nv_vmap(pages, count, cached, unencrypted);
    return virt_addr;
}

void nv_vm_unmap_pages(
    NvUPtr virt_addr,
    NvU32 count
)
{
    if (!NV_MAY_SLEEP())
    {
        nv_printf(NV_DBG_ERRORS,
                  "NVRM: %s: can't unmap %d pages at 0x%0llx, "
                  "invalid context!\n", __FUNCTION__, count, virt_addr);
        os_dbg_breakpoint();
        return;
    }

    nv_vunmap(virt_addr, count);
}
