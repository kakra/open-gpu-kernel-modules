/*
 * SPDX-FileCopyrightText: Copyright (c) 2015-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

/*!
 * @file
 * @brief The PMA implementation file.
 * This file implements the PMA object and the public interfaces.
 *
 */

#include "gpu/mem_mgr/phys_mem_allocator/phys_mem_allocator.h"
#include "gpu/mem_mgr/phys_mem_allocator/phys_mem_allocator_private.h"
#include "gpu/mem_mgr/phys_mem_allocator/phys_mem_allocator_util.h"
#include "gpu/mem_mgr/phys_mem_allocator/numa.h"
#include "gpu/mem_mgr/mem_scrub.h"
#include "utils/nvprintf.h"
#include "utils/nvassert.h"
#include "os/os.h"
#include "nv-vram-pressure.h"

#if !defined(SRT_BUILD)
#define PMA_DEBUG 1
#else
// disable PMA debug prints on SRTs to not bloat the logs
#define PMA_DEBUG 0
#endif

//
// The times of the failed allocations and the eviction attempts. Not
// osGetMonotonicTimeNs(): that one counts jiffies, so a duration below one
// tick (3.3 ms at HZ=300) reads as 0 or a whole tick.
//
static NvU64
_pmaTimeNs(void)
{
    NvU64 ns = 0;

    osGetPerformanceCounter(&ns);
    return ns;
}

//
// Add the time of one allocation pass to the trace, once per pass: the pass
// ends either after its scan of all regions or at its exit.
//
static void
_pmaScanTimed
(
    nv_pma_alloc_trace_t *pTrace,
    NvU32                 scanIdx,
    NvU64                 scanStartNs,
    NvBool               *pbScanTimed
)
{
    if (*pbScanTimed)
        return;

    pTrace->scan_ns[scanIdx] += _pmaTimeNs() - scanStartNs;
    pTrace->passes++;
    *pbScanTimed = NV_TRUE;
}

//
// Whether the scrubber holds no work that PMA has not collected yet. Read
// without the scrubber mutex, as a hint. A free marks its frames as being
// scrubbed under the PMA lock, but hands them to the scrubber only after
// releasing it: until then the list does not show them, although a scan
// already found the frames taken. Such a free counts as work too
// (scrubSubmitsPending), so that a failure is not blamed on frames that the
// wait would collect. cheap_scrub_pending counts the checks it kept from
// calling the scrubber idle.
//
static NvBool
_pmaScrubSubmitsNone
(
    PMA *pPma
)
{
    if (*(volatile NvU32 *)&pPma->scrubSubmitsPending != 0)
    {
        os_pma_cheap_event(NV_PMA_CHEAP_SCRUB_PENDING);
        return NV_FALSE;
    }

    return NV_TRUE;
}

static NvBool
_pmaScrubberIdle
(
    PMA *pPma
)
{
    if (pPma->pScrubObj == NULL)
        return NV_TRUE;

    if (*(volatile NvLength *)&pPma->pScrubObj->scrubListSize != 0)
        return NV_FALSE;

    return _pmaScrubSubmitsNone(pPma);
}

//
// The negative cache: a contiguous allocation that failed without calling an
// eviction helper fails again, as long as no frame may have become available
// since its last scan (the free generation is the same) and the scrubber
// holds no work, for the same or a larger size at the same or a larger
// alignment, looking in the same place. A larger power-of-two alignment
// allows a subset of the start frames, a larger size needs a run that
// contains the smaller one. An entry that allowed eviction also stands for a
// request that does not; a failure whose last scan did not look at evictable
// frames (the retry after the scrubber wait) is entered as one that did not
// allow eviction. Requests that name an address range, a region, a
// speed or localized memory, or that turn the blacklist off, are not cached.
// A scan that left out the reserve at the bottom of the region
// (nv_pma_small_reserve_mb) looked at fewer frames: its failure stands only
// for requests that start at the same frame or above, whatever the reserve
// is by then.
//
#define PMA_NEG_CACHE_KEY_MASK (PMA_ALLOCATE_DONT_EVICT | PMA_ALLOCATE_PROTECTED_REGION | \
                                PMA_ALLOCATE_NO_ZERO)
#define PMA_NEG_CACHE_SKIP     (PMA_ALLOCATE_SPECIFY_ADDRESS_RANGE | PMA_ALLOCATE_SPECIFY_REGION_ID | \
                                PMA_ALLOCATE_SPECIFY_MINIMUM_SPEED | PMA_ALLOCATE_TURN_BLACKLIST_OFF | \
                                PMA_ALLOCATE_LOCALIZED_UGPU0 | PMA_ALLOCATE_LOCALIZED_UGPU1)

static NvBool
_pmaNegCacheEligible
(
    NvU32 flags
)
{
    return (flags & PMA_ALLOCATE_CONTIGUOUS) && !(flags & PMA_NEG_CACHE_SKIP);
}

// Call with pPmaLock held.
static NvBool
_pmaNegCacheLookup
(
    PMA   *pPma,
    NvU64  frames,
    NvU64  alignment,
    NvU64  pageSize,
    NvU32  flags,
    NvU64  startFrame
)
{
    NvU32 key = flags & PMA_NEG_CACHE_KEY_MASK;
    NvU32 i;

    if (pPma->negCacheGen != pPma->freeGeneration)
        return NV_FALSE;

    for (i = 0; i < PMA_NEG_CACHE_SIZE; i++)
    {
        PMA_NEG_CACHE_ENTRY *pEntry = &pPma->negCache[i];

        if (!pEntry->bValid || (pEntry->pageSize != pageSize))
            continue;
        if ((pEntry->key & ~PMA_ALLOCATE_DONT_EVICT) != (key & ~PMA_ALLOCATE_DONT_EVICT))
            continue;
        if ((pEntry->key & PMA_ALLOCATE_DONT_EVICT) && !(key & PMA_ALLOCATE_DONT_EVICT))
            continue;
        if (pEntry->startFrame > startFrame)
            continue;
        if ((frames >= pEntry->frames) && (alignment >= pEntry->alignment))
            return NV_TRUE;
    }

    return NV_FALSE;
}

// Call with pPmaLock held. gen is the free generation of the failed scan.
static void
_pmaNegCacheStore
(
    PMA   *pPma,
    NvU64  gen,
    NvU64  frames,
    NvU64  alignment,
    NvU64  pageSize,
    NvU32  flags,
    NvU64  startFrame
)
{
    PMA_NEG_CACHE_ENTRY *pEntry;

    // Frames may have become available since the scan.
    if (gen != pPma->freeGeneration)
        return;

    if (pPma->negCacheGen != gen)
    {
        portMemSet(pPma->negCache, 0, sizeof(pPma->negCache));
        pPma->negCacheGen  = gen;
        pPma->negCacheNext = 0;
    }
    else if (_pmaNegCacheLookup(pPma, frames, alignment, pageSize, flags, startFrame))
    {
        return;
    }

    pEntry = &pPma->negCache[pPma->negCacheNext];
    pPma->negCacheNext = (pPma->negCacheNext + 1) % PMA_NEG_CACHE_SIZE;

    pEntry->frames    = frames;
    pEntry->alignment = alignment;
    pEntry->pageSize  = pageSize;
    pEntry->key       = flags & PMA_NEG_CACHE_KEY_MASK;
    pEntry->startFrame = startFrame;
    pEntry->bValid    = NV_TRUE;
    os_pma_cheap_event(NV_PMA_CHEAP_NEG_CACHE_STORE);
}

typedef NV_STATUS (*scanFunc)(void *, NvU64, NvU64, NvU64, NvU64, NvU64*, NvU64, NvU64, NvBool, NvU32, NvU64*, NvBool, NvBool);

static void
_pmaRollback
(
    PMA           *pPma,
    NvU64         *pPages,
    NvU32          failCount,
    NvU32          failFrame,
    NvU64          pageSize,
    PMA_PAGESTATUS oldState
)
{
    NvU32 framesPerPage, regId, i, j;
    NvU64 frameNum, addrBase;

    framesPerPage = (NvU32)(pageSize >> PMA_PAGE_SHIFT);
    if (failCount != 0)
    {
        for(i = 0; i < failCount; i++)
        {
            regId = findRegionID(pPma, pPages[i]);
            addrBase = pPma->pRegDescriptors[regId]->base;
            frameNum = PMA_ADDR2FRAME(pPages[i], addrBase);

            for (j = 0; j < framesPerPage; j++)
            {
                pPma->pMapInfo->pmaMapChangeStateAttrib(pPma->pRegions[regId], (frameNum + j), oldState, STATE_MASK);
            }
        }
        pPma->pStatsUpdateCb(pPma->pStatsUpdateCtx, pPma->pmaStats.numFreeFrames);
    }

    if (failFrame != 0)
    {
        // might fail half-way through
        regId = findRegionID(pPma, pPages[failCount]);
        addrBase = pPma->pRegDescriptors[regId]->base;
        frameNum = PMA_ADDR2FRAME(pPages[failCount], addrBase);
        for(i = 0; i < failFrame; i++)
        {
            pPma->pMapInfo->pmaMapChangeStateAttrib(pPma->pRegions[regId], (frameNum + i), oldState, STATE_MASK);
        }
        pPma->pStatsUpdateCb(pPma->pStatsUpdateCtx, pPma->pmaStats.numFreeFrames);
    }
}

static inline void
_pmaDefaultStatsCallback
(
    void *pCtx,
    NvU64 freeFrames
)
{
    return;
}

///////////////////////////////////////////////////////////////////////////////
//
// Public interfaces
//

NV_STATUS
pmaInitialize(PMA **ppPma, NvU32 initFlags)
{
    NV_STATUS status = NV_OK;
    PMA_MAP_INFO *pMapInfo;
    PMA *pPma;

    if (ppPma == NULL)
    {
        return NV_ERR_INVALID_ARGUMENT;
    }

    *ppPma = portMemAllocNonPaged(sizeof(PMA));

    if (*ppPma == NULL)
    {
        status = NV_ERR_NO_MEMORY;
        goto error;
    }

    pPma = *ppPma;
    portMemSet(pPma, 0, sizeof(PMA));
    pPma->pPmaLock = NULL;
    pPma->pEvictionCallbacksLock = NULL;

    // Assume portMemInitialize() has been called
    pPma->pPmaLock = (PORT_SPINLOCK *)portMemAllocNonPaged(portSyncSpinlockSize);
    if (pPma->pPmaLock == NULL)
    {
        status = NV_ERR_NO_MEMORY;
        goto error;
    }

    status = portSyncSpinlockInitialize(pPma->pPmaLock);
    if (status != NV_OK)
    {
        portMemFree(pPma->pPmaLock);
        pPma->pPmaLock = NULL;
        goto error;
    }

    pPma->pEvictionCallbacksLock = (PORT_MUTEX *)portMemAllocNonPaged(portSyncMutexSize);
    if (pPma->pEvictionCallbacksLock == NULL)
    {
        status = NV_ERR_NO_MEMORY;
        goto error;
    }

    status = portSyncMutexInitialize(pPma->pEvictionCallbacksLock);
    if (status != NV_OK)
    {
        portMemFree(pPma->pEvictionCallbacksLock);
        pPma->pEvictionCallbacksLock = NULL;
        goto error;
    }

    pPma->pAllocLock = (PORT_MUTEX *)portMemAllocNonPaged(portSyncMutexSize);
    if (pPma->pAllocLock == NULL)
    {
        status = NV_ERR_NO_MEMORY;
        goto error;
    }

    status = portSyncMutexInitialize(pPma->pAllocLock);
    if (status != NV_OK)
    {
        portMemFree(pPma->pAllocLock);
        pPma->pAllocLock = NULL;
        goto error;
    }

    pPma->pScrubberValidLock = (PORT_RWLOCK *)portMemAllocNonPaged(portSyncRwLockSize);
    if (pPma->pScrubberValidLock == NULL)
    {
        status = NV_ERR_NO_MEMORY;
        goto error;
    }

    pMapInfo = (PMA_MAP_INFO *)portMemAllocNonPaged(sizeof(struct _PMA_MAP_INFO));
    if (pMapInfo == NULL)
    {
        status = NV_ERR_NO_MEMORY;
        goto error;
    }

    status = portSyncRwLockInitialize(pPma->pScrubberValidLock);
    if (status != NV_OK)
    {
        portMemFree(pPma->pScrubberValidLock);
        pPma->pScrubberValidLock = NULL;
        goto error;
    }

    //
    // Initialize all the scanning callbacks to lower layer
    // Default use regmap
    //
    pMapInfo->pmaMapInit = pmaRegmapInit;
    pMapInfo->pmaMapDestroy = pmaRegmapDestroy;
    pMapInfo->pmaMapChangeStateAttrib = pmaRegmapChangeStateAttrib;
    pMapInfo->pmaMapChangePageStateAttrib = pmaRegmapChangePageStateAttrib;
    pMapInfo->pmaMapChangeBlockStateAttrib = pmaRegmapChangeBlockStateAttrib;
    pMapInfo->pmaMapChangeLocalizationState = pmaRegmapChangeLocalizationState;
    pMapInfo->pmaMapChangeBlockLocalizationState = pmaRegmapChangeBlockLocalizationState;
    pMapInfo->pmaMapRead = pmaRegmapRead;
    pMapInfo->pmaMapReadLocalizationInfo = pmaRegmapReadLocalizationInfo;
    pMapInfo->pmaMapReadLocalizationStatus = pmaRegmapReadLocalizationStatus;
    pMapInfo->pmaMapGetLocalizedRegionAllocationCount = pmaRegmapGetLocalizedRegionAllocationCount;
    pMapInfo->pmaMapScanContiguous = pmaRegmapScanContiguous;
    pMapInfo->pmaMapScanDiscontiguous = pmaRegmapScanDiscontiguous;
    pMapInfo->pmaMapGetSize = pmaRegmapGetSize;
    pMapInfo->pmaMapGetLocalizableSize = pmaRegmapGetLocalizableSize;
    pMapInfo->pmaMapGetLargestFree = pmaRegmapGetLargestFree;
    pMapInfo->pmaMapScanContiguousNumaEviction = pmaRegMapScanContiguousNumaEviction;
    pMapInfo->pmaMapGetEvictingFrames = pmaRegmapGetEvictingFrames;
    pMapInfo->pmaMapSetEvictingFrames = pmaRegmapSetEvictingFrames;

    if (initFlags != PMA_INIT_NONE)
    {
        pPma->bForcePersistence = !!(initFlags & PMA_INIT_FORCE_PERSISTENCE);

        // If scrubber feature is enable, PMA is not valid until scrubber registration
        if (initFlags & PMA_INIT_SCRUB_ON_FREE)
        {
            portAtomicSetSize(&pPma->scrubberValid, PMA_SCRUBBER_INVALID);
        }
        pPma->bScrubOnFree = !!(initFlags & PMA_INIT_SCRUB_ON_FREE);

        // If running on NUMA system, we cannot allocate from OS until node is onlined
        if (initFlags & PMA_INIT_NUMA)
        {
            pPma->nodeOnlined = NV_FALSE;
        }
        pPma->bNuma = !!(initFlags & PMA_INIT_NUMA);

        pPma->bNumaAutoOnline = !!(initFlags & PMA_INIT_NUMA_AUTO_ONLINE);
    }
    pPma->pMapInfo = pMapInfo;

    pPma->pmaStats.numFreeFrames = 0;
    pPma->pmaStats.num2mbPages = 0;
    pPma->pmaStats.numFree2mbPages = 0;
    pPma->pmaStats.numFreeFramesProtected = 0;
    pPma->pmaStats.num2mbPagesProtected = 0;
    pPma->pmaStats.numFree2mbPagesProtected = 0;
    for (NvU32 i = 0; i < PMA_MAX_LOCALIZED_REGION_COUNT; ++i)
    {
        pPma->pmaStats.num2mbPagesLocalizable[i] = 0;
        pPma->pmaStats.numFreeFramesLocalizable[i] = 0;
        pPma->pmaStats.numFree2mbPagesLocalizable[i] = 0;
    }
    pPma->regSize = 0;
    portAtomicSetSize(&pPma->initScrubbing, PMA_SCRUB_INITIALIZE);

    pPma->pStatsUpdateCtx = NULL;
    pPma->pStatsUpdateCb = _pmaDefaultStatsCallback;

    // OK not to take lock since it's initialization
    NV_ASSERT(pmaStateCheck(pPma));

    return NV_OK;

error:
    pmaDestroy(*ppPma);
    return status;
}

NV_STATUS
pmaQueryConfigs(PMA *pPma, NvU32 *pConfig)
{
    NvU32 config = 0;

    if (pPma == NULL || pConfig == NULL)
    {
        return NV_ERR_INVALID_STATE;
    }

    if (pPma->bScrubOnFree)
    {
        config |= PMA_QUERY_SCRUB_ENABLED;

        portSyncRwLockAcquireRead(pPma->pScrubberValidLock);
        if (portAtomicGetSize(&pPma->scrubberValid) == PMA_SCRUBBER_VALID)
        {
            config |= PMA_QUERY_SCRUB_VALID;
        }
        portSyncRwLockReleaseRead(pPma->pScrubberValidLock);
    }
    config |= pPma->bNuma ? (PMA_QUERY_NUMA_ENABLED) : 0;

    portSyncSpinlockAcquire(pPma->pPmaLock);
    config |= pPma->nodeOnlined ? (PMA_QUERY_NUMA_ONLINED) : 0;
    portSyncSpinlockRelease(pPma->pPmaLock);

    // Only expose the states the clients asked for
    *pConfig = (*pConfig) & config;
    return NV_OK;
}

NvBool pmaIsPmaManaged(PMA* pPma, NvU64 offset, NvU64 limit)
{
    for (NvU32 i = 0; i < pPma->regSize; i++)
    {
        if ((offset >= pPma->pRegDescriptors[i]->base) &&
            (limit  <= pPma->pRegDescriptors[i]->limit))
        {
            NV_PRINTF(LEVEL_INFO,
                      "range %llx..%llx resides in PMA region=%llx..%llx\n",
                      offset, limit,
                      pPma->pRegDescriptors[i]->base,
                      pPma->pRegDescriptors[i]->limit);
            return NV_TRUE;
        }
#if defined(DEBUG)
        // Check for straddling
        else if (
            (limit >= pPma->pRegDescriptors[i]->base) &&
            (offset <= pPma->pRegDescriptors[i]->limit))
        {
            NV_PRINTF(LEVEL_ERROR,
                      "range %llx..%llx straddles in PMA region=%llx..%llx\n",
                      offset, limit,
                      pPma->pRegDescriptors[i]->base,
                      pPma->pRegDescriptors[i]->limit);
        }
#endif  //defined(DEBUG)
    }

    return NV_FALSE;
}


NV_STATUS
pmaRegMemScrub(PMA *pPma, OBJMEMSCRUB *pScrubObj)
{
    NV_ASSERT(pPma && pPma->bScrubOnFree);
    portSyncRwLockAcquireWrite(pPma->pScrubberValidLock);
    pPma->pScrubObj = pScrubObj;
    portAtomicSetSize(&pPma->scrubberValid, PMA_SCRUBBER_VALID);
    portSyncRwLockReleaseWrite(pPma->pScrubberValidLock);

    return NV_OK;
}

void
pmaUnregMemScrub(PMA *pPma)
{
    NV_ASSERT(pPma && pPma->bScrubOnFree);
    portSyncRwLockAcquireWrite(pPma->pScrubberValidLock);
    portAtomicSetSize(&pPma->scrubberValid, PMA_SCRUBBER_INVALID);
    pPma->pScrubObj = NULL;
    portSyncRwLockReleaseWrite(pPma->pScrubberValidLock);
}

OBJMEMSCRUB *
pmaGetMemScrub(PMA *pPma)
{
    if (pPma == NULL)
        return NULL;

    return pPma->pScrubObj;
}

NV_STATUS
pmaNumaOnlined(PMA *pPma, NvS32 numaNodeId,
               NvU64 coherentCpuFbBase, NvU64 coherentCpuFbSize)
{
    if ((pPma == NULL) || (!pPma->bNuma) ||
        (numaNodeId == PMA_NUMA_NO_NODE))
    {
        NV_ASSERT(0);
        return NV_ERR_INVALID_STATE;
    }

    portSyncSpinlockAcquire(pPma->pPmaLock);
    pPma->nodeOnlined = NV_TRUE;
    pPma->numaNodeId = numaNodeId;
    pPma->coherentCpuFbBase = coherentCpuFbBase;
    pPma->coherentCpuFbSize = coherentCpuFbSize;
    portSyncSpinlockRelease(pPma->pPmaLock);

    return NV_OK;
}


void
pmaNumaOfflined(PMA *pPma)
{
    if ((pPma == NULL) || (!pPma->bNuma))
    {
        NV_ASSERT(0);
        return;
    }

    portSyncSpinlockAcquire(pPma->pPmaLock);
    pPma->nodeOnlined = NV_FALSE;
    pPma->numaNodeId = PMA_NUMA_NO_NODE;
    portSyncSpinlockRelease(pPma->pPmaLock);
}


void
pmaDestroy(PMA *pPma)
{
    NvU32 i;

    // Allow NULL free
    if (pPma == NULL)
    {
        return;
    }

    NV_ASSERT(pmaStateCheck(pPma));

    if (portAtomicGetSize(&pPma->initScrubbing) == PMA_SCRUB_IN_PROGRESS)
    {
        pmaScrubComplete(pPma);
    }

    if (pPma->bNuma)
    {
        if (pPma->nodeOnlined != NV_FALSE)
        {
            //
            // Not really an error right now but it will be later, when we are able
            // to offline memory.
            //
            NV_PRINTF(LEVEL_WARNING, "Destroying PMA before node %d is offlined\n",
                                     pPma->numaNodeId);
        }
    }

    for (i = 0; i < pPma->regSize; i++)
    {
        pPma->pMapInfo->pmaMapDestroy((void *)pPma->pRegions[i]);
        portMemFree(pPma->pRegDescriptors[i]);
    }
    pPma->regSize = 0;

    if (pPma->blacklistCount != 0)
    {
        portMemFree(pPma->pBlacklistChunks);
    }

    portMemFree(pPma->pMapInfo);

    if (pPma->pAllocLock != NULL)
    {
        portSyncMutexDestroy(pPma->pAllocLock);
        portMemFree(pPma->pAllocLock);
    }

    if (pPma->pScrubberValidLock != NULL)
    {
        portSyncRwLockDestroy(pPma->pScrubberValidLock);
        portMemFree(pPma->pScrubberValidLock);
    }

    if (pPma->pEvictionCallbacksLock != NULL)
    {
        portSyncMutexDestroy(pPma->pEvictionCallbacksLock);
        portMemFree(pPma->pEvictionCallbacksLock);
    }

    if (pPma->pPmaLock != NULL)
    {
        portSyncSpinlockDestroy(pPma->pPmaLock);
        portMemFree(pPma->pPmaLock);
    }

    portMemFree(pPma);
}


NV_STATUS
pmaRegisterRegion
(
    PMA                   *pPma,
    NvU32                  id,
    NvBool                 bAsyncEccScrub,
    PMA_REGION_DESCRIPTOR *pRegionDesc,
    NvU32                  blacklistCount,
    PPMA_BLACKLIST_ADDRESS pBlacklistPageBase
)
{
    NvU64 numFrames;
    void *pMap;
    NvU64 physBase, physLimit;
    NV_STATUS status = NV_OK;

    if (pPma == NULL || pRegionDesc == NULL || id != pPma->regSize
        || (pBlacklistPageBase == NULL && blacklistCount != 0))
    {
        if (pPma == NULL)
        {
            NV_PRINTF(LEVEL_ERROR, "ERROR: NULL PMA object\n");
        }
        else if (id != pPma->regSize)
        {
            NV_PRINTF(LEVEL_ERROR, "ERROR: Non-consecutive region ID %d (should be %d)\n",
                id, pPma->regSize);
        }
        if (pRegionDesc == NULL)
            NV_PRINTF(LEVEL_ERROR, "ERROR: NULL region descriptor\n");
        if (pBlacklistPageBase == NULL && blacklistCount != 0)
            NV_PRINTF(LEVEL_ERROR, "ERROR: Blacklist failure.  List is NULL but count = %d\n",
                blacklistCount);

        return NV_ERR_INVALID_ARGUMENT;
    }

    if (pPma->bNuma)
    {
        NV_PRINTF(LEVEL_WARNING, "WARNING: registering regions on NUMA system.\n");
    }

    physBase = pRegionDesc->base;
    physLimit = pRegionDesc->limit;

    if (!NV_IS_ALIGNED(physBase, PMA_GRANULARITY) ||
        !NV_IS_ALIGNED((physLimit + 1), PMA_GRANULARITY))
    {
        NV_PRINTF(LEVEL_ERROR, "ERROR: Region range %llx..%llx unaligned\n",
            physBase, physLimit);
        // just try to check alignment on 64KB boundaries
        return NV_ERR_INVALID_ARGUMENT;
    }

    NV_ASSERT(pmaStateCheck(pPma));

    numFrames = (physLimit - physBase + 1) >> PMA_PAGE_SHIFT;

    pMap = pPma->pMapInfo->pmaMapInit(numFrames, physBase, &pPma->pmaStats,
                                      pRegionDesc->bProtected);
    if (pMap == NULL)
    {
        return NV_ERR_NO_MEMORY;
    }

    pPma->pRegions[id] = pMap;
    pmaRegmapSetFreeGeneration(pMap, &pPma->freeGeneration);
    pPma->freeGeneration++;

    // Deep copy of descriptor
    pPma->pRegDescriptors[id] =
      (PMA_REGION_DESCRIPTOR *) portMemAllocNonPaged(sizeof(PMA_REGION_DESCRIPTOR));
    portMemCopy(pPma->pRegDescriptors[id], sizeof(PMA_REGION_DESCRIPTOR),
        pRegionDesc, sizeof(PMA_REGION_DESCRIPTOR));

    pPma->regSize++;

    if (bAsyncEccScrub)
    {
        //
        // Scrubbing cannot be done before we start. This is to protect against spurious pmaScrubComplete
        // calls from RM
        //
        NV_ASSERT(portAtomicGetSize(&pPma->initScrubbing) != PMA_SCRUB_DONE);

        // Mark region as "scrubbing" until background scrubbing completes
        pmaSetBlockStateAttrib(pPma, physBase, physLimit - physBase + 1, ATTRIB_SCRUBBING, ATTRIB_SCRUBBING);

        //
        // This depends on RM initialization order: RM will only call pmaScrubComplete
        // once after all regions are registered and finished scrubbing.
        // The return value cannot be asserted. For example, when we are registering
        // the second region, the old returned value is _IN_PROGRESS and that is expected.
        //
        portAtomicCompareAndSwapSize(&pPma->initScrubbing, PMA_SCRUB_IN_PROGRESS,
                                                           PMA_SCRUB_INITIALIZE);
    }

    status = pmaRegisterBlacklistInfo(pPma, physBase, pBlacklistPageBase, blacklistCount);
    if (status != NV_OK)
    {
        pPma->pMapInfo->pmaMapDestroy(pMap);
        portMemFree(pPma->pRegDescriptors[id]);
        return status;
    }

    pPma->pStatsUpdateCb(pPma->pStatsUpdateCtx, pPma->pmaStats.numFreeFrames);

    NV_PRINTF(LEVEL_INFO, "Registered region:\n");
    pmaRegionPrint(pPma, pPma->pRegDescriptors[id], pPma->pRegions[id]);
    NV_PRINTF(LEVEL_INFO, "%d region(s) now registered\n", pPma->regSize);

    return status;
}

static NV_STATUS
_pmaAllocatePages
(
    PMA                    *pPma,
    NvLength                allocationCount,
    NvU64                   pageSize,
    PMA_ALLOCATION_OPTIONS *allocationOptions,
    NvU64                  *pPages,
    nv_pma_alloc_trace_t   *pTrace
)
{
    NvS32 regionList[PMA_REGION_SIZE];
    NV_STATUS status, prediction;
    NvU32 flags;
    NvBool evictFlag, contigFlag, persistFlag, alignFlag, pinFlag, rangeFlag, blacklistOffFlag, partialFlag, skipScrubFlag, reverseFlag;

    NvBool localizedFlag = 0;
    NvU32 localizedUgpuNum = 0;

    NvU32 regId, regionIdx;
    NvU64 numPagesAllocatedThisTime, numPagesLeftToAllocate, numPagesAllocatedSoFar;
    NvU64 addrBase, addrLimit;
    NvU64 rangeStart, rangeEnd;
    NvU64 *curPages;
    NvBool blacklistOffPerRegion[PMA_REGION_SIZE]={NV_FALSE};
    NvU64 blacklistOffAddrStart[PMA_REGION_SIZE] = {0}, blacklistOffRangeSize[PMA_REGION_SIZE] = {0};
    NvBool bScrubOnFree = NV_FALSE;

    void *pMap = NULL;
    scanFunc useFunc;
    PMA_PAGESTATUS pageState;
    PMA_PAGESTATUS pageStateMask;
    NvU64 alignment = pageSize;
    NvU32 framesPerPage;
    NvU64 numFramesToAllocateTotal;

    //
    // A boolean indicating if we should try to evict. We at most try eviction once per call
    // to pmaAllocatePages.
    //
    NvBool tryEvict = NV_TRUE;
    NvBool tryAlloc = NV_TRUE;
    NvU64 evictStartNs;
    NvU64 scanStartNs = 0;
    NvU32 scanIdx = 0;
    NvBool bScanTimed = NV_TRUE;
    NvU64 scanGen = 0;
    NvBool bScanEvict = NV_FALSE;
    NvBool bPredicted = NV_FALSE;
    NvBool bScrubNoRun = NV_FALSE;
    NvBool bNegCache = NV_FALSE;
    NvBool bBestFit = NV_FALSE;
    NvBool bReserveSmall = NV_FALSE;
    NvU64 reserveBytes = 0;
    NvU64 reserveStart = 0;

    if (pPma == NULL || pPages == NULL || allocationCount == 0
        || (pageSize != _PMA_64KB && pageSize != _PMA_128KB && pageSize != _PMA_2MB && pageSize != _PMA_512MB)
        || allocationOptions == NULL)
    {
        if (pPma == NULL)
            NV_PRINTF(LEVEL_ERROR, "NULL PMA object\n");
        if (pPages == NULL)
            NV_PRINTF(LEVEL_ERROR, "NULL page list pointer\n");
        if (allocationCount == 0)
            NV_PRINTF(LEVEL_ERROR, "count == 0\n");
        if (pageSize != _PMA_64KB && pageSize != _PMA_128KB && pageSize != _PMA_2MB && pageSize != _PMA_512MB)
            NV_PRINTF(LEVEL_ERROR, "pageSize=0x%llx (not 64K, 128K, 2M, or 512M)\n", pageSize);
        if (allocationOptions == NULL)
            NV_PRINTF(LEVEL_ERROR, "NULL allocationOptions\n");
        return NV_ERR_INVALID_ARGUMENT;
    }

    flags = allocationOptions->flags;
    evictFlag   = !(flags & PMA_ALLOCATE_DONT_EVICT);
    contigFlag  = !!(flags & PMA_ALLOCATE_CONTIGUOUS);
    pinFlag     = !!(flags & PMA_ALLOCATE_PINNED);
    rangeFlag   = !!(flags & PMA_ALLOCATE_SPECIFY_ADDRESS_RANGE);
    persistFlag = pPma->bForcePersistence || !!(flags & PMA_ALLOCATE_PERSISTENT);
    alignFlag   = !!(flags & PMA_ALLOCATE_FORCE_ALIGNMENT);
    blacklistOffFlag = !!(flags & PMA_ALLOCATE_TURN_BLACKLIST_OFF);
    partialFlag = !!(flags & PMA_ALLOCATE_ALLOW_PARTIAL);
    skipScrubFlag = !!(flags & PMA_ALLOCATE_NO_ZERO);
    reverseFlag = !!(flags & PMA_ALLOCATE_REVERSE_ALLOC);
    localizedFlag = !!(flags & PMA_ALLOCATE_LOCALIZED_UGPU0) || !!(flags & PMA_ALLOCATE_LOCALIZED_UGPU1);
    localizedUgpuNum = !!(flags & PMA_ALLOCATE_LOCALIZED_UGPU0) ? 0 : 1;

    // Fork out new code path for NUMA sub-allocation from OS
    if (pPma->bNuma)
    {
        if (reverseFlag)
        {
            NV_PRINTF(LEVEL_ERROR, "Reverse allocation not supported on NUMA.\n");
            return NV_ERR_INVALID_ARGUMENT;
        }

        return pmaNumaAllocate(pPma, allocationCount, pageSize, allocationOptions, pPages);
    }

    //
    // Large pinned contiguous allocations that leave their placement to PMA
    // can be placed from the top of each region (nv_pma_large_from_top), so
    // that the small ones, placed from the bottom, do not cut up the space
    // they need. Allocations that ask for a direction, an address range, a
    // region, a speed, localized or protected memory, persistence, partial
    // results or the blacklist off keep the normal placement, and so do the
    // unpinned ones of UVM; pma_contig_fail counts them by reason. Only the
    // persistence the allocation asks for counts, not bForcePersistence:
    // PreserveVideoMemoryAllocations sets that for every allocation on any
    // system with suspend notifiers, and where the pages lie does not
    // matter for saving them on suspend. Only the scan within a region
    // turns: the order of the regions stays as pmaSelector() chose it.
    // Whether a run exists does not depend on the direction of the scan,
    // so the negative cache and the check before the scrubber wait stay
    // valid.
    //
    if (contigFlag && os_pma_from_top((NvU64)allocationCount * pageSize))
    {
        NvU32 skip = NV_PMA_FROM_TOP_SKIP_COUNT;

        if (!pinFlag)
            skip = NV_PMA_FROM_TOP_SKIP_UNPINNED;
        else if (flags & PMA_ALLOCATE_PERSISTENT)
            skip = NV_PMA_FROM_TOP_SKIP_PERSIST;
        else if (partialFlag)
            skip = NV_PMA_FROM_TOP_SKIP_PARTIAL;
        else if (reverseFlag || rangeFlag || localizedFlag || blacklistOffFlag ||
                 (flags & (PMA_ALLOCATE_SPECIFY_REGION_ID | PMA_ALLOCATE_SPECIFY_MINIMUM_SPEED |
                           PMA_ALLOCATE_PROTECTED_REGION)))
            skip = NV_PMA_FROM_TOP_SKIP_PLACEMENT;

        if (skip == NV_PMA_FROM_TOP_SKIP_COUNT)
        {
            reverseFlag = NV_TRUE;
            pTrace->from_top = NV_TRUE;
        }
        else
        {
            os_pma_from_top_skip_event(skip);
        }
    }

    //
    // The small allocations, below nv_pma_large_threshold_kb, can be placed
    // in the smallest free runs they fit in (nv_pma_small_best_fit), so that
    // they fill the holes the others left and keep the long runs whole.
    // Allocations that ask for a direction, an address range, a region, a
    // speed, localized or protected memory or the blacklist off keep their
    // placement, and so does the NUMA path above. Best fit looks at the same
    // frames as the first fit: a run, or enough pages, exists for both or
    // for neither, so the negative cache and the check before the scrubber
    // wait stay valid; only the free pages are placed that way, the pass
    // that looks at evictable pages keeps the first fit.
    //
    if (!reverseFlag && os_pma_small_best_fit((NvU64)allocationCount * pageSize))
    {
        if (rangeFlag || localizedFlag || blacklistOffFlag ||
            (flags & (PMA_ALLOCATE_SPECIFY_REGION_ID | PMA_ALLOCATE_SPECIFY_MINIMUM_SPEED |
                      PMA_ALLOCATE_PROTECTED_REGION)))
        {
            os_pma_best_fit_event(NV_PMA_BEST_FIT_SKIP);
        }
        else
        {
            bBestFit = NV_TRUE;
            pTrace->best_fit = NV_TRUE;
        }
    }

    //
    // Three classes with a reserve at the bottom of each region
    // (nv_pma_small_reserve_mb): the small allocations, up to
    // nv_pma_small_max_kb, are placed there first, and all others start
    // above it, the ones below nv_pma_large_threshold_kb from there
    // upwards, the large ones still from the top when placed from there.
    // The small ones that live long, such as single 64 KiB pages, then no
    // longer end up between the large ones. A small allocation that finds
    // the reserve full goes above it like the others. Allocations with a
    // placement of their own keep it, as for best fit, and may use the
    // reserve. Only the start of the scan changes, not how it scans. The
    // reserve is capped to 1/64 of each region (pmaRegmapReserveFrames).
    // It is hard: a held allocation does not try the reserve before it
    // fails, since the few medium ones that would fit once video memory
    // is full would fill it, and the small ones that live long would be
    // scattered again (reserve_held_would_fit counts what that costs).
    // The eviction of a discontiguous allocation still looks at the whole
    // region and may hand out pages in the reserve (see there).
    //
    if (os_pma_small_reserve((NvU64)allocationCount * pageSize, &reserveBytes, &bReserveSmall))
    {
        if (rangeFlag || localizedFlag || blacklistOffFlag ||
            (flags & (PMA_ALLOCATE_SPECIFY_REGION_ID | PMA_ALLOCATE_SPECIFY_MINIMUM_SPEED |
                      PMA_ALLOCATE_PROTECTED_REGION)))
        {
            os_pma_reserve_event(NV_PMA_RESERVE_SKIP);
            reserveBytes = 0;
            bReserveSmall = NV_FALSE;
        }
        else if (!bReserveSmall)
        {
            reserveStart = reserveBytes >> PMA_PAGE_SHIFT;
            pTrace->reserve_held = NV_TRUE;
            pTrace->reserve_frames = reserveStart;
        }
    }

    //
    // Scrub on free is enabled for this allocation request if the feature is enabled and the
    // caller does not want to skip scrubber.
    // Caller may want to skip scrubber when it knows the memory is zero'ed or when we are
    // initializing RM structures needed by the scrubber itself.
    //
    bScrubOnFree = pPma->bScrubOnFree && (!skipScrubFlag);

    //
    // PMA only knows the page is zero'ed if PMA scrubbed it.
    // For example, if something else scrubbed the page, called PMA with ALLOCATE_NO_ZERO,
    // the _RESULT_IS_ZERO flag is not set because PMA did not scrub that page.
    //
    allocationOptions->resultFlags = bScrubOnFree ? PMA_ALLOCATE_RESULT_IS_ZERO : 0;

    if (blacklistOffFlag && !contigFlag)
    {
        NV_PRINTF(LEVEL_ERROR, "Blacklist can only be turned off for contiguous allocations\n");
        return NV_ERR_INVALID_ARGUMENT;
    }

    if (bScrubOnFree && blacklistOffFlag)
    {
        NV_PRINTF(LEVEL_ERROR, "Blacklist cannot be turned off when scrub on free is enabled\n");
        return NV_ERR_INVALID_ARGUMENT;
    }

    if (rangeFlag && (!NV_IS_ALIGNED(allocationOptions->physBegin, pageSize)
          || !NV_IS_ALIGNED((allocationOptions->physEnd + 1), pageSize)))
    {
        NV_PRINTF(LEVEL_WARNING,
                "base [0x%llx] or limit [0x%llx] not aligned to page size 0x%llx\n",
                allocationOptions->physBegin,
                allocationOptions->physEnd + 1,
                pageSize);
        return NV_ERR_INVALID_ARGUMENT;
    }

    //
    // Minimum alignment is requested page size. Alignment granularity is 64K.
    // Alignment must be power of two for PMA math
    //
    if (alignFlag)
    {
        if (!NV_IS_ALIGNED(allocationOptions->alignment, _PMA_64KB) ||
            !portUtilIsPowerOfTwo(allocationOptions->alignment))
        {
            NV_PRINTF(LEVEL_WARNING,
                "alignment [%llx] is not aligned to 64KB or is not power of two.",
                alignment);
            return NV_ERR_INVALID_ARGUMENT;
        }

        alignment = NV_MAX(pageSize, allocationOptions->alignment);
        if (!contigFlag && alignment > pageSize)
        {
            NV_PRINTF(LEVEL_WARNING,
                "alignment [%llx] larger than the pageSize [%llx] not supported for non-contiguous allocs\n",
                alignment, pageSize);
            return NV_ERR_INVALID_ARGUMENT;
        }
    }

    if (localizedFlag)
    {
        if (contigFlag && ((allocationCount * pageSize) > PMA_LOCALIZED_MEMORY_ALLOC_STRIDE))
        {
            // Allocating contiguous localized >PMA_LOCALIZED_MEMORY_ALLOC_STRIDE is not possible
            NV_PRINTF(LEVEL_ERROR, "Localized contig allocation size is too large\n");
            return NV_ERR_INVALID_ARGUMENT;
        }

        if (!!(flags & PMA_ALLOCATE_LOCALIZED_UGPU0) == !!(flags & PMA_ALLOCATE_LOCALIZED_UGPU1))
        {
            NV_PRINTF(LEVEL_ERROR, "Only one ugpu can be specified for localized allocations\n");
            return NV_ERR_INVALID_ARGUMENT;
        }
    }

    framesPerPage  = (NvU32)(pageSize >> PMA_PAGE_SHIFT);
    numFramesToAllocateTotal = framesPerPage * allocationCount;

    pageState = pinFlag ? STATE_PIN : STATE_UNPIN;
    pageState |= persistFlag ? ATTRIB_PERSISTENT : 0;
    pageStateMask = MAP_MASK;

    useFunc = contigFlag ? (pPma->pMapInfo->pmaMapScanContiguous) :
                           (pPma->pMapInfo->pmaMapScanDiscontiguous);

    // No locking required because the states don't change
    status = pmaSelector(pPma, allocationOptions, regionList);
    if (status != NV_OK)
    {
        NV_PRINTF(LEVEL_FATAL, "Region selector failed\n");
        return status;
    }

    //
    // A contiguous request that failed before, with nothing freed since,
    // fails without waiting for the allocation mutex, scanning and waiting
    // for the scrubber again.
    //
    bNegCache = _pmaNegCacheEligible(flags);
    if (bNegCache && _pmaScrubberIdle(pPma))
    {
        NvBool bHit;

        portSyncSpinlockAcquire(pPma->pPmaLock);
        bHit = _pmaNegCacheLookup(pPma, numFramesToAllocateTotal, alignment,
                                  pageSize, flags, reserveStart);
        portSyncSpinlockRelease(pPma->pPmaLock);

        if (bHit)
        {
            pTrace->neg_cache_hit = NV_TRUE;
            os_pma_cheap_event(NV_PMA_CHEAP_NEG_CACHE_HIT);
            return NV_ERR_NO_MEMORY;
        }
    }

    if (bScrubOnFree)
    {
        NvU64 lockStartNs = _pmaTimeNs();

        portSyncMutexAcquire(pPma->pAllocLock);
        portSyncRwLockAcquireRead(pPma->pScrubberValidLock);
        pTrace->lock_wait_ns = _pmaTimeNs() - lockStartNs;
        pTrace->locked = NV_TRUE;
        os_pma_lock_wait_event(pTrace->lock_wait_ns);
        if (portAtomicGetSize(&pPma->scrubberValid) != PMA_SCRUBBER_VALID)
        {
            NV_PRINTF(LEVEL_WARNING, "PMA object is not valid\n");
            portSyncRwLockReleaseRead(pPma->pScrubberValidLock);
            portSyncMutexRelease(pPma->pAllocLock);
            return NV_ERR_INVALID_STATE;
        }
    }

    tryEvict = evictFlag;

pmaAllocatePages_retry:
    //
    // Retry implies that the PMA lock has been released and will be re-acquired
    // after checking the scrubber so any pages allocated so far are not guaranteed
    // to be there any more. Restart from scratch.
    //
#if PMA_DEBUG
    NV_PRINTF(LEVEL_INFO, "Attempt %s allocation of 0x%llx pages of size 0x%llx "
                          "(0x%x frames per page)\n",
                          contigFlag ? "contiguous" : "discontiguous",
                          (NvU64)allocationCount, pageSize, framesPerPage);
#endif

    //
    // Time each pass up to its result, including the scrubbed pages it
    // collects first and the eviction helpers it calls: [0] before the first
    // wait for the scrubber, [1] after it.
    //
    scanIdx = tryAlloc ? 0 : 1;
    scanStartNs = _pmaTimeNs();
    bScanTimed = NV_FALSE;

    //
    // Whether this pass may evict: a failure stands for requests that allow
    // eviction only if its last scan looked at evictable frames too.
    //
    bScanEvict = tryEvict;

    //
    // Whether every region this pass failed in has no run even with the
    // pages being scrubbed counted as free (see the scan loop).
    //
    bScrubNoRun = NV_TRUE;

    // Check if scrubbing is done before allocating each time before we retry
    if (bScrubOnFree)
    {
        if ((status = _pmaCheckScrubbedPages(pPma, 0, NULL, 0)) != NV_OK)
            goto scrub_fatal;
    }

    // Attempting to allocate starts here
    numPagesLeftToAllocate = allocationCount;
    numPagesAllocatedSoFar = 0;
    curPages = pPages;

    portSyncSpinlockAcquire(pPma->pPmaLock);

    NV_ASSERT(pmaStateCheck(pPma));

    scanGen = pPma->freeGeneration;

    prediction = _pmaPredictOutOfMemory(pPma, allocationCount, pageSize, allocationOptions);
    if (!tryEvict && (prediction == NV_ERR_NO_MEMORY))
    {
        NV_PRINTF(LEVEL_INFO, "Returning OOM from prediction path.\n");
        status = NV_ERR_NO_MEMORY;
        bPredicted = NV_TRUE;
        goto normal_exit;
    }

    for (regionIdx = 0; regionIdx < pPma->regSize; regionIdx++)
    {
        MEMORY_PROTECTION prot;

        if (regionList[regionIdx] == -1)
        {
            status = NV_ERR_NO_MEMORY;
            goto normal_exit;
        }
        NV_ASSERT(regionList[regionIdx] < PMA_REGION_SIZE);

        regId = (NvU32)regionList[regionIdx];
        pMap  = pPma->pRegions[regId];

        addrBase = pPma->pRegDescriptors[regId]->base;
        addrLimit = pPma->pRegDescriptors[regId]->limit;
        prot = pPma->pRegDescriptors[regId]->bProtected ? MEMORY_PROTECTION_PROTECTED :
                                                          MEMORY_PROTECTION_UNPROTECTED;

        //
        // If the start address of the range is less than the region's base
        // address, start from the base itself.
        //
        rangeStart = rangeFlag ? ((allocationOptions->physBegin >= addrBase) ?
                                  (allocationOptions->physBegin - addrBase) : 0) : 0;
        rangeEnd   = rangeFlag ? ((allocationOptions->physEnd >= addrBase) ?
                                  (allocationOptions->physEnd - addrBase) : 0) : 0;

        if (rangeStart > rangeEnd)
        {
            status = NV_ERR_INVALID_ARGUMENT;
            goto normal_exit;
        }

        //
        // Before continuing with allocation, lets check if we need to turn-off
        // blacklisting. During retry, we don't have to free the blacklisted pages again
        //
        if (blacklistOffFlag && !blacklistOffPerRegion[regId])
        {
            if (allocationOptions->physBegin > addrLimit)
            {
                blacklistOffAddrStart[regId] = 0;
                blacklistOffRangeSize[regId] = 0;
            }
            else
            {
                // if the range falls within the region then free blacklisted pages in the entire region
                blacklistOffAddrStart[regId] = addrBase;
                blacklistOffRangeSize[regId] = (addrLimit - addrBase + 1);
                _pmaFreeBlacklistPages(pPma, regId, blacklistOffAddrStart[regId], blacklistOffRangeSize[regId]);
                blacklistOffPerRegion[regId] = NV_TRUE;
            }
        }

        NV_ASSERT(numPagesLeftToAllocate + numPagesAllocatedSoFar == allocationCount);
        NV_ASSERT(numPagesLeftToAllocate > 0);

        numPagesAllocatedThisTime = 0;
        pmaRegmapSetScanBestFit(pMap, bBestFit);
        pmaRegmapSetScanStart(pMap, reserveStart);
        status = (*useFunc)(pMap, addrBase, rangeStart, rangeEnd, numPagesLeftToAllocate,
            curPages, pageSize, alignment, localizedFlag, localizedUgpuNum, &numPagesAllocatedThisTime, !tryEvict, reverseFlag);
        if (bBestFit)
        {
            pTrace->best_fit_used = (status == NV_OK) && pmaRegmapScanUsedBestFit(pMap);
            pmaRegmapSetScanBestFit(pMap, NV_FALSE);
        }
        if (reserveBytes != 0)
        {
            NvU64 reserveFrames = pmaRegmapReserveFrames(pMap, reserveBytes >> PMA_PAGE_SHIFT);

            // A small allocation with pages above the reserve found it full
            if (bReserveSmall && (status == NV_OK))
            {
                NvU64 p;

                for (p = 0; p < numPagesAllocatedThisTime; p++)
                {
                    NvU64 frame = (curPages[contigFlag ? 0 : p] - addrBase) >> PMA_PAGE_SHIFT;
                    NvU64 last  = frame + (contigFlag ? numFramesToAllocateTotal : framesPerPage) - 1;

                    if (last >= reserveFrames)
                    {
                        pTrace->reserve_overflow = NV_TRUE;
                        break;
                    }
                    if (contigFlag)
                        break;
                }
            }
            //
            // A sample: after the scan, before the pages of this allocation
            // are marked, in the region scanned last, with every map plane
            // (attributes such as scrubbing included) counted as used.
            //
            pTrace->reserve_used_bytes =
                pmaRegmapCountUsedFrames(pMap, 0, reserveFrames) << PMA_PAGE_SHIFT;
            pTrace->reserve_counted = NV_TRUE;
        }

        NV_ASSERT(numPagesAllocatedThisTime <= numPagesLeftToAllocate);

        if (contigFlag)
        {
            // Contiguous allocations are all or nothing
            NV_ASSERT(numPagesAllocatedThisTime == 0 ||
                      numPagesAllocatedThisTime == numPagesLeftToAllocate);
        }

        //
        // A contiguous allocation that failed here waits for the scrubber
        // next. That only helps if the pages being scrubbed complete a run,
        // so scan the region again with them counted as free, still under
        // the PMA lock and with the same range, alignment and eviction as
        // the scan above. Any result other than no memory, or a region not
        // checked, keeps the wait, and so does a free after the PMA lock is
        // released (the free generation changed): the pages it hands to the
        // scrubber are not in the check. A discontiguous allocation takes
        // any page the wait frees, so it is not checked.
        //
        if ((status == NV_ERR_NO_MEMORY) && bScrubNoRun)
        {
            if (contigFlag && !partialFlag && bScrubOnFree && tryAlloc &&
                !_pmaScrubberIdle(pPma))
            {
                NvU64 precheckStartNs = _pmaTimeNs();
                NvU64 precheckBase = 0;
                NvU64 precheckPages = 0;
                NV_STATUS precheck;

                pmaRegmapSetScanIgnoreMask(pMap, ATTRIB_SCRUBBING);
                precheck = (*useFunc)(pMap, addrBase, rangeStart, rangeEnd,
                                      numPagesLeftToAllocate, &precheckBase,
                                      pageSize, alignment, localizedFlag,
                                      localizedUgpuNum, &precheckPages,
                                      !tryEvict, reverseFlag);
                pmaRegmapSetScanIgnoreMask(pMap, 0);
                pTrace->precheck_ns += _pmaTimeNs() - precheckStartNs;

                if (precheck != NV_ERR_NO_MEMORY)
                    bScrubNoRun = NV_FALSE;
            }
            else
            {
                bScrubNoRun = NV_FALSE;
            }
        }

        pmaRegmapSetScanStart(pMap, 0);

        //
        // Adjust the counts and the pointer within the array of pages for the
        // discontiguous case where only some pages might have been successfully
        // allocated.
        //
        numPagesAllocatedSoFar += numPagesAllocatedThisTime;
        curPages += numPagesAllocatedThisTime;
        numPagesLeftToAllocate -= numPagesAllocatedThisTime;

        if (status == NV_ERR_IN_USE && !tryEvict)
        {
            //
            // If memory is evictable, but eviction is not allowed by the
            // caller, just return the no memory error.
            //
            NV_PRINTF(LEVEL_WARNING, "Memory evictable, but eviction not allowed, returning\n");
            status = NV_ERR_NO_MEMORY;
        }

        if (status == NV_OK)
        {
            NV_ASSERT(numPagesLeftToAllocate == 0);
            NV_ASSERT(numPagesAllocatedSoFar == allocationCount);
            break;
        }
        else if (status == NV_ERR_NO_MEMORY)
        {
            //
            // Print an "out of memory" mssg only after we've scanned through
            // all the regions. Printing an OOM message on per region basis may
            // confuse someone debugging that we've actually run out of memory.
            //
            if ((regionIdx < (pPma->regSize - 1)) && (regionList[regionIdx + 1] == -1))
            {
                NV_PRINTF(LEVEL_ERROR, "Status no_memory\n");
            }
            if (contigFlag)
            {
                // Contiguous allocations are all or nothing.
                NV_ASSERT(numPagesAllocatedThisTime == 0);
            }
        }
        else if (tryEvict)
        {
            NV_PRINTF(LEVEL_INFO, "Status evictable, region before eviction:\n");
            pmaRegionPrint(pPma, pPma->pRegDescriptors[regId], pMap);

            NV_ASSERT(numPagesLeftToAllocate > 0);

            if (contigFlag)
            {
                NV_ASSERT(numPagesLeftToAllocate == allocationCount);
                NV_ASSERT(numPagesAllocatedThisTime == 0);
                NV_ASSERT(numPagesAllocatedSoFar == 0);

                NvU64 evictStart  = *curPages;
                NvU64 evictEnd    = *curPages + (numFramesToAllocateTotal << PMA_PAGE_SHIFT) - 1;

                NV_PRINTF(LEVEL_INFO, "Attempt %s eviction of 0x%llx pages of size 0x%llx, "
                                      "(0x%x frames per page) in the frame range 0x%llx..0x%llx\n",
                                      contigFlag ? "contiguous" : "discontiguous",
                                      numPagesLeftToAllocate,
                                      pageSize,
                                      framesPerPage,
                                      (evictStart - addrBase) >> PMA_PAGE_SHIFT,
                                      (evictEnd - addrBase) >> PMA_PAGE_SHIFT);

                evictStartNs = _pmaTimeNs();
                status = _pmaEvictContiguous(pPma, pMap, evictStart, evictEnd, prot);
                os_pma_evict_event(_pmaTimeNs() - evictStartNs,
                                   status == NV_OK);
                pTrace->helper_calls++;
                pTrace->helper_status = status;
            }
            else
            {
                // Default to allowing the whole region to be evicted
                NvU64 evictPhysBegin = addrBase;
                NvU64 evictPhysEnd = addrLimit;

                if (rangeFlag)
                {
                    //
                    // And if a specific physical range was requested, intersect
                    // it with the region.
                    //
                    evictPhysBegin = NV_MAX(allocationOptions->physBegin, evictPhysBegin);
                    evictPhysEnd   = NV_MIN(allocationOptions->physEnd, evictPhysEnd);

                    // Regions that would cause the intersection to be empty are skipped.
                    NV_ASSERT(evictPhysBegin <= evictPhysEnd);
                }

                NV_PRINTF(LEVEL_INFO, "Attempt %s eviction of 0x%llx pages of size 0x%llx, "
                                      "(0x%x frames per page), in the frame range 0x%llx..0x%llx\n",
                                      contigFlag ? "contiguous" : "discontiguous",
                                      numPagesLeftToAllocate,
                                      pageSize,
                                      framesPerPage,
                                      (evictPhysBegin - addrBase) >> PMA_PAGE_SHIFT,
                                      (evictPhysEnd - addrBase) >> PMA_PAGE_SHIFT);

                evictStartNs = _pmaTimeNs();
                status = _pmaEvictPages(pPma, pMap, curPages, numPagesLeftToAllocate,
                                        pPages, numPagesAllocatedSoFar, pageSize,
                                        evictPhysBegin, evictPhysEnd, prot);
                os_pma_evict_event(_pmaTimeNs() - evictStartNs,
                                   status == NV_OK);
                pTrace->helper_calls++;
                pTrace->helper_status = status;

                //
                // The eviction may hand out pages of the whole region, the
                // reserve included: UVM picks the chunks to evict itself, and
                // keeping it out of the reserve could fail allocations that
                // succeed today. Count an allocation held above the reserve
                // that got pages in it that way.
                //
                if ((status == NV_OK) && (reserveStart != 0))
                {
                    NvU64 reserveFrames = pmaRegmapReserveFrames(pMap, reserveStart);
                    NvU64 p;

                    for (p = 0; p < numPagesLeftToAllocate; p++)
                    {
                        if (((curPages[p] - addrBase) >> PMA_PAGE_SHIFT) < reserveFrames)
                        {
                            pTrace->reserve_evict_intrusion = NV_TRUE;
                            break;
                        }
                    }
                }
            }

            if (status == NV_OK)
            {
                numPagesAllocatedSoFar = allocationCount;
            }
            else
            {
                NV_PRINTF(LEVEL_INFO, "Eviction/scrubbing failed, region after:\n");
                pmaRegionPrint(pPma, pPma->pRegDescriptors[regId], pMap);
            }

            if (status == NV_ERR_INSUFFICIENT_RESOURCES)
            {
                NV_PRINTF(LEVEL_ERROR, "ERROR: scrubber OOM\n");

                // Scrubber is out of memory
                goto scrub_fatal;
            }
        }
    }

    _pmaScanTimed(pTrace, scanIdx, scanStartNs, &bScanTimed);

    //
    // if scrubbing is active in the background, release lock and spin until it
    // completes, then re-try.
    //
    if ((status == NV_ERR_NO_MEMORY) &&
        (portAtomicGetSize(&pPma->initScrubbing) == PMA_SCRUB_IN_PROGRESS))
    {
        // Release the spinlock before attempting a semaphore acquire.
        portSyncSpinlockRelease(pPma->pPmaLock);

        // Wait until scrubbing is complete.
        while (portAtomicGetSize(&pPma->initScrubbing) != PMA_SCRUB_DONE)
        {
            // Deschedule without PMA lock
            pmaOsSchedule();
        }
        NV_PRINTF(LEVEL_INFO, "Retrying after eviction/scrub\n");
        goto pmaAllocatePages_retry;
    }

    if ((status == NV_ERR_NO_MEMORY) && partialFlag && (numPagesAllocatedSoFar > 0))
    {
        //
        // If scrub on free is enabled, continue to scrubWaitForAll if we haven't already,
        // otherwise succeed the partial allocation.
        // If scrub on free is not enabled, there is no waiting to try, so succeed the
        // partial allocation immediately.
        //
        if (!bScrubOnFree  || !tryAlloc)
        {
            NV_PRINTF(LEVEL_INFO, "Succeed partial allocation\n");
            status = NV_OK;
        }
    }

    if (status == NV_ERR_NO_MEMORY && bScrubOnFree)
    {
        PSCRUB_NODE pPmaScrubList = NULL;
        NvU64       count;
        portSyncSpinlockRelease(pPma->pPmaLock);

        NV_PRINTF(LEVEL_INFO, "Waiting for scrubber\n");

        if (tryAlloc)
        {
            NvU64 freeBytes;

            pmaGetFreeMemory(pPma, &freeBytes);
            pTrace->free_frames_before_scrub = freeBytes >> PMA_PAGE_SHIFT;
        }

        NvU32       scrubIdx = tryAlloc ? 0 : 1;
        NvU64       scrubStartNs;
        NvU32       skipEvent = NV_PMA_CHEAP_EVENT_COUNT;

        //
        // The first wait is for the pages that frees handed to the scrubber.
        // When the pass called no eviction helper, which could have freed
        // pages itself, the wait cannot help if the free memory, which
        // counts the pages being scrubbed, is short of the request, or if
        // the scrubber holds no work. The scrubber list is read without its
        // mutex, as a hint: work submitted after the read comes from frees
        // after this allocation's scan, as if they had come after its
        // failure. A partial allocation still takes what the wait frees, so
        // only the idle check applies to it. Neither does the prediction for
        // pages smaller than 2 MiB with a forced 2 MiB alignment: it counts
        // whole free 2 MiB blocks against the number of small pages, and can
        // fail a request the scan would place. The prediction is made
        // again here, without the PMA lock: pages freed since the scan go to
        // the scrubber and count as free memory, and the wait would collect
        // them.
        //
        if (tryAlloc && (pTrace->helper_calls == 0))
        {
            if (!partialFlag &&
                (_pmaPredictOutOfMemory(pPma, allocationCount, pageSize,
                                        allocationOptions) == NV_ERR_NO_MEMORY) &&
                !(alignFlag && (alignment == _PMA_2MB) && (pageSize != _PMA_2MB)))
                skipEvent = NV_PMA_CHEAP_SCRUB1_SKIPPED_SHORT;
            else if (_pmaScrubberIdle(pPma))
                skipEvent = NV_PMA_CHEAP_SCRUB1_SKIPPED_IDLE;
            else if (contigFlag && !partialFlag && bScrubNoRun &&
                     (*(volatile NvU64 *)&pPma->freeGeneration == scanGen))
                skipEvent = NV_PMA_CHEAP_SCRUB1_SKIPPED_NORUN;
        }

        scrubStartNs = _pmaTimeNs();
        if (tryAlloc && (skipEvent != NV_PMA_CHEAP_EVENT_COUNT))
        {
            os_pma_cheap_event(skipEvent);
            status = NV_ERR_NO_MEMORY;
            count = 0;
        }
        else if (tryAlloc)
        {
            pTrace->scrub_calls++;
            status = scrubCheckAndWaitForSize(pPma->pScrubObj, numPagesLeftToAllocate,
                                              pageSize, &pPmaScrubList, &count);
        }
        else
        {
            //
            // The retry after the first wait has failed and there is no
            // further one: waiting for the scrubber again cannot change the
            // result, it only holds the allocation mutex longer while the
            // other allocations queue behind it. The next allocation collects
            // the scrubbed pages, before its scan.
            //
            os_pma_cheap_event(NV_PMA_CHEAP_SCRUB2_SKIPPED);
            status = NV_ERR_NO_MEMORY;
            count = 0;
        }
        pTrace->scrub_ns[scrubIdx] += _pmaTimeNs() - scrubStartNs;

        if (status == NV_OK)
        {
            pTrace->scrub_items[scrubIdx] += count;
            if (count > 0)
            {
                _pmaClearScrubBit(pPma, pPmaScrubList, count);
            }

            //
            // Free the actual list, although allocated by objscrub
            // there is no need for failure case handling to free the list,  because the call
            // returns error for 1)memory allocation failure or 2)nothing remaining to scrub.
            //
            portMemFree(pPmaScrubList);
        }

        //
        // Set tryEvict to NV_FALSE because we know UVM already failed eviction and any
        // available memory that comes after we tried eviction will not be counted towards
        // this allocation.
        //
        if (tryAlloc)
        {
            NvU64 freeBytes;

            pmaGetFreeMemory(pPma, &freeBytes);
            pTrace->free_frames_after_scrub = freeBytes >> PMA_PAGE_SHIFT;
            pTrace->scrub_waited = NV_TRUE;
            pTrace->scrub_retired = tryEvict;

            tryAlloc = NV_FALSE;
            tryEvict = NV_FALSE;

            //
            // The retry scans for free frames only, a subset of what the
            // first pass looked for. Without a frame that may have become
            // available since, a contiguous one fails the same way. Not a
            // discontiguous one: with ALLOW_PARTIAL, the retry is the pass
            // that returns the pages found. Nor while a free has frames
            // marked as being scrubbed that the scrubber does not hold yet
            // (see _pmaScrubberIdle()): they may come free before the retry
            // scans, as they may in the original driver.
            //
            if (contigFlag && (pTrace->helper_calls == 0) &&
                (*(volatile NvU64 *)&pPma->freeGeneration == scanGen) &&
                _pmaScrubSubmitsNone(pPma))
            {
                os_pma_cheap_event(NV_PMA_CHEAP_SCAN2_SKIPPED);
                pTrace->scrub_retired = NV_FALSE;
            }
            else
            {
                NV_PRINTF(LEVEL_INFO, "Retrying after waiting for scrubber\n");
                goto pmaAllocatePages_retry;
            }
        }

        if (blacklistOffFlag)
        {
            for (regionIdx = 0; regionIdx < pPma->regSize; regionIdx++)
            {
                if (blacklistOffPerRegion[regionIdx] == NV_FALSE)
                    continue;
                _pmaReallocBlacklistPages(pPma, regionIdx, blacklistOffAddrStart[regionIdx], blacklistOffRangeSize[regionIdx]);
            }
        }
        if (bNegCache && (pTrace->helper_calls == 0))
        {
            portSyncSpinlockAcquire(pPma->pPmaLock);
            _pmaNegCacheStore(pPma, scanGen, numFramesToAllocateTotal, alignment,
                              pageSize, bScanEvict ? flags :
                              (flags | PMA_ALLOCATE_DONT_EVICT), reserveStart);
            portSyncSpinlockRelease(pPma->pPmaLock);
        }
        if (bScrubOnFree)
        {
            portSyncRwLockReleaseRead(pPma->pScrubberValidLock);
            portSyncMutexRelease(pPma->pAllocLock);
        }
        NV_PRINTF(LEVEL_INFO, "Returning OOM after waiting for scrubber\n");
        return NV_ERR_NO_MEMORY;
    }

    if (status == NV_OK)
    {
        NvU64 i;

        //
        // Here we need to double check if the scrubber was valid because the contiguous eviction
        // which called pmaFreePages could have had a fatal failure that resulted in some
        // pages being unscrubbed.
        //
        if (bScrubOnFree && (portAtomicGetSize(&pPma->scrubberValid) != PMA_SCRUBBER_VALID))
        {
            portSyncSpinlockRelease(pPma->pPmaLock);
            NV_PRINTF(LEVEL_FATAL, "Failing allocation because the scrubber is not valid.\n");
            status = NV_ERR_INSUFFICIENT_RESOURCES;
            goto scrub_fatal;
        }

        // Commit
        allocationOptions->numPagesAllocated = (NvLength)numPagesAllocatedSoFar;

        if (contigFlag)
        {
            NvU64 frameBase;
            const NvU64 numFramesAllocated = framesPerPage * numPagesAllocatedSoFar;

            regId = findRegionID(pPma, pPages[0]);
            pMap  = pPma->pRegions[regId];
            addrBase = pPma->pRegDescriptors[regId]->base;
            addrLimit = pPma->pRegDescriptors[regId]->limit;
            frameBase = PMA_ADDR2FRAME(pPages[0], addrBase);

#if PMA_DEBUG
            NV_PRINTF(LEVEL_INFO, "Successfully allocated frames 0x%llx through 0x%llx\n",
                                  frameBase,
                                  frameBase + numFramesAllocated - 1);
#endif

            if (localizedFlag)
            {
                //
                // Set localization state for the frame and surrounding region.
                // 
                // Note: There is no need to account for the number of frames allocated here, since a single contiguous
                //       localized allocation cannot span multiple regions. The scan loop will have already verified
                //       that the region is either localized (in which case this will have no effect) or free of other
                //       allocations and may be localized here.
                //
                    
#if PMA_DEBUG
                NV_PRINTF(LEVEL_INFO, "Marking region containing frame 0x%llx as localized\n", frameBase);
#endif
                pPma->pMapInfo->pmaMapChangeLocalizationState(pMap, frameBase, LOCALIZATION_STATE_IS_LOCALIZED, LOCALIZATION_STATE_IS_LOCALIZED);
            }

            pPma->pMapInfo->pmaMapChangeBlockStateAttrib(pMap, frameBase, numFramesAllocated,
                                                         pageState, pageStateMask);

            pPma->pStatsUpdateCb(pPma->pStatsUpdateCtx, pPma->pmaStats.numFreeFrames);

            if (blacklistOffFlag && blacklistOffPerRegion[regId])
            {
                NvU64 allocatedRegionEnd = PMA_FRAME2ADDR(frameBase + numFramesAllocated - 1, addrBase) + PMA_GRANULARITY - 1;
                NvU64 blacklistOffAddrEnd = blacklistOffAddrStart[regId] + blacklistOffRangeSize[regId] - 1;
                blacklistOffPerRegion[regId] = NV_FALSE;
                _pmaReallocBlacklistPages(pPma, regId, blacklistOffAddrStart[regId],  (pPages[0] - blacklistOffAddrStart[regId] + 1));
                if (allocatedRegionEnd < blacklistOffAddrEnd)
                    _pmaReallocBlacklistPages(pPma, regId, allocatedRegionEnd, (blacklistOffAddrEnd - allocatedRegionEnd));
            }
        }
        else
        {
            NvU64 frameBase = 0;
#if PMA_DEBUG
            NvU64 frameRangeStart   = 0;
            NvU64 nextExpectedFrame = 0;
            NvU32 frameRangeRegId   = 0;

            (void)frameRangeStart;   //Silence the compiler
            (void)nextExpectedFrame;
            (void)frameRangeRegId;

            NV_PRINTF(LEVEL_INFO, "Successfully allocated frames:\n");
#endif

            for (i = 0; i < numPagesAllocatedSoFar; i++)
            {
                regId = findRegionID(pPma, pPages[i]);
                pMap  = pPma->pRegions[regId];
                addrBase = pPma->pRegDescriptors[regId]->base;
                addrLimit = pPma->pRegDescriptors[regId]->limit;
                frameBase =  PMA_ADDR2FRAME(pPages[i], addrBase);

#if PMA_DEBUG
                // Print out contiguous frames in the same NV_PRINTF
                if (i == 0)
                {
                    frameRangeStart = frameBase;
                    frameRangeRegId = regId;
                }
                else if ((frameRangeRegId != regId) || (nextExpectedFrame != frameBase))
                {
                    // Break in frame range detected
                    NV_PRINTF(LEVEL_INFO, "0x%llx through 0x%llx region %d \n",
                                          reverseFlag ? nextExpectedFrame + framesPerPage : frameRangeStart,
                                          reverseFlag ? frameRangeStart + framesPerPage - 1 : nextExpectedFrame - 1,
                                          frameRangeRegId);

                    frameRangeStart = frameBase;
                    frameRangeRegId = regId;
                }
                nextExpectedFrame = reverseFlag ? frameBase - framesPerPage : frameBase + framesPerPage;
#endif

                if (localizedFlag)
                {
                    //
                    // Set localization state for the frame and surrounding region.
                    //
                    
#if PMA_DEBUG
                    NV_PRINTF(LEVEL_INFO, "Marking region containing frame 0x%llx as localized\n", frameBase);
#endif

                    pPma->pMapInfo->pmaMapChangeLocalizationState(pMap, frameBase, LOCALIZATION_STATE_IS_LOCALIZED, LOCALIZATION_STATE_IS_LOCALIZED);
                }

                pPma->pMapInfo->pmaMapChangePageStateAttrib(pMap, frameBase,
                                                            pageSize, pageState, pageStateMask);

            }

            pPma->pStatsUpdateCb(pPma->pStatsUpdateCtx, pPma->pmaStats.numFreeFrames);

#if PMA_DEBUG
                // Break in frame range detected
                NV_PRINTF(LEVEL_INFO, "0x%llx through 0x%llx region %d \n",
                                      reverseFlag ? nextExpectedFrame + framesPerPage : frameRangeStart,
                                      reverseFlag ? frameRangeStart + framesPerPage - 1 : nextExpectedFrame - 1,
                                      frameRangeRegId);
#endif
        }
    }

normal_exit:
    _pmaScanTimed(pTrace, scanIdx, scanStartNs, &bScanTimed);

    //
    // A failure of the prediction is not entered: it is not exact for every
    // alignment (pages smaller than 2 MiB with a forced 2 MiB alignment), so
    // it does not stand for other alignments as a scan does.
    //
    if ((status == NV_ERR_NO_MEMORY) && bNegCache && !bPredicted &&
        (pTrace->helper_calls == 0))
    {
        _pmaNegCacheStore(pPma, scanGen, numFramesToAllocateTotal, alignment,
                          pageSize, bScanEvict ? flags :
                          (flags | PMA_ALLOCATE_DONT_EVICT), reserveStart);
    }

    if (blacklistOffFlag)
    {
        for (regionIdx = 0; regionIdx < pPma->regSize; regionIdx++)
        {
            if (blacklistOffPerRegion[regionIdx] == NV_FALSE)
                continue;
            _pmaReallocBlacklistPages(pPma, regionIdx, blacklistOffAddrStart[regionIdx], blacklistOffRangeSize[regionIdx]);
        }
    }

    portSyncSpinlockRelease(pPma->pPmaLock);
    if (bScrubOnFree)
    {
        portSyncRwLockReleaseRead(pPma->pScrubberValidLock);
        portSyncMutexRelease(pPma->pAllocLock);
    }
    return status;

scrub_fatal:
    if (blacklistOffFlag)
    {
        for (regionIdx = 0; regionIdx < pPma->regSize; regionIdx++)
        {
            if (blacklistOffPerRegion[regionIdx] == NV_FALSE)
                continue;
            _pmaReallocBlacklistPages(pPma, regionIdx, blacklistOffAddrStart[regionIdx], blacklistOffRangeSize[regionIdx]);
        }
    }
    // Note we do not have the PMA lock.
    portAtomicSetSize(&pPma->scrubberValid, PMA_SCRUBBER_INVALID);
    portSyncRwLockReleaseRead(pPma->pScrubberValidLock);
    portSyncMutexRelease(pPma->pAllocLock);
    return status;

}

/*
 * The largest free run and the free memory of a failed contiguous
 * allocation, over the regions its scan could use: those of its protection
 * (PMA_ALLOCATE_PROTECTED_REGION), as pmaSelectRegionOrder() picks them.
 * For one that was held above the reserve, only the frames above it count:
 * the free frames in the reserve were not open to it, so counting them
 * would make a full and scattered rest look like a large enough run
 * (frag_fail, largest_fits, last_largest_free, last_free_bytes). Its
 * largest free run in the whole region, reserve included, goes to
 * pLargestFreeAll, in the same pass.
 */
static void
_pmaGetFreeForRequest
(
    PMA   *pPma,
    NvU32  flags,
    NvU64  reserveFrames,
    NvU64 *pLargestFree,
    NvU64 *pFreeBytes,
    NvU64 *pLargestFreeAll
)
{
    NvU64 largestFrames, freeFrames, largestAllFrames;
    NvU32 i;

    *pLargestFree = 0;
    *pFreeBytes = 0;
    *pLargestFreeAll = 0;

    portSyncSpinlockAcquire(pPma->pPmaLock);
    for (i = 0; i < pPma->regSize; i++)
    {
        void *pMap = pPma->pRegions[i];

        if (!!(flags & PMA_ALLOCATE_PROTECTED_REGION) ^
            pPma->pRegDescriptors[i]->bProtected)
            continue;

        pmaRegmapGetFreeFrom(pMap, pmaRegmapReserveFrames(pMap, reserveFrames),
                             &largestFrames, &freeFrames,
                             (reserveFrames != 0) ? &largestAllFrames : NULL);
        if (reserveFrames == 0)
            largestAllFrames = largestFrames;
        *pLargestFree = NV_MAX(*pLargestFree, largestFrames << PMA_PAGE_SHIFT);
        *pLargestFreeAll = NV_MAX(*pLargestFreeAll, largestAllFrames << PMA_PAGE_SHIFT);
        *pFreeBytes += freeFrames << PMA_PAGE_SHIFT;
    }
    portSyncSpinlockRelease(pPma->pPmaLock);
}

/*
 * Count the allocations that fail for lack of memory. For a contiguous one,
 * record the request, the largest free run and the free memory, so that
 * fragmentation can be told from placement. pmaGetLargestFree() and
 * pmaGetFreeMemory() take the PMA lock, which _pmaAllocatePages() has
 * released on every return. For a failed contiguous one, also record
 * whether it called an eviction helper and with what result, and the free
 * frames around its first wait for the scrubber, after which it retries
 * with eviction turned off.
 */
NV_STATUS
pmaAllocatePages
(
    PMA                    *pPma,
    NvLength                allocationCount,
    NvU64                   pageSize,
    PMA_ALLOCATION_OPTIONS *allocationOptions,
    NvU64                  *pPages
)
{
    static volatile NvU32 contigFailLogged;
    NV_STATUS status;
    NvU64 bytes, largestFree, largestFreeAll, freeBytes;
    NvU32 flags;
    NvBool bEvictCb;
    NvU64 startNs, failNs, diagStartNs;
    nv_pma_alloc_trace_t trace = { 0 };

    if (pPma != NULL)
        trace.in_flight = portAtomicIncrementU32(&pPma->allocInFlight) - 1;

    startNs = _pmaTimeNs();
    status = _pmaAllocatePages(pPma, allocationCount, pageSize,
                               allocationOptions, pPages, &trace);

    if (pPma != NULL)
        portAtomicDecrementU32(&pPma->allocInFlight);

    if ((status != NV_OK) && (status != NV_ERR_NO_MEMORY))
        return status;

    failNs = _pmaTimeNs() - startNs;
    os_pma_alloc_latency(&trace, failNs, status == NV_OK);
    if (trace.from_top)
        os_pma_from_top_event(status != NV_OK);
    if (trace.best_fit)
        os_pma_best_fit_event(trace.best_fit_used ? NV_PMA_BEST_FIT_PLACED :
                                                    NV_PMA_BEST_FIT_FALLBACK);
    if (trace.reserve_counted)
        os_pma_reserve_usage(trace.reserve_used_bytes);
    if (trace.reserve_held)
    {
        os_pma_reserve_event((status == NV_OK) ? NV_PMA_RESERVE_HELD : NV_PMA_RESERVE_HELD_FAIL);
        if (trace.reserve_evict_intrusion && (status == NV_OK))
            os_pma_reserve_event(NV_PMA_RESERVE_EVICT_INTRUSION);
    }
    else if (trace.reserve_counted && (status == NV_OK))
    {
        os_pma_reserve_event(trace.reserve_overflow ? NV_PMA_RESERVE_OVERFLOW : NV_PMA_RESERVE_SMALL);
    }

    if (status == NV_OK)
        return status;

    os_pma_nomem_event(failNs);

    bytes = (NvU64)allocationCount * pageSize;
    os_vram_pressure_event(NV_VRAM_PRESSURE_PMA_ALLOC_FAIL, bytes);

    flags = allocationOptions->flags;
    if (!(flags & PMA_ALLOCATE_CONTIGUOUS))
        return status;

    os_vram_pressure_event(NV_VRAM_PRESSURE_PMA_CONTIG_FAIL, bytes);

    //
    // A hit of the negative cache repeats a failure already recorded, with
    // the same free memory; it is counted as cheap_neg_cache_hit only, and
    // spares the PMA lock for the largest free run.
    //
    if (trace.neg_cache_hit)
        return status;

    diagStartNs = _pmaTimeNs();
    _pmaGetFreeForRequest(pPma, flags,
                          trace.reserve_held ? trace.reserve_frames : 0,
                          &largestFree, &freeBytes, &largestFreeAll);
    trace.diag_ns = _pmaTimeNs() - diagStartNs;

    //
    // The cost of holding it above the reserve: it found no run above the
    // reserve, but one in the whole region, so it would have been placed
    // without the reserve (the alignment is not checked, as for
    // largest_fits).
    //
    if (trace.reserve_held && (largestFree < bytes) && (largestFreeAll >= bytes))
        trace.reserve_would_fit_bytes = bytes;
    bEvictCb = (pPma->evictPagesCb != NULL);

    os_pma_contig_fail_event(bytes, pageSize, flags, largestFree, freeBytes,
                             bEvictCb, failNs);
    os_pma_contig_fail_trace(&trace);

    if (portAtomicIncrementU32(&contigFailLogged) <= 5)
    {
        NV_PRINTF(LEVEL_ERROR,
                  "contiguous PMA allocation failed: 0x%llx bytes, page size 0x%llx, flags 0x%x, largest free 0x%llx, free 0x%llx, evict cb %u, %llu us, helper calls %u status 0x%x, scrub wait %u free frames %llu->%llu, retried without eviction %u\n",
                  bytes, pageSize, flags, largestFree, freeBytes, bEvictCb,
                  failNs / 1000, trace.helper_calls, trace.helper_status,
                  trace.scrub_waited, trace.free_frames_before_scrub,
                  trace.free_frames_after_scrub, trace.scrub_retired);
    }

    return status;
}

NV_STATUS
pmaPinPages
(
    PMA      *pPma,
    NvU64    *pPages,
    NvLength  pageCount,
    NvU64     pageSize
)
{
    NV_STATUS status = NV_OK;
    NvU32          framesPerPage, regId, i, j;
    NvU64          frameNum, addrBase;
    PMA_PAGESTATUS state;
    framesPerPage  = (NvU32)(pageSize >> PMA_PAGE_SHIFT);

    if (pPma == NULL || pageCount == 0 || pPages == NULL
        || (pageSize != _PMA_64KB && pageSize != _PMA_128KB && pageSize != _PMA_2MB && pageSize != _PMA_512MB))
    {
        return NV_ERR_INVALID_ARGUMENT;
    }

    portSyncSpinlockAcquire(pPma->pPmaLock);

    PMA_LOCALIZATION_STATUS localizationState;

    {
        regId = findRegionID(pPma, pPages[0]);
        addrBase = pPma->pRegDescriptors[regId]->base;
        frameNum = PMA_ADDR2FRAME(pPages[0], addrBase);
        localizationState = pPma->pMapInfo->pmaMapReadLocalizationStatus(pPma->pRegions[regId], frameNum);
        if (localizationState & LOCALIZATION_STATE_IS_LOCALIZED)
        {
            NV_PRINTF(LEVEL_ERROR, "Localized allocations cannot change pin state\n");
            status = NV_ERR_INVALID_ARGUMENT;
            goto done;
        }
    }

    for(i = 0; i < pageCount; i++)
    {
        regId = findRegionID(pPma, pPages[i]);
        addrBase = pPma->pRegDescriptors[regId]->base;
        frameNum = PMA_ADDR2FRAME(pPages[i], addrBase);

        for (j = 0; j < framesPerPage; j++)
        {
            state = pPma->pMapInfo->pmaMapRead(pPma->pRegions[regId], (frameNum + j), NV_TRUE);

            //
            // Check for incorrect usage of the API where the caller requests to
            // pin pages that are not allocated unpinned.
            //
            if ((state & STATE_MASK) != STATE_UNPIN)
                status = NV_ERR_INVALID_STATE;

            //
            // Check for pages being evicted. Notably this is expected if the
            // call races with eviction.
            //
            if (state & ATTRIB_EVICTING)
                status = NV_ERR_IN_USE;

            if (status != NV_OK)
            {
                //
                // Don't print the error for the eviction case as that's
                // expected to happen.
                //
                if (status != NV_ERR_IN_USE)
                {
                    NV_PRINTF(LEVEL_ERROR,
                        "Pin failed at page %d frame %d in region %d state %d\n",
                        i, j, regId, state);
                }
                _pmaRollback(pPma, pPages, i, j, pageSize, STATE_UNPIN);
                goto done;
            }
            else
            {
                pPma->pMapInfo->pmaMapChangeStateAttrib(pPma->pRegions[regId], (frameNum + j), STATE_PIN, STATE_MASK);
            }
        }
    }

done:
    portSyncSpinlockRelease(pPma->pPmaLock);

    return status;
}

void
pmaFreePages
(
    PMA   *pPma,
    NvU64 *pPages,
    NvU64  pageCount,
    NvU64  size,
    NvU32  flag
)
{
    // TODO Support free of multiple regions in one call??
    NvU64 i, j, frameNum, framesPerPage, addrBase;
    NvU32 regId;
    void *pMap = NULL;
    NvU32 scrubFlags = 0;
    NvBool bScrubValid = NV_TRUE;
    NvBool bNeedScrub = pPma->bScrubOnFree && !(flag & PMA_FREE_SKIP_SCRUB);

    NV_ASSERT(pPma != NULL);
    NV_ASSERT(pageCount != 0);
    NV_ASSERT(pPages != NULL);

    if (pageCount != 1)
    {
        NV_ASSERT((size == _PMA_64KB)  ||
                  (size == _PMA_128KB) ||
                  (size == _PMA_2MB)   ||
                  (size == _PMA_512MB));
    }

    // Fork out new code path for NUMA sub-allocation from OS
    if (pPma->bNuma)
    {
        portSyncSpinlockAcquire(pPma->pPmaLock);
        pmaNumaFreeInternal(pPma, pPages, pageCount, size, flag);
        portSyncSpinlockRelease(pPma->pPmaLock);

        return;
    }

    // Check if any scrubbing is done before we actually free
    if (bNeedScrub)
    {
        portSyncRwLockAcquireRead(pPma->pScrubberValidLock);
        if (portAtomicGetSize(&pPma->scrubberValid) == PMA_SCRUBBER_VALID)
        {
            if (_pmaCheckScrubbedPages(pPma, 0, NULL, 0) != NV_OK)
            {
                portAtomicSetSize(&pPma->scrubberValid, PMA_SCRUBBER_INVALID);
                portSyncRwLockReleaseRead(pPma->pScrubberValidLock);
                bScrubValid = NV_FALSE;
                NV_PRINTF(LEVEL_WARNING, "Scrubber object is not valid\n");
            }
        }
        else
        {
            // We allow free with invalid scrubber object
            portSyncRwLockReleaseRead(pPma->pScrubberValidLock);
            bScrubValid = NV_FALSE;
            NV_PRINTF(LEVEL_WARNING, "Scrubber object is not valid\n");
        }
    }
    // Only hold Reader lock here if (bScrubValid && bNeedScrub)

    portSyncSpinlockAcquire(pPma->pPmaLock);

    framesPerPage = size >> PMA_PAGE_SHIFT;

    for (i = 0; i < pageCount; i++)
    {
        regId    = findRegionID(pPma, pPages[i]);
        pMap     = pPma->pRegions[regId];
        addrBase = pPma->pRegDescriptors[regId]->base;
        frameNum = PMA_ADDR2FRAME(pPages[i], addrBase);

        _pmaReallocBlacklistPages(pPma, regId, pPages[i], pageCount * size);

        for (j = 0; j < framesPerPage; j++)
        {
            PMA_PAGESTATUS newStatus = (bScrubValid && bNeedScrub) ? ATTRIB_SCRUBBING : STATE_FREE;
            PMA_PAGESTATUS exceptedMask = ATTRIB_EVICTING | ATTRIB_BLACKLIST;

            //
            // Reset everything except for the (ATTRIB_EVICTING and ATTRIB_BLACKLIST) state to support memory being freed
            // after being picked for eviction.
            //
            pPma->pMapInfo->pmaMapChangeStateAttrib(pMap, (frameNum + j), newStatus, ~(exceptedMask));
        }
    }

    //
    // Must scan the entire reserved region surrounding each freed page to see whether we can clear
    // ATTRIB_LOCALIZED / ATTRIB_NONLOCALIZED and adjust free counts.
    // 
    //  - Simplify pmaMapRead loop to read only ATTRIB_(NON)LOCALIZED; read state for multiple pages at once.
    //  - Skip any further pages in same region after pmaMapChangeBlockStateAttrib without further pmaMapRead.
    //
    for (i = 0; i < pageCount; i++)
    {
        PMA_LOCALIZATION_INFO localizationInfo;

        regId = findRegionID(pPma, pPages[i]);
        pMap = pPma->pRegions[regId];
        addrBase = pPma->pRegDescriptors[regId]->base;
        frameNum = PMA_ADDR2FRAME(pPages[i], addrBase);

        localizationInfo = pPma->pMapInfo->pmaMapReadLocalizationInfo(pMap, frameNum);
    
        if ((localizationInfo.status & LOCALIZATION_STATE_IS_LOCALIZED) == 0)
        {
            //
            // May have already cleared this region,
            // but keep going to find any more flagged regions
            // in the allocation being freed.
            //
            continue;
        }

        scrubFlags |= SCRUBBER_SUBMIT_FLAGS_LOCALIZED_SCRUB;

#if PMA_DEBUG
        NV_PRINTF(LEVEL_INFO, "Reclaiming localized region containing frame 0x%llx\n", frameNum);
#endif
        //
        // If we're not going to scrub, reclaim now. Otherwise we reclaim after
        // scrub in _pmaClearScrubBit
        //
        if ( (!(bScrubValid && bNeedScrub)) && (localizationInfo.allocatedFrameCount == 0))
        {
            pPma->pMapInfo->pmaMapChangeLocalizationState(pMap, frameNum, 0, LOCALIZATION_STATE_IS_LOCALIZED);
        }
    }

    pPma->pStatsUpdateCb(pPma->pStatsUpdateCtx, pPma->pmaStats.numFreeFrames);

    //
    // The frames are taken until the scrubber is done with them, but it does
    // not hold them before the submission below; see _pmaScrubberIdle().
    //
    if (bScrubValid && bNeedScrub)
        portAtomicIncrementU32(&pPma->scrubSubmitsPending);

    portSyncSpinlockRelease(pPma->pPmaLock);

    // Maybe we need to scrub the page on free
    if (bScrubValid && bNeedScrub)
    {
        PSCRUB_NODE pPmaScrubList = NULL;
        NvU64 count;

        if (scrubSubmitPages(pPma->pScrubObj, size, pPages, pageCount,
                             &pPmaScrubList, &count, scrubFlags) == NV_OK)
        {
            if (count > 0)
            {
                _pmaClearScrubBit(pPma, pPmaScrubList, count);
            }
        }
        else
        {
            portAtomicSetSize(&pPma->scrubberValid, PMA_SCRUBBER_INVALID);
        }

        // Free the actual list, although allocated by objscrub
        portMemFree(pPmaScrubList);

        portAtomicDecrementU32(&pPma->scrubSubmitsPending);
        portSyncRwLockReleaseRead(pPma->pScrubberValidLock);
    }
}


void
pmaClearScrubRange
(
    PMA *pPma,
    NvU64 rangeBase,
    NvU64 rangeLimit
)
{
    NvU32 regionIdx;
    NvU64 physBase, physLimit;

    for (regionIdx = 0; regionIdx < pPma->regSize; regionIdx++)
    {
        physBase = pPma->pRegDescriptors[regionIdx]->base;
        physLimit = pPma->pRegDescriptors[regionIdx]->limit;

        if ((physBase >= rangeBase) && (physLimit <= rangeLimit))
        {
            pmaSetBlockStateAttrib(pPma, physBase, physLimit - physBase + 1, 0, ATTRIB_SCRUBBING);
        }
    }

    pPma->pStatsUpdateCb(pPma->pStatsUpdateCtx, pPma->pmaStats.numFreeFrames);
}


NV_STATUS
pmaScrubComplete
(
    PMA *pPma
)
{
    NvU32 regionIdx;
    NvU64 physBase, physLimit;


    if (pPma == NULL)
    {
        return NV_ERR_INVALID_ARGUMENT;
    }

    if (portAtomicGetSize(&pPma->initScrubbing) != PMA_SCRUB_IN_PROGRESS)
    {
        return NV_ERR_GENERIC;
    }

    // Clear the scrubbing bit for all regions
    for (regionIdx = 0; regionIdx < pPma->regSize; regionIdx++)
    {
        physBase = pPma->pRegDescriptors[regionIdx]->base;
        physLimit = pPma->pRegDescriptors[regionIdx]->limit;

        pmaSetBlockStateAttrib(pPma, physBase, physLimit - physBase + 1, 0, ATTRIB_SCRUBBING);
    }

    pPma->pStatsUpdateCb(pPma->pStatsUpdateCtx, pPma->pmaStats.numFreeFrames);

    NV_PRINTF(LEVEL_INFO, "Inside\n");
    for (regionIdx = 0; regionIdx < pPma->regSize; regionIdx++)
    {
        pmaRegionPrint(pPma, pPma->pRegDescriptors[regionIdx], pPma->pRegions[regionIdx]);
    }

    portAtomicSetSize(&pPma->initScrubbing, PMA_SCRUB_DONE);


    return NV_OK;
}

void
pmaRegisterUpdateStatsCb
(
    PMA *pPma,
    pmaUpdateStatsCb_t pUpdateCb,
    void *pCtxPtr
)
{
    // Only supported right after init, so we don't bother taking locks.
    pPma->pStatsUpdateCb = pUpdateCb;
    pPma->pStatsUpdateCtx = pCtxPtr;

    if (pUpdateCb != NULL)
    {
        pUpdateCb(pCtxPtr, pPma->pmaStats.numFreeFrames);
    }
}

NV_STATUS
pmaRegisterEvictionCb
(
    PMA              *pPma,
    pmaEvictPagesCb_t pEvictPagesCb,
    pmaEvictRangeCb_t pEvictRangeCb,
    void             *ctxPtr
)
{
    NV_STATUS status = NV_OK;

    if (pPma == NULL || pEvictPagesCb == NULL || pEvictRangeCb == NULL)
        return NV_ERR_INVALID_ARGUMENT;

    //
    // Lock the eviction callback mutex to guarantee that all the previously
    // registered callbacks have been flushed before registering new ones.
    //
    portSyncMutexAcquire(pPma->pEvictionCallbacksLock);

    //
    // Take the spin lock to make setting the callbacks atomic with allocations
    // using the callbacks.
    //
    portSyncSpinlockAcquire(pPma->pPmaLock);

    //
    // Both callbacks are always set together to a non-NULL value so just check
    // one of them to make sure they are unset.
    //
    if (pPma->evictPagesCb == NULL)
    {
        pPma->evictPagesCb = pEvictPagesCb;
        pPma->evictRangeCb = pEvictRangeCb;
        pPma->evictCtxPtr  = ctxPtr;
        // Frames may be evictable now: failures cached without it are stale.
        pPma->freeGeneration++;
    }
    else
    {
        status = NV_ERR_INVALID_STATE;
    }

    portSyncSpinlockRelease(pPma->pPmaLock);

    portSyncMutexRelease(pPma->pEvictionCallbacksLock);

    return status;
}


void
pmaUnregisterEvictionCb
(
    PMA *pPma
)
{
    NvBool evictionPending;

    if (pPma == NULL)
        return;

    //
    // Lock the eviction callbacks mutex to prevent new callbacks from being
    // registered while the old ones are being unregistered and flushed.
    //
    portSyncMutexAcquire(pPma->pEvictionCallbacksLock);

    //
    // Take the spin lock to make removing the callbacks atomic with allocations
    // using the callbacks.
    //
    portSyncSpinlockAcquire(pPma->pPmaLock);

    // TODO: Assert that no unpinned allocations are left.

    pPma->evictPagesCb = NULL;
    pPma->evictRangeCb = NULL;
    pPma->evictCtxPtr  = NULL;

    evictionPending = pmaIsEvictionPending(pPma);

    portSyncSpinlockRelease(pPma->pPmaLock);

    //
    // Even though no unpinned allocations should be present, there still could
    // be pending eviction callbacks that picked some unpinned pages for
    // eviction before they were freed. Wait for all of them to finish.
    //
    while (evictionPending)
    {
        // TODO: Consider adding a better wait mechanism.
        pmaOsSchedule();

        portSyncSpinlockAcquire(pPma->pPmaLock);

        evictionPending = pmaIsEvictionPending(pPma);

        portSyncSpinlockRelease(pPma->pPmaLock);
    }

    portSyncMutexRelease(pPma->pEvictionCallbacksLock);
}

NV_STATUS
pmaExportBitplanes
(
    PMA   *pPma,
    NvU32  regionIdx,
    NvU64  firstFrame,
    NvU64  numFrames,
    NvU64 *pBuf,
    NvU64  planeWords
)
{
    PMA_REGMAP *pRegmap;
    NV_STATUS status = NV_ERR_INVALID_ARGUMENT;

    if ((firstFrame % 64) != 0 || numFrames == 0 ||
        ((numFrames + 63) / 64) > planeWords)
        return NV_ERR_INVALID_ARGUMENT;

    portSyncSpinlockAcquire(pPma->pPmaLock);
    if (regionIdx < pPma->regSize && pPma->pRegions[regionIdx] != NULL)
    {
        pRegmap = (PMA_REGMAP *)pPma->pRegions[regionIdx];
        if (firstFrame < pRegmap->totalFrames &&
            numFrames <= pRegmap->totalFrames - firstFrame)
        {
            pmaRegmapCopyPlanes(pRegmap, firstFrame, numFrames, pBuf, planeWords);
            status = NV_OK;
        }
    }
    portSyncSpinlockRelease(pPma->pPmaLock);

    return status;
}

void
pmaExportLayout
(
    PMA   *pPma,
    NvU32  maxRegions,
    NvU32 *pCount,
    NvU64 *pBase,
    NvU64 *pFrames,
    NvU64 *pTotalFrames,
    NvU64 *pFreeFrames,
    NvU64 *pTotal2mPages,
    NvU64 *pFree2mPages
)
{
    NvU32 i, n = 0;
    NvU64 total = 0;

    portSyncSpinlockAcquire(pPma->pPmaLock);
    for (i = 0; i < pPma->regSize; i++)
    {
        PMA_REGMAP *pRegmap = (PMA_REGMAP *)pPma->pRegions[i];

        if (pRegmap == NULL || pPma->pRegDescriptors[i] == NULL)
            continue;

        total += pRegmap->totalFrames;
        if (n < maxRegions)
        {
            pBase[n] = pPma->pRegDescriptors[i]->base;
            pFrames[n] = pRegmap->totalFrames;
            n++;
        }
    }
    *pCount = n;
    *pTotalFrames = total;
    *pFreeFrames = pPma->pmaStats.numFreeFrames;
    *pTotal2mPages = pPma->pmaStats.num2mbPages;
    *pFree2mPages = pPma->pmaStats.numFree2mbPages;
    portSyncSpinlockRelease(pPma->pPmaLock);
}

void
pmaGetFreeMemory
(
    PMA             *pPma,
    NvU64           *pBytesFree
)
{
#if !defined(SRT_BUILD)
    NvU64 val;

    portSyncSpinlockAcquire(pPma->pPmaLock);
    NvBool nodeOnlined = pPma->nodeOnlined;
    portSyncSpinlockRelease(pPma->pPmaLock);

    if (nodeOnlined)
    {
        osGetNumaMemoryUsage(pPma->numaNodeId, pBytesFree, &val);
        return;
    }
    //
    // what to return when bNUMA == NV_TRUE and nodeOnlined==NV_FALSE?
    // TODO : BUG 4199482.
    //
#endif

    portSyncSpinlockAcquire(pPma->pPmaLock);

    *pBytesFree = pPma->pmaStats.numFreeFrames << PMA_PAGE_SHIFT;

    portSyncSpinlockRelease(pPma->pPmaLock);
}

void
pmaGetUgpuFreeMemory
(
    PMA             *pPma,
    NvU32            ugpuId,
    NvU64           *pBytesFree
)
{
    if (ugpuId >= PMA_MAX_LOCALIZED_REGION_COUNT)
    {
        *pBytesFree = 0;
        return;
    }

#if !defined(SRT_BUILD)
    portSyncSpinlockAcquire(pPma->pPmaLock);
    NvBool nodeOnlined = pPma->nodeOnlined;
    portSyncSpinlockRelease(pPma->pPmaLock);

    //
    // TODO : BUG 4732271.
    //
    NV_ASSERT_OR_RETURN_VOID(!nodeOnlined);
#endif

    portSyncSpinlockAcquire(pPma->pPmaLock);

    *pBytesFree = pPma->pmaStats.numFreeFramesLocalizable[ugpuId] << PMA_PAGE_SHIFT;

    portSyncSpinlockRelease(pPma->pPmaLock);
}

void
pmaGetTotalMemory
(
    PMA             *pPma,
    NvU64           *pBytesTotal
)
{
    void *pMap;
    NvU64 totalBytesInRegion;
    NvU32 i;

    *pBytesTotal = 0;

#if !defined(SRT_BUILD)
    NvU64 val;

    portSyncSpinlockAcquire(pPma->pPmaLock);
    NvBool nodeOnlined = pPma->nodeOnlined;
    portSyncSpinlockRelease(pPma->pPmaLock);

    if (nodeOnlined)
    {
        osGetNumaMemoryUsage(pPma->numaNodeId, &val, pBytesTotal);
        return;
    }
    //
    // what to return when bNUMA == NV_TRUE and nodeOnlined==NV_FALSE?
    // TODO : BUG 4199482.
    //
#endif

    for (i = 0; i < pPma->regSize; i++)
    {
        pMap = pPma->pRegions[i];
        pPma->pMapInfo->pmaMapGetSize(pMap, &totalBytesInRegion);

        *pBytesTotal += totalBytesInRegion;
    }
}

void
pmaGetUgpuTotalMemory
(
    PMA             *pPma,
    NvU32            ugpuId,
    NvU64           *pBytesTotal
)
{
    void *pMap;
    NvU64 totalBytesInRegion;

    *pBytesTotal = 0;

    if (ugpuId >= PMA_MAX_LOCALIZED_REGION_COUNT)
    {
        return;
    }

#if !defined(SRT_BUILD)
    portSyncSpinlockAcquire(pPma->pPmaLock);
    NvBool nodeOnlined = pPma->nodeOnlined;
    portSyncSpinlockRelease(pPma->pPmaLock);

    //
    // TODO : BUG 4732271.
    //
    NV_ASSERT_OR_RETURN_VOID(!nodeOnlined);
#endif

    for (NvU32 i = 0; i < pPma->regSize; i++)
    {
        pMap = pPma->pRegions[i];
        pPma->pMapInfo->pmaMapGetLocalizableSize(pMap, ugpuId, &totalBytesInRegion);

        *pBytesTotal += totalBytesInRegion;
    }
}

void
pmaGetClientAddrSpaceSize
(
    PMA             *pPma,
    NvU64           *pSize
)
{
    NvU64 highestAddr = 0;

    // Iterate the regions that were given to PMA
    for (NvU32 i = 0; i < pPma->regSize; i++)
    {
        highestAddr = NV_MAX(highestAddr, pPma->pRegDescriptors[i]->limit);
    }

    // should end in 0xFFFF as a limit
    NV_ASSERT((highestAddr & RM_PAGE_MASK) != 0);

    *pSize = highestAddr + 1;
}

NV_STATUS
pmaGetRegionInfo
(
    PMA                     *pPma,
    NvU32                   *pRegSize,
    PMA_REGION_DESCRIPTOR  **ppRegionDesc
)
{
    if (pPma == NULL || pRegSize == NULL || ppRegionDesc == NULL)
        return NV_ERR_INVALID_ARGUMENT;

    *pRegSize = pPma->regSize;
    *ppRegionDesc = pPma->pRegDescriptors[0];
    return NV_OK;
}

PMA_STATS *
pmaGetStats
(
    PMA *pPma
)
{
    if (pPma == NULL)
        return NULL;

    return &pPma->pmaStats;
}

void
pmaGetLargestFree
(
    PMA             *pPma,
    NvU64           *pLargestFree,
    NvU64           *pRegionBase,
    NvU64           *pLargestOffset
)
{
    void *pMap;
    NvU64 largestFreeInRegion;
    NvU32 i;

    *pLargestFree = 0;
    *pRegionBase = 0;

    portSyncSpinlockAcquire(pPma->pPmaLock);

    for (i = 0; i < pPma->regSize; i++)
    {
        pMap = pPma->pRegions[i];
        pPma->pMapInfo->pmaMapGetLargestFree(pMap, &largestFreeInRegion, pLargestOffset);

        if (*pLargestFree < largestFreeInRegion)
        {
            *pLargestFree = largestFreeInRegion;
            *pRegionBase = pPma->pRegDescriptors[i]->base;
        }
    }

    portSyncSpinlockRelease(pPma->pPmaLock);

    NV_PRINTF(LEVEL_INFO, "PMA Handle = 0x%p, Largest Free Bytes = 0x%llx, base = 0x%llx, largestOffset = 0x%llx\n",
        (void *) pPma,*pLargestFree, *pRegionBase, *pLargestOffset);
}

/*!
 * @brief Returns a list of PMA allocated blocks which has ATTRIB_PERSISTENT
 *        attribute set. It will be used by FBSR module to save/restore
 *        clients PMA allocations during system suspend/resume.
 *
 * @param[in]     pPma              PMA pointer
 * @param[in/out] ppPersistList     Pointer to list of persistent segments
 *
 * @return
 *      NV_OK                   Success
 *      NV_ERR_NO_MEMORY        Failure to allocate list
 */
NV_STATUS
pmaBuildPersistentList
(
    PMA             *pPma,
    PRANGELISTTYPE  *ppPersistList
)
{
    return pmaBuildList(pPma, ppPersistList, ATTRIB_PERSISTENT);
}

/*!
 * @brief Returns a list of all PMA allocated blocks. For all the PMA
 *        allocated blocks, either STATE_PIN or STATE_UNPIN attribute will
 *        be set. It will be used by FBSR module to save/restore clients
 *        PMA allocations for Unix GC-OFF based power management.
 *
 * @param[in]     pPma      PMA pointer
 * @param[in/out] ppList    Pointer to list of all the PMA allocated blocks.
 *
 * @return
 *      NV_OK                   Success
 *      NV_ERR_NO_MEMORY        Failure to allocate list
 */
NV_STATUS
pmaBuildAllocatedBlocksList
(
    PMA             *pPma,
    PRANGELISTTYPE  *ppList
)
{
    return pmaBuildList(pPma, ppList, STATE_PIN | STATE_UNPIN);
}

/*!
 * @brief Frees previously generated list by function pmaBuildPersistentList().
 *
 * @param[in]       pPma            PMA pointer
 * @param[in/out]   ppPersistList   Pointer to list of persistent segments
 *
 * @return
 *      void
 */
void
pmaFreePersistentList
(
    PMA             *pPma,
    PRANGELISTTYPE  *ppPersistList
)
{
    pmaFreeList(pPma, ppPersistList);
}

/*!
 * @brief Frees previously generated list by function
 *        pmaBuildAllocatedBlocksList().
 *
 * @param[in]     pPma      PMA pointer
 * @param[in/out] ppList    Pointer to list of all the PMA allocated blocks.
 *
 * @return
 *      void
 */
void
pmaFreeAllocatedBlocksList
(
    PMA             *pPma,
    PRANGELISTTYPE  *ppList
)
{
    pmaFreeList(pPma, ppList);
}

/*!
 * @brief Returns client managed blacklisted pages in the PMA region
 *
 * @param[in]  pPma             PMA pointer
 * @param[in]  pChunks          pointer to blacklist addresses in the PMA region
 * @param[in]  pPageSize        pointer to Size of each blacklist page addresses
 * @param[in]  pValidEntries    pointer to valid client managed blacklist pages
 *
 * @return
 *     void
 */
void
pmaGetClientBlacklistedPages
(
    PMA   *pPma,
    NvU64 *pChunks,
    NvU64 *pPageSize,
    NvU32 *pNumChunks
)
{
    NvU32  region = 0;
    NvU32  validEntries = 0;
    NvU32  chunk  = 0;

    NvU32 blacklistCount = 0;
    NvBool bClientManagedBlacklist = NV_FALSE;
    PMA_BLACKLIST_CHUNK *pBlacklistChunks, *pBlacklistChunk;

    NV_ASSERT_OR_RETURN_VOID((pPma != NULL) && (pChunks != NULL) && (pPageSize != NULL) && (pNumChunks != NULL));

    for (region = 0; region < pPma->regSize; region++)
    {
        pmaQueryBlacklistInfo(pPma, &blacklistCount,
                              &bClientManagedBlacklist, &pBlacklistChunks);
        if (blacklistCount && bClientManagedBlacklist)
        {
            for (chunk = 0; chunk < blacklistCount; chunk++)
            {
                pBlacklistChunk = &pBlacklistChunks[chunk];
                if (!pBlacklistChunk->bIsValid)
                {
                    pChunks[validEntries++] = pBlacklistChunk->physOffset;
                }
            }
        }
    }

    if (validEntries == 0)
        pChunks = NULL;

    *pPageSize  = _PMA_64KB;
    *pNumChunks = validEntries;
}

/*!
 * @brief Returns the total blacklist size in bytes for
 *        both statically and dynamically blacklisted pages.
 *        pDynamicBlacklistSize and pStaticBlacklistSize are only copied-out if non-NULL.
 *
 * @param[in]  pPma                     PMA pointer
 * @param[in]  pDynamicBlacklistSize    pointer to dynamic blacklist size (bytes)
 * @param[in]  pStaticBlacklistSize     pointer to static blacklist size  (bytes)
 *
 * @return
 *     void
 */
void
pmaGetBlacklistSize
(
    PMA   *pPma,
    NvU32 *pDynamicBlacklistSize,
    NvU32 *pStaticBlacklistSize
)
{
    NvU32 dynamicBlacklistCount = 0;
    NvU32 staticBlacklistCount = 0;
    NvU32 blacklistCount = 0;
    NvU32 region, size;

    PMA_BLACKLIST_CHUNK *pBlacklistChunks, *pChunk;

    for (region = 0; region < pPma->regSize; region++)
    {
        pmaQueryBlacklistInfo(pPma, &blacklistCount,
                              NULL, &pBlacklistChunks);
        for (size = 0; size < blacklistCount; size++)
        {
            pChunk = &pBlacklistChunks[size];

            if (pChunk->bIsDynamic)
                dynamicBlacklistCount++;
            else
                staticBlacklistCount++;
        }
    }

    if (pDynamicBlacklistSize != NULL)
        *pDynamicBlacklistSize = dynamicBlacklistCount << PMA_PAGE_SHIFT;

    if (pStaticBlacklistSize != NULL)
        *pStaticBlacklistSize = staticBlacklistCount << PMA_PAGE_SHIFT;
}

void
pmaClearScrubbedPages
(
    PMA *pPma,
    PSCRUB_NODE pPmaScrubList,
    NvU64 count
)
{
    _pmaClearScrubBit(pPma, pPmaScrubList, count);
}

NV_STATUS
pmaAddToBlacklistTracking
(
    PMA   *pPma,
    NvU64  physAddr
)
{
    PMA_BLACKLIST_ADDRESS blacklistPages = {0};
    NV_STATUS status = NV_OK;
    if (pmaIsBlacklistingAddrUnique(pPma, physAddr))
    {
        blacklistPages.physOffset  = physAddr;
        blacklistPages.bIsDynamic  = NV_TRUE;
        status = pmaRegisterBlacklistInfo(pPma, 0, &blacklistPages, 1);
    }
    return status;
}

void
pmaGetTotalProtectedMemory
(
    PMA   *pPma,
    NvU64 *pBytesTotal
)
{
    void *pMap;
    NvU64 totalBytesInRegion;
    NvU32 i;

    *pBytesTotal = 0;

    for (i = 0; i < pPma->regSize; i++)
    {
        if (pPma->pRegDescriptors[i]->bProtected)
        {
            pMap = pPma->pRegions[i];
            pPma->pMapInfo->pmaMapGetSize(pMap, &totalBytesInRegion);
            *pBytesTotal += totalBytesInRegion;
        }
    }
}

void
pmaGetTotalUnprotectedMemory
(
    PMA   *pPma,
    NvU64 *pBytesTotal
)
{
    NvU64 totalBytesInProtectedRegion = 0;
    NvU64 totalBytesOverall = 0;

    *pBytesTotal = 0;

    pmaGetTotalMemory(pPma, &totalBytesOverall);
    pmaGetTotalProtectedMemory(pPma, &totalBytesInProtectedRegion);

    NV_ASSERT_OR_RETURN_VOID(totalBytesOverall >= totalBytesInProtectedRegion);

    *pBytesTotal = totalBytesOverall - totalBytesInProtectedRegion;
}

void
pmaGetFreeProtectedMemory
(
    PMA   *pPma,
    NvU64 *pBytesFree
)
{
    portSyncSpinlockAcquire(pPma->pPmaLock);

    *pBytesFree = (pPma->pmaStats.numFreeFramesProtected) << PMA_PAGE_SHIFT;

    portSyncSpinlockRelease(pPma->pPmaLock);
}

void
pmaGetFreeUnprotectedMemory
(
    PMA   *pPma,
    NvU64 *pBytesFree
)
{
    portSyncSpinlockAcquire(pPma->pPmaLock);

    *pBytesFree = (pPma->pmaStats.numFreeFrames -
                   pPma->pmaStats.numFreeFramesProtected) << PMA_PAGE_SHIFT;

    portSyncSpinlockRelease(pPma->pPmaLock);
}
