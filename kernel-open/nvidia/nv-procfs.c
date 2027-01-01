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

#define  __NO_VERSION__

#include "os-interface.h"
#include "nv-linux.h"

#if defined(CONFIG_PROC_FS)

#include "nv-procfs.h"
#include "nv_compiler.h"
#include "nv-reg.h"
#include "conftest/patches.h"

#define NV_DEFINE_SINGLE_NVRM_PROCFS_FILE(name) \
    NV_DEFINE_SINGLE_PROCFS_FILE_READ_ONLY(name, nv_system_pm_lock)

static const char *__README_warning = \
    "The NVIDIA graphics driver tries to detect potential problems\n"
    "with the host system and warns about them using the system's\n"
    "logging mechanisms. Important warning message are also logged\n"
    "to dedicated text files in this directory.\n";

static const char *__README_patches = \
    "The NVIDIA graphics driver's kernel interface files can be\n"
    "patched to improve compatibility with new Linux kernels or to\n"
    "fix bugs in these files. When applied, each official patch\n"
    "provides a short text file with a short description of itself\n"
    "in this directory.\n";

static struct proc_dir_entry *proc_nvidia;
static struct proc_dir_entry *proc_nvidia_warnings;
static struct proc_dir_entry *proc_nvidia_patches;
static struct proc_dir_entry *proc_nvidia_gpus;

extern NvU32 NVreg_EnableNUMA;
extern char *NVreg_RegistryDwords;
extern char *NVreg_RegistryDwordsPerDevice;
extern char *NVreg_RegistryBinaryFilePerDevice;
extern char *NVreg_RmMsg;
extern char *NVreg_GpuBlacklist;
extern char *NVreg_TemporaryFilePath;
extern char *NVreg_ExcludedGpus;

static char nv_registry_keys[NV_MAX_REGISTRY_KEYS_LENGTH];
static struct semaphore nv_registry_keys_lock;

static atomic_t nv_procfs_binary_registry_deprecation_warned = ATOMIC_INIT(0);

#if defined(CONFIG_PM)
nv_pm_action_depth_t nv_procfs_pm_action_depth = NV_PM_ACTION_DEPTH_DEFAULT;
#endif

static int nv_procfs_read_registry(struct seq_file *s, void *v);

#define NV_NUMA_STATUS_MSG_LEN      (32)
#define NV_PROC_WRITE_BUFFER_SIZE   (512 * PAGE_SIZE)

typedef struct
{
    nvidia_stack_t *sp;
    struct semaphore sp_lock;

    nv_state_t *nv;

    void *data;
    off_t off;
} nv_procfs_private_t;

/*
 * Status messages directly corresponding to states in nv_numa_states_t.
 */
static const char *nv_numa_status_messages[] =
{
    "disabled",
    "offline",
    "online_in_progress",
    "online",
    "online_failed",
    "offline_in_progress",
    "offline_failed",
};

static int
nv_procfs_read_gpu_info(
    struct seq_file *s,
    void *v
)
{
    nv_state_t *nv = s->private;
    nv_linux_state_t *nvl = NV_GET_NVL_FROM_NV_STATE(nv);
    struct pci_dev *pci_dev = nvl->pci_dev;
    char *type;
    const char *name;
    char *uuid;
    nvidia_stack_t *sp = NULL;

    if (nv_kmem_cache_alloc_stack(&sp) != 0)
    {
        return 0;
    }

    name = rm_get_device_name(pci_dev->device,
                              pci_dev->subsystem_vendor,
                              pci_dev->subsystem_device);

    seq_printf(s, "Model: \t\t %s\n", name);
    seq_printf(s, "IRQ:   \t\t %d\n", nv->interrupt_line);

    if (nv->nv_uuid_cache.valid)
    {
        uuid = rm_get_gpu_uuid(sp, nv);

        if (uuid != NULL)
        {
            seq_printf(s, "GPU UUID: \t %s\n", uuid);
            os_free_mem(uuid);
            uuid = NULL;
        }
    }
    else
    {
        nv_printf(NV_DBG_ERRORS, "GPU UUID cache not valid!\n");
    }

    seq_printf(s, "Video BIOS: \t %s\n", nv->cached_gpu_info.vbios_version);

    if (nv_find_pci_capability(pci_dev, PCI_CAP_ID_EXP))
        type = "PCIe";
    else
        type = "PCI";
    seq_printf(s, "Bus Type: \t %s\n", type);

    seq_printf(s, "DMA Size: \t %d bits\n",
     nv_count_bits(pci_dev->dma_mask));
    seq_printf(s, "DMA Mask: \t 0x%llx\n", pci_dev->dma_mask);
    seq_printf(s, "Bus Location: \t %04x:%02x:%02x.%x\n",
                   nv->pci_info.domain, nv->pci_info.bus,
                   nv->pci_info.slot, PCI_FUNC(pci_dev->devfn));
    seq_printf(s, "Device Minor: \t %u\n", nvl->minor_num);

    if (nv->cached_gpu_info.firmware_version[0] == '\0')
    {
        seq_printf(s, "GPU Firmware: \t N/A\n");
    }
    else
    {
        seq_printf(s, "GPU Firmware: \t %s\n", nv->cached_gpu_info.firmware_version);
    }

#if defined(DEBUG)
    do
    {
        int j;
        for (j = 0; j < NV_GPU_NUM_BARS; j++)
        {
            seq_printf(s, "BAR%u: \t\t 0x%llx (%lluMB)\n",
                       j, nv->bars[j].cpu_address, (nv->bars[j].size >> 20));
        }
    } while (0);
#endif

    seq_printf(s, "GPU Excluded:\t %s\n",
               ((nv->flags & NV_FLAG_EXCLUDE) != 0) ? "Yes" : "No");


    nv_kmem_cache_free_stack(sp);

    return 0;
}

NV_DEFINE_SINGLE_NVRM_PROCFS_FILE(gpu_info);

static int
nv_procfs_read_power(
    struct seq_file *s,
    void *v
)
{
    nv_state_t *nv = s->private;
    nvidia_stack_t *sp = NULL;
    nv_power_info_t power_info;

    if (nv_kmem_cache_alloc_stack(&sp) != 0)
    {
        return 0;
    }

    rm_get_power_info(sp, nv, &power_info);
    seq_printf(s, "Runtime D3 status:          %s\n", power_info.dynamic_power_status);
    seq_printf(s, "Tegra iGPU Rail-Gating:     %s\n",
                    nv->is_tegra_pci_igpu_rg_enabled ? "Enabled" : "Disabled");
    seq_printf(s, "Video Memory:               %s\n\n", power_info.vidmem_power_status);

    seq_printf(s, "GPU Hardware Support:\n");
    seq_printf(s, " Video Memory Self Refresh: %s\n", power_info.gc6_support);
    seq_printf(s, " Video Memory Off:          %s\n\n", power_info.gcoff_support);

    seq_printf(s, "S0ix Power Management:\n");
    seq_printf(s, " Platform Support:          %s\n",
               nv_platform_supports_s0ix() ? "Supported" : "Not Supported");
    seq_printf(s, " Status:                    %s\n\n", power_info.s0ix_status);
    seq_printf(s, "Notebook Dynamic Boost:     %s\n", power_info.db_support);

    nv_kmem_cache_free_stack(sp);
    return 0;
}

NV_DEFINE_SINGLE_NVRM_PROCFS_FILE(power);

/*
 * Video memory map of the GPU's PMA, see the commit introducing it:
 * vidmem_layout describes vidmem_bitmap, vidmem_stats gives the PMA-wide
 * counts without a scan. The bitmap holds, for each region and from its
 * frame 0, chunks of NV_VIDMEM_CHUNK_FRAMES frames (the last one may be
 * shorter); a chunk holds the NV_VIDMEM_PLANES PMA bitplanes one after the
 * other, each ceil(frames / 64) little-endian 64-bit words with bit i of
 * word w for frame 64 * w + i of the chunk. Each chunk is copied under the
 * PMA spinlock, so a chunk is consistent in itself, the file as a whole is
 * not.
 */
static const char * const nv_vidmem_plane_names[NV_VIDMEM_PLANES] =
{
    "unpinned", "pinned", "evicting", "scrubbing", "persistent",
    "numa_reuse", "blacklist",
};

static int nv_vidmem_errno(NV_STATUS status)
{
    switch (status)
    {
        case NV_OK:
            return 0;
        case NV_ERR_NOT_READY:
        case NV_ERR_GPU_IS_LOST:
            return -ENODEV;
        case NV_ERR_GPU_IN_FULLCHIP_RESET:
            return -EAGAIN;
        case NV_ERR_INVALID_ARGUMENT:
            return -EINVAL;
        default:
            return -EIO;
    }
}

static NvU64 nv_vidmem_chunk_bytes(NvU64 frames)
{
    return (NvU64)NV_VIDMEM_PLANES * ((frames + 63) / 64) * sizeof(NvU64);
}

// Bytes of a region in vidmem_bitmap
static NvU64 nv_vidmem_region_bytes(NvU64 frames)
{
    NvU64 full = frames / NV_VIDMEM_CHUNK_FRAMES;
    NvU64 rest = frames % NV_VIDMEM_CHUNK_FRAMES;

    return full * nv_vidmem_chunk_bytes(NV_VIDMEM_CHUNK_FRAMES) +
           (rest ? nv_vidmem_chunk_bytes(rest) : 0);
}

static int nv_vidmem_get_layout(nv_state_t *nv, nv_vidmem_layout_t *layout)
{
    nvidia_stack_t *sp = NULL;
    NV_STATUS status;

    if (nv_kmem_cache_alloc_stack(&sp) != 0)
        return -ENOMEM;

    status = rm_vidmem_get_layout(sp, nv, layout);
    nv_kmem_cache_free_stack(sp);

    return nv_vidmem_errno(status);
}

static int
nv_procfs_read_vidmem_layout(
    struct seq_file *s,
    void *v
)
{
    nv_state_t *nv = s->private;
    nv_vidmem_layout_t *layout;
    NvU64 first_frame = 0, offset = 0;
    NvU32 i;
    int ret;

    layout = kzalloc(sizeof(*layout), GFP_KERNEL);
    if (layout == NULL)
        return -ENOMEM;

    ret = nv_vidmem_get_layout(nv, layout);
    if (ret != 0)
        goto done;

    seq_printf(s, "version 1\n");
    seq_printf(s, "clock monotonic\n");
    seq_printf(s, "now_ns %llu\n", ktime_get_ns());
    seq_printf(s, "frame_size %u\n", 1U << NV_VIDMEM_FRAME_SHIFT);
    seq_printf(s, "chunk_frames %u\n", NV_VIDMEM_CHUNK_FRAMES);
    seq_printf(s, "chunk_bytes %llu\n", nv_vidmem_chunk_bytes(NV_VIDMEM_CHUNK_FRAMES));
    seq_printf(s, "planes");
    for (i = 0; i < NV_VIDMEM_PLANES; i++)
        seq_printf(s, " %s", nv_vidmem_plane_names[i]);
    seq_printf(s, "\n");
    seq_printf(s, "regions %u\n", layout->count);

    // region id base size frames first_frame bitmap_offset bitmap_bytes
    for (i = 0; i < layout->count; i++)
    {
        NvU64 frames = layout->region[i].frames;
        NvU64 bytes = nv_vidmem_region_bytes(frames);

        seq_printf(s, "region %u base 0x%llx size %llu frames %llu first_frame %llu offset %llu bytes %llu\n",
                   i, layout->region[i].base,
                   frames << NV_VIDMEM_FRAME_SHIFT, frames, first_frame,
                   offset, bytes);
        first_frame += frames;
        offset += bytes;
    }
    seq_printf(s, "bitmap_bytes %llu\n", offset);

done:
    kfree(layout);
    return ret;
}

NV_DEFINE_SINGLE_NVRM_PROCFS_FILE(vidmem_layout);

static int
nv_procfs_read_vidmem_stats(
    struct seq_file *s,
    void *v
)
{
    nv_state_t *nv = s->private;
    nv_vidmem_layout_t *layout;
    int ret;

    layout = kzalloc(sizeof(*layout), GFP_KERNEL);
    if (layout == NULL)
        return -ENOMEM;

    ret = nv_vidmem_get_layout(nv, layout);
    if (ret == 0)
    {
        seq_printf(s, "now_ns %llu\n", ktime_get_ns());
        seq_printf(s, "total_frames %llu\n", layout->total_frames);
        seq_printf(s, "free_frames %llu\n", layout->free_frames);
        seq_printf(s, "total_2m_pages %llu\n", layout->total_2m_pages);
        seq_printf(s, "free_2m_pages %llu\n", layout->free_2m_pages);
    }

    kfree(layout);
    return ret;
}

NV_DEFINE_SINGLE_NVRM_PROCFS_FILE(vidmem_stats);

typedef struct
{
    nv_state_t *nv;
    nv_vidmem_layout_t layout;
    NvU64 buf[NV_VIDMEM_PLANES * (NV_VIDMEM_CHUNK_FRAMES / 64)];
} nv_vidmem_bitmap_file_t;

static int
nv_procfs_open_vidmem_bitmap(
    struct inode *inode,
    struct file *file
)
{
    nv_vidmem_bitmap_file_t *f = kvzalloc(sizeof(*f), GFP_KERNEL);

    if (f == NULL)
        return -ENOMEM;

    f->nv = NV_PDE_DATA(inode);
    file->private_data = f;

    return 0;
}

static int
nv_procfs_release_vidmem_bitmap(
    struct inode *inode,
    struct file *file
)
{
    kvfree(file->private_data);
    return 0;
}

/*
 * Reads whole or partial chunks; offset and size must be multiples of 8.
 * Each chunk is fetched under the PMA lock right before it is copied out.
 */
static ssize_t
nv_procfs_read_vidmem_bitmap(
    struct file *file,
    char __user *ubuf,
    size_t size,
    loff_t *ppos
)
{
    nv_vidmem_bitmap_file_t *f = file->private_data;
    nvidia_stack_t *sp = NULL;
    NvU64 pos = *ppos, region_start = 0;
    size_t done = 0;
    NvU32 r;
    int ret;

    if ((pos % sizeof(NvU64)) != 0 || (size % sizeof(NvU64)) != 0)
        return -EINVAL;

    ret = nv_down_read_interruptible(&nv_system_pm_lock);
    if (ret < 0)
        return ret;

    ret = nv_vidmem_get_layout(f->nv, &f->layout);
    if (ret != 0)
        goto out;

    if (nv_kmem_cache_alloc_stack(&sp) != 0)
    {
        ret = -ENOMEM;
        goto out;
    }

    for (r = 0; r < f->layout.count && done < size; r++)
    {
        NvU64 frames = f->layout.region[r].frames;
        NvU64 region_bytes = nv_vidmem_region_bytes(frames);
        NvU64 full_bytes = nv_vidmem_chunk_bytes(NV_VIDMEM_CHUNK_FRAMES);

        while (done < size && pos >= region_start &&
               pos < region_start + region_bytes)
        {
            NvU64 in_region = pos - region_start;
            NvU64 chunk = in_region / full_bytes;
            NvU64 first = chunk * NV_VIDMEM_CHUNK_FRAMES;
            NvU64 n = min_t(NvU64, NV_VIDMEM_CHUNK_FRAMES, frames - first);
            NvU64 plane_words = (n + 63) / 64;
            NvU64 in_chunk = in_region - chunk * full_bytes;
            NvU64 chunk_bytes = nv_vidmem_chunk_bytes(n);
            NvU64 len = min_t(NvU64, chunk_bytes - in_chunk, size - done);
            NvU32 p;
            NV_STATUS status;

            status = rm_vidmem_read_chunk(sp, f->nv, r, first, n, f->buf);
            if (status != NV_OK)
            {
                ret = nv_vidmem_errno(status);
                goto out;
            }

            // RM laid the planes out for a full chunk; close the gaps of a short one
            for (p = 1; p < NV_VIDMEM_PLANES && plane_words < NV_VIDMEM_CHUNK_FRAMES / 64; p++)
            {
                memmove(&f->buf[p * plane_words],
                        &f->buf[p * (NV_VIDMEM_CHUNK_FRAMES / 64)],
                        plane_words * sizeof(NvU64));
            }

            if (copy_to_user(ubuf + done, (char *)f->buf + in_chunk, len))
            {
                ret = -EFAULT;
                goto out;
            }

            done += len;
            pos += len;
        }

        region_start += region_bytes;
    }

out:
    if (sp != NULL)
        nv_kmem_cache_free_stack(sp);
    up_read(&nv_system_pm_lock);

    if (done > 0)
    {
        *ppos = pos;
        return done;
    }

    return ret;
}

static const nv_proc_ops_t nv_procfs_vidmem_bitmap_fops = {
    NV_PROC_OPS_SET_OWNER()
    .NV_PROC_OPS_OPEN    = nv_procfs_open_vidmem_bitmap,
    .NV_PROC_OPS_READ    = nv_procfs_read_vidmem_bitmap,
    .NV_PROC_OPS_LSEEK   = default_llseek,
    .NV_PROC_OPS_RELEASE = nv_procfs_release_vidmem_bitmap,
};

static int
nv_procfs_read_version(
    struct seq_file *s,
    void *v
)
{
    seq_printf(s, "NVRM version: %s\n", pNVRM_ID);
    seq_printf(s, "GCC version:  %s\n", NV_COMPILER);

    return 0;
}

NV_DEFINE_SINGLE_NVRM_PROCFS_FILE(version);

/*
 * Diagnostic: how often RM and nvidia-drm took paths that only run when
 * video memory is short (nv-vram-pressure.h). One line per event: name,
 * count, bytes, CLOCK_MONOTONIC time of the last event in ns (0: never).
 * The counters only grow; sample and difference them.
 */
static const char * const nv_vram_pressure_names[NV_VRAM_PRESSURE_EVENT_COUNT] =
{
    [NV_VRAM_PRESSURE_VIDMEM_ALLOC_FAIL]   = "vidmem_alloc_fail",
    [NV_VRAM_PRESSURE_SYSMEM_PAGE_RETRY]   = "sysmem_page_retry",
    [NV_VRAM_PRESSURE_DMA_MAP_FAIL]        = "dma_map_fail",
    [NV_VRAM_PRESSURE_DMA_UNMAP_FAIL]      = "dma_unmap_fail",
    [NV_VRAM_PRESSURE_GEM_NO_COMPRESSION]  = "gem_no_compression",
    [NV_VRAM_PRESSURE_GEM_SYSMEM_FALLBACK] = "gem_sysmem_fallback",
    [NV_VRAM_PRESSURE_GEM_ALLOC_FAIL]      = "gem_alloc_fail",
    [NV_VRAM_PRESSURE_GEM_BACKOFF]         = "gem_backoff",
    [NV_VRAM_PRESSURE_DMA_UNMAP_UNREGISTERED] = "dma_unmap_unregistered",
    [NV_VRAM_PRESSURE_SYSMEM_BLOCK]        = "sysmem_block",
    [NV_VRAM_PRESSURE_SYSMEM_BLOCK_FALLBACK] = "sysmem_block_fallback",
    [NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE] = "sysmem_block_reserve",
    [NV_VRAM_PRESSURE_PAGE_POOL_TRIM]      = "page_pool_trim",
    [NV_VRAM_PRESSURE_SYSMEM_BLOCK_CMA]    = "sysmem_block_cma",
    [NV_VRAM_PRESSURE_SYSMEM_BLOCK_TAIL]   = "sysmem_block_tail",
    [NV_VRAM_PRESSURE_SYSMEM_ARENA]        = "sysmem_arena",
    [NV_VRAM_PRESSURE_SYSMEM_ARENA_BLOCK]  = "sysmem_arena_block",
    [NV_VRAM_PRESSURE_SYSMEM_ARENA_FALLBACK] = "sysmem_arena_fallback",
    [NV_VRAM_PRESSURE_PMA_ALLOC_FAIL]      = "pma_alloc_fail",
    [NV_VRAM_PRESSURE_PMA_CONTIG_FAIL]     = "pma_contig_fail",
    [NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_SHRINK] = "sysmem_block_reserve_shrink",
    [NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_REFILL] = "sysmem_block_reserve_refill",
    [NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_REFILL_FAIL] = "sysmem_block_reserve_refill_fail",
    [NV_VRAM_PRESSURE_SYSMEM_BLOCK_RESERVE_REFILL_LOW] = "sysmem_block_reserve_refill_low",
    [NV_VRAM_PRESSURE_GEM_SYSMEM_ALLOC_OK] = "gem_sysmem_alloc_ok",
};

static int
nv_procfs_read_vram_pressure(
    struct seq_file *s,
    void *v
)
{
    NvU32 i;

    seq_printf(s, "# event count bytes last_ns now_ns=%llu\n", ktime_get_ns());

    for (i = 0; i < NV_VRAM_PRESSURE_EVENT_COUNT; i++)
    {
        NvU64 count, bytes, last_ns;

        os_vram_pressure_get(i, &count, &bytes, &last_ns);
        seq_printf(s, "%s %llu %llu %llu\n", nv_vram_pressure_names[i],
                   count, bytes, last_ns);
    }

    return 0;
}

NV_DEFINE_SINGLE_PROCFS_FILE_READ_ONLY_WITHOUT_LOCK(vram_pressure);

/*
 * Diagnostic: details of the failed contiguous PMA video memory allocations.
 * largest_free is the largest free run over the PMA regions the allocation
 * could use (those of its protection), sampled right after the failure,
 * and free_bytes their free memory; for an allocation held above the
 * reserve (reserve_held) both only count the frames above it, since the
 * reserve was not open to it. largest_fits counts the failures
 * where that run was at least as large as the request, so placement (range,
 * alignment, region) rather than fragmentation refused them; total_fits
 * counts those with enough free memory in total, frag_fail those of them
 * without a run large enough. The *_ns fields are durations: of the
 * failed contiguous allocations, of all failures for lack of memory
 * (nomem_*), and of the eviction attempts inside the allocator, failed or
 * not (evict_*).
 * contig_* and pages_* count the entries into the two eviction helpers and the
 * eviction callbacks they called. For each failed contiguous allocation,
 * fail_no_helper counts those that called no helper, fail_helper_failed
 * those whose last helper call failed, and fail_scrub_retired those that
 * waited for the scrubber and retried with eviction turned off. The last_*
 * fields below describe the last such failure: the free frames (64 KiB)
 * before and after its first wait for the scrubber, 0 without a wait.
 * lock_wait_*, scanN_*, scrubN_* and diag_* split the time of the failed
 * contiguous allocations (see nv_pma_contig_fail_t); alloc_lock_* is the
 * wait for the allocation mutex of every allocation that took it. vidmem_*
 * counts the failed contiguous video memory allocations by the physicality,
 * format, ISO flag and type the client asked for. cheap_* counts the steps
 * of failed allocations skipped because they could not change the result.
 * The failures from the negative cache (cheap_neg_cache_hit) are not in
 * count and the fields that follow it, which describe failures that
 * scanned; vram_pressure counts them in pma_contig_fail.
 * reserve_* count the allocations by nv_pma_reserve_event_t. The reserve
 * is hard: reserve_held_fail counts every failure of an allocation held
 * above it, for whatever reason (no run above the reserve, a hit of the
 * negative cache, too little memory at all), discontiguous ones included.
 * reserve_held_would_fit counts the contiguous ones among them that
 * scanned and would have found a run in the whole region, reserve
 * included (alignment not checked), and their bytes: what the reserve
 * cost. reserve_used_bytes and reserve_peak_bytes are samples, taken
 * after the scan of an allocation that counts the reserve and before its
 * pages are marked, in the last region it scanned; frames with only an
 * attribute set (being scrubbed, evicted, blacklisted) count as used.
 */
/* Names of the nv_pma_cheap_event_t counters, in order. */
static const char * const nv_pma_cheap_names[NV_PMA_CHEAP_EVENT_COUNT] =
{
    [NV_PMA_CHEAP_SCRUB2_SKIPPED] = "cheap_scrub2_skipped",
    [NV_PMA_CHEAP_SCRUB1_SKIPPED_SHORT] = "cheap_scrub1_skipped_short",
    [NV_PMA_CHEAP_SCRUB1_SKIPPED_IDLE] = "cheap_scrub1_skipped_idle",
    [NV_PMA_CHEAP_SCRUB_PENDING] = "cheap_scrub_pending",
    [NV_PMA_CHEAP_SCRUB1_SKIPPED_NORUN] = "cheap_scrub1_skipped_norun",
    [NV_PMA_CHEAP_SCAN2_SKIPPED] = "cheap_scan2_skipped",
    [NV_PMA_CHEAP_NEG_CACHE_HIT] = "cheap_neg_cache_hit",
    [NV_PMA_CHEAP_NEG_CACHE_STORE] = "cheap_neg_cache_store",
};

static int
nv_procfs_read_pma_contig_fail(
    struct seq_file *s,
    void *v
)
{
    nv_pma_contig_fail_t *st;
    unsigned int i;

    // Too large for the stack
    st = kzalloc(sizeof(*st), GFP_KERNEL);
    if (st == NULL)
        return -ENOMEM;

    os_pma_contig_fail_get(st);

    seq_printf(s, "now_ns %llu\n", ktime_get_ns());
    seq_printf(s, "count %llu\n", st->count);
    seq_printf(s, "last_ns %llu\n", st->last_ns);
    seq_printf(s, "last_bytes %llu\n", st->last_bytes);
    seq_printf(s, "max_bytes %llu\n", st->max_bytes);
    seq_printf(s, "last_page_size %llu\n", st->last_page_size);
    seq_printf(s, "last_flags 0x%llx\n", st->last_flags);
    seq_printf(s, "last_largest_free %llu\n", st->last_largest_free);
    seq_printf(s, "min_largest_free %llu\n", st->min_largest_free);
    seq_printf(s, "last_free_bytes %llu\n", st->last_free_bytes);
    seq_printf(s, "evict_cb %llu\n", st->evict_cb);
    seq_printf(s, "largest_fits %llu\n", st->largest_fits);
    seq_printf(s, "total_fits %llu\n", st->total_fits);
    seq_printf(s, "frag_fail %llu\n", st->frag_fail);
    seq_printf(s, "fail_ns_total %llu\n", st->fail_ns_total);
    seq_printf(s, "fail_ns_max %llu\n", st->fail_ns_max);
    seq_printf(s, "last_fail_ns %llu\n", st->last_fail_ns);
    seq_printf(s, "nomem_ns_total %llu\n", st->nomem_ns_total);
    seq_printf(s, "nomem_ns_max %llu\n", st->nomem_ns_max);
    seq_printf(s, "evict_attempts %llu\n", st->evict_attempts);
    seq_printf(s, "evict_success %llu\n", st->evict_success);
    seq_printf(s, "evict_ns_total %llu\n", st->evict_ns_total);
    seq_printf(s, "evict_ns_max %llu\n", st->evict_ns_max);
    seq_printf(s, "contig_entries %llu\n", st->contig_entries);
    seq_printf(s, "contig_cb_calls %llu\n", st->contig_cb_calls);
    seq_printf(s, "pages_entries %llu\n", st->pages_entries);
    seq_printf(s, "pages_cb_calls %llu\n", st->pages_cb_calls);
    seq_printf(s, "fail_no_helper %llu\n", st->fail_no_helper);
    seq_printf(s, "fail_helper_failed %llu\n", st->fail_helper_failed);
    seq_printf(s, "fail_scrub_retired %llu\n", st->fail_scrub_retired);
    seq_printf(s, "last_helper_calls %llu\n", st->last_helper_calls);
    seq_printf(s, "last_helper_status 0x%llx\n", st->last_helper_status);
    seq_printf(s, "last_scrub_waited %llu\n", st->last_scrub_waited);
    seq_printf(s, "last_free_frames_before_scrub %llu\n", st->last_free_frames_before_scrub);
    seq_printf(s, "last_free_frames_after_scrub %llu\n", st->last_free_frames_after_scrub);
    seq_printf(s, "last_scrub_retired %llu\n", st->last_scrub_retired);
    seq_printf(s, "lock_wait_ns_total %llu\n", st->lock_wait_ns_total);
    seq_printf(s, "lock_wait_ns_max %llu\n", st->lock_wait_ns_max);
    seq_printf(s, "scan1_ns_total %llu\n", st->scan1_ns_total);
    seq_printf(s, "scan1_ns_max %llu\n", st->scan1_ns_max);
    seq_printf(s, "scrub1_ns_total %llu\n", st->scrub1_ns_total);
    seq_printf(s, "scrub1_ns_max %llu\n", st->scrub1_ns_max);
    seq_printf(s, "scrub1_items %llu\n", st->scrub1_items);
    seq_printf(s, "scan2_ns_total %llu\n", st->scan2_ns_total);
    seq_printf(s, "scan2_ns_max %llu\n", st->scan2_ns_max);
    seq_printf(s, "scrub2_ns_total %llu\n", st->scrub2_ns_total);
    seq_printf(s, "scrub2_ns_max %llu\n", st->scrub2_ns_max);
    seq_printf(s, "scrub2_items %llu\n", st->scrub2_items);
    seq_printf(s, "diag_ns_total %llu\n", st->diag_ns_total);
    seq_printf(s, "diag_ns_max %llu\n", st->diag_ns_max);
    seq_printf(s, "precheck_ns_total %llu\n", st->precheck_ns_total);
    seq_printf(s, "precheck_ns_max %llu\n", st->precheck_ns_max);
    seq_printf(s, "in_flight_total %llu\n", st->in_flight_total);
    seq_printf(s, "in_flight_max %llu\n", st->in_flight_max);
    seq_printf(s, "last_lock_wait_ns %llu\n", st->last_lock_wait_ns);
    seq_printf(s, "last_scan1_ns %llu\n", st->last_scan1_ns);
    seq_printf(s, "last_scrub1_ns %llu\n", st->last_scrub1_ns);
    seq_printf(s, "last_scan2_ns %llu\n", st->last_scan2_ns);
    seq_printf(s, "last_scrub2_ns %llu\n", st->last_scrub2_ns);
    seq_printf(s, "last_in_flight %llu\n", st->last_in_flight);
    seq_printf(s, "alloc_lock_count %llu\n", st->alloc_lock_count);
    seq_printf(s, "alloc_lock_wait_ns_total %llu\n", st->alloc_lock_wait_ns_total);
    seq_printf(s, "alloc_lock_wait_ns_max %llu\n", st->alloc_lock_wait_ns_max);
    seq_printf(s, "vidmem_fail %llu\n", st->vidmem_fail);
    seq_printf(s, "vidmem_phys_default %llu\n", st->vidmem_phys[0]);
    seq_printf(s, "vidmem_phys_noncontiguous %llu\n", st->vidmem_phys[1]);
    seq_printf(s, "vidmem_phys_contiguous %llu\n", st->vidmem_phys[2]);
    seq_printf(s, "vidmem_phys_allow_noncontiguous %llu\n", st->vidmem_phys[3]);
    seq_printf(s, "vidmem_format_pitch %llu\n", st->vidmem_format[0]);
    seq_printf(s, "vidmem_format_swizzled %llu\n", st->vidmem_format[1]);
    seq_printf(s, "vidmem_format_block_linear %llu\n", st->vidmem_format[2]);
    seq_printf(s, "vidmem_format_other %llu\n", st->vidmem_format[3]);
    seq_printf(s, "vidmem_iso %llu\n", st->vidmem_iso);
    seq_printf(s, "vidmem_plain %llu\n", st->vidmem_plain);
    for (i = 0; i < NV_PMA_VIDMEM_TYPES; i++)
    {
        if (st->vidmem_type[i] != 0)
            seq_printf(s, "vidmem_type_%u %llu\n", i, st->vidmem_type[i]);
    }
    seq_printf(s, "last_vidmem_attr 0x%llx\n", st->last_vidmem_attr);
    seq_printf(s, "last_vidmem_attr2 0x%llx\n", st->last_vidmem_attr2);
    seq_printf(s, "last_vidmem_owner 0x%llx\n", st->last_vidmem_owner);
    seq_printf(s, "last_vidmem_type %llu\n", st->last_vidmem_type);
    seq_printf(s, "last_vidmem_bytes %llu\n", st->last_vidmem_bytes);
    for (i = 0; i < NV_PMA_CHEAP_EVENT_COUNT; i++)
        seq_printf(s, "%s %llu\n", nv_pma_cheap_names[i], st->cheap[i]);
    seq_printf(s, "from_top %llu\n", st->from_top);
    seq_printf(s, "from_top_fail %llu\n", st->from_top_fail);
    seq_printf(s, "from_top_skip_unpinned %llu\n", st->from_top_skip[NV_PMA_FROM_TOP_SKIP_UNPINNED]);
    seq_printf(s, "from_top_skip_persist %llu\n", st->from_top_skip[NV_PMA_FROM_TOP_SKIP_PERSIST]);
    seq_printf(s, "from_top_skip_partial %llu\n", st->from_top_skip[NV_PMA_FROM_TOP_SKIP_PARTIAL]);
    seq_printf(s, "from_top_skip_placement %llu\n", st->from_top_skip[NV_PMA_FROM_TOP_SKIP_PLACEMENT]);
    seq_printf(s, "small_best_fit %llu\n", st->best_fit[NV_PMA_BEST_FIT_PLACED]);
    seq_printf(s, "small_best_fit_fallback %llu\n", st->best_fit[NV_PMA_BEST_FIT_FALLBACK]);
    seq_printf(s, "small_best_fit_skip %llu\n", st->best_fit[NV_PMA_BEST_FIT_SKIP]);
    seq_printf(s, "reserve_small %llu\n", st->reserve[NV_PMA_RESERVE_SMALL]);
    seq_printf(s, "reserve_overflow %llu\n", st->reserve[NV_PMA_RESERVE_OVERFLOW]);
    seq_printf(s, "reserve_held %llu\n", st->reserve[NV_PMA_RESERVE_HELD]);
    seq_printf(s, "reserve_held_fail %llu\n", st->reserve[NV_PMA_RESERVE_HELD_FAIL]);
    seq_printf(s, "reserve_skip %llu\n", st->reserve[NV_PMA_RESERVE_SKIP]);
    seq_printf(s, "reserve_evict_intrusion %llu\n", st->reserve[NV_PMA_RESERVE_EVICT_INTRUSION]);
    seq_printf(s, "reserve_used_bytes %llu\n", st->reserve_used_bytes);
    seq_printf(s, "reserve_peak_bytes %llu\n", st->reserve_peak_bytes);
    seq_printf(s, "reserve_held_would_fit %llu\n", st->reserve_held_would_fit);
    seq_printf(s, "reserve_held_would_fit_bytes %llu\n", st->reserve_held_would_fit_bytes);

    kfree(st);
    return 0;
}

NV_DEFINE_SINGLE_PROCFS_FILE_READ_ONLY_WITHOUT_LOCK(pma_contig_fail);

/* Rows of pma_latency, in nv_pma_latency_phase_t order. */
static const char * const nv_pma_latency_names[NV_PMA_LATENCY_PHASES] =
{
    [NV_PMA_LATENCY_LOCK_WAIT] = "lock_wait",
    [NV_PMA_LATENCY_SCAN] = "scan",
    [NV_PMA_LATENCY_SCRUB_OK] = "scrub_ok",
    [NV_PMA_LATENCY_SCRUB_FAIL] = "scrub_fail",
    [NV_PMA_LATENCY_TOTAL_OK] = "total_ok",
    [NV_PMA_LATENCY_TOTAL_FAIL] = "total_fail",
};

/*
 * Latency histograms of the PMA allocations of all GPUs since the module
 * was loaded (see nv_pma_latency_phase_t): a version line, the upper bounds
 * of the buckets in ns (the last bucket has none), then one row per phase
 * with its name and NV_PMA_LATENCY_BUCKETS counts.
 */
static int
nv_procfs_read_pma_latency(
    struct seq_file *s,
    void *v
)
{
    static NvU64 counts[NV_PMA_LATENCY_PHASES][NV_PMA_LATENCY_BUCKETS];
    static DEFINE_MUTEX(lock);
    unsigned int p, k;

    mutex_lock(&lock);
    os_pma_latency_get(counts);

    seq_printf(s, "version 1\n");
    seq_printf(s, "bounds_ns");
    for (k = 0; k < NV_PMA_LATENCY_BUCKETS - 1; k++)
        seq_printf(s, " %llu", NV_PMA_LATENCY_BOUND_NS(k));
    seq_printf(s, "\n");
    for (p = 0; p < NV_PMA_LATENCY_PHASES; p++)
    {
        seq_printf(s, "%s", nv_pma_latency_names[p]);
        for (k = 0; k < NV_PMA_LATENCY_BUCKETS; k++)
            seq_printf(s, " %llu", counts[p][k]);
        seq_printf(s, "\n");
    }
    mutex_unlock(&lock);

    return 0;
}

NV_DEFINE_SINGLE_PROCFS_FILE_READ_ONLY_WITHOUT_LOCK(pma_latency);

static int
nv_procfs_read_sysmem(
    struct seq_file *s,
    void *v
)
{
    nv_show_sysmem(s);
    return 0;
}

NV_DEFINE_SINGLE_PROCFS_FILE_READ_ONLY_WITHOUT_LOCK(sysmem);

/*
 * Diagnostic: how often fixes of the ogkm series took the path that the
 * unpatched driver got wrong (nv-fix-hits.h). Same format as vram_pressure.
 */
static const char * const nv_fix_hit_names[NV_FIX_HIT_EVENT_COUNT] =
{
    [NV_FIX_HIT_DMA_UNMAP_HOLE_REMAINDER]  = "dma_unmap_hole_remainder",
    [NV_FIX_HIT_DMA_UNMAP_FOREIGN_SKIPPED] = "dma_unmap_foreign_skipped",
    [NV_FIX_HIT_DMA_LEFTOVER_FREED]        = "dma_leftover_freed",
    [NV_FIX_HIT_SEMSURF_WAITER_KEPT]       = "semsurf_waiter_kept",
    [NV_FIX_HIT_OOB_XID_RPC_SKIPPED]       = "oob_xid_rpc_skipped",
    [NV_FIX_HIT_ISR_BH_INACCESSIBLE]       = "isr_bh_inaccessible",
    [NV_FIX_HIT_AER_RECOVERY_SURVIVED]     = "aer_recovery_survived",
    [NV_FIX_HIT_HWMON_READ_RETRY]          = "hwmon_read_retry",
    [NV_FIX_HIT_DMA_UNMAP_ALIGN_REFUSED]    = "dma_unmap_align_refused",
    [NV_FIX_HIT_DMA_SPLIT_REFUSED]          = "dma_split_refused",
    [NV_FIX_HIT_DMA_UNMAP_FREE_RETAINED]    = "dma_unmap_free_retained",
    [NV_FIX_HIT_GVAS_UNMAP_REFUSED]         = "gvas_unmap_refused",
    [NV_FIX_HIT_GVAS_FREE_STRAY_NODE]       = "gvas_free_stray_node",
    [NV_FIX_HIT_GVAS_FREE_ORPHAN_NODE]      = "gvas_free_orphan_node",
    [NV_FIX_HIT_GVAS_FREE_LOOP_ABORTED]     = "gvas_free_loop_aborted",
    [NV_FIX_HIT_DMA_UNMAP_SHIFT_NORMALIZED] = "dma_unmap_shift_normalized",
};

static int
nv_procfs_read_fix_hits(
    struct seq_file *s,
    void *v
)
{
    NvU32 i;

    seq_printf(s, "# fix count bytes last_ns now_ns=%llu\n", ktime_get_ns());

    for (i = 0; i < NV_FIX_HIT_EVENT_COUNT; i++)
    {
        NvU64 count, bytes, last_ns;

        os_fix_hit_get(i, &count, &bytes, &last_ns);
        seq_printf(s, "%s %llu %llu %llu\n", nv_fix_hit_names[i],
                   count, bytes, last_ns);
    }

    return 0;
}

NV_DEFINE_SINGLE_PROCFS_FILE_READ_ONLY_WITHOUT_LOCK(fix_hits);

static void
nv_procfs_close_file(
    nv_procfs_private_t *nvpp
)
{
    nvidia_stack_t *sp;

    if (nvpp->data != NULL)
    {
        os_free_mem(nvpp->data);
    }

    sp  = nvpp->sp;
    if (sp != NULL)
    {
        nv_kmem_cache_free_stack(sp);
    }

    NV_KFREE(nvpp, sizeof(*nvpp));
}

static int
nv_procfs_open_file(
    struct inode *inode,
    struct file  *file,
    nv_procfs_private_t **pnvpp
)
{
    int retval = 0;
    NV_STATUS status;
    nv_procfs_private_t *nvpp = NULL;
    nvidia_stack_t *sp = NULL;

    NV_KZALLOC(nvpp, sizeof(nv_procfs_private_t));
    if (nvpp == NULL)
    {
        nv_printf(NV_DBG_ERRORS, "NVRM: failed to allocate procfs private!\n");
        return -ENOMEM;
    }

    NV_INIT_MUTEX(&nvpp->sp_lock);

    nvpp->nv = NV_PDE_DATA(inode);

    if (0 == (file->f_mode & FMODE_WRITE))
        goto done;

    retval = nv_kmem_cache_alloc_stack(&sp);
    if (retval != 0)
    {
        goto done;
    }

    status = os_alloc_mem((void **)&nvpp->data, NV_PROC_WRITE_BUFFER_SIZE);
    if (status != NV_OK)
    {
        retval = -ENOMEM;
        goto done;
    }

    os_mem_set((void *)nvpp->data, 0, NV_PROC_WRITE_BUFFER_SIZE);
    nvpp->sp = sp;

done:
    if (retval < 0)
    {
        nv_procfs_close_file(nvpp);
        return retval;
    }

    *pnvpp = nvpp;

    return 0;
}

static int
nv_procfs_open_registry(
    struct inode *inode,
    struct file  *file
)
{
    nv_procfs_private_t *nvpp = NULL;
    int retval;

    retval = nv_procfs_open_file(inode, file, &nvpp);
    if (retval < 0)
    {
        return retval;
    }

    retval = single_open(file, nv_procfs_read_registry, nvpp);
    if (retval < 0)
    {
        nv_procfs_close_file(nvpp);
        return retval;
    }

    retval = nv_down_read_interruptible(&nv_system_pm_lock);
    if (retval < 0)
    {
        single_release(inode, file);
        nv_procfs_close_file(nvpp);
    }

    return retval;
}

static int
nv_procfs_close_registry(
    struct inode *inode,
    struct file  *file
)
{
    struct seq_file *s = file->private_data;
    nv_procfs_private_t *nvpp = s->private;
    nv_state_t *nv;
    nv_linux_state_t *nvl = NULL;
    nvidia_stack_t *sp = nvpp->sp;
    char *key_name, *key_value, *registry_keys;
    size_t key_len;
    long count;
    NV_STATUS rm_status;
    int rc = 0;

    if (0 != nvpp->off)
    {
        nv = nvpp->nv;
        if (nv != NULL)
            nvl = NV_GET_NVL_FROM_NV_STATE(nv);
        key_value = (char *)nvpp->data;

        key_name = strsep(&key_value, "=");

        if (NULL == key_name || NULL == key_value)
        {
            rc = -EINVAL;
            goto done;
        }

        key_len = (strlen(key_name) + 1);
        count = (nvpp->off - key_len);

        if (count <= 0)
        {
            rc = -EINVAL;
            goto done;
        }

        if (atomic_cmpxchg(&nv_procfs_binary_registry_deprecation_warned, 0, 1) == 0)
        {
            nv_printf(NV_DBG_WARNINGS,
                      "NVRM: Writing binary registry keys through procfs is deprecated on Linux. Use NVreg_RegistryBinaryFilePerDevice instead.\n");
        }

        rm_status = rm_write_registry_binary(sp, nv, key_name,
                key_value, count);
        if (rm_status != NV_OK)
        {
            rc = -EFAULT;
            goto done;
        }

        registry_keys = ((nvl != NULL) ?
                nvl->registry_keys : nv_registry_keys);
        if (nvl != NULL)
            down(&nvl->ldata_lock);
        else
            down(&nv_registry_keys_lock);

        // Keep the duplicate check, length check, and append atomic.
        if (strstr(registry_keys, key_name) == NULL)
        {
            size_t len = strlen(registry_keys);

            if ((len + key_len + 2) <= NV_MAX_REGISTRY_KEYS_LENGTH)
            {
                if (len != 0)
                    strcat(registry_keys, ", ");
                strcat(registry_keys, key_name);
            }
        }

        if (nvl != NULL)
            up(&nvl->ldata_lock);
        else
            up(&nv_registry_keys_lock);
    }

done:
    up_read(&nv_system_pm_lock);

    single_release(inode, file);

    nv_procfs_close_file(nvpp);

    return rc;
}

static int
nv_procfs_read_params(
    struct seq_file *s,
    void *v
)
{
    unsigned int i;
    nv_parm_t *entry;

    for (i = 0; (entry = &nv_parms[i])->name != NULL; i++)
        seq_printf(s, "%s: %u\n", entry->name, *entry->data);

    seq_printf(s, "CoherentGPUMemoryMode: \"%s\"\n",
               (NVreg_EnableNUMA == 1) ? "numa" : "driver");
    seq_printf(s, "RegistryDwords: \"%s\"\n",
               (NVreg_RegistryDwords != NULL) ? NVreg_RegistryDwords : "");
    seq_printf(s, "RegistryDwordsPerDevice: \"%s\"\n",
               (NVreg_RegistryDwordsPerDevice != NULL) ? NVreg_RegistryDwordsPerDevice : "");
    seq_printf(s, "RegistryBinaryFilePerDevice: \"%s\"\n",
               (NVreg_RegistryBinaryFilePerDevice != NULL) ? NVreg_RegistryBinaryFilePerDevice : "");
    seq_printf(s, "RmMsg: \"%s\"\n",
               (NVreg_RmMsg != NULL) ? NVreg_RmMsg : "");
    seq_printf(s, "GpuBlacklist: \"%s\"\n",
               (NVreg_GpuBlacklist != NULL) ? NVreg_GpuBlacklist : "");
    seq_printf(s, "TemporaryFilePath: \"%s\"\n",
               (NVreg_TemporaryFilePath != NULL) ? NVreg_TemporaryFilePath : "");
    seq_printf(s, "ExcludedGpus: \"%s\"\n",
               (NVreg_ExcludedGpus != NULL) ? NVreg_ExcludedGpus : "");

    return 0;
}

NV_DEFINE_SINGLE_NVRM_PROCFS_FILE(params);

static int
nv_procfs_read_registry(
    struct seq_file *s,
    void *v
)
{
    nv_procfs_private_t *nvpp = s->private;
    nv_state_t *nv = nvpp->nv;
    nv_linux_state_t *nvl = NULL;
    char *registry_keys;

    if (nv != NULL)
        nvl = NV_GET_NVL_FROM_NV_STATE(nv);
    registry_keys = ((nvl != NULL) ?
            nvl->registry_keys : nv_registry_keys);

    if (nvl != NULL)
        down(&nvl->ldata_lock);
    else
        down(&nv_registry_keys_lock);

    seq_printf(s, "Binary: \"%s\"\n", registry_keys);

    if (nvl != NULL)
        up(&nvl->ldata_lock);
    else
        up(&nv_registry_keys_lock);

    return 0;
}

static ssize_t
nv_procfs_write_file(
    struct file   *file,
    const char __user *buffer,
    size_t count,
    loff_t *pos
)
{
    int status = 0;
    struct seq_file *s = file->private_data;
    nv_procfs_private_t *nvpp = s->private;
    char *proc_buffer;
    unsigned long bytes_left;

    if (!NV_IS_SUSER())
    {
        return -EPERM;
    }

    down(&nvpp->sp_lock);

    bytes_left = (NV_PROC_WRITE_BUFFER_SIZE - nvpp->off - 1);

    if (count == 0)
    {
        status = -EINVAL;
        goto done;
    }
    else if ((bytes_left == 0) || (count > bytes_left))
    {
        status = -ENOSPC;
        goto done;
    }

    proc_buffer = &((char *)nvpp->data)[nvpp->off];

    if (copy_from_user(proc_buffer, buffer, count))
    {
        nv_printf(NV_DBG_ERRORS, "NVRM: failed to copy in proc data!\n");
        status = -EFAULT;
    }
    else
    {
        nvpp->off += count;
    }

    *pos = nvpp->off;

done:
    up(&nvpp->sp_lock);

    return ((status < 0) ? status : (int)count);
}

static nv_proc_ops_t nv_procfs_registry_fops = {
     NV_PROC_OPS_SET_OWNER()
    .NV_PROC_OPS_OPEN    = nv_procfs_open_registry,
    .NV_PROC_OPS_READ    = seq_read,
    .NV_PROC_OPS_WRITE   = nv_procfs_write_file,
    .NV_PROC_OPS_LSEEK   = seq_lseek,
    .NV_PROC_OPS_RELEASE = nv_procfs_close_registry,
};

#if defined(CONFIG_PM)
static int
nv_procfs_show_suspend_depth(
    struct seq_file *m,
    void *v
)
{
    seq_printf(m, "default modeset uvm\n");
    return 0;
}

static ssize_t
nv_procfs_write_suspend_depth(
    struct file *file,
    const char __user *buf,
    size_t count,
    loff_t *pos
)
{
    char kbuf[sizeof("modeset\n")];
    unsigned i;

    if (!NV_IS_SUSER())
    {
        return -EPERM;
    }

    if (count < strlen("uvm") || count > sizeof(kbuf))
    {
        return -EINVAL;
    }

    if (copy_from_user(kbuf, buf, count))
    {
        return -EFAULT;
    }

    count = min(count, sizeof(kbuf) - 1);
    for (i = 0; i < count && isalpha(kbuf[i]); i++);
    kbuf[i] = '\0';

    if (strcasecmp(kbuf, "uvm") == 0)
    {
        nv_procfs_pm_action_depth = NV_PM_ACTION_DEPTH_UVM;
    }
    else if (strcasecmp(kbuf, "modeset") == 0)
    {
        nv_procfs_pm_action_depth = NV_PM_ACTION_DEPTH_MODESET;
    }
    else if (strcasecmp(kbuf, "default") == 0)
    {
        nv_procfs_pm_action_depth = NV_PM_ACTION_DEPTH_DEFAULT;
    }
    else
    {
        return -EINVAL;
    }

    return count;
}

static int
nv_procfs_open_suspend_depth(
    struct inode *inode,
    struct file *file
)
{
    return single_open(file, nv_procfs_show_suspend_depth, NULL);
}

static nv_proc_ops_t nv_procfs_suspend_depth_fops = {
     NV_PROC_OPS_SET_OWNER()
    .NV_PROC_OPS_OPEN    = nv_procfs_open_suspend_depth,
    .NV_PROC_OPS_READ    = seq_read,
    .NV_PROC_OPS_WRITE   = nv_procfs_write_suspend_depth,
    .NV_PROC_OPS_LSEEK   = seq_lseek,
    .NV_PROC_OPS_RELEASE = single_release
};

static int
nv_procfs_show_suspend(
    struct seq_file *m,
    void *v
)
{
    seq_printf(m, "suspend hibernate resume\n");
    return 0;
}

static ssize_t
nv_procfs_write_suspend(
    struct file *file,
    const char __user *buf,
    size_t count,
    loff_t *pos
)
{
    NV_STATUS status;
    char kbuf[sizeof("hibernate\n")];
    nv_power_state_t power_state;
    unsigned i;

    if (!NV_IS_SUSER())
    {
        return -EPERM;
    }

    if (count < strlen("resume") || count > sizeof(kbuf))
    {
        return -EINVAL;
    }

    if (copy_from_user(kbuf, buf, count))
    {
        return -EFAULT;
    }

    count = min(count, sizeof(kbuf) - 1);
    for (i = 0; i < count && isalpha(kbuf[i]); i++);
    kbuf[i] = '\0';

    if (strcasecmp(kbuf, "suspend") == 0)
    {
        power_state = NV_POWER_STATE_IN_STANDBY;
    }
    else if (strcasecmp(kbuf, "hibernate") == 0)
    {
        power_state = NV_POWER_STATE_IN_HIBERNATE;
    }
    else if (strcasecmp(kbuf, "resume") == 0)
    {
        power_state = NV_POWER_STATE_RUNNING;
    }
    else
    {
        return -EINVAL;
    }

    status = nv_set_system_power_state(power_state, nv_procfs_pm_action_depth);

    if (status == NV_ERR_NOT_SUPPORTED)
        return -EOPNOTSUPP;

    if (status != NV_OK)
        return -EIO;

    return count;
}

static int
nv_procfs_open_suspend(
    struct inode *inode,
    struct file *file
)
{
    return single_open(file, nv_procfs_show_suspend, NULL);
}

static nv_proc_ops_t nv_procfs_suspend_fops = {
     NV_PROC_OPS_SET_OWNER()
    .NV_PROC_OPS_OPEN    = nv_procfs_open_suspend,
    .NV_PROC_OPS_READ    = seq_read,
    .NV_PROC_OPS_WRITE   = nv_procfs_write_suspend,
    .NV_PROC_OPS_LSEEK   = seq_lseek,
    .NV_PROC_OPS_RELEASE = single_release
};

#endif

/*
 * Forwards error to nv_log_error which exposes data to vendor callback
 */
static void
exercise_error_forwarding_va(
    nv_state_t *nv,
    NvU32 err,
    const char *fmt,
    ...
)
{
    va_list arguments;

    va_start(arguments, fmt);
    nv_log_error(nv, err, fmt, arguments);
    va_end(arguments);
}

static int
nv_procfs_show_exercise_error_forwarding(
    struct seq_file *m,
    void *v
)
{
    return 0;
}

static int
nv_procfs_open_exercise_error_forwarding(
    struct inode *inode,
    struct file  *file
)
{
    nv_procfs_private_t *nvpp = NULL;
    int retval;

    retval = nv_procfs_open_file(inode, file, &nvpp);
    if (retval < 0)
    {
        return retval;
    }

    retval = single_open(file, nv_procfs_show_exercise_error_forwarding, nvpp);
    if (retval < 0)
    {
        nv_procfs_close_file(nvpp);
        return retval;
    }

    retval = nv_down_read_interruptible(&nv_system_pm_lock);
    if (retval < 0)
    {
        single_release(inode, file);
        nv_procfs_close_file(nvpp);
    }

    return retval;
}

static int
nv_procfs_close_exercise_error_forwarding(
    struct inode *inode,
    struct file *file
)
{
    struct seq_file *s = file->private_data;
    nv_procfs_private_t *nvpp = s->private;
    nv_state_t *nv = nvpp->nv;
    char *proc_buffer = &((char *)nvpp->data)[0];
    size_t count = nvpp->off;
    int i = 0, status = 0;
    NvU32 xid = 0;
    const NvU8 MAX_XID_DIGITS = 3;

    while (i < count && i <= MAX_XID_DIGITS && proc_buffer[i] != ',')
    {
        if (proc_buffer[i] < '0' || proc_buffer[i] > '9')
        {
            status = -EINVAL;
            goto done;
        }

        xid = xid * 10 + (proc_buffer[i++] - '0');
    }

    if (count > (i + 1) && proc_buffer[i] == ',')
        exercise_error_forwarding_va(nv, xid, &proc_buffer[i + 1], 0xdeadbee0,
                0xdeadbee1, 0xdeadbee2, 0xdeadbee3, 0xdeadbee4, 0xdeadbee5);
    else
        status = -EINVAL;

done:
    up_read(&nv_system_pm_lock);

    single_release(inode, file);

    nv_procfs_close_file(nvpp);

    return status;
}

static nv_proc_ops_t nv_procfs_exercise_error_forwarding_fops = {
     NV_PROC_OPS_SET_OWNER()
    .NV_PROC_OPS_OPEN    = nv_procfs_open_exercise_error_forwarding,
    .NV_PROC_OPS_WRITE   = nv_procfs_write_file,
    .NV_PROC_OPS_RELEASE = nv_procfs_close_exercise_error_forwarding,
};

static int
nv_procfs_read_unbind_lock(
    struct seq_file *s,
    void *v
)
{
    nv_procfs_private_t *nvpp = s->private;
    nv_state_t *nv = nvpp->nv;
    nv_linux_state_t *nvl = NV_GET_NVL_FROM_NV_STATE(nv);

    down(&nvl->ldata_lock);
    if (nv->flags & NV_FLAG_UNBIND_LOCK)
    {
        seq_printf(s, "1\n");
    }
    else
    {
        seq_printf(s, "0\n");
    }
    up(&nvl->ldata_lock);

    return 0;
}

static int
nv_procfs_open_unbind_lock(
    struct inode *inode,
    struct file  *file
)
{
    nv_procfs_private_t *nvpp = NULL;
    int retval;

    retval = nv_procfs_open_file(inode, file, &nvpp);
    if (retval < 0)
    {
        return retval;
    }

    retval = single_open(file, nv_procfs_read_unbind_lock, nvpp);
    if (retval < 0)
    {
        nv_procfs_close_file(nvpp);
        return retval;
    }

    retval = nv_down_read_interruptible(&nv_system_pm_lock);
    if (retval < 0)
    {
        single_release(inode, file);
        nv_procfs_close_file(nvpp);
    }

    return retval;
}

static int
nv_procfs_close_unbind_lock(
    struct inode *inode,
    struct file  *file
)
{
    struct seq_file *s = file->private_data;
    nv_procfs_private_t *nvpp = s->private;
    nv_state_t *nv;
    nvidia_stack_t *sp = nvpp->sp;
    int rc = 0;
    nv_linux_state_t * nvl;
    int value;

    if (0 != nvpp->off)
    {
        nv = nvpp->nv;
        nvl = NV_GET_NVL_FROM_NV_STATE(nv);

        if (NULL == nvpp->data || NULL == nv)
        {
            rc = -EINVAL;
            goto done;
        }

        if (sscanf((char *)nvpp->data, "%u\n", &value) != 1)
        {
            rc = -EINVAL;
            goto done;
        }

        down(&nvl->ldata_lock);
        if ((value == 1) && !(nv->flags & NV_FLAG_UNBIND_LOCK))
        {
            if (atomic64_read(&nvl->usage_count) == 0)
                rm_unbind_lock(sp, nv);

            if (nv->flags & NV_FLAG_UNBIND_LOCK)
            {
                NV_DEV_PRINTF(NV_DBG_ERRORS, nv, "UnbindLock acquired\n");
            }
            else
            {
                NV_DEV_PRINTF(NV_DBG_ERRORS, nv, "Could not acquire UnbindLock\n");
            }
        }
        else if ((value == 0) && (nv->flags & NV_FLAG_UNBIND_LOCK))
        {
            nv->flags &= ~NV_FLAG_UNBIND_LOCK;
            NV_DEV_PRINTF(NV_DBG_ERRORS, nv, "UnbindLock released\n");
        }
        up(&nvl->ldata_lock);
    }

done:
    up_read(&nv_system_pm_lock);

    single_release(inode, file);

    nv_procfs_close_file(nvpp);

    return rc;
}

static nv_proc_ops_t nv_procfs_unbind_lock_fops = {
    NV_PROC_OPS_SET_OWNER()
    .NV_PROC_OPS_OPEN    = nv_procfs_open_unbind_lock,
    .NV_PROC_OPS_READ    = seq_read,
    .NV_PROC_OPS_WRITE   = nv_procfs_write_file,
    .NV_PROC_OPS_LSEEK   = seq_lseek,
    .NV_PROC_OPS_RELEASE = nv_procfs_close_unbind_lock,
};

static const char*
numa_status_describe(nv_numa_status_t state)
{
    if (state < 0 || state >= NV_NUMA_STATUS_COUNT)
        return "invalid";

    return nv_numa_status_messages[state];
}

static NvBool
numa_is_change_allowed(nv_numa_status_t current_state, nv_numa_status_t requested)
{
    NvBool allowed = NV_TRUE;

    switch (requested) {
        case NV_NUMA_STATUS_OFFLINE:
        case NV_NUMA_STATUS_OFFLINE_FAILED:
            allowed = (current_state == NV_NUMA_STATUS_OFFLINE_IN_PROGRESS);
            break;

        /* All except Offline. */
        case NV_NUMA_STATUS_OFFLINE_IN_PROGRESS:
            allowed = (current_state != NV_NUMA_STATUS_OFFLINE);
            break;

        case NV_NUMA_STATUS_ONLINE:
            allowed = (current_state == NV_NUMA_STATUS_ONLINE_IN_PROGRESS);
            break;

        case NV_NUMA_STATUS_ONLINE_FAILED:
            allowed = (current_state == NV_NUMA_STATUS_ONLINE_IN_PROGRESS) ||
                      (current_state == NV_NUMA_STATUS_ONLINE);
            break;

        case NV_NUMA_STATUS_ONLINE_IN_PROGRESS:
            allowed = (current_state == NV_NUMA_STATUS_OFFLINE);
            break;

        /* Fallthrough. */
        case NV_NUMA_STATUS_DISABLED:
        default:
            return NV_FALSE;
    }

    return allowed;
}

static NV_STATUS
numa_status_read(
    nv_state_t              *nv,
    nv_stack_t              *sp,
    nv_ioctl_numa_info_t    *numa_info
)
{
    NV_STATUS rm_status;
    nv_linux_state_t *nvl = NV_GET_NVL_FROM_NV_STATE(nv);

    down(&nvl->ldata_lock);

    /*
     * If GPU has not been initialized but NUMA info is valid, populate
     * NUMA node ID and status. Memory range and offline addresses cannot
     * be read at this point so fill in dummy values.
     */
    if (!(nv->flags & NV_FLAG_INITIALIZED))
    {
        if (nv_platform_supports_numa(nvl))
        {
            memset(numa_info, 0x0, sizeof(*numa_info));
            numa_info->nid = nvl->numa_info.node_id;
            numa_info->status = nv_get_numa_status(nvl);
        }

        rm_status = NV_ERR_NOT_READY;
        goto done;
    }

    rm_status = rm_get_gpu_numa_info(sp, nv, numa_info);
    if (rm_status == NV_OK && numa_info->nid == NUMA_NO_NODE)
    {
        // 
        // RM returns NUMA_NO_NODE when running MIG instances because
        // this rmClient is not subscribed to any MIG partition since
        // it was subscribed to whole GPU only during RMInit and is not
        // updated when MIG partitions are created.
        // Returning error here so that numa_status results in EIO
        // because of missing support in numa_status to use it for multiple 
        // numa nodes.
        // 
        // TODO: add support for multiple numa nodes in numa_status interface 
        // and remove this check, bug 4006012
        //
        rm_status = NV_ERR_NOT_SUPPORTED;
    } 
    numa_info->status = nv_get_numa_status(nvl);

done:
    up(&nvl->ldata_lock);
    return rm_status;
}

static int
nv_procfs_read_offline_pages(
    struct seq_file *s,
    void *v
)
{
    NvU32 i;
    int retval = 0;
    NV_STATUS rm_status;
    nv_ioctl_numa_info_t numa_info = { 0 };
    nv_procfs_private_t *nvpp = s->private;
    nv_stack_t *sp = nvpp->sp;
    nv_state_t *nv = nvpp->nv;

    numa_info.offline_addresses.numEntries =
        ARRAY_SIZE(numa_info.offline_addresses.addresses);

    rm_status = numa_status_read(nv, sp, &numa_info);
    if (rm_status != NV_OK)
        return -EIO;

    for (i = 0; i < numa_info.offline_addresses.numEntries; ++i)
    {
        seq_printf(s, "%p\n",
                (void*) numa_info.offline_addresses.addresses[i]);
    }

    return retval;
}

static int
nv_procfs_open_offline_pages(
        struct inode *inode,
        struct file  *file
)
{
    int retval;
    nv_procfs_private_t *nvpp = NULL;

    retval = nv_procfs_open_file(inode, file, &nvpp);
    if (retval < 0)
    {
        return retval;
    }

    retval = single_open(file, nv_procfs_read_offline_pages, nvpp);
    if (retval < 0)
    {
        nv_procfs_close_file(nvpp);
        return retval;
    }

    retval = nv_down_read_interruptible(&nv_system_pm_lock);
    if (retval < 0)
    {
        single_release(inode, file);
        nv_procfs_close_file(nvpp);
    }

    return retval;
}

static int
nv_procfs_close_offline_pages(
        struct inode *inode,
        struct file  *file
)
{
    struct seq_file *s = file->private_data;
    nv_procfs_private_t *nvpp = s->private;

    up_read(&nv_system_pm_lock);

    single_release(inode, file);

    nv_procfs_close_file(nvpp);

    return 0;
}

static int
nv_procfs_read_numa_status(
    struct seq_file *s,
    void *v
)
{
    int retval = 0;
    NV_STATUS rm_status;
    nv_ioctl_numa_info_t numa_info = { 0 };
    nv_procfs_private_t *nvpp = s->private;
    nv_stack_t *sp = nvpp->sp;
    nv_state_t *nv = nvpp->nv;

    /*
     * Note: we leave numa_info.offline_addresses.numEntries as 0, so that
     * the numa_status_read() callchain doesn't perform expensive page
     * querying that we don't need here.
     */
    rm_status = numa_status_read(nv, sp, &numa_info);
    if ((rm_status != NV_OK) && (rm_status != NV_ERR_NOT_READY))
        return -EIO;

    /* Note: RM clients need to read block size from sysfs. */
    seq_printf(s, "Node:      %d\n", numa_info.nid);
    seq_printf(s, "Status:    %s\n", numa_status_describe(numa_info.status));

    if (rm_status == NV_OK)
    {
        seq_printf(s, "Address:   %llx\n", numa_info.numa_mem_addr);
        seq_printf(s, "Size:      %llx\n", numa_info.numa_mem_size);
    }

    return retval;
}

static int
nv_procfs_open_numa_status(
        struct inode *inode,
        struct file  *file
)
{
    int retval;
    nv_procfs_private_t *nvpp = NULL;

    retval = nv_procfs_open_file(inode, file, &nvpp);
    if (retval < 0)
    {
        return retval;
    }

    retval = single_open(file, nv_procfs_read_numa_status, nvpp);
    if (retval < 0)
    {
        nv_procfs_close_file(nvpp);
        return retval;
    }

    retval = nv_down_read_interruptible(&nv_system_pm_lock);
    if (retval < 0)
    {
        single_release(inode, file);
        nv_procfs_close_file(nvpp);
    }

    return retval;
}

static int
nv_procfs_close_numa_status(
        struct inode *inode,
        struct file  *file
)
{
    int retval = 0;
    struct seq_file *s = file->private_data;
    nv_procfs_private_t *nvpp = s->private;
    nvidia_stack_t *sp = nvpp->sp;
    nv_state_t *nv = nvpp->nv;
    nv_linux_state_t *nvl = NV_GET_NVL_FROM_NV_STATE(nv);

    const size_t MAX_STATES = ARRAY_SIZE(nv_numa_status_messages);
    nv_numa_status_t current_state = nv_get_numa_status(nvl);
    char *cmd = nvpp->data;

    down(&nvl->ldata_lock);

    if (nvpp->off != 0)
    {
        NvU32 state;
        nv_numa_status_t requested = NV_NUMA_STATUS_DISABLED;
        NV_STATUS rm_status = NV_OK;

        for (state = 0; state < MAX_STATES; ++state)
        {
            if (strncmp(nv_numa_status_messages[state],
                        cmd,
                        NV_NUMA_STATUS_MSG_LEN) == 0)
            {
                requested = state;
                break;
            }
        }

        if (requested != current_state)
        {
            /* Validate state transition. */
            if (!numa_is_change_allowed(current_state, requested))
            {
                retval = -EINVAL;
                goto done;
            }

            if (requested == NV_NUMA_STATUS_OFFLINE_IN_PROGRESS)
            {
                /*
                 * If this call fails, RM is not ready to offline
                 * memory => retain status.
                 */
                rm_status = rm_gpu_numa_offline(sp, nv);
            }

            if (rm_status == NV_OK)
            {
                retval = nv_set_numa_status(nvl, requested);
                if (retval < 0)
                    goto done;

                if (requested == NV_NUMA_STATUS_ONLINE)
                {
                    rm_status = rm_gpu_numa_online(sp, nv);
                }
            }

            retval = (rm_status == NV_OK) ? retval: -EBUSY;
        }
    }

done:
    up(&nvl->ldata_lock);

    up_read(&nv_system_pm_lock);

    single_release(inode, file);

    nv_procfs_close_file(nvpp);

    return retval;
}

static const nv_proc_ops_t nv_procfs_numa_status_fops = {
    NV_PROC_OPS_SET_OWNER()
    .NV_PROC_OPS_OPEN    = nv_procfs_open_numa_status,
    .NV_PROC_OPS_READ    = seq_read,
    .NV_PROC_OPS_WRITE   = nv_procfs_write_file,
    .NV_PROC_OPS_LSEEK   = seq_lseek,
    .NV_PROC_OPS_RELEASE = nv_procfs_close_numa_status,
};

static const nv_proc_ops_t nv_procfs_offline_pages_fops = {
    NV_PROC_OPS_SET_OWNER()
    .NV_PROC_OPS_OPEN    = nv_procfs_open_offline_pages,
    .NV_PROC_OPS_READ    = seq_read,
    .NV_PROC_OPS_LSEEK   = seq_lseek,
    .NV_PROC_OPS_RELEASE = nv_procfs_close_offline_pages,
};

static int
nv_procfs_read_text_file(
    struct seq_file *s,
    void *v
)
{
    seq_puts(s, s->private);
    return 0;
}

NV_DEFINE_SINGLE_NVRM_PROCFS_FILE(text_file);

static void
nv_procfs_add_text_file(
    struct proc_dir_entry *parent,
    const char *filename,
    const char *text
)
{
    NV_CREATE_PROC_FILE(filename, parent, text_file, (void *)text);
}
#endif

void nv_procfs_add_warning(
    const char *filename,
    const char *text
)
{
#if defined(CONFIG_PROC_FS)
    nv_procfs_add_text_file(proc_nvidia_warnings, filename, text);
#endif
}

int nv_procfs_init(void)
{
#if defined(CONFIG_PROC_FS)
    NvU32 i = 0;
    char nv_dir_name[20];
    struct proc_dir_entry *entry;
#if defined(CONFIG_PM)
    NvBool create_suspend_file = NV_TRUE;
#endif

    snprintf(nv_dir_name, sizeof(nv_dir_name), "driver/%s", nv_device_name);

    nv_dir_name[sizeof(nv_dir_name) - 1] = '\0';

    NV_INIT_MUTEX(&nv_registry_keys_lock);

    proc_nvidia = NV_CREATE_PROC_DIR(nv_dir_name, NULL);

    if (!proc_nvidia)
        goto failed;

    entry = NV_CREATE_PROC_FILE("params", proc_nvidia, params, NULL);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("registry", proc_nvidia, registry, NULL);
    if (!entry)
        goto failed;

#if defined(CONFIG_PM)
    entry = NV_CREATE_PROC_FILE("suspend_depth", proc_nvidia, suspend_depth, NULL);
    if (!entry)
        goto failed;

    if (NVreg_UseKernelSuspendNotifiers)
    {
        create_suspend_file = NV_FALSE;
    }

    if (create_suspend_file)
    {
        entry = NV_CREATE_PROC_FILE("suspend", proc_nvidia, suspend, NULL);
        if (!entry)
            goto failed;
    }
#endif

    proc_nvidia_warnings = NV_CREATE_PROC_DIR("warnings", proc_nvidia);
    if (!proc_nvidia_warnings)
        goto failed;
    nv_procfs_add_text_file(proc_nvidia_warnings, "README", __README_warning);

    proc_nvidia_patches = NV_CREATE_PROC_DIR("patches", proc_nvidia);
    if (!proc_nvidia_patches)
        goto failed;

    for (i = 0; __nv_patches[i].short_description; i++)
    {
        nv_procfs_add_text_file(proc_nvidia_patches,
            __nv_patches[i].short_description, __nv_patches[i].description);
    }

    nv_procfs_add_text_file(proc_nvidia_patches, "README", __README_patches);

    entry = NV_CREATE_PROC_FILE("version", proc_nvidia, version, NULL);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("vram_pressure", proc_nvidia, vram_pressure, NULL);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("sysmem", proc_nvidia, sysmem, NULL);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("fix_hits", proc_nvidia, fix_hits, NULL);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("pma_contig_fail", proc_nvidia, pma_contig_fail, NULL);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("pma_latency", proc_nvidia, pma_latency, NULL);
    if (!entry)
        goto failed;

    proc_nvidia_gpus = NV_CREATE_PROC_DIR("gpus", proc_nvidia);
    if (!proc_nvidia_gpus)
        goto failed;
#endif
    return 0;
#if defined(CONFIG_PROC_FS)
failed:
    proc_remove(proc_nvidia);
    return -ENOMEM;
#endif
}

void nv_procfs_exit(void)
{
#if defined(CONFIG_PROC_FS)
    proc_remove(proc_nvidia);
#endif
}

int nv_procfs_add_gpu(nv_linux_state_t *nvl)
{
#if defined(CONFIG_PROC_FS)
    nv_state_t *nv;

    /* Buffer size is 32 in order to fit the full name when PCI domain is 32 bit. */
    char name[32];
    struct proc_dir_entry *proc_nvidia_gpu, *entry;

    nv = NV_STATE_PTR(nvl);

    snprintf(name, sizeof(name), "%04x:%02x:%02x.%1x",
                   nv->pci_info.domain, nv->pci_info.bus,
                   nv->pci_info.slot, PCI_FUNC(nvl->pci_dev->devfn));

    proc_nvidia_gpu = NV_CREATE_PROC_DIR(name, proc_nvidia_gpus);
    if (!proc_nvidia_gpu)
        goto failed;

    entry = NV_CREATE_PROC_FILE("information", proc_nvidia_gpu, gpu_info,
                                nv);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("registry", proc_nvidia_gpu, registry, nv);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("power", proc_nvidia_gpu, power, nv);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("vidmem_layout", proc_nvidia_gpu, vidmem_layout, nv);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("vidmem_bitmap", proc_nvidia_gpu, vidmem_bitmap, nv);
    if (!entry)
        goto failed;

    entry = NV_CREATE_PROC_FILE("vidmem_stats", proc_nvidia_gpu, vidmem_stats, nv);
    if (!entry)
        goto failed;

    if (IS_EXERCISE_ERROR_FORWARDING_ENABLED())
    {
        entry = NV_CREATE_PROC_FILE("exercise_error_forwarding", proc_nvidia_gpu,
                                    exercise_error_forwarding, nv);
        if (!entry)
            goto failed;
    }

    if (os_is_vgx_hyper())
    {
        entry = NV_CREATE_PROC_FILE("unbindLock", proc_nvidia_gpu, unbind_lock, nv);
        if (!entry)
            goto failed;
    }

    if (nv_get_numa_status(nvl) != NV_IOCTL_NUMA_STATUS_DISABLED)
    {
        entry = NV_CREATE_PROC_FILE("numa_status", proc_nvidia_gpu, numa_status,
                                    nv);
        if (!entry)
            goto failed;

        entry = NV_CREATE_PROC_FILE("offline_pages", proc_nvidia_gpu, offline_pages,
                                    nv);
        if (!entry)
            goto failed;
    }

    nvl->proc_dir = proc_nvidia_gpu;
#endif
    return 0;
#if defined(CONFIG_PROC_FS)
failed:
    if (proc_nvidia_gpu)
    {
        proc_remove(proc_nvidia_gpu);
    }
    return -1;
#endif
}

void nv_procfs_remove_gpu(nv_linux_state_t *nvl)
{
#if defined(CONFIG_PROC_FS)
    proc_remove(nvl->proc_dir);
#endif
}
