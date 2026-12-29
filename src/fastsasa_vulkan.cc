#include "fastsasa_vulkan_internal.h"
#include "fastsasa_backend_internal.h"
#include "fastsasa_cpu.h"

/* volk loads the Vulkan loader at runtime so FastSASA binaries do not carry a
 * hard DT_NEEDED dependency on libvulkan.so.1. */
#include "volk.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

#include "fastsasa_vk_cell_count_spv.h"
#include "fastsasa_vk_cell_scan_spv.h"
#include "fastsasa_vk_cell_fill_spv.h"
#include "fastsasa_vk_widen_spv.h"
#include "fastsasa_vk_widen_fp64_spv.h"
#include "fastsasa_vk_sr_cell_list_32_spv.h"
#include "fastsasa_vk_sr_cell_list_64_spv.h"
#include "fastsasa_vk_sr_cell_list_sg_spv.h"
#include "fastsasa_vk_lee_richards_cell_spv.h"
#include "fastsasa_vk_lee_richards_reduce_spv.h"
#include "fastsasa_vk_cell_count_fp64_spv.h"
#include "fastsasa_vk_cell_fill_fp64_spv.h"
#include "fastsasa_vk_sr_cell_list_fp64_32_spv.h"
#include "fastsasa_vk_sr_cell_list_fp64_64_spv.h"
#include "fastsasa_vk_sr_cell_list_fp64_sg_spv.h"
#include "fastsasa_vk_lee_richards_cell_fp64_spv.h"
#include "fastsasa_vk_lee_richards_reduce_fp64_spv.h"
#include "fastsasa_vk_sr_exposed_points_fp64_64_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w1_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w1_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w2_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w2_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w3_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w3_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w4_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w4_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w5_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w5_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w6_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w6_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w7_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w7_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w8_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w8_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w9_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w9_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w10_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w10_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w11_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w11_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w12_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w12_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w13_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w13_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w14_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w14_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w15_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w15_spv.h"
#include "fastsasa_vk_sr_mask_fp64_w16_spv.h"
#include "fastsasa_vk_sr_mask_fp32_w16_spv.h"

/* mask SR shaders by 64-point word count (up to 1,024 points) */
constexpr int kVkMaskMaxWords = 16;
#define FASTSASA_VK_MASK_BLOBS(p) \
    {fastsasa_vk_sr_mask_##p##_w1_spv, fastsasa_vk_sr_mask_##p##_w2_spv, fastsasa_vk_sr_mask_##p##_w3_spv, \
     fastsasa_vk_sr_mask_##p##_w4_spv, fastsasa_vk_sr_mask_##p##_w5_spv, fastsasa_vk_sr_mask_##p##_w6_spv, \
     fastsasa_vk_sr_mask_##p##_w7_spv, fastsasa_vk_sr_mask_##p##_w8_spv, fastsasa_vk_sr_mask_##p##_w9_spv, \
     fastsasa_vk_sr_mask_##p##_w10_spv, fastsasa_vk_sr_mask_##p##_w11_spv, fastsasa_vk_sr_mask_##p##_w12_spv, \
     fastsasa_vk_sr_mask_##p##_w13_spv, fastsasa_vk_sr_mask_##p##_w14_spv, fastsasa_vk_sr_mask_##p##_w15_spv, \
     fastsasa_vk_sr_mask_##p##_w16_spv}
#define FASTSASA_VK_MASK_LENS(p) \
    {fastsasa_vk_sr_mask_##p##_w1_spv_len, fastsasa_vk_sr_mask_##p##_w2_spv_len, fastsasa_vk_sr_mask_##p##_w3_spv_len, \
     fastsasa_vk_sr_mask_##p##_w4_spv_len, fastsasa_vk_sr_mask_##p##_w5_spv_len, fastsasa_vk_sr_mask_##p##_w6_spv_len, \
     fastsasa_vk_sr_mask_##p##_w7_spv_len, fastsasa_vk_sr_mask_##p##_w8_spv_len, fastsasa_vk_sr_mask_##p##_w9_spv_len, \
     fastsasa_vk_sr_mask_##p##_w10_spv_len, fastsasa_vk_sr_mask_##p##_w11_spv_len, fastsasa_vk_sr_mask_##p##_w12_spv_len, \
     fastsasa_vk_sr_mask_##p##_w13_spv_len, fastsasa_vk_sr_mask_##p##_w14_spv_len, fastsasa_vk_sr_mask_##p##_w15_spv_len, \
     fastsasa_vk_sr_mask_##p##_w16_spv_len}

constexpr uint32_t kBinThreads = 128;
constexpr uint32_t kSrThreads = 64;
/* Shrake-Rupley launches (calculate_shrake_rupley): many small frames are
 * merged into one system per launch, so every stage is a single dispatch and
 * the device sees enough work to stay busy. About kLaunchCenters computed
 * atom-frames fill the GPUs measured (RTX 3060, Radeon iGPU) while keeping a
 * submission to milliseconds; the other limits bound a launch's memory. A
 * frame that exceeds a limit on its own runs as a launch of one. */
constexpr uint32_t kLaunchCenters = 128u * 1024u;
constexpr uint32_t kLaunchFrames = 128u;   /* origins also fit vkCmdUpdateBuffer */
constexpr uint32_t kLaunchAtoms = 1024u * 1024u;
constexpr uint64_t kLaunchCells = 4ull * 1024ull * 1024ull;
constexpr VkDeviceSize kLaunchParkingBytes = 96ull * 1024ull * 1024ull;
/* Launches in flight at once, each on its own lane of buffers: the host packs
 * the next one and reads the last one back while the device works. */
constexpr uint32_t kVkLanes = 3;
/* Storage-buffer bindings of the shared descriptor layout. */
constexpr uint32_t kVkBindings = 16;
/* Below this many centres per launch the point-parallel reference shaders
 * win (FASTSASA_MASK_MIN_CENTERS overrides it); below this many centre-frames
 * per context, times the points of each, the table setup does not pay for
 * itself. Both measured on an RTX 4060 Ti. Above them, which shader is faster depends on the device
 * (on an RTX A5000 the FP64 mask shaders are slower), so each context times
 * both once and keeps the faster; see mask_tuning. */
constexpr uint32_t kMaskMinCenters = 2048u;
constexpr uint64_t kMaskMinWork = 100u * 512u * 1024u;

uint32_t mask_min_centers()
{
    const char *value = std::getenv("FASTSASA_MASK_MIN_CENTERS");
    if (value == nullptr || value[0] == '\0') return kMaskMinCenters;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed > UINT32_MAX) return kMaskMinCenters;
    return static_cast<uint32_t>(parsed);
}
constexpr uint64_t kMaxCells = 16ull * 1024ull * 1024ull;
/* Atoms and sphere points per frame the shaders' 32-bit indices and
 * uncertainty flag (sr_cell_list.comp) leave room for. */
constexpr uint32_t kMaxAtoms = 1u << 28;
constexpr uint32_t kMaxPoints = 1u << 22;
/* Matches the SR shaders: neighbours an invocation can park, and the count
 * that marks a centre a certified run could not settle. */
constexpr VkDeviceSize kMaskPending = 32;
constexpr uint32_t kCountUncertain = 0xFFFFFFFEu;
constexpr double kPi = 3.14159265358979323846;

/* Mirrors the CUDA backend's kill switch: the FP32-prefiltered FP64 path is
 * on by default and FASTSASA_SR_FP64_HYBRID=0 restores pure-FP64 behavior by
 * widening the uncertainty margin so every test re-runs in FP64. */
bool sr_fp64_hybrid_enabled()
{
    const char *value = std::getenv("FASTSASA_SR_FP64_HYBRID");
    if (value == nullptr || value[0] == '\0') return true;
    return std::strcmp(value, "0") != 0;
}

/* Conservative FP32 uncertainty margin; see the CUDA launch site for the
 * derivation. Coordinates are frame-local, so magnitudes are bounded by the
 * cell-grid extent. */
double sr_hybrid_margin(double cell_size, uint32_t dim_x, uint32_t dim_y,
                        uint32_t dim_z)
{
    const double eps32 = 5.9604644775390625e-8; /* 2^-24 */
    const uint32_t max_dim = std::max(dim_x, std::max(dim_y, dim_z));
    const double extent = cell_size * (double)(max_dim + 1u);
    const double dmax = 6.0 * cell_size;
    const double delta = 8.0 * eps32 * extent;

    if (!sr_fp64_hybrid_enabled()) return 1.0e30;
    return 2.0 * (2.0 * dmax * delta + delta * delta + 8.0 * eps32 * dmax * dmax);
}

/* The SR shader returns the exact exposed-point count; the area formula runs
 * on the host in FP64 in the same operation order as the CUDA kernels. */
double sr_count_to_area(double exposed_count,
                        double radius,
                        double probe_radius,
                        double point_count)
{
    const double expanded_radius = radius + probe_radius;
    return 4.0 * kPi * expanded_radius * expanded_radius * exposed_count /
           point_count;
}

template <typename Real>
struct Vec4T {
    Real x, y, z, w;
};

template <typename Real>
struct ParametersT {
    uint32_t atom_count;
    uint32_t point_count;
    uint32_t center_count;
    uint32_t base_index;
    uint32_t dim_x;
    uint32_t dim_y;
    uint32_t dim_z;                       /* of one frame; frames are stacked along z */
    uint32_t frame_atoms;
    uint32_t frame_centers;
    Real probe_radius;
    Real cell_size;
    Real margin;
};

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void *mapped = nullptr;
    VkDeviceSize capacity = 0;
    bool zeroed = false;                  /* cell counts: known to be all zero */
};

/* How a Shrake-Rupley run gets its answer. kCertified runs the FP32 shaders
 * with an error margin and recomputes the atoms they cannot settle on the
 * host, for FP64 results without shaderFloat64. */
enum SrMode { kSrFp32 = 0, kSrFp64 = 1, kSrCertified = 2 };

/* Shaders, created on first use: a context needs only a few of them, and
 * compiling all of them would dominate its creation. The mask shaders come
 * last, indexed by their 64-point word count. */
enum Program {
    kProgramCount32, kProgramCount64, kProgramFill32, kProgramFill64, kProgramWiden32, kProgramWiden64,
    kProgramScan, kProgramLr32, kProgramLr64, kProgramLrReduce32, kProgramLrReduce64, kProgramExposed,
    kProgramReference,                    /* [mode][32 lanes, 64 lanes, subgroup] */
    kProgramMask = kProgramReference + 3 * 3, /* [mode][words - 1] */
    kPrograms = kProgramMask + 3 * kVkMaskMaxWords
};

void check(VkResult result, const char *operation)
{
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed: " +
                                 std::to_string(static_cast<int>(result)));
    }
}

uint32_t find_memory_type(VkPhysicalDevice physical,
                          uint32_t allowed,
                          VkMemoryPropertyFlags required)
{
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(physical, &properties);
    for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
        if ((allowed & (1u << i)) != 0 &&
            (properties.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    throw std::runtime_error("Vulkan device has no compatible memory type");
}

/*
 * Memory for buffers the host reads back. Plain HOST_VISIBLE|HOST_COHERENT
 * memory is typically write-combined and uncached, so reading results
 * element by element costs a full uncached transaction each (measured at
 * ~1.6 ms per 13,658-atom frame, more than the SR compute itself). Prefer a
 * HOST_CACHED type when the device offers one.
 */
VkMemoryPropertyFlags readback_memory_flags(VkPhysicalDevice physical)
{
    const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(physical, &properties);
    for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
        if ((properties.memoryTypes[i].propertyFlags & cached) == cached) return cached;
    }
    return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
}

/* FASTSASA_VK_DEVICE=<index> picks a compute device when the caller did not
 * name one; -1 when unset. Indices count the Vulkan 1.1 compute devices in
 * the loader's order, as listed by the out-of-range error. */
int device_index_from_env()
{
    const char *value = std::getenv("FASTSASA_VK_DEVICE");
    if (value == nullptr || value[0] == '\0') return -1;
    char *end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 0 || parsed > 1024) {
        throw std::runtime_error(std::string("FASTSASA_VK_DEVICE must be a device index (0, 1, ...), not '") +
                                 value + "'");
    }
    return static_cast<int>(parsed);
}

VkPhysicalDevice select_device(VkInstance instance,
                               int requested_index,
                               uint32_t *queue_family,
                               VkPhysicalDeviceProperties *selected_properties)
{
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(instance, &count, nullptr),
          "vkEnumeratePhysicalDevices");
    if (count == 0) throw std::runtime_error("no Vulkan devices found");
    std::vector<VkPhysicalDevice> devices(count);
    const VkResult enumerated =
        vkEnumeratePhysicalDevices(instance, &count, devices.data());
    if (enumerated != VK_SUCCESS && enumerated != VK_INCOMPLETE) {
        check(enumerated, "vkEnumeratePhysicalDevices");
    }
    devices.resize(count);

    const int env_index = requested_index < 0 ? device_index_from_env() : -1;
    if (env_index >= 0) requested_index = env_index;
    std::string available;                /* for the out-of-range error */
    VkPhysicalDevice fallback = VK_NULL_HANDLE;
    uint32_t fallback_family = 0;
    VkPhysicalDeviceProperties fallback_properties{};
    int compute_index = 0;
    for (VkPhysicalDevice candidate : devices) {
        uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
        for (uint32_t family = 0; family < family_count; ++family) {
            if ((families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(candidate, &properties);
            /* FastSASA requires Vulkan 1.1 device behavior; probing 1.0-only
             * ICDs with 1.1 queries can crash old drivers. */
            if (properties.apiVersion < VK_API_VERSION_1_1) break;
            /* Automatic selection never lands on a software rasterizer
             * (llvmpipe, SwiftShader): the threaded CPU backend is several
             * times faster on the same cores. An explicit Vulkan request
             * still accepts it. */
            if (requested_index == FASTSASA_VK_AUTO_HARDWARE &&
                properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
                ++compute_index;
                break;
            }
            if (requested_index == compute_index) {
                *queue_family = family;
                *selected_properties = properties;
                return candidate;
            }
            available += (compute_index > 0 ? ", " : "") + std::to_string(compute_index) + ": " +
                         properties.deviceName;
            ++compute_index;
            if (requested_index < 0 &&
                properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                *queue_family = family;
                *selected_properties = properties;
                return candidate;
            }
            if (fallback == VK_NULL_HANDLE) {
                fallback = candidate;
                fallback_family = family;
                fallback_properties = properties;
            }
            break;
        }
    }
    if (requested_index >= 0) {
        throw std::runtime_error((env_index >= 0 ? "FASTSASA_VK_DEVICE=" : "Vulkan device index ") +
                                 std::to_string(requested_index) + " is out of range (available devices: " +
                                 (available.empty() ? "none" : available) + ")");
    }
    if (fallback == VK_NULL_HANDLE) {
        if (requested_index == FASTSASA_VK_AUTO_HARDWARE && compute_index > 0) {
            throw std::runtime_error("only a software Vulkan device is available (skipped in automatic mode; "
                                     "use --backend vulkan to force it)");
        }
        throw std::runtime_error("no Vulkan 1.1 compute queue found");
    }
    *queue_family = fallback_family;
    *selected_properties = fallback_properties;
    return fallback;
}

} // namespace

struct fastsasa_vk_context {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties{};
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory{};
    uint32_t queue_family = 0;
    uint32_t subgroup_size = 0;
    uint32_t sr_workgroup_size = 64;
    uint32_t sr_atoms_per_group = 1;
    bool subgroup_sr = false;
    bool shader_float64 = false;
    VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipelines[kPrograms]{};
    VkCommandPool command_pool = VK_NULL_HANDLE;
    bool mask_sr = true;                  /* mask shaders allowed (FASTSASA_VK_SR_KERNEL) */
    uint64_t mask_work = 0;               /* centre-frames times points dispatched so far */
    /* Run-time choice between the mask and reference SR shaders, which give
     * identical results, per (mode, points, centre-count octave): four
     * launches on warm buffers time mask and reference alternately under a
     * host timer, then the faster is kept. The choice only affects speed. */
    struct MaskTuning {
        uint32_t key = 0;
        int trials = 0;
        double best_mask = 0.0;
        double best_reference = 0.0;
        int decision = -1;                /* -1 tuning, 0 reference, 1 mask */
    };
    std::vector<MaskTuning> mask_tuning;
    uint64_t buffers_created = 0;
    /* Measured Lee-Richards slice throughput (workgroups per second), FP32
     * and FP64, used to size submissions; 0 until the first measurement. */
    double lr_groups_per_second[2] = {0.0, 0.0};
    int mask_table_n_points = 0;
    std::vector<double> mask_table_points;
    VkDeviceSize mask_table_upload_bytes = 0; /* staged table not yet copied */
    /* Shared by every launch of a call. */
    /* As sr_mask.comp reads them. */
    struct MaskParams {
        uint32_t resolution, tbins;
        float lim_pad;
        uint32_t cell_order;
        float dot_pad;
    } mask_params_value{};
    Buffer mask_params;
    Buffer mask_table;
    Buffer staging_mask_table;
    Buffer points;
    Buffer centers;
    Buffer atom_radii;                    /* one frame's radii ... */
    Buffer shadow_r2;                     /* ... and expanded radii squared, as float */
    Buffer staging_shared;                /* points, centres, radii, r2 */
    Buffer lr_slices;                     /* Lee-Richards slice areas */
    Buffer exposed_points;                /* atom_count * point_count uints */
    Buffer staging_exposed_points;
    Buffer placeholder;                   /* bound where a launch has no buffer */
    /* What one launch owns, so several can be in flight. Lee-Richards and
     * the surface-point export use lane 0. */
    struct Lane {
        Buffer atoms;
        Buffer coords;                    /* float frame upload (widen.comp) */
        Buffer origins;                   /* per-frame grid origin */
        Buffer heads;                     /* cell_offsets: cells + 1 exclusive prefix sums */
        Buffer next;                      /* cell_atoms: atom indices grouped by cell */
        Buffer cell_counts;               /* per-cell counts, then fill cursors */
        Buffer atoms_shadow_sorted;       /* float records in cell order */
        Buffer areas;                     /* exposed counts, or Lee-Richards areas */
        Buffer mask_pending;
        Buffer mask_pending_slot;
        Buffer staging_atoms;
        Buffer staging_areas;
        VkDescriptorSet set = VK_NULL_HANDLE;
        VkCommandBuffer command = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkQueryPool profile_pool = VK_NULL_HANDLE; /* GPU timestamps, FASTSASA_VK_PROFILE */
        bool in_flight = false;
        uint32_t first_frame = 0;
        uint32_t frame_count = 0;
    };
    Lane lanes[kVkLanes];
    std::string error;
};

namespace {

/* A dispatch the driver kills and then recovers from (an amdgpu ring
 * timeout on a long Lee-Richards dispatch, for example) can still report
 * VK_SUCCESS, with the results never copied back. The readback buffer is
 * therefore filled with all-ones bytes before every submit, a bit pattern no
 * result has (the NaN marker for CPU recompute is the canonical quiet NaN,
 * COUNT_UNCERTAIN is one less), and any survivor fails the call instead of
 * returning stale or zero areas. */
void poison_readback(Buffer *buffer,
                     VkDeviceSize bytes)
{
    std::memset(buffer->mapped, 0xFF, static_cast<size_t>(bytes));
}

[[noreturn]] void throw_unfinished()
{
    throw std::runtime_error("the GPU did not finish the calculation (driver timeout or device reset); "
                             "no results were returned");
}

template <typename Real>
void require_readback(const Real *values,
                      size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        unsigned char bytes[sizeof(Real)];
        std::memcpy(bytes, &values[i], sizeof(Real));
        bool all_ones = true;
        for (unsigned char byte : bytes) all_ones = all_ones && byte == 0xFFu;
        if (all_ones) throw_unfinished();
    }
}

void check_storage_range(const fastsasa_vk_context *context,
                         VkDeviceSize bytes,
                         const char *name)
{
    if (bytes > context->properties.limits.maxStorageBufferRange) {
        throw std::runtime_error(std::string(name) +
                                 " exceeds the Vulkan storage-buffer limit");
    }
}

void record_barrier(VkCommandBuffer command,
                    VkPipelineStageFlags source_stage,
                    VkAccessFlags source_access,
                    VkPipelineStageFlags target_stage,
                    VkAccessFlags target_access)
{
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = source_access;
    barrier.dstAccessMask = target_access;
    vkCmdPipelineBarrier(command, source_stage, target_stage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

/* Makes a stage's shader writes visible to the next stage. */
void record_stage_barrier(VkCommandBuffer command)
{
    record_barrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

/* Issues a 1D dispatch in chunks that respect maxComputeWorkGroupCount[0]
 * (spec minimum 65,535). Each chunk re-pushes the constants with the shader
 * index offset advanced by indices_per_group per submitted workgroup, so
 * arbitrarily large systems run on spec-minimum devices. */
template <typename Real>
void dispatch_chunked(const fastsasa_vk_context *context,
                      VkCommandBuffer command,
                      ParametersT<Real> parameters,
                      uint64_t total_groups,
                      uint32_t indices_per_group,
                      uint64_t first_group = 0)
{
    const uint64_t group_limit =
        context->properties.limits.maxComputeWorkGroupCount[0];
    const uint64_t end_group = first_group + total_groups;
    uint64_t issued = first_group;
    while (issued < end_group) {
        const uint32_t groups = static_cast<uint32_t>(
            std::min<uint64_t>(end_group - issued, group_limit));
        parameters.base_index =
            static_cast<uint32_t>(issued * indices_per_group);
        vkCmdPushConstants(command, context->pipeline_layout,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(parameters),
                           &parameters);
        vkCmdDispatch(command, groups, 1, 1);
        issued += groups;
    }
}

void destroy_buffer(fastsasa_vk_context *context, Buffer *buffer)
{
    if (buffer->mapped != nullptr) vkUnmapMemory(context->device, buffer->memory);
    if (buffer->handle != VK_NULL_HANDLE) vkDestroyBuffer(context->device, buffer->handle, nullptr);
    if (buffer->memory != VK_NULL_HANDLE) vkFreeMemory(context->device, buffer->memory, nullptr);
    *buffer = {};
}

void ensure_buffer(fastsasa_vk_context *context,
                   Buffer *buffer,
                   VkDeviceSize bytes,
                   VkBufferUsageFlags usage,
                   VkMemoryPropertyFlags memory_flags)
{
    if (bytes == 0) bytes = 4;
    if (buffer->capacity >= bytes) return;
    destroy_buffer(context, buffer);

    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = bytes;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ++context->buffers_created;
    check(vkCreateBuffer(context->device, &info, nullptr, &buffer->handle),
          "vkCreateBuffer");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(context->device, buffer->handle, &requirements);
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = find_memory_type(context->physical,
                                                   requirements.memoryTypeBits,
                                                   memory_flags);
    check(vkAllocateMemory(context->device, &allocation, nullptr, &buffer->memory),
          "vkAllocateMemory");
    check(vkBindBufferMemory(context->device, buffer->handle, buffer->memory, 0),
          "vkBindBufferMemory");
    if ((memory_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
        check(vkMapMemory(context->device, buffer->memory, 0, VK_WHOLE_SIZE, 0,
                          &buffer->mapped),
              "vkMapMemory");
    }
    buffer->capacity = bytes;
}

bool instance_extension_available(const char *name)
{
    uint32_t count = 0;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) !=
            VK_SUCCESS || count == 0) {
        return false;
    }
    std::vector<VkExtensionProperties> extensions(count);
    const VkResult listed = vkEnumerateInstanceExtensionProperties(
        nullptr, &count, extensions.data());
    if (listed != VK_SUCCESS && listed != VK_INCOMPLETE) return false;
    for (uint32_t i = 0; i < count; ++i) {
        if (std::strcmp(extensions[i].extensionName, name) == 0) return true;
    }
    return false;
}

void initialize(fastsasa_vk_context *context, int device_index)
{
    if (volkInitialize() != VK_SUCCESS) {
        throw std::runtime_error(
            "the Vulkan loader (libvulkan.so.1) is not installed");
    }

    VkApplicationInfo application{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    application.pApplicationName = "FastSASA Vulkan backend";
    application.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    application.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &application;
    /* Lets MoltenVK-style portability drivers enumerate when present. */
    const char *portability = "VK_KHR_portability_enumeration";
    if (instance_extension_available(portability)) {
        instance_info.flags |= 0x00000001; /* ..ENUMERATE_PORTABILITY_BIT_KHR */
        instance_info.enabledExtensionCount = 1;
        instance_info.ppEnabledExtensionNames = &portability;
    }
    check(vkCreateInstance(&instance_info, nullptr, &context->instance),
          "vkCreateInstance");
    volkLoadInstance(context->instance);

    context->physical = select_device(context->instance, device_index,
                                      &context->queue_family, &context->properties);
    VkPhysicalDeviceSubgroupProperties subgroup{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    properties2.pNext = &subgroup;
    if (vkGetPhysicalDeviceProperties2 == nullptr) {
        throw std::runtime_error("the Vulkan loader does not expose Vulkan 1.1");
    }
    vkGetPhysicalDeviceProperties2(context->physical, &properties2);
    VkPhysicalDeviceFeatures available_features{};
    vkGetPhysicalDeviceFeatures(context->physical, &available_features);
    context->shader_float64 = available_features.shaderFloat64 == VK_TRUE;
    context->subgroup_size = subgroup.subgroupSize;
    context->sr_workgroup_size = 64u;
    {
        const VkSubgroupFeatureFlags needed = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                              VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        /* Software devices (llvmpipe) emulate subgroup operations; the
         * one-atom-per-workgroup shaders are far faster there. */
        context->subgroup_sr = context->properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU &&
                               (subgroup.supportedOperations & needed) == needed &&
                               (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
                               subgroup.subgroupSize >= 8u && subgroup.subgroupSize <= 256u &&
                               256u % subgroup.subgroupSize == 0u &&
                               context->properties.limits.maxComputeWorkGroupInvocations >= 256u &&
                               context->properties.limits.maxComputeWorkGroupSize[0] >= 256u;
    }
    if (const char *value = std::getenv("FASTSASA_VK_SR_KERNEL")) {
        if (std::strcmp(value, "reference") == 0) context->mask_sr = false;
    }
    vkGetPhysicalDeviceMemoryProperties(context->physical, &context->memory);
    if (context->properties.limits.maxPushConstantsSize < sizeof(ParametersT<double>) ||
        context->properties.limits.maxComputeWorkGroupInvocations < kBinThreads ||
        context->properties.limits.maxComputeWorkGroupSize[0] < kBinThreads) {
        throw std::runtime_error("Vulkan compute limits are below FastSASA requirements");
    }
    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = context->queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    VkPhysicalDeviceFeatures enabled_features{};
    enabled_features.shaderFloat64 = context->shader_float64 ? VK_TRUE : VK_FALSE;
    device_info.pEnabledFeatures = &enabled_features;
    check(vkCreateDevice(context->physical, &device_info, nullptr, &context->device),
          "vkCreateDevice");
    vkGetDeviceQueue(context->device, context->queue_family, 0, &context->queue);

    VkDescriptorSetLayoutBinding bindings[kVkBindings]{};
    for (uint32_t i = 0; i < kVkBindings; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo descriptor_info{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    descriptor_info.bindingCount = kVkBindings;
    descriptor_info.pBindings = bindings;
    check(vkCreateDescriptorSetLayout(context->device, &descriptor_info, nullptr,
                                      &context->descriptor_layout),
          "vkCreateDescriptorSetLayout");

    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0,
                              (uint32_t)sizeof(ParametersT<double>)};
    VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &context->descriptor_layout;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &range;
    check(vkCreatePipelineLayout(context->device, &layout_info, nullptr,
                                 &context->pipeline_layout),
          "vkCreatePipelineLayout");

    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kVkBindings * kVkLanes};
    VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pool_info.maxSets = kVkLanes;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;
    check(vkCreateDescriptorPool(context->device, &pool_info, nullptr,
                                 &context->descriptor_pool),
          "vkCreateDescriptorPool");
    VkCommandPoolCreateInfo command_pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    command_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    command_pool_info.queueFamilyIndex = context->queue_family;
    check(vkCreateCommandPool(context->device, &command_pool_info, nullptr,
                              &context->command_pool),
          "vkCreateCommandPool");
    for (fastsasa_vk_context::Lane &lane : context->lanes) {
        VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        set_info.descriptorPool = context->descriptor_pool;
        set_info.descriptorSetCount = 1;
        set_info.pSetLayouts = &context->descriptor_layout;
        check(vkAllocateDescriptorSets(context->device, &set_info, &lane.set), "vkAllocateDescriptorSets");
        VkCommandBufferAllocateInfo command_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        command_info.commandPool = context->command_pool;
        command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command_info.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(context->device, &command_info, &lane.command), "vkAllocateCommandBuffers");
        VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(context->device, &fence_info, nullptr, &lane.fence), "vkCreateFence");
    }
}

struct ProgramCode {
    const unsigned char *bytes;
    unsigned int length;
};

ProgramCode program_code(int program)
{
    static const unsigned char *const mask_bytes[2][kVkMaskMaxWords] = {
        FASTSASA_VK_MASK_BLOBS(fp32), FASTSASA_VK_MASK_BLOBS(fp64)};
    static const unsigned int mask_lengths[2][kVkMaskMaxWords] = {
        FASTSASA_VK_MASK_LENS(fp32), FASTSASA_VK_MASK_LENS(fp64)};
    if (program >= kProgramMask) {
        const int index = program - kProgramMask;
        const int fp64 = index / kVkMaskMaxWords == kSrFp64 ? 1 : 0;
        return {mask_bytes[fp64][index % kVkMaskMaxWords], mask_lengths[fp64][index % kVkMaskMaxWords]};
    }
    if (program >= kProgramReference) {
        const int index = program - kProgramReference;
        const bool fp64 = index / 3 == kSrFp64;
        switch (index % 3) {
        case 0:
            return fp64 ? ProgramCode{fastsasa_vk_sr_cell_list_fp64_32_spv, fastsasa_vk_sr_cell_list_fp64_32_spv_len}
                        : ProgramCode{fastsasa_vk_sr_cell_list_32_spv, fastsasa_vk_sr_cell_list_32_spv_len};
        case 1:
            return fp64 ? ProgramCode{fastsasa_vk_sr_cell_list_fp64_64_spv, fastsasa_vk_sr_cell_list_fp64_64_spv_len}
                        : ProgramCode{fastsasa_vk_sr_cell_list_64_spv, fastsasa_vk_sr_cell_list_64_spv_len};
        default:
            return fp64 ? ProgramCode{fastsasa_vk_sr_cell_list_fp64_sg_spv, fastsasa_vk_sr_cell_list_fp64_sg_spv_len}
                        : ProgramCode{fastsasa_vk_sr_cell_list_sg_spv, fastsasa_vk_sr_cell_list_sg_spv_len};
        }
    }
    switch (program) {
    case kProgramCount32: return {fastsasa_vk_cell_count_spv, fastsasa_vk_cell_count_spv_len};
    case kProgramCount64: return {fastsasa_vk_cell_count_fp64_spv, fastsasa_vk_cell_count_fp64_spv_len};
    case kProgramFill32: return {fastsasa_vk_cell_fill_spv, fastsasa_vk_cell_fill_spv_len};
    case kProgramFill64: return {fastsasa_vk_cell_fill_fp64_spv, fastsasa_vk_cell_fill_fp64_spv_len};
    case kProgramWiden32: return {fastsasa_vk_widen_spv, fastsasa_vk_widen_spv_len};
    case kProgramWiden64: return {fastsasa_vk_widen_fp64_spv, fastsasa_vk_widen_fp64_spv_len};
    case kProgramScan: return {fastsasa_vk_cell_scan_spv, fastsasa_vk_cell_scan_spv_len};
    case kProgramLr32: return {fastsasa_vk_lee_richards_cell_spv, fastsasa_vk_lee_richards_cell_spv_len};
    case kProgramLr64: return {fastsasa_vk_lee_richards_cell_fp64_spv, fastsasa_vk_lee_richards_cell_fp64_spv_len};
    case kProgramLrReduce32: return {fastsasa_vk_lee_richards_reduce_spv, fastsasa_vk_lee_richards_reduce_spv_len};
    case kProgramLrReduce64:
        return {fastsasa_vk_lee_richards_reduce_fp64_spv, fastsasa_vk_lee_richards_reduce_fp64_spv_len};
    default: return {fastsasa_vk_sr_exposed_points_fp64_64_spv, fastsasa_vk_sr_exposed_points_fp64_64_spv_len};
    }
}

/* The pipeline of a program, compiled on first use. */
VkPipeline pipeline(fastsasa_vk_context *context, int program)
{
    if (context->pipelines[program] != VK_NULL_HANDLE) return context->pipelines[program];

    const ProgramCode code = program_code(program);
    if (code.bytes == nullptr || code.length == 0 || code.length % 4 != 0) {
        throw std::runtime_error("invalid embedded SPIR-V shader");
    }
    /* The generated byte arrays carry no alignment guarantee, while
     * VkShaderModuleCreateInfo::pCode must be 4-byte aligned. */
    std::vector<uint32_t> words(code.length / 4);
    std::memcpy(words.data(), code.bytes, code.length);
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = code.length;
    module_info.pCode = words.data();
    VkShaderModule module = VK_NULL_HANDLE;
    check(vkCreateShaderModule(context->device, &module_info, nullptr, &module), "vkCreateShaderModule");

    /* Specialization constants; a shader without one ignores it.
     * 0: certified mode of the FP32 SR shaders.
     * 1: PLACE_FP32 of the FP64 reference shader. Off on AMD, where the
     *    other form measured faster (Radeon iGPU against RTX 3060). */
    const bool certified =
        program >= kProgramMask ? (program - kProgramMask) / kVkMaskMaxWords == kSrCertified
                                : program >= kProgramReference && (program - kProgramReference) / 3 == kSrCertified;
    constexpr uint32_t kVendorAmd = 0x1002u;
    const VkBool32 constants[2] = {certified ? VK_TRUE : VK_FALSE,
                                   context->properties.vendorID != kVendorAmd ? VK_TRUE : VK_FALSE};
    const VkSpecializationMapEntry entries[2] = {{0, 0, sizeof(VkBool32)},
                                                 {1, sizeof(VkBool32), sizeof(VkBool32)}};
    const VkSpecializationInfo specialization{2, entries, sizeof(constants), constants};
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.stage.pSpecializationInfo = &specialization;
    info.layout = context->pipeline_layout;
    const VkResult created = vkCreateComputePipelines(context->device, VK_NULL_HANDLE, 1, &info, nullptr,
                                                      &context->pipelines[program]);
    vkDestroyShaderModule(context->device, module, nullptr);
    if (created != VK_SUCCESS) context->pipelines[program] = VK_NULL_HANDLE;
    check(created, "vkCreateComputePipelines");
    return context->pipelines[program];
}

using Lane = fastsasa_vk_context::Lane;

void bind_program(fastsasa_vk_context *context, const Lane &lane, int program)
{
    vkCmdBindPipeline(lane.command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline(context, program));
}

/* Records the contiguous cell-list build (count, exclusive scan, fill) for
 * the atoms in the lane's device buffer; the caller has bound the descriptor
 * set and made the atoms visible to compute. Ends with the grid and the
 * cell-ordered float records visible to compute. */
template <typename Real>
void record_cell_list_build(fastsasa_vk_context *context,
                            Lane &lane,
                            const ParametersT<Real> &parameters)
{
    const bool use_fp64 = std::is_same<Real, double>::value;
    const uint64_t groups = (static_cast<uint64_t>(parameters.atom_count) + kBinThreads - 1u) / kBinThreads;

    bind_program(context, lane, use_fp64 ? kProgramCount64 : kProgramCount32);
    dispatch_chunked(context, lane.command, parameters, groups, kBinThreads);
    record_stage_barrier(lane.command);
    bind_program(context, lane, kProgramScan);
    dispatch_chunked(context, lane.command, parameters, 1u, 1u);
    record_stage_barrier(lane.command);
    bind_program(context, lane, use_fp64 ? kProgramFill64 : kProgramFill32);
    dispatch_chunked(context, lane.command, parameters, groups, kBinThreads);
    record_stage_barrier(lane.command);
}

/* The fill pass counts every cell back down to zero, so the counts need
 * clearing only in a new buffer or after a launch that may not have
 * finished; finish_counts() vouches for a completed one. */
void record_counts_clear(Lane &lane)
{
    if (!lane.cell_counts.zeroed) {
        vkCmdFillBuffer(lane.command, lane.cell_counts.handle, 0, VK_WHOLE_SIZE, 0u);
    }
    lane.cell_counts.zeroed = false;
}

void finish_counts(Lane &lane)
{
    lane.cell_counts.zeroed = true;
}

constexpr VkBufferUsageFlags kStorage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
constexpr VkBufferUsageFlags kUpload = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
constexpr VkBufferUsageFlags kReadback = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
constexpr VkMemoryPropertyFlags kDeviceMemory = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
constexpr VkMemoryPropertyFlags kHostMemory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

/* Binds a lane's buffers and the shared ones; points (binding 1) and output
 * (binding 5) differ between the calculations. The lane must be idle. */
void write_descriptor_set(fastsasa_vk_context *context, const Lane &lane, const Buffer &points, const Buffer &output)
{
    const Buffer *buffers[kVkBindings] = {
        &lane.atoms, &points, &lane.heads, &lane.next, &context->centers, &output, &lane.origins,
        &lane.cell_counts, &lane.atoms_shadow_sorted, &context->mask_params, &context->mask_table,
        &lane.mask_pending, &lane.mask_pending_slot, &lane.coords, &context->atom_radii, &context->shadow_r2};
    VkDescriptorBufferInfo infos[kVkBindings]{};
    VkWriteDescriptorSet writes[kVkBindings]{};
    for (uint32_t i = 0; i < kVkBindings; ++i) {
        /* Buffers this calculation has no use for need not exist. */
        if (buffers[i]->handle == VK_NULL_HANDLE) {
            ensure_buffer(context, &context->placeholder, 16, kStorage, kDeviceMemory);
            buffers[i] = &context->placeholder;
        }
        infos[i] = {buffers[i]->handle, 0, buffers[i]->capacity};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = lane.set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(context->device, kVkBindings, writes, 0, nullptr);
}

void begin_commands(const fastsasa_vk_context *context, const Lane &lane)
{
    check(vkResetCommandBuffer(lane.command, 0), "vkResetCommandBuffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check(vkBeginCommandBuffer(lane.command, &begin), "vkBeginCommandBuffer");
    vkCmdBindDescriptorSets(lane.command, VK_PIPELINE_BIND_POINT_COMPUTE, context->pipeline_layout, 0, 1,
                            &lane.set, 0, nullptr);
}

void submit_commands(fastsasa_vk_context *context, Lane &lane)
{
    check(vkEndCommandBuffer(lane.command), "vkEndCommandBuffer");
    check(vkResetFences(context->device, 1, &lane.fence), "vkResetFences");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &lane.command;
    check(vkQueueSubmit(context->queue, 1, &submit, lane.fence), "vkQueueSubmit");
    lane.in_flight = true;
}

void wait_for_lane(fastsasa_vk_context *context, Lane &lane)
{
    check(vkWaitForFences(context->device, 1, &lane.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    lane.in_flight = false;
}

/* After an error: nothing may stay in flight, and nothing a launch was to
 * leave on the device can be relied on. */
void abandon_launches(fastsasa_vk_context *context)
{
    vkDeviceWaitIdle(context->device);
    for (Lane &lane : context->lanes) {
        lane.in_flight = false;
        lane.cell_counts.zeroed = false;
    }
    context->mask_table_n_points = 0;
    context->mask_table_upload_bytes = 0;
}

/* Copies a launch's output to host-visible memory at the end of its
 * commands, and marks the readback buffer unwritten. */
void record_readback(const Lane &lane, const Buffer &output, Buffer *staging, VkDeviceSize bytes)
{
    record_barrier(lane.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    const VkBufferCopy copy{0, 0, bytes};
    vkCmdCopyBuffer(lane.command, output.handle, staging->handle, 1, &copy);
    record_barrier(lane.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    poison_readback(staging, bytes);
}

/* Cell buffers for a launch. Frames of a trajectory change their grids a
 * little, so growth leaves headroom. */
void ensure_cell_buffers(fastsasa_vk_context *context, Lane &lane, uint64_t cell_count, uint64_t atom_count)
{
    const VkDeviceSize bytes = sizeof(int32_t) * (cell_count + 1u);
    const VkDeviceSize limit = context->properties.limits.maxStorageBufferRange;
    const VkDeviceSize roomy = std::max(bytes, std::min<VkDeviceSize>(bytes + bytes / 4u, limit / 4u * 4u));
    check_storage_range(context, bytes, "cell buffer");
    check_storage_range(context, sizeof(Vec4T<float>) * atom_count, "cell-ordered atom buffer");
    if (lane.cell_counts.capacity < bytes) ensure_buffer(context, &lane.cell_counts, roomy, kUpload, kDeviceMemory);
    if (lane.heads.capacity < bytes) ensure_buffer(context, &lane.heads, roomy, kStorage, kDeviceMemory);
    ensure_buffer(context, &lane.next, sizeof(int32_t) * atom_count, kStorage, kDeviceMemory);
    ensure_buffer(context, &lane.atoms_shadow_sorted, sizeof(Vec4T<float>) * atom_count, kStorage, kDeviceMemory);
}

/* Inputs every launch of a call shares, staged in one buffer: sphere points
 * (none for Lee-Richards), centre list, and one frame's radii as the shaders
 * take them, with the expanded radii squared in double and rounded once. */
struct SharedLayout {
    VkDeviceSize points, centers, radii, r2, end;
};

template <typename Real>
SharedLayout stage_shared(fastsasa_vk_context *context,
                          const double *sphere_xyz,
                          uint32_t point_count,
                          const std::vector<uint32_t> &centers,
                          const double *radii,
                          uint32_t atom_count,
                          double probe_radius,
                          bool expand_radii)
{
    SharedLayout layout{};
    layout.points = 0;
    layout.radii = sphere_xyz != nullptr ? sizeof(Vec4T<Real>) * static_cast<VkDeviceSize>(point_count) : 0u;
    layout.centers = layout.radii + sizeof(Real) * static_cast<VkDeviceSize>(atom_count);
    layout.r2 = layout.centers + sizeof(uint32_t) * static_cast<VkDeviceSize>(centers.size());
    layout.end = layout.r2 + sizeof(float) * static_cast<VkDeviceSize>(atom_count);
    check_storage_range(context, layout.end, "shared input buffer");
    ensure_buffer(context, &context->staging_shared, layout.end, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHostMemory);
    if (sphere_xyz != nullptr) ensure_buffer(context, &context->points, layout.radii, kUpload, kDeviceMemory);
    ensure_buffer(context, &context->centers, layout.r2 - layout.centers, kUpload, kDeviceMemory);
    ensure_buffer(context, &context->atom_radii, layout.centers - layout.radii, kUpload, kDeviceMemory);
    ensure_buffer(context, &context->shadow_r2, layout.end - layout.r2, kUpload, kDeviceMemory);

    char *const base = static_cast<char *>(context->staging_shared.mapped);
    if (sphere_xyz != nullptr) {
        Vec4T<Real> *const points = reinterpret_cast<Vec4T<Real> *>(base);
        for (uint32_t i = 0; i < point_count; ++i) {
            points[i] = {static_cast<Real>(sphere_xyz[3u * i]), static_cast<Real>(sphere_xyz[3u * i + 1u]),
                         static_cast<Real>(sphere_xyz[3u * i + 2u]), Real(0)};
        }
    }
    Real *const radii_out = reinterpret_cast<Real *>(base + layout.radii);
    float *const r2_out = reinterpret_cast<float *>(base + layout.r2);
    for (uint32_t atom = 0; atom < atom_count; ++atom) {
        const double expanded = radii[atom] + probe_radius;
        radii_out[atom] = static_cast<Real>(expand_radii ? expanded : radii[atom]);
        r2_out[atom] = static_cast<float>(expanded * expanded);
    }
    std::memcpy(base + layout.centers, centers.data(), sizeof(uint32_t) * centers.size());
    return layout;
}

/* Records the shared uploads, and the mask parameters and table, in a
 * call's first launch. The transfer-to-compute barrier that follows them
 * there also covers the later launches on the same queue. */
void record_shared_uploads(fastsasa_vk_context *context, const Lane &lane, const SharedLayout &layout)
{
    const VkBuffer source = context->staging_shared.handle;
    const VkBufferCopy points{layout.points, 0, layout.radii};
    const VkBufferCopy radii{layout.radii, 0, layout.centers - layout.radii};
    const VkBufferCopy centers{layout.centers, 0, layout.r2 - layout.centers};
    const VkBufferCopy r2{layout.r2, 0, layout.end - layout.r2};
    if (points.size > 0) vkCmdCopyBuffer(lane.command, source, context->points.handle, 1, &points);
    vkCmdCopyBuffer(lane.command, source, context->atom_radii.handle, 1, &radii);
    vkCmdCopyBuffer(lane.command, source, context->centers.handle, 1, &centers);
    vkCmdCopyBuffer(lane.command, source, context->shadow_r2.handle, 1, &r2);
    if (context->mask_params.handle != VK_NULL_HANDLE) {
        vkCmdUpdateBuffer(lane.command, context->mask_params.handle, 0, sizeof(context->mask_params_value),
                          &context->mask_params_value);
    }
    if (context->mask_table_upload_bytes > 0) {
        const VkBufferCopy table{0, 0, context->mask_table_upload_bytes};
        vkCmdCopyBuffer(lane.command, context->staging_mask_table.handle, context->mask_table.handle, 1, &table);
        context->mask_table_upload_bytes = 0;
    }
}

std::vector<uint32_t> center_list(const uint32_t *requested, uint32_t center_count, uint32_t atom_count)
{
    std::vector<uint32_t> centers(center_count);
    for (uint32_t i = 0; i < center_count; ++i) {
        centers[i] = requested == nullptr ? i : requested[i];
        if (centers[i] >= atom_count) throw std::runtime_error("center index is outside atom array");
    }
    return centers;
}

/* Number of cells of the given size along one axis of a frame's box. */
uint32_t grid_dimension(double minimum, double maximum, double cell_size)
{
    const double cells = std::floor((maximum - minimum) / cell_size) + 1.0;
    if (!(cells >= 1.0) || cells > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("invalid cell-grid dimension");
    }
    return static_cast<uint32_t>(cells);
}

uint64_t grid_cells(const uint32_t dims[3])
{
    /* checked in two steps: the full product can wrap */
    const uint64_t layer = static_cast<uint64_t>(dims[0]) * dims[1];
    if (layer > kMaxCells || layer * dims[2] > kMaxCells) {
        throw std::runtime_error("cell grid is too large; unwrap or filter sparse coordinates");
    }
    return layer * dims[2];
}

/* Mask shaders or the point-parallel reference shaders? One mask invocation
 * per centre needs enough centres in flight to hide the serial neighbour
 * walk, so small launches stay on the reference shaders. Preparing the
 * table costs several milliseconds per context, so the mask shaders also
 * wait until the context has dispatched enough centre-frames to pay for it,
 * unless the table is already resident. Every remaining launch goes to the
 * family measured faster on this device (choose_mask_shader); both give the
 * same result in each mode, bit for bit.
 * FASTSASA_VK_SR_KERNEL=mask forces the mask shaders whenever they can run. */
bool mask_tuning_enabled()
{
    const char *value = std::getenv("FASTSASA_VK_MASK_TUNE");
    return value == nullptr || value[0] == '\0' || std::strcmp(value, "0") != 0;
}

bool mask_shader_forced()
{
    const char *value = std::getenv("FASTSASA_VK_SR_KERNEL");
    return value != nullptr && std::strcmp(value, "mask") == 0;
}

/* Whether the calling run's launches may use the mask shaders; if so, their
 * parameters are set and the direction table is on the device or staged for
 * the run's first launch. */
bool prepare_mask_resources(fastsasa_vk_context *context,
                            uint32_t point_count,
                            const double *sphere_xyz,
                            uint32_t launch_centers,
                            uint64_t total_centers,
                            bool cell_order)
{
    if (!context->mask_sr || point_count > 64u * kVkMaskMaxWords) return false;
    const bool same_points =
        context->mask_table.handle != VK_NULL_HANDLE &&
        context->mask_table_n_points == static_cast<int>(point_count) &&
        context->mask_table_points.size() == 3u * point_count &&
        std::memcmp(context->mask_table_points.data(), sphere_xyz, sizeof(double) * 3u * point_count) == 0;
    context->mask_work += total_centers * point_count;
    if (!mask_shader_forced()) {
        if (launch_centers < mask_min_centers()) return false;
        if (!same_points && context->mask_work < kMaskMinWork) return false;
    }
    fastsasa_cpu_mask_table_view view{};
    void *handle = fastsasa_cpu_mask_table_acquire(static_cast<int>(point_count), sphere_xyz, &view);
    if (handle == nullptr) return false;
    struct Release {
        void *handle;
        ~Release() { fastsasa_cpu_mask_table_release(handle); }
    } release{handle};
    context->mask_params_value = {static_cast<uint32_t>(view.resolution), static_cast<uint32_t>(view.threshold_bins),
                                  static_cast<float>(view.max_delta + view.dot_pad), cell_order ? 1u : 0u,
                                  static_cast<float>(view.dot_pad)};
    ensure_buffer(context, &context->mask_params, sizeof(context->mask_params_value), kUpload, kDeviceMemory);
    if (!same_points) {
        const VkDeviceSize bytes = sizeof(uint64_t) * view.entry_count;
        ensure_buffer(context, &context->staging_mask_table, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHostMemory);
        ensure_buffer(context, &context->mask_table, bytes, kUpload, kDeviceMemory);
        std::memcpy(context->staging_mask_table.mapped, view.entry, bytes);
        /* Copied to the device by the run's first launch. */
        context->mask_table_upload_bytes = bytes;
        context->mask_table_n_points = static_cast<int>(point_count);
        context->mask_table_points.assign(sphere_xyz, sphere_xyz + 3u * point_count);
    }
    return true;
}

/* Shader family for one launch. *trial is the mask_tuning index to report
 * the launch's time to, or -1 when it is not a timed trial. */
bool choose_mask_shader(fastsasa_vk_context *context,
                        SrMode mode,
                        uint32_t point_count,
                        uint32_t launch_centers,
                        int *trial)
{
    *trial = -1;
    if (mask_shader_forced() || !mask_tuning_enabled()) return true;
    uint32_t octave = 0;
    while ((launch_centers >> octave) > 1u) ++octave;
    const uint32_t key = point_count | (octave << 11) | (static_cast<uint32_t>(mode) << 16);
    size_t index = 0;
    while (index < context->mask_tuning.size() && context->mask_tuning[index].key != key) ++index;
    if (index == context->mask_tuning.size()) {
        context->mask_tuning.emplace_back();
        context->mask_tuning.back().key = key;
    }
    fastsasa_vk_context::MaskTuning &tuning = context->mask_tuning[index];
    if (tuning.decision >= 0) return tuning.decision == 1;
    ++tuning.trials;
    *trial = static_cast<int>(index);
    return tuning.trials % 2 == 1;
}

/* A launch that uploaded the table or runs on new buffers (warm false) also
 * times the driver's first touch of that memory, which a large parking buffer
 * makes longer than the kernel: it does not count and is repeated. */
void record_mask_trial(fastsasa_vk_context *context, int trial, bool mask, bool warm, double seconds,
                       uint32_t launch_centers)
{
    fastsasa_vk_context::MaskTuning &tuning = context->mask_tuning[static_cast<size_t>(trial)];
    if (!warm) {
        --tuning.trials;
        return;
    }
    const double per_center = seconds / launch_centers;
    double &best = mask ? tuning.best_mask : tuning.best_reference;
    if (best == 0.0 || per_center < best) best = per_center;
    if (tuning.trials >= 4) tuning.decision = tuning.best_mask < tuning.best_reference ? 1 : 0;
}

/* Reference-shader variant for the device and point count: sets the context's
 * workgroup size and atoms per workgroup and returns the variant. */
int select_reference_variant(fastsasa_vk_context *context, uint32_t point_count)
{
    context->sr_workgroup_size =
        context->subgroup_size > 0 && context->subgroup_size <= 32 && point_count <= 32
            ? 32u
            : 64u;
    /* One atom per subgroup (256-lane workgroups) is the default where the
     * device supports subgroup arithmetic: atoms retire independently, which
     * is measurably better on dense systems and never worse in our tests.
     * FASTSASA_VK_SR_LANES=64|32 selects the one-atom-per-workgroup shaders. */
    bool subgroup_mode = context->subgroup_sr;
    if (const char *lanes = std::getenv("FASTSASA_VK_SR_LANES")) {
        subgroup_mode = false;
        if (std::strcmp(lanes, "32") == 0 && context->subgroup_size <= 32) context->sr_workgroup_size = 32u;
        if (std::strcmp(lanes, "64") == 0) context->sr_workgroup_size = 64u;
        if (std::strcmp(lanes, "sg") == 0 && context->subgroup_sr) subgroup_mode = true;
    }
    context->sr_atoms_per_group = subgroup_mode ? 256u / context->subgroup_size : 1u;
    return subgroup_mode ? 2 : (context->sr_workgroup_size == 32u ? 0 : 1);
}

/*
 * Margin on |point - neighbour|^2 - R_j^2 within which an FP32 test does not
 * trust its own sign: the FP64 shaders then run the exact test, the certified
 * ones leave the point to the host.
 *
 * Coordinates reach the device as floats of x - min, formed in double, so
 * with u = 2^-24 and m = extent (at least two cells, so m >= 4 R for every
 * expanded radius R, and every coordinate involved is below m), each axis of
 * the offset point - c_j is off by at most
 *     u m           rounding c_i's local coordinate
 *   + 3 u R         rounding s and R_i, and their product   (<= 0.75 u m)
 *   + u m           adding the two
 *   + u m           rounding c_j's local coordinate
 *   + u |offset|    the subtraction, |offset| <= 3 R        (<= 0.75 u m)
 * < 5 u m =: e. The double arithmetic on both sides (forming x - min here,
 * and the reference's own rounding on absolute coordinates up to a) adds at
 * most 2^-50 a. An offset of length D then has a square that is off by at
 * most 2 sqrt(3) D e + 3 e^2, plus 3 u D^2 for squaring and summing and
 * u R_j^2 for the stored radius. The sign can only be wrong where D is
 * within 2 sqrt(3) e of R_j, so D <= R + 4 e bounds the cases that matter.
 * The last term below is twice what the roundings need.
 */
double certified_margin(double extent, double max_radius, double max_coordinate)
{
    const double e = 5.0 * FASTSASA_FLOAT_UNIT * extent + 8.8817841970012523e-16 * max_coordinate;
    const double reach = max_radius + 4.0 * e;
    return 1.001 * (2.0 * 1.7320508075688773 * reach * e + 3.0 * e * e + 8.0 * FASTSASA_FLOAT_UNIT * reach * reach);
}

/* Runs body over n independent pieces of a launch's host work, on the CPU
 * pool when there is enough of it to repay waking the workers. */
constexpr size_t kHostBlock = 32768;      /* atoms per piece of a large frame */
void run_host_blocks(size_t n, size_t items, void (*body)(void *, int), void *job)
{
    if (items < 2u * 8192u) {
        for (size_t i = 0; i < n; ++i) body(job, static_cast<int>(i));
    } else {
        fastsasa_cpu_parallel_for(static_cast<int>(n), body, job);
    }
}

struct Box {
    double low[3], high[3];
    bool finite, float_exact;
};

/* Packs a launch's frames into staging memory, block by block. */
struct PackJob {
    const double *xyz;                    /* the launch's first frame */
    const double *radii;
    size_t atom_count;                    /* per frame */
    size_t blocks;                        /* per frame */
    float *coords;                        /* float x, y, z, or ... */
    void *records;                        /* ... full records (Vec4T<Real>), or neither */
    Box *boxes;                           /* one per block */
};

/* Finds each block's bounds and writes its coordinates. An FP64 run takes
 * the float form only where it is exact (float_exact). */
template <typename Real>
void pack_block(void *context, int index)
{
    const PackJob &job = *static_cast<const PackJob *>(context);
    const size_t frame = static_cast<size_t>(index) / job.blocks;
    const size_t begin = (static_cast<size_t>(index) % job.blocks) * kHostBlock;
    const size_t end = std::min(job.atom_count, begin + kHostBlock);
    const double *const xyz = job.xyz + 3u * frame * job.atom_count;
    float *const coords = job.coords != nullptr ? job.coords + 3u * frame * job.atom_count : nullptr;
    Vec4T<Real> *const records =
        job.records != nullptr ? static_cast<Vec4T<Real> *>(job.records) + frame * job.atom_count : nullptr;
    const Real infinity = std::numeric_limits<Real>::infinity();
    Real low[3] = {infinity, infinity, infinity};
    Real high[3] = {-infinity, -infinity, -infinity};
    bool finite = true;
    bool exact = true;

    for (size_t atom = begin; atom < end; ++atom) {
        for (size_t axis = 0; axis < 3u; ++axis) {
            const double wide = xyz[3u * atom + axis];
            const Real value = static_cast<Real>(wide);
            finite = finite && std::isfinite(value);
            low[axis] = std::min(low[axis], value);
            high[axis] = std::max(high[axis], value);
            if (coords != nullptr) {
                const float narrow = static_cast<float>(wide);
                exact = exact && static_cast<double>(narrow) == wide;
                coords[3u * atom + axis] = narrow;
            }
        }
        if (records != nullptr) {
            records[atom] = {static_cast<Real>(xyz[3u * atom]), static_cast<Real>(xyz[3u * atom + 1u]),
                             static_cast<Real>(xyz[3u * atom + 2u]), static_cast<Real>(job.radii[atom])};
        }
    }
    Box &box = job.boxes[index];
    for (size_t axis = 0; axis < 3u; ++axis) {
        box.low[axis] = low[axis];
        box.high[axis] = high[axis];
    }
    box.finite = finite;
    box.float_exact = exact;
}

/* Certified runs: box-local floats, shifted in double. */
struct ShiftJob {
    const double *xyz;
    size_t atom_count;
    size_t blocks;
    const Box *frames;
    float *coords;
};

void shift_block(void *context, int index)
{
    const ShiftJob &job = *static_cast<const ShiftJob *>(context);
    const size_t frame = static_cast<size_t>(index) / job.blocks;
    const size_t begin = (static_cast<size_t>(index) % job.blocks) * kHostBlock;
    const size_t end = std::min(job.atom_count, begin + kHostBlock);
    const double *const xyz = job.xyz + 3u * frame * job.atom_count;
    const double *const low = job.frames[frame].low;
    float *const coords = job.coords + 3u * frame * job.atom_count;

    for (size_t atom = begin; atom < end; ++atom) {
        for (size_t axis = 0; axis < 3u; ++axis) {
            coords[3u * atom + axis] = static_cast<float>(xyz[3u * atom + axis] - low[axis]);
        }
    }
}

/* Turns a launch's exposed counts into areas, block by block. */
struct AreaJob {
    const uint32_t *counts;
    const uint32_t *centers;
    const double *radii;
    double probe_radius;
    double point_count;
    size_t center_count;                  /* per frame */
    size_t blocks;                        /* per frame */
    double *sasa;
    std::atomic<bool> unfinished;
    std::atomic<uint32_t> uncertain;      /* centres left to the host */
};

void area_block(void *context, int index)
{
    AreaJob &job = *static_cast<AreaJob *>(context);
    const size_t frame = static_cast<size_t>(index) / job.blocks;
    const size_t begin = (static_cast<size_t>(index) % job.blocks) * kHostBlock;
    const size_t end = std::min(job.center_count, begin + kHostBlock);
    const uint32_t *const counts = job.counts + frame * job.center_count;
    double *const sasa = job.sasa + frame * job.center_count;
    uint32_t uncertain = 0;
    bool unfinished = false;

    for (size_t center = begin; center < end; ++center) {
        const uint32_t count = counts[center];
        unfinished = unfinished || count == UINT32_MAX;
        uncertain += count == kCountUncertain ? 1u : 0u;
        sasa[center] = sr_count_to_area(static_cast<double>(count), job.radii[job.centers[center]],
                                        job.probe_radius, job.point_count);
    }
    if (unfinished) job.unfinished = true;
    if (uncertain > 0u) job.uncertain += uncertain;
}

/* Narrows the exposed-point flags (0 or 1, all ones when unfinished). */
struct FlagJob {
    const uint32_t *flags;
    unsigned char *exposed;
    size_t count;
    std::atomic<bool> unfinished;
};

void flag_block(void *context, int index)
{
    FlagJob &job = *static_cast<FlagJob *>(context);
    const size_t begin = static_cast<size_t>(index) * kHostBlock;
    const size_t end = std::min(job.count, begin + kHostBlock);
    uint32_t seen = 0;

    for (size_t i = begin; i < end; ++i) {
        const uint32_t flag = job.flags[i];
        seen |= flag;
        job.exposed[i] = static_cast<unsigned char>(flag);
    }
    if (seen > 1u) job.unfinished = true;
}

/* Recomputes a launch's uncertain centres with the CPU reference, whose
 * FP64 result the certified run promises. */
struct RecomputeJob {
    const double *xyz;                    /* the launch's first frame */
    const uint32_t *counts;
    const uint32_t *centers;
    const double *expanded_radii;
    const double *sphere_xyz;
    size_t atom_count;
    size_t center_count;
    int point_count;
    int threads;                          /* per frame; 0 for all */
    double *sasa;
    std::atomic<bool> failed;
};

void recompute_frame(void *context, int frame)
{
    RecomputeJob &job = *static_cast<RecomputeJob *>(context);
    const uint32_t *const counts = job.counts + static_cast<size_t>(frame) * job.center_count;
    const double *const xyz = job.xyz + 3u * static_cast<size_t>(frame) * job.atom_count;
    double *const sasa = job.sasa + static_cast<size_t>(frame) * job.center_count;

    try {
        std::vector<int> atoms;
        for (size_t center = 0; center < job.center_count; ++center) {
            if (counts[center] == kCountUncertain) atoms.push_back(static_cast<int>(job.centers[center]));
        }
        if (atoms.empty()) return;
        std::vector<double> work(4u * job.atom_count);
        double *const x = work.data();
        double *const y = x + job.atom_count;
        double *const z = y + job.atom_count;
        double *const areas = z + job.atom_count;
        for (size_t atom = 0; atom < job.atom_count; ++atom) {
            x[atom] = xyz[3u * atom];
            y[atom] = xyz[3u * atom + 1u];
            z[atom] = xyz[3u * atom + 2u];
        }
        if (fastsasa_cpu_shrake_rupley_centers(static_cast<int>(job.atom_count), job.point_count, x, y, z,
                                               job.expanded_radii, job.sphere_xyz, job.threads,
                                               FASTSASA_PRECISION_FP64, atoms.data(),
                                               static_cast<int>(atoms.size()), areas) != FASTSASA_SUCCESS) {
            job.failed = true;
            return;
        }
        for (size_t center = 0; center < job.center_count; ++center) {
            if (counts[center] == kCountUncertain) sasa[center] = areas[job.centers[center]];
        }
    } catch (...) {
        job.failed = true;
    }
}

/*
 * Shrake-Rupley for one frame or many, over all atoms or a centre list.
 *
 * Frames are merged into launches (kLaunchCenters and friends): the atoms of
 * a launch are concatenated, its frames share grid dimensions (the largest
 * of the launch) but keep their own origins, and their grids are stacked
 * along z. Each stage - upload, count, scan, fill, SR - is then one dispatch
 * however small the frames are. Up to kVkLanes launches are in flight, each
 * on its own buffers; the host packs the next and forms the areas of the
 * last one meanwhile. A single frame is a launch of one.
 */
template <typename Real>
int calculate_shrake_rupley(fastsasa_vk_context *context,
                            const double *frame_xyz,
                            const double *radii,
                            uint32_t frame_count,
                            uint32_t atom_count,
                            const double *sphere_xyz,
                            uint32_t point_count,
                            double probe_radius,
                            const uint32_t *requested_centers,
                            uint32_t center_count,
                            double *frame_sasa,
                            bool certified)
{
    if (context == nullptr || frame_xyz == nullptr || radii == nullptr || sphere_xyz == nullptr ||
        frame_sasa == nullptr || frame_count == 0 || atom_count == 0 || atom_count > kMaxAtoms ||
        point_count == 0 || point_count > kMaxPoints || center_count == 0 || !std::isfinite(probe_radius) ||
        probe_radius < 0.0) {
        if (context != nullptr) context->error = "invalid Shrake-Rupley arguments";
        return 1;
    }
    try {
        using Clock = std::chrono::steady_clock;
        const bool use_fp64 = std::is_same<Real, double>::value;
        const SrMode mode = use_fp64 ? kSrFp64 : (certified ? kSrCertified : kSrFp32);
        const bool profile = std::getenv("FASTSASA_VK_PROFILE") != nullptr;
        const bool cell_order = requested_centers == nullptr && center_count == atom_count;
        const std::vector<uint32_t> centers = center_list(requested_centers, center_count, atom_count);

        double max_radius = 0.0;          /* expanded */
        for (uint32_t atom = 0; atom < atom_count; ++atom) {
            if (!std::isfinite(radii[atom]) || !(static_cast<Real>(radii[atom]) > Real(0))) {
                throw std::runtime_error("radii must be finite and positive");
            }
            max_radius = std::max(max_radius, radii[atom] + probe_radius);
        }
        const Real cell_size = Real(2.0 * FASTSASA_CELL_PAD) * static_cast<Real>(max_radius);
        std::vector<double> expanded;     /* for recompute_frame() */
        if (certified) {
            expanded.resize(atom_count);
            for (uint32_t atom = 0; atom < atom_count; ++atom) expanded[atom] = radii[atom] + probe_radius;
        }

        /* Launch size. Beyond the mask shaders' point range the work per
         * centre keeps growing with the points, so launches shrink. */
        const uint32_t words = (point_count + 63u) / 64u;
        const VkDeviceSize parking = kMaskPending * (sizeof(uint64_t) * words + sizeof(uint32_t));
        uint64_t launch_limit = std::min<uint64_t>(kLaunchFrames, kLaunchAtoms / atom_count);
        launch_limit = std::min<uint64_t>(launch_limit, kLaunchCenters / center_count);
        launch_limit = std::min<uint64_t>(launch_limit, point_count <= 64u * kVkMaskMaxWords
            ? kLaunchParkingBytes / (parking * center_count)
            : static_cast<uint64_t>(kLaunchCenters) * 1024u / point_count / center_count);
        launch_limit = std::min<uint64_t>(std::max<uint64_t>(launch_limit, 1u), frame_count);

        const SharedLayout shared = stage_shared<Real>(context, sphere_xyz, point_count, centers, radii,
                                                       atom_count, probe_radius, certified);
        const bool mask_allowed = prepare_mask_resources(
            context, point_count, sphere_xyz, static_cast<uint32_t>(launch_limit * center_count),
            static_cast<uint64_t>(frame_count) * center_count, cell_order);
        const int reference_variant = select_reference_variant(context, point_count);

        /* Lanes: no more than the launches need, or than fit in half of the
         * device's memory. */
        VkDeviceSize device_heap = 0;
        for (uint32_t i = 0; i < context->memory.memoryHeapCount; ++i) {
            if ((context->memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                device_heap = std::max(device_heap, context->memory.memoryHeaps[i].size);
            }
        }
        const VkDeviceSize lane_bytes =
            launch_limit * ((sizeof(Vec4T<Real>) + 32u) * static_cast<VkDeviceSize>(atom_count) +
                            (mask_allowed ? parking : 0u) * center_count) + 8u * kLaunchCells;
        const uint32_t lane_count = static_cast<uint32_t>(std::max<uint64_t>(1u, std::min<uint64_t>(
            std::min<uint64_t>(kVkLanes, (frame_count + launch_limit - 1u) / launch_limit),
            device_heap / 2u / lane_bytes)));

        const size_t frame_blocks = (atom_count + kHostBlock - 1u) / kHostBlock;
        const size_t center_blocks = (center_count + kHostBlock - 1u) / kHostBlock;
        std::vector<Box> blocks(static_cast<size_t>(launch_limit) * frame_blocks);
        std::vector<Box> boxes(static_cast<size_t>(launch_limit));
        std::vector<Vec4T<Real>> origins(static_cast<size_t>(launch_limit));

        /* Reads a finished launch back into frame_sasa. */
        const auto collect = [&](Lane &lane) {
            wait_for_lane(context, lane);
            const auto begin = Clock::now();
            const uint32_t *const counts = static_cast<const uint32_t *>(lane.staging_areas.mapped);
            const size_t items = static_cast<size_t>(lane.frame_count) * center_count;
            double *const sasa = frame_sasa + static_cast<size_t>(lane.first_frame) * center_count;
            AreaJob job{counts, centers.data(), radii, probe_radius, static_cast<double>(point_count),
                        center_count, center_blocks, sasa, {false}, {0u}};
            run_host_blocks(lane.frame_count * center_blocks, items, area_block, &job);
            if (job.unfinished) throw_unfinished();
            finish_counts(lane);
            if (job.uncertain > 0u) {
                RecomputeJob again{frame_xyz + 3u * static_cast<size_t>(lane.first_frame) * atom_count, counts,
                                   centers.data(), expanded.data(), sphere_xyz, atom_count, center_count,
                                   static_cast<int>(point_count), lane.frame_count > 1u ? 1 : 0, sasa, {false}};
                fastsasa_cpu_parallel_for(static_cast<int>(lane.frame_count), recompute_frame, &again);
                if (again.failed) throw std::runtime_error("host Shrake-Rupley recompute failed");
            }
            if (profile) {
                uint64_t ticks[5]{};
                double ms[4]{};
                if (lane.profile_pool != VK_NULL_HANDLE &&
                    vkGetQueryPoolResults(context->device, lane.profile_pool, 0, 5, sizeof(ticks), ticks,
                                          sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                    for (int i = 0; i < 4; ++i) {
                        ms[i] = static_cast<double>(ticks[i + 1] - ticks[i]) *
                                context->properties.limits.timestampPeriod * 1e-6;
                    }
                }
                std::fprintf(stderr, "vk launch frames %u+%u atoms %u: gpu upload %.3f cells %.3f sr %.3f "
                             "readback %.3f ms; host areas %.3f ms, %u centres recomputed\n",
                             lane.first_frame, lane.frame_count, atom_count, ms[0], ms[1], ms[2], ms[3],
                             std::chrono::duration<double, std::milli>(Clock::now() - begin).count(),
                             job.uncertain.load());
            }
        };

        /* Until an FP64 frame turns out not to be exact; coordinates from
         * text files show that within a few atoms, before a wasted pass. */
        bool float_upload = true;
        for (size_t i = 0; use_fp64 && float_upload && i < 3u * std::min<size_t>(atom_count, 16u); ++i) {
            float_upload = static_cast<double>(static_cast<float>(frame_xyz[i])) == frame_xyz[i];
        }
        uint32_t try_frames = static_cast<uint32_t>(launch_limit);
        uint32_t launch = 0;
        for (uint32_t first = 0; first < frame_count; ++launch) {
            Lane &lane = context->lanes[launch % lane_count];
            if (lane.in_flight) collect(lane);

            /* Pack. Frames that are exact as floats (read from float
             * trajectory files), and every FP32 run, are staged as float x,
             * y, z and widened on the device (widen.comp): 12 bytes per atom
             * cross the bus instead of a record. */
            const auto pack_begin = Clock::now();
            const uint64_t buffers_before = context->buffers_created;
            const bool table_upload = context->mask_table_upload_bytes > 0;
            uint32_t frames = std::min(try_frames, frame_count - first);
            const double *const xyz = frame_xyz + 3u * static_cast<size_t>(first) * atom_count;
            const VkDeviceSize launch_atoms = launch_limit * atom_count;
            ensure_buffer(context, &lane.origins, sizeof(Vec4T<Real>) * launch_limit, kUpload, kDeviceMemory);
            for (;;) {
                const VkDeviceSize item = float_upload ? 3u * sizeof(float) : sizeof(Vec4T<Real>);
                ensure_buffer(context, &lane.staging_atoms, item * launch_atoms,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHostMemory);
                PackJob job{xyz, radii, atom_count, frame_blocks,
                            float_upload && !certified ? static_cast<float *>(lane.staging_atoms.mapped) : nullptr,
                            float_upload ? nullptr : lane.staging_atoms.mapped, blocks.data()};
                /* Certified runs take their bounds in double. */
                run_host_blocks(frames * frame_blocks, static_cast<size_t>(frames) * atom_count,
                                certified ? pack_block<double> : pack_block<Real>, &job);
                bool exact = true;
                for (uint32_t frame = 0; frame < frames; ++frame) {
                    Box box = blocks[frame * frame_blocks];
                    for (size_t block = 0; block < frame_blocks; ++block) {
                        const Box &part = blocks[frame * frame_blocks + block];
                        for (int axis = 0; axis < 3; ++axis) {
                            box.low[axis] = std::min(box.low[axis], part.low[axis]);
                            box.high[axis] = std::max(box.high[axis], part.high[axis]);
                        }
                        box.finite = box.finite && part.finite;
                        exact = exact && part.float_exact;
                    }
                    if (!box.finite) throw std::runtime_error("coordinates must be finite");
                    boxes[frame] = box;
                }
                if (!use_fp64 || exact || !float_upload) break;
                float_upload = false;
            }

            /* Common grid: as many of the packed frames as fit the cell
             * limit; the rest go to the next launch. */
            uint32_t dims[3] = {0u, 0u, 0u};
            uint64_t frame_cells = 0;
            double max_coordinate = 0.0;
            for (uint32_t frame = 0; frame < frames; ++frame) {
                uint32_t merged[3], own[3];
                for (int axis = 0; axis < 3; ++axis) {
                    own[axis] = grid_dimension(boxes[frame].low[axis], boxes[frame].high[axis], cell_size);
                    merged[axis] = std::max(dims[axis], own[axis]);
                }
                grid_cells(own);          /* rejects a frame that is too sparse */
                const uint64_t layer = static_cast<uint64_t>(merged[0]) * merged[1];
                if (frame > 0u && (layer > kLaunchCells || layer * merged[2] * (frame + 1u) > kLaunchCells)) {
                    frames = frame;
                    break;
                }
                std::copy(merged, merged + 3, dims);
                frame_cells = grid_cells(dims);
                for (int axis = 0; axis < 3; ++axis) {
                    max_coordinate = std::max(max_coordinate, std::max(std::fabs(boxes[frame].low[axis]),
                                                                       std::fabs(boxes[frame].high[axis])));
                }
            }
            try_frames = static_cast<uint32_t>(std::min<uint64_t>(launch_limit, frames < try_frames
                                                                                    ? frames : 2ull * try_frames));
            for (uint32_t frame = 0; frame < frames; ++frame) {
                const double *const low = boxes[frame].low;
                origins[frame] = certified ? Vec4T<Real>{} : Vec4T<Real>{static_cast<Real>(low[0]),
                                                                         static_cast<Real>(low[1]),
                                                                         static_cast<Real>(low[2]), Real(0)};
            }
            if (certified) {
                ShiftJob job{xyz, atom_count, frame_blocks, boxes.data(),
                             static_cast<float *>(lane.staging_atoms.mapped)};
                run_host_blocks(frames * frame_blocks, static_cast<size_t>(frames) * atom_count, shift_block, &job);
            }

            /* The FP32 shaders form x / cell in float, off by up to 6 u dim
             * for each atom of a pair (u = 2^-24; Vulkan division is good to
             * 2.5 ulp). FASTSASA_CELL_PAD covers that for 1,000 cells to a
             * side; larger grids get wider cells. */
            Real launch_cell = cell_size;
            const uint32_t longest = std::max(dims[0], std::max(dims[1], dims[2]));
            if (!use_fp64 && longest > 1000u) {
                launch_cell = static_cast<Real>(cell_size * (1.0 + 16.0 * FASTSASA_FLOAT_UNIT * longest));
                std::fill(dims, dims + 3, 0u);
                for (uint32_t frame = 0; frame < frames; ++frame) {
                    for (int axis = 0; axis < 3; ++axis) {
                        dims[axis] = std::max(dims[axis], grid_dimension(boxes[frame].low[axis],
                                                                         boxes[frame].high[axis], launch_cell));
                    }
                }
                frame_cells = grid_cells(dims);
            }

            const uint32_t total_atoms = frames * atom_count;
            const uint32_t total_centers = frames * center_count;
            const double extent = static_cast<double>(launch_cell) *
                                  (std::max(dims[0], std::max(dims[1], dims[2])) + 1.0);
            const ParametersT<Real> parameters{
                total_atoms, point_count, total_centers, 0u, dims[0], dims[1], dims[2], atom_count, center_count,
                static_cast<Real>(certified ? 0.0 : probe_radius), launch_cell,
                static_cast<Real>(certified || sr_fp64_hybrid_enabled()
                                      ? certified_margin(extent, max_radius, max_coordinate)
                                      : 1.0e30)};

            int trial = -1;
            const bool use_mask = mask_allowed &&
                                  choose_mask_shader(context, mode, point_count, total_centers, &trial);
            const int program = use_mask ? kProgramMask + mode * kVkMaskMaxWords + static_cast<int>(words) - 1
                                         : kProgramReference + mode * 3 + reference_variant;
            /* Mask centres per dispatch: a frame too large for the parking
             * space takes several, one after the other. */
            const uint64_t group_limit = context->properties.limits.maxComputeWorkGroupCount[0];
            const uint32_t park = static_cast<uint32_t>(std::min<uint64_t>(
                (total_centers + kSrThreads - 1ull) / kSrThreads,
                std::min<uint64_t>(group_limit, kLaunchParkingBytes / (parking * kSrThreads)))) * kSrThreads;

            check_storage_range(context, sizeof(Vec4T<Real>) * launch_atoms, "atom buffer");
            ensure_buffer(context, &lane.atoms, sizeof(Vec4T<Real>) * launch_atoms, kUpload, kDeviceMemory);
            if (float_upload) {
                ensure_buffer(context, &lane.coords, 3u * sizeof(float) * launch_atoms, kUpload, kDeviceMemory);
            }
            ensure_cell_buffers(context, lane, frame_cells * frames, launch_atoms);
            const VkDeviceSize count_bytes = sizeof(uint32_t) * static_cast<VkDeviceSize>(total_centers);
            check_storage_range(context, sizeof(uint32_t) * launch_limit * center_count, "area buffer");
            ensure_buffer(context, &lane.areas, sizeof(uint32_t) * launch_limit * center_count, kReadback,
                          kDeviceMemory);
            ensure_buffer(context, &lane.staging_areas, sizeof(uint32_t) * launch_limit * center_count,
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT, readback_memory_flags(context->physical));
            if (use_mask) {
                ensure_buffer(context, &lane.mask_pending, sizeof(uint64_t) * kMaskPending * words * park, kStorage,
                              kDeviceMemory);
                ensure_buffer(context, &lane.mask_pending_slot, sizeof(uint32_t) * kMaskPending * park, kStorage,
                              kDeviceMemory);
            }
            write_descriptor_set(context, lane, context->points, lane.areas);

            begin_commands(context, lane);
            const bool stamps = profile && context->properties.limits.timestampComputeAndGraphics;
            if (stamps && lane.profile_pool == VK_NULL_HANDLE) {
                VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
                info.queryType = VK_QUERY_TYPE_TIMESTAMP;
                info.queryCount = 5;
                check(vkCreateQueryPool(context->device, &info, nullptr, &lane.profile_pool), "vkCreateQueryPool");
            }
            if (stamps) vkCmdResetQueryPool(lane.command, lane.profile_pool, 0, 5);
            const auto stamp = [&](uint32_t i) {
                if (stamps) {
                    vkCmdWriteTimestamp(lane.command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, lane.profile_pool, i);
                }
            };
            stamp(0);
            if (launch == 0u) record_shared_uploads(context, lane, shared);
            const VkBufferCopy upload{0, 0, (float_upload ? 3u * sizeof(float) : sizeof(Vec4T<Real>)) *
                                                static_cast<VkDeviceSize>(total_atoms)};
            vkCmdCopyBuffer(lane.command, lane.staging_atoms.handle,
                            float_upload ? lane.coords.handle : lane.atoms.handle, 1, &upload);
            /* The origins are read by every invocation, so they live in
             * device memory; they are small enough to travel in the commands. */
            vkCmdUpdateBuffer(lane.command, lane.origins.handle, 0, sizeof(Vec4T<Real>) * frames, origins.data());
            record_counts_clear(lane);
            record_barrier(lane.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            if (float_upload) {
                bind_program(context, lane, use_fp64 ? kProgramWiden64 : kProgramWiden32);
                dispatch_chunked(context, lane.command, parameters,
                                 (static_cast<uint64_t>(total_atoms) + kBinThreads - 1u) / kBinThreads, kBinThreads);
                record_stage_barrier(lane.command);
            }
            stamp(1);
            record_cell_list_build(context, lane, parameters);
            stamp(2);
            bind_program(context, lane, program);
            if (use_mask) {
                context->sr_workgroup_size = kSrThreads;
                for (uint32_t done = 0; done < total_centers;) {
                    if (done > 0u) record_stage_barrier(lane.command);
                    const uint32_t count = std::min(park, total_centers - done);
                    dispatch_chunked(context, lane.command, parameters, (count + kSrThreads - 1u) / kSrThreads,
                                     kSrThreads, done / kSrThreads);
                    done += count;
                }
            } else {
                dispatch_chunked(context, lane.command, parameters,
                                 (static_cast<uint64_t>(total_centers) + context->sr_atoms_per_group - 1u) /
                                     context->sr_atoms_per_group,
                                 context->sr_atoms_per_group);
            }
            stamp(3);
            record_readback(lane, lane.areas, &lane.staging_areas, count_bytes);
            stamp(4);
            lane.first_frame = first;
            lane.frame_count = frames;
            if (trial >= 0) {
                /* A timed launch runs alone. */
                for (uint32_t other = 1; other < lane_count; ++other) {
                    Lane &earlier = context->lanes[(launch + other) % lane_count];
                    if (earlier.in_flight) collect(earlier);
                }
            }
            const auto submitted = Clock::now();
            submit_commands(context, lane);
            if (trial >= 0) {
                check(vkWaitForFences(context->device, 1, &lane.fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
                record_mask_trial(context, trial, use_mask,
                                  !table_upload && context->buffers_created == buffers_before,
                                  std::chrono::duration<double>(Clock::now() - submitted).count(), total_centers);
            }
            if (profile) {
                std::fprintf(stderr, "vk submit frames %u+%u %s: host pack+record %.3f ms, grid %ux%ux%u\n", first,
                             frames, use_mask ? "mask" : "reference",
                             std::chrono::duration<double, std::milli>(submitted - pack_begin).count(), dims[0],
                             dims[1], dims[2]);
            }
            first += frames;
        }
        for (uint32_t other = 0; other < lane_count; ++other) {
            Lane &lane = context->lanes[(launch + other) % lane_count];
            if (lane.in_flight) collect(lane);
        }
        context->error.clear();
        return 0;
    } catch (const std::exception &error) {
        abandon_launches(context);
        context->error = error.what();
        return 1;
    }
}

/*
 * Lee-Richards slices that need more arcs than the shader's local buffer
 * are written as NaN, as are slices of a submission the driver stopped (the
 * slice buffer is prefilled with NaN); those atoms are recomputed here with
 * the CPU reference itself, so FP64 results stay bit-identical to it.
 */
static void
recompute_nan_lee_richards(const double *xyz,
                           const double *radii,
                           uint32_t atom_count,
                           uint32_t slice_count,
                           double probe_radius,
                           const uint32_t *centers,
                           uint32_t center_count,
                           double *sasa)
{
    std::vector<int> pending_slots, pending_atoms;
    std::vector<double> x, y, z, expanded, areas;

    for (uint32_t center = 0; center < center_count; ++center) {
        if (!std::isnan(sasa[center])) continue;
        pending_slots.push_back(static_cast<int>(center));
        pending_atoms.push_back(static_cast<int>(centers[center]));
    }
    if (pending_atoms.empty()) return;
    x.resize(atom_count);
    y.resize(atom_count);
    z.resize(atom_count);
    expanded.resize(atom_count);
    for (uint32_t atom = 0; atom < atom_count; ++atom) {
        x[atom] = xyz[3u * atom];
        y[atom] = xyz[3u * atom + 1u];
        z[atom] = xyz[3u * atom + 2u];
        expanded[atom] = radii[atom] + probe_radius;
    }
    areas.resize(pending_atoms.size());
    if (fastsasa_cpu_lee_richards_centers(static_cast<int>(atom_count), static_cast<int>(slice_count),
                                          x.data(), y.data(), z.data(), expanded.data(), 0,
                                          pending_atoms.data(), static_cast<int>(pending_atoms.size()),
                                          areas.data()) != 0) {
        throw std::runtime_error("host Lee-Richards recompute failed");
    }
    for (size_t i = 0; i < pending_slots.size(); ++i) sasa[pending_slots[i]] = areas[i];
}

/* Target GPU time per submission for Lee-Richards slices, well below the
 * driver watchdogs (amdgpu resets a ring after about 2-10 s and reports no
 * error), and the smallest first submission when nothing has been measured. */
constexpr double kLrSubmitSeconds = 0.1;
constexpr uint64_t kLrFirstSubmitGroups = 256;

/* Records the Lee-Richards slice dispatch into the open command buffer, but
 * splits it over several queue submissions when one would run long: each
 * submission is sized from the throughput measured on this device, and every
 * one but the last is submitted and waited for here, leaving the command
 * buffer open after the final part. Fast GPUs end up with one or two
 * submissions per frame; slow ones (integrated GPUs in FP64) stay under the
 * watchdog. Results do not depend on the split. */
template <typename Real>
void record_lee_richards_slices(fastsasa_vk_context *context,
                                Lane &lane,
                                const ParametersT<Real> &parameters,
                                uint64_t total_groups)
{
    const bool use_fp64 = std::is_same<Real, double>::value;
    double &rate = context->lr_groups_per_second[use_fp64 ? 1 : 0];
    uint64_t done = 0;

    for (;;) {
        uint64_t groups = total_groups - done;
        if (rate > 0.0) {
            groups = std::min<uint64_t>(groups, std::max<uint64_t>(
                kLrFirstSubmitGroups, static_cast<uint64_t>(rate * kLrSubmitSeconds)));
        } else {
            groups = std::min<uint64_t>(groups, kLrFirstSubmitGroups);
        }
        bind_program(context, lane, use_fp64 ? kProgramLr64 : kProgramLr32);
        dispatch_chunked(context, lane.command, parameters, groups, kSrThreads, done);
        done += groups;
        if (done >= total_groups) return;

        const auto start = std::chrono::steady_clock::now();
        submit_commands(context, lane);
        wait_for_lane(context, lane);
        const double seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        /* The first submission also carries the uploads and the cell list,
         * so this rate errs low, which only makes later parts shorter. A
         * part too short to time grows the next one sixteenfold. */
        const double measured = static_cast<double>(groups) / std::max(seconds, 1.0e-6);
        rate = seconds >= 1.0e-3 ? measured : std::max(rate, 16.0 * groups / kLrSubmitSeconds);

        begin_commands(context, lane);
        /* Make the earlier submissions' buffer writes (cell list, slices)
         * visible to this one. */
        record_barrier(lane.command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
}

/* One frame's atom records and grid in lane 0, for the calculations that
 * take frames one at a time. */
struct FrameGrid {
    uint32_t dims[3];
    double low[3];
    double cell_size;
};

template <typename Real, typename Coordinate>
FrameGrid stage_single_frame(fastsasa_vk_context *context,
                             Lane &lane,
                             const Coordinate &coordinate,
                             const double *radii,
                             uint32_t atom_count,
                             double probe_radius)
{
    const VkDeviceSize atom_bytes = sizeof(Vec4T<Real>) * static_cast<VkDeviceSize>(atom_count);
    check_storage_range(context, atom_bytes, "atom buffer");
    ensure_buffer(context, &lane.staging_atoms, atom_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, kHostMemory);
    ensure_buffer(context, &lane.atoms, atom_bytes, kUpload, kDeviceMemory);
    ensure_buffer(context, &lane.origins, sizeof(Vec4T<Real>), kUpload, kDeviceMemory);

    Vec4T<Real> *const records = static_cast<Vec4T<Real> *>(lane.staging_atoms.mapped);
    const Real infinity = std::numeric_limits<Real>::infinity();
    Real low[3] = {infinity, infinity, infinity};
    Real high[3] = {-infinity, -infinity, -infinity};
    Real max_radius = Real(0);
    for (uint32_t atom = 0; atom < atom_count; ++atom) {
        const Real position[3] = {static_cast<Real>(coordinate(atom, 0)), static_cast<Real>(coordinate(atom, 1)),
                                  static_cast<Real>(coordinate(atom, 2))};
        const Real radius = static_cast<Real>(radii[atom]);
        if (!std::isfinite(position[0]) || !std::isfinite(position[1]) || !std::isfinite(position[2]) ||
            !std::isfinite(radius) || !(radius > Real(0))) {
            throw std::runtime_error("coordinates and radii must be finite; radii must be positive");
        }
        records[atom] = {position[0], position[1], position[2], radius};
        for (int axis = 0; axis < 3; ++axis) {
            low[axis] = std::min(low[axis], position[axis]);
            high[axis] = std::max(high[axis], position[axis]);
        }
        max_radius = std::max(max_radius, radius + static_cast<Real>(probe_radius));
    }

    FrameGrid grid{};
    const Real cell_size = Real(2.0 * FASTSASA_CELL_PAD) * max_radius;
    grid.cell_size = cell_size;
    for (int axis = 0; axis < 3; ++axis) {
        grid.low[axis] = low[axis];
        grid.dims[axis] = grid_dimension(low[axis], high[axis], grid.cell_size);
    }
    ensure_cell_buffers(context, lane, grid_cells(grid.dims), atom_count);
    return grid;
}

/* Records the uploads of stage_single_frame() and the shared inputs, the
 * cell-list build, and nothing else. */
template <typename Real>
void record_single_frame(fastsasa_vk_context *context,
                         Lane &lane,
                         const SharedLayout &shared,
                         const FrameGrid &grid,
                         const ParametersT<Real> &parameters)
{
    const Vec4T<Real> origin{static_cast<Real>(grid.low[0]), static_cast<Real>(grid.low[1]),
                             static_cast<Real>(grid.low[2]), Real(0)};
    record_shared_uploads(context, lane, shared);
    vkCmdUpdateBuffer(lane.command, lane.origins.handle, 0, sizeof(origin), &origin);
    const VkBufferCopy atoms{0, 0, sizeof(Vec4T<Real>) * static_cast<VkDeviceSize>(parameters.atom_count)};
    vkCmdCopyBuffer(lane.command, lane.staging_atoms.handle, lane.atoms.handle, 1, &atoms);
    record_counts_clear(lane);
    record_barrier(lane.command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    record_cell_list_build(context, lane, parameters);
}

/* Lee-Richards for one frame. */
template <typename Real>
int calculate_lee_richards(fastsasa_vk_context *context,
                           const double *xyz,
                           const double *radii,
                           uint32_t atom_count,
                           uint32_t slice_count,
                           double probe_radius,
                           const uint32_t *requested_centers,
                           uint32_t center_count,
                           double *sasa)
{
    if (context == nullptr || xyz == nullptr || radii == nullptr || sasa == nullptr || atom_count == 0 ||
        atom_count > kMaxAtoms || slice_count == 0 || center_count == 0 || !std::isfinite(probe_radius) ||
        probe_radius < 0.0) {
        if (context != nullptr) context->error = "invalid Lee-Richards arguments";
        return 1;
    }
    try {
        const bool use_fp64 = std::is_same<Real, double>::value;
        Lane &lane = context->lanes[0];
        const std::vector<uint32_t> centers = center_list(requested_centers, center_count, atom_count);
        const FrameGrid grid = stage_single_frame<Real>(
            context, lane, [xyz](uint32_t atom, int axis) { return xyz[3u * static_cast<size_t>(atom) + axis]; },
            radii, atom_count, probe_radius);
        const SharedLayout shared = stage_shared<Real>(context, nullptr, 0, centers, radii, atom_count,
                                                       probe_radius, false);
        const uint64_t slices = static_cast<uint64_t>(center_count) * slice_count;
        const VkDeviceSize area_bytes = sizeof(Real) * static_cast<VkDeviceSize>(center_count);
        check_storage_range(context, sizeof(Real) * slices, "slice buffer");
        ensure_buffer(context, &context->lr_slices, sizeof(Real) * slices, kUpload, kDeviceMemory);
        ensure_buffer(context, &lane.areas, area_bytes, kReadback, kDeviceMemory);
        ensure_buffer(context, &lane.staging_areas, area_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      readback_memory_flags(context->physical));
        write_descriptor_set(context, lane, context->lr_slices, lane.areas);

        const ParametersT<Real> parameters{
            atom_count, slice_count, center_count, 0u, grid.dims[0], grid.dims[1], grid.dims[2], atom_count,
            center_count, static_cast<Real>(probe_radius), static_cast<Real>(grid.cell_size), Real(0)};
        begin_commands(context, lane);
        /* Every slice starts as all-ones bits (NaN in FP32 and FP64), so
         * a slice whose submission never ran (a driver reset that still
         * reports success) cannot pass as a real area: its atom is
         * recomputed on the host (or the readback check fails the call). */
        vkCmdFillBuffer(lane.command, context->lr_slices.handle, 0, VK_WHOLE_SIZE, 0xFFFFFFFFu);
        record_single_frame(context, lane, shared, grid, parameters);
        record_lee_richards_slices(context, lane, parameters, (slices + kSrThreads - 1u) / kSrThreads);
        record_stage_barrier(lane.command);
        bind_program(context, lane, use_fp64 ? kProgramLrReduce64 : kProgramLrReduce32);
        dispatch_chunked(context, lane.command, parameters,
                         (static_cast<uint64_t>(center_count) + kSrThreads - 1u) / kSrThreads, kSrThreads);
        record_readback(lane, lane.areas, &lane.staging_areas, area_bytes);
        submit_commands(context, lane);
        wait_for_lane(context, lane);

        const Real *areas = static_cast<const Real *>(lane.staging_areas.mapped);
        require_readback(areas, center_count);
        finish_counts(lane);
        for (uint32_t center = 0; center < center_count; ++center) {
            sasa[center] = static_cast<double>(areas[center]);
        }
        recompute_nan_lee_richards(xyz, radii, atom_count, slice_count, probe_radius,
                                   centers.data(), center_count, sasa);
        context->error.clear();
        return 0;
    } catch (const std::exception &error) {
        abandon_launches(context);
        context->error = error.what();
        return 1;
    }
}

/* Lee-Richards frames run one at a time so each can be split into short
 * submissions (see record_lee_richards_slices); the work per frame dwarfs
 * what batching would save. */
template <typename Real>
int calculate_lee_richards_frames(fastsasa_vk_context *context,
                                  const double *frame_xyz,
                                  const double *radii,
                                  uint32_t frame_count,
                                  uint32_t atom_count,
                                  uint32_t slice_count,
                                  double probe_radius,
                                  const uint32_t *requested_centers,
                                  uint32_t center_count,
                                  double *frame_sasa)
{
    if (context == nullptr || frame_xyz == nullptr || frame_sasa == nullptr || frame_count == 0) {
        if (context != nullptr) context->error = "invalid frame arguments";
        return 1;
    }
    for (uint32_t frame = 0; frame < frame_count; ++frame) {
        if (calculate_lee_richards<Real>(context, frame_xyz + 3u * static_cast<size_t>(frame) * atom_count,
                                         radii, atom_count, slice_count, probe_radius, requested_centers,
                                         center_count,
                                         frame_sasa + static_cast<size_t>(frame) * center_count) != 0) {
            return 1;
        }
    }
    return 0;
}

/*
 * FP64-only host dispatch for VMD-style surface-point export. Every atom is
 * its own centre - there is no compact-centre concept for this path, every
 * calc atom's surface points are wanted - and the output is the full
 * per-point exposed/buried mask (matching fastsasa_cpu_exposed_points()'s
 * layout exactly: exposed[atom * point_count + point]), not a reduced area.
 * It shares the cell-list build and staging helpers of the other
 * calculations, so the grid construction cannot silently drift apart.
 */
int calculate_exposed_points(fastsasa_vk_context *context,
                             const double *xyz,
                             const double *x,
                             const double *y,
                             const double *z,
                             const double *radii,
                             uint32_t atom_count,
                             const double *sphere_xyz,
                             uint32_t point_count,
                             double probe_radius,
                             unsigned char *exposed)
{
    if (context == nullptr || radii == nullptr ||
        (xyz == nullptr && (x == nullptr || y == nullptr || z == nullptr)) ||
        sphere_xyz == nullptr || exposed == nullptr || atom_count == 0 || atom_count > kMaxAtoms ||
        point_count == 0 || !std::isfinite(probe_radius) || probe_radius < 0.0) {
        if (context != nullptr) context->error = "invalid exposed-point arguments";
        return 1;
    }
    if (!fastsasa_vk_supports_fp64(context)) {
        context->error = "Vulkan device does not support shaderFloat64; surface-point "
                         "export falls back to the CPU backend";
        return 1;
    }

    try {
        Lane &lane = context->lanes[0];
        const std::vector<uint32_t> centers = center_list(nullptr, atom_count, atom_count);
        const double *const planar[3] = {x, y, z};
        const FrameGrid grid = stage_single_frame<double>(
            context, lane,
            [xyz, &planar](uint32_t atom, int axis) {
                return xyz != nullptr ? xyz[3u * static_cast<size_t>(atom) + axis] : planar[axis][atom];
            },
            radii, atom_count, probe_radius);
        const SharedLayout shared = stage_shared<double>(context, sphere_xyz, point_count, centers, radii,
                                                         atom_count, probe_radius, false);
        const VkDeviceSize exposed_bytes = sizeof(uint32_t) *
            static_cast<VkDeviceSize>(atom_count) * static_cast<VkDeviceSize>(point_count);
        check_storage_range(context, exposed_bytes, "exposed-point buffer");
        ensure_buffer(context, &context->exposed_points, exposed_bytes, kReadback, kDeviceMemory);
        ensure_buffer(context, &context->staging_exposed_points, exposed_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      readback_memory_flags(context->physical));
        write_descriptor_set(context, lane, context->points, context->exposed_points);

        const ParametersT<double> parameters{
            atom_count, point_count, atom_count, 0u, grid.dims[0], grid.dims[1], grid.dims[2], atom_count,
            atom_count, probe_radius, grid.cell_size,
            sr_hybrid_margin(grid.cell_size, grid.dims[0], grid.dims[1], grid.dims[2])};
        begin_commands(context, lane);
        record_single_frame(context, lane, shared, grid, parameters);
        bind_program(context, lane, kProgramExposed);
        /* One workgroup per atom, matching the non-subgroup SR dispatch
         * geometry exactly (indices_per_group=1). */
        dispatch_chunked(context, lane.command, parameters, atom_count, 1u);
        record_readback(lane, context->exposed_points, &context->staging_exposed_points, exposed_bytes);
        submit_commands(context, lane);
        wait_for_lane(context, lane);

        const size_t total_points = static_cast<size_t>(atom_count) * point_count;
        FlagJob job{static_cast<const uint32_t *>(context->staging_exposed_points.mapped), exposed, total_points,
                    {false}};
        run_host_blocks((total_points + kHostBlock - 1u) / kHostBlock, total_points, flag_block, &job);
        if (job.unfinished) throw_unfinished();
        finish_counts(lane);
        context->error.clear();
        return 0;
    } catch (const std::exception &error) {
        abandon_launches(context);
        context->error = error.what();
        return 1;
    }
}

} // namespace

namespace {
thread_local std::string create_error;
} // namespace

extern "C" int fastsasa_vk_context_create(fastsasa_vk_context **output, int device_index)
{
    if (output == nullptr) return 1;
    *output = nullptr;
    fastsasa_vk_context *context = nullptr;
    try {
        context = new fastsasa_vk_context();
        initialize(context, device_index);
        *output = context;
        create_error.clear();
        return 0;
    } catch (const std::exception &error) {
        try {
            create_error = error.what();
        } catch (...) {
        }
        if (context != nullptr) fastsasa_vk_context_free(context);
        return 1;
    } catch (...) {
        if (context != nullptr) fastsasa_vk_context_free(context);
        return 1;
    }
}

extern "C" const char *fastsasa_vk_create_error(void)
{
    return create_error.c_str();
}

extern "C" void fastsasa_vk_context_free(fastsasa_vk_context *context)
{
    if (context == nullptr) return;
    if (context->device != VK_NULL_HANDLE) vkDeviceWaitIdle(context->device);
    for (Buffer *buffer : {&context->mask_params, &context->mask_table, &context->staging_mask_table,
                           &context->points, &context->centers, &context->atom_radii, &context->shadow_r2,
                           &context->staging_shared, &context->lr_slices, &context->exposed_points,
                           &context->staging_exposed_points, &context->placeholder}) {
        destroy_buffer(context, buffer);
    }
    for (fastsasa_vk_context::Lane &lane : context->lanes) {
        for (Buffer *buffer : {&lane.atoms, &lane.coords, &lane.origins, &lane.heads, &lane.next, &lane.cell_counts,
                               &lane.atoms_shadow_sorted, &lane.areas, &lane.mask_pending, &lane.mask_pending_slot,
                               &lane.staging_atoms, &lane.staging_areas}) {
            destroy_buffer(context, buffer);
        }
        if (lane.fence != VK_NULL_HANDLE) vkDestroyFence(context->device, lane.fence, nullptr);
        if (lane.profile_pool != VK_NULL_HANDLE) vkDestroyQueryPool(context->device, lane.profile_pool, nullptr);
    }
    for (VkPipeline created : context->pipelines) {
        if (created != VK_NULL_HANDLE) vkDestroyPipeline(context->device, created, nullptr);
    }
    if (context->command_pool != VK_NULL_HANDLE)
        vkDestroyCommandPool(context->device, context->command_pool, nullptr);
    if (context->pipeline_layout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(context->device, context->pipeline_layout, nullptr);
    if (context->descriptor_pool != VK_NULL_HANDLE)
        vkDestroyDescriptorPool(context->device, context->descriptor_pool, nullptr);
    if (context->descriptor_layout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(context->device, context->descriptor_layout, nullptr);
    if (context->device != VK_NULL_HANDLE) vkDestroyDevice(context->device, nullptr);
    if (context->instance != VK_NULL_HANDLE) vkDestroyInstance(context->instance, nullptr);
    delete context;
}

extern "C" const char *fastsasa_vk_device_name(const fastsasa_vk_context *context)
{
    return context == nullptr ? "" : context->properties.deviceName;
}

extern "C" const char *fastsasa_vk_last_error(const fastsasa_vk_context *context)
{
    return context == nullptr ? "invalid Vulkan context" : context->error.c_str();
}

extern "C" uint32_t fastsasa_vk_subgroup_size(const fastsasa_vk_context *context)
{
    return context == nullptr ? 0u : context->subgroup_size;
}

extern "C" uint32_t fastsasa_vk_sr_workgroup_size(const fastsasa_vk_context *context)
{
    return context == nullptr ? 0u : context->sr_workgroup_size;
}

extern "C" int fastsasa_vk_supports_fp64(const fastsasa_vk_context *context)
{
    const char *disabled = std::getenv("FASTSASA_TEST_VULKAN_NO_FP64");

    if (disabled != nullptr && disabled[0] != '\0' &&
        std::strcmp(disabled, "0") != 0) {
        return 0;
    }
    return context != nullptr && context->shader_float64 ? 1 : 0;
}

extern "C" int fastsasa_vk_supports_fp64_sr(const fastsasa_vk_context *context)
{
    /* With FP64 shaders or, without them, the certified FP32 ones. */
    return context != nullptr ? 1 : 0;
}

static int require_precision(fastsasa_vk_context *context, int use_fp64)
{
    if (context == nullptr) return 0;
    /* fastsasa_vk_supports_fp64 also honors the FP64 test override, so direct
     * backend calls and fastsasa_context_set_precision gate identically. */
    if (use_fp64 && !fastsasa_vk_supports_fp64(context)) {
        context->error = "Vulkan device does not support shaderFloat64; use FP32 or the CPU backend";
        return 0;
    }
    return 1;
}

/* Whether an FP64 Shrake-Rupley run takes the certified FP32 shaders:
 * always without shaderFloat64; otherwise only on request
 * (FASTSASA_VK_SR_FP64=certified). */
static bool certified_fp64(const fastsasa_vk_context *context)
{
    if (!fastsasa_vk_supports_fp64(context)) return true;
    const char *value = std::getenv("FASTSASA_VK_SR_FP64");
    return value != nullptr && std::strcmp(value, "certified") == 0;
}

static int shrake_rupley(fastsasa_vk_context *context,
                         const double *frame_xyz,
                         const double *radii,
                         uint32_t frame_count,
                         uint32_t atom_count,
                         const double *sphere_xyz,
                         uint32_t point_count,
                         double probe_radius,
                         const uint32_t *center_indices,
                         uint32_t center_count,
                         int use_fp64,
                         double *frame_sasa)
{
    if (context == nullptr) return 1;
    if (use_fp64 && !certified_fp64(context)) {
        return calculate_shrake_rupley<double>(context, frame_xyz, radii, frame_count, atom_count, sphere_xyz,
                                               point_count, probe_radius, center_indices, center_count,
                                               frame_sasa, false);
    }
    return calculate_shrake_rupley<float>(context, frame_xyz, radii, frame_count, atom_count, sphere_xyz,
                                          point_count, probe_radius, center_indices, center_count,
                                          frame_sasa, use_fp64 != 0);
}

static int lee_richards(fastsasa_vk_context *context,
                        const double *frame_xyz,
                        const double *radii,
                        uint32_t frame_count,
                        uint32_t atom_count,
                        uint32_t slice_count,
                        double probe_radius,
                        const uint32_t *center_indices,
                        uint32_t center_count,
                        int use_fp64,
                        double *frame_sasa)
{
    if (!require_precision(context, use_fp64)) return 1;
    return use_fp64
        ? calculate_lee_richards_frames<double>(context, frame_xyz, radii, frame_count, atom_count, slice_count,
                                                probe_radius, center_indices, center_count, frame_sasa)
        : calculate_lee_richards_frames<float>(context, frame_xyz, radii, frame_count, atom_count, slice_count,
                                               probe_radius, center_indices, center_count, frame_sasa);
}

extern "C" int fastsasa_vk_sr(fastsasa_vk_context *context,
                             const double *xyz,
                             const double *radii,
                             uint32_t atom_count,
                             const double *sphere_xyz,
                             uint32_t point_count,
                             double probe_radius,
                             int use_fp64,
                             double *sasa)
{
    return shrake_rupley(context, xyz, radii, 1u, atom_count, sphere_xyz, point_count, probe_radius,
                         nullptr, atom_count, use_fp64, sasa);
}

extern "C" int fastsasa_vk_sr_exposed_points(fastsasa_vk_context *context,
                                            const double *xyz,
                                            const double *x,
                                            const double *y,
                                            const double *z,
                                            const double *radii,
                                            uint32_t atom_count,
                                            const double *sphere_xyz,
                                            uint32_t point_count,
                                            double probe_radius,
                                            unsigned char *exposed)
{
    return calculate_exposed_points(context, xyz, x, y, z, radii, atom_count,
                                    sphere_xyz, point_count, probe_radius, exposed);
}

extern "C" int fastsasa_vk_sr_centers(fastsasa_vk_context *context,
                                     const double *xyz,
                                     const double *radii,
                                     uint32_t atom_count,
                                     const double *sphere_xyz,
                                     uint32_t point_count,
                                     double probe_radius,
                                     const uint32_t *center_indices,
                                     uint32_t center_count,
                                     int use_fp64,
                                     double *sasa)
{
    if (center_indices == nullptr) {
        if (context != nullptr) context->error = "center_indices is null";
        return 1;
    }
    return shrake_rupley(context, xyz, radii, 1u, atom_count, sphere_xyz, point_count, probe_radius,
                         center_indices, center_count, use_fp64, sasa);
}

extern "C" int fastsasa_vk_lee_richards(fastsasa_vk_context *context,
                                       const double *xyz,
                                       const double *radii,
                                       uint32_t atom_count,
                                       uint32_t slice_count,
                                       double probe_radius,
                                       int use_fp64,
                                       double *sasa)
{
    return lee_richards(context, xyz, radii, 1u, atom_count, slice_count, probe_radius,
                        nullptr, atom_count, use_fp64, sasa);
}

extern "C" int fastsasa_vk_lee_richards_centers(fastsasa_vk_context *context,
                                               const double *xyz,
                                               const double *radii,
                                               uint32_t atom_count,
                                               uint32_t slice_count,
                                               double probe_radius,
                                               const uint32_t *center_indices,
                                               uint32_t center_count,
                                               int use_fp64,
                                               double *sasa)
{
    if (center_indices == nullptr) {
        if (context != nullptr) context->error = "center_indices is null";
        return 1;
    }
    return lee_richards(context, xyz, radii, 1u, atom_count, slice_count, probe_radius,
                        center_indices, center_count, use_fp64, sasa);
}

extern "C" int fastsasa_vk_sr_frames(fastsasa_vk_context *context,
                                    const double *frame_xyz,
                                    const double *radii,
                                    uint32_t frame_count,
                                    uint32_t atom_count,
                                    const double *sphere_xyz,
                                    uint32_t point_count,
                                    double probe_radius,
                                    int use_fp64,
                                    double *frame_sasa)
{
    return shrake_rupley(context, frame_xyz, radii, frame_count, atom_count, sphere_xyz, point_count, probe_radius,
                         nullptr, atom_count, use_fp64, frame_sasa);
}

extern "C" int fastsasa_vk_sr_center_frames(fastsasa_vk_context *context,
                                           const double *frame_xyz,
                                           const double *radii,
                                           uint32_t frame_count,
                                           uint32_t atom_count,
                                           const double *sphere_xyz,
                                           uint32_t point_count,
                                           double probe_radius,
                                           const uint32_t *center_indices,
                                           uint32_t center_count,
                                           int use_fp64,
                                           double *frame_sasa)
{
    if (center_indices == nullptr) {
        if (context != nullptr) context->error = "center_indices is null";
        return 1;
    }
    return shrake_rupley(context, frame_xyz, radii, frame_count, atom_count, sphere_xyz, point_count, probe_radius,
                         center_indices, center_count, use_fp64, frame_sasa);
}

extern "C" int fastsasa_vk_lee_richards_center_frames(fastsasa_vk_context *context,
                                                     const double *frame_xyz,
                                                     const double *radii,
                                                     uint32_t frame_count,
                                                     uint32_t atom_count,
                                                     uint32_t slice_count,
                                                     double probe_radius,
                                                     const uint32_t *center_indices,
                                                     uint32_t center_count,
                                                     int use_fp64,
                                                     double *frame_sasa)
{
    if (center_indices == nullptr) {
        if (context != nullptr) context->error = "center_indices is null";
        return 1;
    }
    return lee_richards(context, frame_xyz, radii, frame_count, atom_count, slice_count, probe_radius,
                        center_indices, center_count, use_fp64, frame_sasa);
}

extern "C" int fastsasa_vk_lee_richards_frames(fastsasa_vk_context *context,
                                              const double *frame_xyz,
                                              const double *radii,
                                              uint32_t frame_count,
                                              uint32_t atom_count,
                                              uint32_t slice_count,
                                              double probe_radius,
                                              int use_fp64,
                                              double *frame_sasa)
{
    return lee_richards(context, frame_xyz, radii, frame_count, atom_count, slice_count, probe_radius,
                        nullptr, atom_count, use_fp64, frame_sasa);
}
