#include "compute.h"
#include "gpu_policy.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <inttypes.h>

#define MAX_TIMESTAMPS 8192
#define EXTRA_COMMANDS 25  /* modes 25/26: dedicated short prefill tails */

typedef struct { uint64_t device; uint32_t bytes, host; } TransferSpan;

/* One host-visible storage arena. The caller owns offsets (in 32-bit words)
 * and records its dispatch sequence once, then updates inputs and replays it. */
struct Compute {
    int owns_device, profile_mode, recording_mode, wave32, rdna4, int8_coop;
    int memory_budget, memory_trace, memory_guard, host_staging;
    uint64_t memory_reserve;
    VkInstance instance;
    VkDevice device;
    VkQueue queue, sparse_queue;
    VkPhysicalDevice gpu;
    uint32_t bytes, mapped_bytes, family;
    VkBuffer local_buffer, workspace;
    VkDeviceMemory workspace_memory;
    uint32_t workspace_bytes;
    /* Last allocated sizes, tracked for CITRON_MEMORY_TRACE lifecycle reporting. */
    uint64_t memory_size, local_size, sparse_host_size, workspace_mem_bytes;
    int owns_workspace, borrows_local;
    const char *memory_label, *local_label;
    uint32_t private_mask, shared_mask;
    VkDeviceMemory local_memory, sparse_host_memory;
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    TransferSpan *spans;
    uint32_t span_count, host_table_bytes, host_table_offset, bindings;
    int invalid_transfer;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipelines[256];
    uint32_t pipeline_count;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkCommandPool commands;
    VkCommandBuffer cmd, decode_cmd, prompt_cmd, extra[EXTRA_COMMANDS];
    VkQueryPool timers;
    float timestamp_ns;
    uint32_t timed_dispatches;
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
};

/* Free one tracked allocation and report it under the category used at
 * allocation time, after the memory is actually returned to the driver. */
static void free_tracked(Compute *c, VkDeviceMemory memory, uint64_t bytes, const char *label) {
    if (!memory) return;
    vkFreeMemory(c->device, memory, NULL);
    if (c->memory_trace && bytes && label)
        fprintf(stderr, "citron memory freed %s: bytes=%" PRIu64 "\n", label, bytes);
}

void citron_free(Compute *c) {
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        vkDestroyQueryPool(c->device, c->timers, NULL);
        vkDestroyCommandPool(c->device, c->commands, NULL);
        vkDestroyDescriptorPool(c->device, c->descriptors, NULL);
        for (uint32_t i = 0; i < c->pipeline_count; ++i)
            vkDestroyPipeline(c->device, c->pipelines[i], NULL);
        vkDestroyPipelineLayout(c->device, c->layout, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->set_layout, NULL);
        if (c->mapped) vkUnmapMemory(c->device, c->memory);
        if (c->owns_workspace) {
            vkDestroyBuffer(c->device, c->workspace, NULL);
            free_tracked(c, c->workspace_memory, c->workspace_mem_bytes, "workspace");
        }
        if (!c->borrows_local) vkDestroyBuffer(c->device, c->local_buffer, NULL);
        free_tracked(c, c->local_memory, c->local_size, c->local_label);
        free_tracked(c, c->sparse_host_memory, c->sparse_host_size, "sparse-host-kv");
        vkDestroyBuffer(c->device, c->buffer, NULL);
        free_tracked(c, c->memory, c->memory_size, c->memory_label);
        if (c->owns_device) vkDestroyDevice(c->device, NULL);
    }
    if (c->owns_device && c->instance) vkDestroyInstance(c->instance, NULL);
    free(c->spans);
    free(c);
}

void citron_workspace_masks(Compute *c, uint32_t private_mask, uint32_t shared_mask) {
    c->private_mask = private_mask;
    c->shared_mask = shared_mask;
}

static int add_pipeline(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values, int wave32) {
    if (c->pipeline_count == sizeof(c->pipelines)/sizeof(c->pipelines[0]) || count > 2) return VK_ERROR_TOO_MANY_OBJECTS;
    VkSpecializationMapEntry entries[5] = {{0,0,4},{1,4,4}};
    uint32_t data[5] = {0};
    if (count) memcpy(data, values, count*sizeof(*data));
    if (c->workspace_bytes) {
        entries[count] = (VkSpecializationMapEntry){2, count*4, 4};
        data[count++] = c->private_mask;
        entries[count] = (VkSpecializationMapEntry){3, count*4, 4};
        data[count++] = c->shared_mask;
    }
    if (wave32 && c->rdna4) {
        /* Match qwen4_fragments.glsl; leave every gfx11 default unchanged. */
        entries[count] = (VkSpecializationMapEntry){4, count*4, 4};
        data[count++] = 1;
    }
    VkSpecializationInfo spec = {count, entries, count*4, data};
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = length, .pCode = code};
    VkShaderModule shader;
    VkResult rc = vkCreateShaderModule(c->device, &sm, NULL, &shader);
    if (rc != VK_SUCCESS) return rc;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = 32};
    VkComputePipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = c->layout, .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = wave32 && c->wave32 ? &wave : NULL, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main", .pSpecializationInfo = count ? &spec : NULL}};
    rc = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pi, NULL, &c->pipelines[c->pipeline_count]);
    vkDestroyShaderModule(c->device, shader, NULL);
    if (rc == VK_SUCCESS) ++c->pipeline_count;
    return rc;
}

int citron_add_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 0);
}

int citron_add_wave32_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 1);
}

int citron_add_matrix_kernel(Compute *c, const uint32_t *code, size_t length, int single_wave) {
    uint32_t size = c->wave32 ? 32 : 64;
    return add_pipeline(c, code, length, single_wave ? 1 : 0, &size, 1);
}

int citron_add_kernel(Compute *c, const uint32_t *code, size_t length) {
    return citron_add_variant(c, code, length, 0, NULL);
}

#define CHECK(call) do { rc = (call); if (rc != VK_SUCCESS) goto fail; } while (0)
/* Optional actual-heap guard, including transient staging allocations.
 * Budget is a driver estimate, not a reservation or guarantee of residency. */
static VkResult allocate_tracked(Compute *c, const VkMemoryAllocateInfo *info, VkDeviceMemory *out, const char *label, uint64_t *recorded) {
    if (!c->memory_trace && !c->memory_guard)
        return vkAllocateMemory(c->device, info, NULL, out);
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
        .pNext = c->memory_budget ? &budget : NULL};
    vkGetPhysicalDeviceMemoryProperties2(c->gpu, &props);
    const VkMemoryType *type = &props.memoryProperties.memoryTypes[info->memoryTypeIndex];
    uint32_t heap = type->heapIndex;
    int local = !!(props.memoryProperties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT);
    uint64_t available = budget.heapBudget[heap] > budget.heapUsage[heap] ? budget.heapBudget[heap]-budget.heapUsage[heap] : 0;
    if (c->memory_trace)
        fprintf(stderr, "citron memory %s: bytes=%" PRIu64 " heap=%u local=%d type_flags=0x%x budget_known=%d usage=%" PRIu64 " budget=%" PRIu64 "\n",
            label,(uint64_t)info->allocationSize,heap,local,type->propertyFlags,c->memory_budget,
            (uint64_t)budget.heapUsage[heap],(uint64_t)budget.heapBudget[heap]);
    uint64_t reserve = local ? c->memory_reserve : 0;
    int guarded = local || !strcmp(label,"sparse-host-kv");
    if (c->memory_guard && guarded && (reserve > available || info->allocationSize > available-reserve)) {
        fprintf(stderr, "citron memory guard: %s allocation of %" PRIu64 " bytes exceeds available %" PRIu64 " minus reserve %" PRIu64 "\n",
            label,(uint64_t)info->allocationSize,available,reserve);
        if (c->memory_trace)
            fprintf(stderr, "citron memory %s: guard rejected bytes=%" PRIu64 "\n", label,(uint64_t)info->allocationSize);
        return CITRON_GUARD_REJECTED;
    }
    VkResult rc = vkAllocateMemory(c->device, info, NULL, out);
    if (c->memory_trace)
        fprintf(stderr, "citron memory %s: %s bytes=%" PRIu64 " status=%d\n", label,
            rc == VK_SUCCESS ? "allocated" : "allocation failed",(uint64_t)info->allocationSize,rc);
    if (rc == VK_SUCCESS && recorded) *recorded = info->allocationSize;
    return rc;
}

static VkResult create_mapped_buffer(Compute *c,uint32_t bytes,int transfer) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i=mem.memoryTypeCount;
    int best=-1;
    for (uint32_t j=0;j<mem.memoryTypeCount;j++) {
        VkMemoryPropertyFlags properties=mem.memoryTypes[j].propertyFlags;
        if (!(req.memoryTypeBits & (1u<<j)) || (properties & flags)!=flags) continue;
        int local=(properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)!=0;
        int cached=(properties & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)!=0;
        /* Explicit host-only upload staging reduces transient VRAM duplication.
         * Resident allocations remain device-local. Do not use for mapped-only diagnostics. */
        if (!transfer && c->host_staging && (local ||
            (mem.memoryHeaps[mem.memoryTypes[j].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT))) continue;
        // The resident buffer handles GPU arithmetic. Readback spans also
        // carry tens of KiB of features per accepted token back to the CPU.
        int score=transfer ? 2*cached + !local : local;
        if (score>best) { i=j; best=score; }
    }
    if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    c->memory_label = transfer ? "transfer" : "mapped";
    CHECK(allocate_tracked(c, &alloc, &c->memory, c->memory_label, &c->memory_size));
    CHECK(vkBindBufferMemory(c->device, c->buffer, c->memory, 0));
    c->mapped_bytes = bytes;
    CHECK(vkMapMemory(c->device, c->memory, 0, bytes, 0, &c->mapped));
    return VK_SUCCESS;
fail:
    return rc;
}

static CitronGpuClass classify_gpu(const VkPhysicalDeviceProperties *props) {
    return citron_classify_gpu(props->vendorID, props->deviceID,
                               props->deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
                               props->deviceName);
}

static VkResult select_gpu(VkInstance instance, int index, VkPhysicalDevice *gpu,
                           VkPhysicalDeviceProperties *props, char *error) {
    VkResult rc;
    do {
        uint32_t count = 0;
        rc = vkEnumeratePhysicalDevices(instance, &count, NULL);
        if (rc != VK_SUCCESS) return rc;
        if (!count) break;
        VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
        if (!devices) return VK_ERROR_OUT_OF_HOST_MEMORY;
        rc = vkEnumeratePhysicalDevices(instance, &count, devices);
        if (rc == VK_SUCCESS) {
            if (index >= 0) {
                if ((uint32_t)index >= count) {
                    snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                             "Vulkan GPU index %d was not found (%u visible)", index, count);
                } else {
                    vkGetPhysicalDeviceProperties(devices[index], props);
                    if (classify_gpu(props) != CITRON_GPU_OTHER) {
                        *gpu = devices[index];
                        free(devices);
                        return VK_SUCCESS;
                    }
                    snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                             "Vulkan GPU %d is %s (%s). Citron requires an RX 7900 XTX or RX 9070/gfx1201 discrete GPU.",
                             index, props->deviceName,
                             props->deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? "integrated GPU" : "unsupported device");
                }
            } else {
                // Preserve the upstream RX 7900 XTX default, then accept an
                // explicit gfx1201 RX 9070 when that is the only target present.
                VkPhysicalDevice chosen = VK_NULL_HANDLE;
                VkPhysicalDeviceProperties chosen_props;
                for (int pass = 0; pass < 2 && !chosen; ++pass) {
                    CitronGpuClass want = pass == 0 ? CITRON_GPU_XTX : CITRON_GPU_RDNA4_9070;
                    for (uint32_t i = 0; i < count; ++i) {
                        vkGetPhysicalDeviceProperties(devices[i], props);
                        if (classify_gpu(props) == want) {
                            chosen = devices[i];
                            chosen_props = *props;
                            break;
                        }
                    }
                }
                if (chosen) {
                    *gpu = chosen;
                    *props = chosen_props;
                    free(devices);
                    return VK_SUCCESS;
                }
                snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                         "No Radeon RX 7900 XTX or RX 9070/gfx1201 discrete GPU is visible to Vulkan");
            }
        }
        free(devices);
    } while (rc == VK_INCOMPLETE);
    if (rc != VK_SUCCESS) return rc;
    if (!error[0]) {
        if (index >= 0)
            snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128, "Vulkan GPU index %d was not found", index);
        else
            strcpy(error, "No Radeon RX 7900 XTX or RX 9070/gfx1201 discrete GPU is visible to Vulkan");
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

/* Query advertised extensions before using extension-specific properties. */
static VkResult has_device_extension(VkPhysicalDevice gpu, const char *name, int *found) {
    *found = 0;
    VkResult rc;
    do {
        uint32_t count = 0;
        rc = vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, NULL);
        if (rc != VK_SUCCESS || !count) return rc;
        VkExtensionProperties *props = calloc(count, sizeof(*props));
        if (!props) return VK_ERROR_OUT_OF_HOST_MEMORY;
        rc = vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, props);
        if (rc == VK_SUCCESS)
            for (uint32_t i = 0; i < count; ++i)
                if (!strcmp(props[i].extensionName, name)) { *found = 1; break; }
        free(props);
    } while (rc == VK_INCOMPLETE);
    return rc;
}

/* Check the exact nonsaturating subgroup tiles used by the shaders in one query. */
static VkResult coop_matrix_tiles(VkInstance instance, VkPhysicalDevice gpu, int *f16, int *i8) {
    *f16 = *i8 = 0;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR get =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
            instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!get) return VK_ERROR_EXTENSION_NOT_PRESENT;
    const CitronMatrixShape fp = {16, 16, 16, VK_COMPONENT_TYPE_FLOAT16_KHR,
        VK_COMPONENT_TYPE_FLOAT16_KHR, VK_COMPONENT_TYPE_FLOAT32_KHR,
        VK_COMPONENT_TYPE_FLOAT32_KHR, VK_SCOPE_SUBGROUP_KHR, 0};
    const CitronMatrixShape in = {16, 16, 16, VK_COMPONENT_TYPE_SINT8_KHR,
        VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT32_KHR,
        VK_COMPONENT_TYPE_SINT32_KHR, VK_SCOPE_SUBGROUP_KHR, 0};
    VkResult rc;
    do {
        uint32_t count = 0;
        rc = get(gpu, &count, NULL);
        if (rc != VK_SUCCESS || !count) return rc;
        VkCooperativeMatrixPropertiesKHR *props = calloc(count, sizeof(*props));
        if (!props) return VK_ERROR_OUT_OF_HOST_MEMORY;
        for (uint32_t i = 0; i < count; ++i)
            props[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        rc = get(gpu, &count, props);
        if (rc == VK_SUCCESS) {
            for (uint32_t i = 0; i < count; ++i) {
                const VkCooperativeMatrixPropertiesKHR *p = &props[i];
                const CitronMatrixShape actual = {p->MSize, p->NSize, p->KSize,
                    p->AType, p->BType, p->CType, p->ResultType, p->scope, !!p->saturatingAccumulation};
                *f16 |= citron_matrix_matches(actual, fp);
                *i8 |= citron_matrix_matches(actual, in);
                if (*f16 && *i8) break;
            }
        }
        free(props);
    } while (rc == VK_INCOMPLETE);
    return rc;
}

static int coop_matrix_compute_stages(VkPhysicalDevice gpu) {
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &props};
    vkGetPhysicalDeviceProperties2(gpu, &p2);
    return !!(props.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT);
}

int citron_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length, Compute *parent, int gpu_index, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128], int profile_decode, uint32_t host_table_bytes, uint32_t shared_buffers, uint32_t workspace_bytes) {
    device_error[0] = 0;
    Compute *c = calloc(1, sizeof(*c));
    if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult rc;
    VkPhysicalDevice gpu;
    uint32_t family = 0;
    int timestamps = 0;
    VkPhysicalDeviceProperties props;
    c->bytes = bytes;
    c->workspace_bytes = workspace_bytes;
    c->host_table_bytes = host_table_bytes;
    if (parent) {
        c->gpu = gpu = parent->gpu;
        c->device = parent->device;
        c->wave32 = parent->wave32;
        c->rdna4 = parent->rdna4;
        c->int8_coop = parent->int8_coop;
        c->memory_budget = parent->memory_budget;
        c->memory_trace = parent->memory_trace;
        c->memory_guard = parent->memory_guard;
        c->host_staging = parent->host_staging;
        c->memory_reserve = parent->memory_reserve;
        c->queue = parent->queue;
        c->sparse_queue = parent->sparse_queue;
        family = parent->family;
        timestamps = parent->timestamp_ns > 0;
        vkGetPhysicalDeviceProperties(gpu, &props);
        memcpy(c->name, parent->name, sizeof(c->name));
    } else {
        c->owns_device = 1;
        VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
        VkInstanceCreateInfo instance = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
        CHECK(vkCreateInstance(&instance, NULL, &c->instance));
        CHECK(select_gpu(c->instance, gpu_index, &gpu, &props, device_error));
        c->gpu = gpu;
        uint32_t n = 0;
        memcpy(c->name, props.deviceName, sizeof(c->name));
        if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
        VkQueueFamilyProperties *families = calloc(n, sizeof(*families));
        if (!families) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families);
        while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        timestamps = family < n && families[family].timestampValidBits == 64;
        const char *host_kv = getenv("CITRON_KV_HOST_BACKING");
        int sparse = host_kv && !strcmp(host_kv,"1");
        uint32_t sparse_family=family;
        if (sparse && family<n && !(families[family].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)) {
            sparse_family=0;
            while (sparse_family<n && !(families[sparse_family].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT)) ++sparse_family;
        }
        free(families);
        if (sparse && sparse_family==n) {
            strcpy(device_error,"host K/V requires a sparse-binding queue");
            rc=VK_ERROR_FEATURE_NOT_PRESENT; goto fail;
        }
        if (family == n) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        float priority = 1;
        VkDeviceQueueCreateInfo qi[2] = {
            {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex = family,.queueCount = 1,.pQueuePriorities = &priority},
            {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,.queueFamilyIndex = sparse_family,.queueCount = 1,.pQueuePriorities = &priority}};
        uint32_t queue_count = sparse && sparse_family!=family ? 2u : 1u;
        VkPhysicalDeviceVulkan13Features v13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v13};
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (sparse && !features.features.sparseBinding) {
            strcpy(device_error,"host K/V requires Vulkan sparseBinding");
            rc=VK_ERROR_FEATURE_NOT_PRESENT; goto fail;
        }
        if (!v13.shaderIntegerDotProduct) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        VkPhysicalDeviceSubgroupSizeControlProperties subgroup = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceProperties2 props2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup};
        vkGetPhysicalDeviceProperties2(gpu, &props2);
        c->wave32 = v13.subgroupSizeControl && subgroup.minSubgroupSize <= 32 && subgroup.maxSubgroupSize >= 32 &&
                    (subgroup.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        const int rdna4 = c->rdna4 = classify_gpu(&props) == CITRON_GPU_RDNA4_9070;
        if (rdna4 && !c->wave32) {
            rc = VK_ERROR_FEATURE_NOT_PRESENT;
            snprintf(device_error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                     "Citron requires subgroup size 32 on compute, but %s supports %u..%u without a compute requirement",
                     props.deviceName, subgroup.minSubgroupSize, subgroup.maxSubgroupSize);
            goto fail;
        }
        if (props.limits.maxPushConstantsSize < 64 || props.limits.maxComputeWorkGroupInvocations < 256 ||
            props.limits.maxComputeWorkGroupSize[0] < 256) {
            rc = VK_ERROR_FEATURE_NOT_PRESENT;
            snprintf(device_error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                     "%s lacks the workgroup/push-constant limits required by Citron", props.deviceName);
            goto fail;
        }
        const char *staging = getenv("CITRON_HOST_STAGING");
        c->host_staging = staging && !strcmp(staging,"1");
        const char *trace = getenv("CITRON_MEMORY_TRACE");
        c->memory_trace = trace && !strcmp(trace,"1");
        const char *reserve = getenv("CITRON_VRAM_GUARD_MIB");
        if (reserve) {
            errno = 0;
            unsigned long long mib = strtoull(reserve,NULL,10);
            if (!*reserve || strspn(reserve,"0123456789") != strlen(reserve) || errno || mib > UINT64_MAX/1048576u) {
                rc = VK_ERROR_INITIALIZATION_FAILED;
                strcpy(device_error,"CITRON_VRAM_GUARD_MIB must be a nonnegative integer in MiB");
                goto fail;
            }
            c->memory_guard = 1;
            c->memory_reserve = (uint64_t)mib*1048576u;
        }
        if (c->memory_trace || c->memory_guard)
            CHECK(has_device_extension(gpu,VK_EXT_MEMORY_BUDGET_EXTENSION_NAME,&c->memory_budget));
        if (c->memory_guard && !c->memory_budget) {
            rc = VK_ERROR_EXTENSION_NOT_PRESENT;
            strcpy(device_error,"CITRON_VRAM_GUARD_MIB requires VK_EXT_memory_budget");
            goto fail;
        }
        int matrix_ext = 0;
        CHECK(has_device_extension(gpu, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, &matrix_ext));
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceVulkan12Features v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = matrix_ext ? &matrix : NULL};
        VkPhysicalDeviceVulkan11Features v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12};
        features.pNext = &v11;
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (workspace_bytes && !v12.shaderStorageBufferArrayNonUniformIndexing) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        int matrix_f16 = 0, matrix_i8 = 0, matrix_stages = 0;
        if (matrix_ext && matrix.cooperativeMatrix) {
            VkResult tiles = coop_matrix_tiles(c->instance, gpu, &matrix_f16, &matrix_i8);
            if (rdna4 && tiles != VK_SUCCESS) { rc = tiles; goto fail; }
            matrix_stages = coop_matrix_compute_stages(gpu);
        }
        int matrix_sb16 = v11.storageBuffer16BitAccess;
        /* Preserve the upstream XTX optional-matrix feature policy. */
        int cooperative = matrix_ext && matrix.cooperativeMatrix && v12.shaderFloat16 && matrix_sb16;
        c->int8_coop = cooperative && v12.shaderInt8 && matrix_i8 && matrix_stages && c->wave32;
        if (rdna4 && !(cooperative && v12.shaderInt8 && matrix_f16 && matrix_i8 && matrix_stages)) {
            rc = VK_ERROR_FEATURE_NOT_PRESENT;
            snprintf(device_error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                     "%.128s lacks cooperative matrix 16x16x16 fp16->f32 and int8->int32 on compute "
                     "(f16=%d int8=%d sb16=%d sb8=%d stages=%d f16_tile=%d int8_tile=%d)",
                     props.deviceName, v12.shaderFloat16, v12.shaderInt8, matrix_sb16,
                     v12.storageBuffer8BitAccess, matrix_stages, matrix_f16, matrix_i8);
            goto fail;
        }
        matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;
        VkPhysicalDeviceVulkan13Features v13_enabled = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .shaderIntegerDotProduct = VK_TRUE, .subgroupSizeControl = c->wave32};
        VkPhysicalDeviceVulkan12Features v12_enabled = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .shaderFloat16 = cooperative, .shaderInt8 = v12.shaderInt8,
            .storageBuffer8BitAccess = v12.storageBuffer8BitAccess,
            .shaderStorageBufferArrayNonUniformIndexing = workspace_bytes != 0,
            .vulkanMemoryModel = v12.vulkanMemoryModel, .pNext = cooperative ? &matrix : NULL};
        VkPhysicalDeviceVulkan11Features v11_enabled = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .storageBuffer16BitAccess = cooperative, .pNext = &v12_enabled};
        v13_enabled.pNext = &v11_enabled;
        const char *extensions[] = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
        VkPhysicalDeviceFeatures enabled = {.sparseBinding = sparse ? VK_TRUE : VK_FALSE};
        VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = queue_count, .pQueueCreateInfos = qi, .pNext = &v13_enabled,
            .pEnabledFeatures = &enabled,
            .enabledExtensionCount = cooperative ? 1u : 0u, .ppEnabledExtensionNames = extensions};
        CHECK(vkCreateDevice(gpu, &di, NULL, &c->device));
        vkGetDeviceQueue(c->device, family, 0, &c->queue);
        if (sparse) vkGetDeviceQueue(c->device,sparse_family,0,&c->sparse_queue);
        fprintf(stderr, "citron: using %s (vendor %04x device %04x, driver %d, API %d.%d.%d); "
                        "subgroup %u..%u wave32=%d coopmat fp16 16x16x16->f32=%d int8 16x16x16->int32=%d sb16=%d\n",
                props.deviceName, props.vendorID, props.deviceID, props.driverVersion,
                VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion),
                subgroup.minSubgroupSize, subgroup.maxSubgroupSize, c->wave32, matrix_f16, matrix_i8, matrix_sb16);
    }
    c->family = family;
    if (bytes > props.limits.maxStorageBufferRange || workspace_bytes > props.limits.maxStorageBufferRange) {
        fprintf(stderr,"citron: storage buffer range exceeds device limit\n");
        rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail;
    }
    CHECK(create_mapped_buffer(c,bytes,0));
    if (shared_buffers>6) { rc=VK_ERROR_INITIALIZATION_FAILED; goto fail; }
    uint32_t bindings = c->bindings = (host_table_bytes ? 2 : 1) + shared_buffers;
    VkDescriptorSetLayoutBinding binding[8];
    for (uint32_t i=0; i<bindings; ++i)
        binding[i] = (VkDescriptorSetLayoutBinding){.binding=i, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    if (workspace_bytes) binding[0].descriptorCount = 2;
    VkDescriptorSetLayoutCreateInfo sl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = bindings, .pBindings = binding};
    CHECK(vkCreateDescriptorSetLayout(c->device, &sl, NULL, &c->set_layout));
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &c->set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CHECK(vkCreatePipelineLayout(c->device, &pl, NULL, &c->layout));
    CHECK(citron_add_kernel(c, code, length));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings + (workspace_bytes != 0)};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    CHECK(vkCreateDescriptorPool(c->device, &dp, NULL, &c->descriptors));
    VkDescriptorSetAllocateInfo sa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->descriptors, .descriptorSetCount = 1, .pSetLayouts = &c->set_layout};
    CHECK(vkAllocateDescriptorSets(c->device, &sa, &c->set));
    VkDescriptorBufferInfo db = {c->buffer, 0, bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    if (workspace_bytes) {
        if (parent) {
            if (parent->workspace_bytes != workspace_bytes) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
            c->workspace = parent->workspace;
        } else {
            c->owns_workspace = 1;
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = workspace_bytes,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->workspace));
            VkMemoryRequirements req;
            VkPhysicalDeviceMemoryProperties mem;
            vkGetBufferMemoryRequirements(c->device, c->workspace, &req);
            vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
            uint32_t i = 0;
            while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
                   !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
            if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
            VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i};
            CHECK(allocate_tracked(c, &alloc, &c->workspace_memory, "workspace", &c->workspace_mem_bytes));
            CHECK(vkBindBufferMemory(c->device, c->workspace, c->workspace_memory, 0));
        }
        db = (VkDescriptorBufferInfo){c->workspace, 0, workspace_bytes};
        write.dstArrayElement = 1;
        vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    }
    VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
    CHECK(vkCreateCommandPool(c->device, &cp, NULL, &c->commands));
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &c->cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(c->cmd, &begin));
    c->profile_mode = getenv("CITRON_PROFILE_PROMPT") ? 1 : 0;
    const char *width = getenv("CITRON_PROFILE_VERIFY_WIDTH");
    if (width) {
        // Match Qwen4VerifierGraph::WIDTH_MODES for the recorded windows.
        static const uint8_t modes[] = {2,16,3,17,18,19,4};
        if (width[0] < '2' || width[0] > '8' || width[1]) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
        c->profile_mode = modes[width[0] - '2'];
    }
    c->timestamp_ns = timestamps ? props.limits.timestampPeriod : 0;
    if (timestamps && (profile_decode || getenv("CITRON_PROFILE") || c->profile_mode)) {
        VkQueryPoolCreateInfo query = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = MAX_TIMESTAMPS};
        CHECK(vkCreateQueryPool(c->device, &query, NULL, &c->timers));
        if (c->profile_mode == 0) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    }
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[0]);
    *out = c;
    return VK_SUCCESS;
fail:
    citron_free(c);
    return rc;
}

uint32_t citron_mapped_bytes(Compute *c) { return c->mapped_bytes; }
void *citron_mapped(Compute *c) { return c->mapped; }
const char *citron_device_name(Compute *c) { return c->name; }
int citron_int8_coop_capable(Compute *c) { return c ? c->int8_coop : 0; }

static void barrier(Compute *c, VkPipelineStageFlags dst, VkAccessFlags access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access};
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

void citron_dispatch(Compute *c, const uint32_t params[4], uint32_t groups) {
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, params);
    vkCmdDispatch(c->cmd, groups, 1, 1);
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth, int join) {
    int timed = c->profile_mode == c->recording_mode && c->timers && c->timed_dispatches < MAX_TIMESTAMPS / 2;
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[kernel]);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, params);
    vkCmdDispatch(c->cmd, groups, batch, depth);
    if (join) barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches++ + 1);
}

void citron_record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,1);
}

// The following independent dispatch provides the barrier for both grids.
void citron_record_grid_unjoined(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,0);
}

void citron_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups) {
    citron_record_grid(c, kernel, params, groups, 1, 1);
}

static void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags src_access,
                           VkPipelineStageFlags dst, VkAccessFlags dst_access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src_access,
        .dstAccessMask = dst_access};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

// Upload the initialized arena once. Only the per-token input and output ranges
// cross the host bus on replay. The other callers can still use a mapped arena.
static int allocate_local(Compute *c) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = c->bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->local_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->local_buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    uint32_t i = 0;
    while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
           !(mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) ++i;
    if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    c->local_label = "resident";
    CHECK(allocate_tracked(c, &alloc, &c->local_memory, c->local_label, &c->local_size));
    CHECK(vkBindBufferMemory(c->device, c->local_buffer, c->local_memory, 0));
    return VK_SUCCESS;
fail:
    return rc;
}

/* Fully bind the original virtual arena to two disjoint physical allocations.
 * Only explicitly planned, aligned K/V pages use non-device-local host memory.
 * No shader addresses, cache formats, or execution schedules change. */
static VkResult allocate_sparse_local(Compute *c,const CitronKVRange *ranges,uint32_t count) {
    VkResult rc;
    if (!c->sparse_queue || !c->memory_guard || !c->host_staging)
        return VK_ERROR_FEATURE_NOT_PRESENT;
    VkBufferCreateInfo bi = {.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,.size=c->bytes,
        .flags=VK_BUFFER_CREATE_SPARSE_BINDING_BIT,
        .usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device,&bi,NULL,&c->local_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device,c->local_buffer,&req);
    CitronKVBind layout[2*CITRON_KV_MAX_RANGES+1];
    uint32_t n=0;
    uint64_t local=0,host=0;
    if (!citron_kv_partition(c->bytes,req.size,req.alignment,ranges,count,layout,&n,&local,&host)) {
        fprintf(stderr,"citron host K/V: unsupported sparse alignment or range layout\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu,&mem);
    uint32_t li=mem.memoryTypeCount,hi=mem.memoryTypeCount;
    for (uint32_t i=0;i<mem.memoryTypeCount;i++) {
        if (!(req.memoryTypeBits & (1u<<i))) continue;
        const VkMemoryType *t=&mem.memoryTypes[i];
        int local_heap=!!(mem.memoryHeaps[t->heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT);
        if (local_heap && (t->propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && li==mem.memoryTypeCount) li=i;
        if (!local_heap && !(t->propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            (t->propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && hi==mem.memoryTypeCount) hi=i;
    }
    if (li==mem.memoryTypeCount || hi==mem.memoryTypeCount) {
        fprintf(stderr,"citron host K/V: no compatible non-device-local host memory type\n");
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkMemoryAllocateInfo alloc={.sType=VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,.allocationSize=local,.memoryTypeIndex=li};
    c->local_label = "sparse-resident";
    CHECK(allocate_tracked(c,&alloc,&c->local_memory,c->local_label,&c->local_size));
    alloc.allocationSize=host; alloc.memoryTypeIndex=hi;
    CHECK(allocate_tracked(c,&alloc,&c->sparse_host_memory,"sparse-host-kv",&c->sparse_host_size));
    VkSparseMemoryBind binds[2*CITRON_KV_MAX_RANGES+1];
    for (uint32_t i=0;i<n;i++)
        binds[i]=(VkSparseMemoryBind){.resourceOffset=layout[i].start,.size=layout[i].size,
            .memory=layout[i].host ? c->sparse_host_memory : c->local_memory,.memoryOffset=layout[i].memory_offset};
    VkSparseBufferMemoryBindInfo buffer={.buffer=c->local_buffer,.bindCount=n,.pBinds=binds};
    VkBindSparseInfo bind={.sType=VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,.bufferBindCount=1,.pBufferBinds=&buffer};
    VkFence fence=VK_NULL_HANDLE;
    VkFenceCreateInfo fi={.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    CHECK(vkCreateFence(c->device,&fi,NULL,&fence));
    rc=vkQueueBindSparse(c->sparse_queue,1,&bind,fence);
    if (rc==VK_SUCCESS) rc=vkWaitForFences(c->device,1,&fence,VK_TRUE,UINT64_MAX);
    vkDestroyFence(c->device,fence,NULL);
    if (rc==VK_SUCCESS)
        fprintf(stderr,"citron host K/V: local=%" PRIu64 " host=%" PRIu64 " alignment=%" PRIu64 " binds=%u\n",
            local,host,(uint64_t)req.alignment,n);
    return rc;
fail:
    return rc;
}

// Recurrent-depth passes share weights in the owner's buffer. Each pass
// initializes only its disjoint region for state, parameters, and scratch.
static int upload_region(Compute *c, Compute *owner, uint32_t offset, const CitronKVRange *ranges, uint32_t count) {
    VkResult rc;
    if (offset >= c->bytes || c->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    if (owner) {
        if (!owner->local_buffer || owner->device != c->device || c->bytes > owner->bytes)
            return VK_ERROR_INITIALIZATION_FAILED;
        c->local_buffer = owner->local_buffer;
        c->borrows_local = 1;
    } else {
        CHECK(count ? allocate_sparse_local(c,ranges,count) : allocate_local(c));
    }
    VkDescriptorBufferInfo db = {c->local_buffer, 0, c->bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    VkBufferCopy copy = {offset, offset, c->bytes-offset};
    vkCmdCopyBuffer(tmp, c->buffer, c->local_buffer, 1, &copy);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    return VK_SUCCESS;
fail:
    return rc;
}

int citron_upload_region(Compute *c, Compute *owner, uint32_t offset) { return upload_region(c,owner,offset,NULL,0); }
int citron_upload(Compute *c) { return upload_region(c,NULL,0,NULL,0); }
int citron_upload_sparse(Compute *c,const CitronKVRange *ranges,uint32_t count) {
    if (!ranges || !count) return VK_ERROR_INITIALIZATION_FAILED;
    return upload_region(c,NULL,0,ranges,count);
}

// Once the device copy is ready, replace the upload allocation with just
// the host-visible ranges used by the recorded command buffers.
int citron_compact_staging(Compute *c,const uint64_t *ranges,uint32_t count) {
    if (!count || !c->local_buffer || c->spans) return VK_ERROR_INITIALIZATION_FAILED;
    TransferSpan *spans=calloc(count,sizeof(*spans));
    if (!spans) return VK_ERROR_OUT_OF_HOST_MEMORY;
    c->spans=spans;
    uint32_t bytes=0;
    for (uint32_t i=0;i<count;i++) {
        uint64_t start=ranges[2*i],length=ranges[2*i+1];
        uint32_t limit=start>>32 ? c->workspace_bytes : c->bytes;
        uint32_t offset=(uint32_t)start;
        if (start>>33 || !length || offset>limit || length>limit-offset || length>UINT32_MAX-bytes ||
            (i && start<spans[i-1].device+spans[i-1].bytes)) return VK_ERROR_INITIALIZATION_FAILED;
        spans[i]=(TransferSpan){start,length,bytes};
        bytes+=length;
    }
    if (c->host_table_bytes > UINT32_MAX-bytes) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    c->host_table_offset=bytes;
    VkBuffer upload=c->buffer;
    VkDeviceMemory allocation=c->memory;
    void *mapped=c->mapped;
    uint64_t freed_bytes=c->memory_size;
    const char *freed_label=c->memory_label;
    c->buffer=VK_NULL_HANDLE;
    c->memory=VK_NULL_HANDLE;
    c->memory_size=0;
    c->mapped=NULL;
    VkResult rc=create_mapped_buffer(c,bytes+c->host_table_bytes,1);
    if (rc==VK_SUCCESS)
        for (uint32_t i=0;i<count;i++)
            if (!(spans[i].device>>32))
                memcpy((char *)c->mapped+spans[i].host,(char *)mapped+spans[i].device,spans[i].bytes);
    vkUnmapMemory(c->device,allocation);
    vkDestroyBuffer(c->device,upload,NULL);
    free_tracked(c,allocation,freed_bytes,freed_label);
    if (rc==VK_SUCCESS && c->host_table_bytes) {
        VkDescriptorBufferInfo db={c->buffer,0,bytes+c->host_table_bytes};
        VkWriteDescriptorSet write={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=c->set,.dstBinding=1,
            .descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&db};
        vkUpdateDescriptorSets(c->device,1,&write,0,NULL);
    }
    c->span_count=count;
    return rc;
}

uint32_t citron_host_table_offset(Compute *c) { return c->host_table_offset; }

static uint32_t transfer_offset(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans) return offset;
    for (uint32_t i=0;i<c->span_count;i++) {
        TransferSpan r=c->spans[i];
        uint64_t delta=offset-r.device;
        if (delta<=r.bytes && bytes<=r.bytes-delta) return r.host+delta;
    }
    return UINT32_MAX;
}

void *citron_transfer_address(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans && (offset > c->mapped_bytes || bytes > c->mapped_bytes - offset)) return NULL;
    uint32_t host=transfer_offset(c,offset,bytes);
    return host==UINT32_MAX ? NULL : (char *)c->mapped+host;
}

// Swap only occupied KV rows, through a bounded range of the host-visible staging buffer.
int citron_transfer_kv(Compute *c, uint32_t offset, uint32_t scratch, uint32_t chunk, void *data, uint32_t bytes, int upload) {
    uint32_t host = transfer_offset(c, scratch, chunk);
    if (host == UINT32_MAX || !chunk || ((chunk | offset | bytes) & 3) ||
        offset > c->bytes || bytes > c->bytes - offset) return VK_ERROR_INITIALIZATION_FAILED;
    for (uint32_t pos = 0; pos < bytes;) {
        uint32_t n = bytes - pos < chunk ? bytes - pos : chunk;
        char *mapped = (char *)c->mapped + host, *payload = (char *)data + pos;
        if (upload) memcpy(mapped, payload, n);
        VkCommandBuffer cmd;
        VkCommandBufferAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        VkResult rc = vkAllocateCommandBuffers(c->device, &alloc, &cmd);
        if (rc != VK_SUCCESS) return rc;
        VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        rc = vkBeginCommandBuffer(cmd, &begin);
        if (rc == VK_SUCCESS) {
            memory_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                           VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferCopy copy = {upload ? host : offset+pos, upload ? offset+pos : host, n};
            vkCmdCopyBuffer(cmd, upload ? c->buffer : c->local_buffer, upload ? c->local_buffer : c->buffer, 1, &copy);
            memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_MEMORY_READ_BIT);
            rc = vkEndCommandBuffer(cmd);
        }
        VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
        if (rc == VK_SUCCESS) rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
        if (rc == VK_SUCCESS) rc = vkQueueWaitIdle(c->queue);
        vkFreeCommandBuffers(c->device, c->commands, 1, &cmd);
        if (rc != VK_SUCCESS) return rc;
        if (!upload) memcpy(payload, mapped, n);
        pos += n;
    }
    return VK_SUCCESS;
}

void citron_input(Compute *c, uint64_t offset, uint32_t bytes) {
    uint32_t host=transfer_offset(c,offset,bytes);
    if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
    // A shared input may reuse bytes just read by the preceding group's
    // compute dispatches or residual copy. Order the overwrite after both.
    if (offset >> 32)
        memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBufferCopy copy = {host, (uint32_t)offset, bytes};
    vkCmdCopyBuffer(c->cmd, c->buffer, offset>>32 ? c->workspace : c->local_buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void citron_output(Compute *c, uint64_t offset, uint32_t bytes) {
    uint32_t host=transfer_offset(c,offset,bytes);
    if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
    VkBufferCopy copy = {(uint32_t)offset, host, bytes};
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(c->cmd, offset>>32 ? c->workspace : c->local_buffer, c->buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

int citron_finish(Compute *c) {
    if (c->invalid_transfer) return VK_ERROR_INITIALIZATION_FAILED;
    barrier(c, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    return vkEndCommandBuffer(c->cmd);
}

int citron_run(Compute *c) {
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd};
    VkResult rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(c->queue) : rc;
}

int citron_last_times(Compute *c, double *ms, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < n; ++i) ms[i] = (ticks[2*i+1]-ticks[2*i]) * (double)c->timestamp_ns / 1e6;
    return n;
}

// Absolute device times in ns: start and end of each timed dispatch.
int citron_last_ticks(Compute *c, double *ns, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < 2*n; ++i) ns[i] = ticks[i] * (double)c->timestamp_ns;
    return n;
}

// Bind another arena on the same device for read-only shader access.
int citron_bind_shared_buffer(Compute *dst, uint32_t binding, Compute *src) {
    if (binding < (dst->host_table_bytes ? 2u : 1u) || binding >= dst->bindings ||
        dst->device != src->device || !src->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorBufferInfo db = {src->local_buffer, 0, src->bytes};
    VkWriteDescriptorSet write = {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet=dst->set,
        .dstBinding=binding, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&db};
    vkUpdateDescriptorSets(dst->device,1,&write,0,NULL);
    return VK_SUCCESS;
}

void citron_link(Compute *dst, Compute *src, uint64_t input, uint64_t output, uint32_t bytes) {
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBuffer source = output >> 32 ? src->workspace : src->local_buffer;
    VkBuffer target = input >> 32 ? dst->workspace : dst->local_buffer;
    uint32_t from=(uint32_t)output, to=(uint32_t)input;
    if (source == target && from == to) {
        memory_barrier(dst->cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        return;
    }
    // Overlapping tensor lifetimes are packed independently in adjacent
    // groups. Vulkan copies may not overlap, so move toward the free end.
    uint32_t step = source != target ? bytes : (from > to ? from-to : to-from);
    for (uint32_t done=0; done<bytes;) {
        uint32_t count=bytes-done < step ? bytes-done : step;
        uint32_t offset=to>from ? bytes-done-count : done;
        VkBufferCopy copy = {from+offset,to+offset,count};
        vkCmdCopyBuffer(dst->cmd, source, target, 1, &copy);
        done+=count;
        if (done<bytes)
            memory_barrier(dst->cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

// Record a second schedule against the same resident weights and recurrent state.
int citron_begin_prompt(Compute *c) {
    c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->prompt_cmd);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->prompt_cmd;
    c->recording_mode = 1;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == 1 && c->timers) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    return rc;
}

// Extra reusable schedules share the resident arena (verification widths and
// state copies). Each chain submission selects the same slot in every group.
int citron_begin_extra(Compute *c, unsigned slot) {
    if (slot >= EXTRA_COMMANDS || c->extra[slot]) return VK_ERROR_INITIALIZATION_FAILED;
    if (!c->decode_cmd) c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->extra[slot]);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->extra[slot];
    c->recording_mode = (int)slot + 2;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == c->recording_mode && c->timers)
        vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    return rc;
}

// The verifier copies disjoint live/saved state ranges under one dependency.
void citron_local_copies(Compute *c, const VkBufferCopy *copies, uint32_t count) {
    if (!count) return;
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(c->cmd, c->local_buffer, c->local_buffer, count, copies);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

// Submit complete device-side schedules in order, with a single host wait for
// the result. A speculative round can restore, checkpoint and verify here.
static int run_sequence(Compute **groups, uint32_t count, const uint32_t *steps, uint32_t n) {
    if (!count || !n || n > 3) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmds[n * count];
    uint32_t total = 0;
    for (uint32_t s = 0; s < n; ++s) {
        uint32_t length = steps[2*s], mode = steps[2*s+1];
        if (!length || length > count || mode >= 2 + EXTRA_COMMANDS) return VK_ERROR_INITIALIZATION_FAILED;
        for (uint32_t i = 0; i < length; ++i) {
            Compute *c = groups[i];
            VkCommandBuffer cmd = mode >= 2 ? c->extra[mode-2] :
                                  mode == 1 ? c->prompt_cmd : (c->decode_cmd ? c->decode_cmd : c->cmd);
            if (!cmd) return VK_ERROR_INITIALIZATION_FAILED;
            cmds[total++] = cmd;
        }
    }
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = total, .pCommandBuffers = cmds};
    VkResult rc = vkQueueSubmit(groups[0]->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(groups[0]->queue) : rc;
}

int citron_run_chain(Compute **groups, uint32_t count, int mode) {
    uint32_t step[] = {count,(uint32_t)mode};
    return run_sequence(groups,count,step,1);
}

// Feature injection writes committed K/V. Queue it immediately before the
// forecast, so the CPU only waits for the completed candidate lattice.
int citron_run_draft(Compute *c, uint32_t inject_mode) {
    if (inject_mode!=2 && inject_mode!=3) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[]={1,inject_mode,1,0};
    return run_sequence(&c,1,steps,2);
}

// Prefix restoration is optional and belongs to the next target read. The
// selected experts themselves are discovered entirely inside the FFN shaders.
int citron_run_target(Compute **groups, uint32_t count, int head, uint32_t mode, int restore, int checkpoint) {
    if (count < 2 || restore < -1 || (restore > 13 && restore != 24)) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[6], n = 0, trunk = count-1;
    if (restore >= 0) { steps[2*n] = trunk; steps[2*n+1] = (uint32_t)restore; ++n; }
    if (checkpoint) { steps[2*n] = trunk; steps[2*n+1] = 5; ++n; }
    steps[2*n] = head ? count : trunk;
    steps[2*n+1] = mode;
    return run_sequence(groups,count,steps,n+1);
}
