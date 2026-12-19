// vulkan_compute_smoke.c — standalone Vulkan compute smoke test.
//
// Independent of Citron: official Vulkan headers, system loader, no wrappers,
// no generated structures, no Ruby FFI.
//
//   primary   : resource-free shader (no descriptors, no push constants).
//               Measures pipeline creation + dispatch completion.
//   dataflow  : one storage-buffer descriptor binding, writes a known value.
//               Proves actual execution/output (the only descriptor use).
//
// Exit codes: 0 pass, 2 failure, 3 device not selected/found.
#include <vulkan/vulkan.h>
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ELEMENTS 4096u
#define LOCAL_X 64u
#define GROUPS (ELEMENTS / LOCAL_X)

static VkDebugUtilsMessengerEXT g_messenger = VK_NULL_HANDLE;

static void check(VkResult r, const char *what) {
    if (r != VK_SUCCESS) {
        fprintf(stderr, "FAIL: %s -> VkResult %d\n", what, (int)r);
        exit(2);
    }
}

static void die(const char *what) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(2);
}

static VkBool32 on_debug_message(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                VkDebugUtilsMessageTypeFlagsEXT type,
                                const VkDebugUtilsMessengerCallbackDataEXT *data,
                                void *user) {
    (void)type;
    (void)user;
    const char *sev = (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) ? "ERROR"
                    : (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) ? "WARNING"
                    : "INFO";
    fprintf(stderr, "[vulkan:%s] %s\n", sev, data->pMessage ? data->pMessage : "");
    return VK_TRUE;
}

static uint32_t api_major(uint32_t v) { return v >> 22; }
static uint32_t api_minor(uint32_t v) { return (v >> 12) & 0x3ffu; }
static uint32_t api_patch(uint32_t v) { return v & 0x3ffu; }

static int contains_ci(const char *hay, const char *needle) {
    if (!needle || !*needle) return 1;
    for (; *hay; hay++) {
        const char *h = hay;
        const char *n = needle;
        while (*h && *n && tolower((unsigned char)*h) == tolower((unsigned char)*n)) {
            h++;
            n++;
        }
        if (!*n) return 1;
    }
    return 0;
}

static VkInstance create_instance(void) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_3,
    };
    const char *exts[] = {"VK_EXT_debug_utils"};
    VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = exts,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VkResult r = vkCreateInstance(&ci, NULL, &inst);
    if (r == VK_ERROR_EXTENSION_NOT_PRESENT) {
        ci.enabledExtensionCount = 0;
        r = vkCreateInstance(&ci, NULL, &inst);
    }
    check(r, "vkCreateInstance");

    PFN_vkCreateDebugUtilsMessengerEXT create =
        (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
            inst, "vkCreateDebugUtilsMessengerEXT");
    if (create) {
        VkDebugUtilsMessengerCreateInfoEXT mci = {
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
            .pfnUserCallback = on_debug_message,
        };
        check(create(inst, &mci, NULL, &g_messenger), "vkCreateDebugUtilsMessengerEXT");
    }
    return inst;
}

typedef struct {
    VkInstance instance;
    VkPhysicalDevice pdev;
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    VkPhysicalDeviceProperties props;
} Ctx;

static uint32_t pick_memory_type(VkPhysicalDevice pdev, uint32_t type_bits,
                                VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if (((type_bits >> i) & 1u) && ((mp.memoryTypes[i].propertyFlags & want) == want))
            return i;
    die("no suitable memory type");
    return 0;
}

static VkPhysicalDevice select_device(VkInstance inst, const char *index_arg,
                                      const char *name_arg) {
    uint32_t count = 0;
    check(vkEnumeratePhysicalDevices(inst, &count, NULL), "vkEnumeratePhysicalDevices(count)");
    if (count == 0) die("no physical devices");

    VkPhysicalDevice *devs = calloc(count, sizeof *devs);
    if (!devs) die("oom");
    check(vkEnumeratePhysicalDevices(inst, &count, devs), "vkEnumeratePhysicalDevices");

    printf("Physical devices:\n");
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        printf("  [%u] %s | vendor=%04x device=%04x type=%d api=%u.%u.%u\n",
               i, p.deviceName, p.vendorID, p.deviceID, (int)p.deviceType,
               api_major(p.apiVersion), api_minor(p.apiVersion), api_patch(p.apiVersion));
    }

    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    if (index_arg) {
        unsigned long idx = strtoul(index_arg, NULL, 10);
        if (idx >= count) {
            fprintf(stderr, "FAIL: device index %lu out of range (0..%u)\n", idx, count - 1);
            exit(3);
        }
        chosen = devs[idx];
    } else if (name_arg) {
        uint32_t matches = 0;
        for (uint32_t i = 0; i < count; i++) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (contains_ci(p.deviceName, name_arg)) {
                chosen = devs[i];
                matches++;
            }
        }
        if (matches != 1) {
            fprintf(stderr, "FAIL: %s matched %u devices; use --device-index\n", name_arg, matches);
            exit(3);
        }
    } else if (count == 1) {
        chosen = devs[0];
    } else {
        for (uint32_t i = 0; i < count; i++) {
            VkPhysicalDeviceProperties q;
            vkGetPhysicalDeviceProperties(devs[i], &q);
            if (q.vendorID == 0x1002 && q.deviceID == 0x7550 &&
                q.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                chosen = devs[i];
                printf("Auto-selected RX 9070 (0x7550).\n");
                break;
            }
        }
        if (!chosen) {
            fprintf(stderr, "FAIL: multiple devices and no RX 9070 found; pass --device-index or --device\n");
            exit(3);
        }
    }

    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(chosen, &p);
    printf("Selected: %s (vendor=%04x device=%04x)\n", p.deviceName, p.vendorID, p.deviceID);
    free(devs);
    return chosen;
}

static VkDevice create_device(VkPhysicalDevice pdev, uint32_t *family_out, VkQueue *queue_out) {
    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &family_count, NULL);
    VkQueueFamilyProperties *fams = calloc(family_count, sizeof *fams);
    if (!fams) die("oom");
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &family_count, fams);

    int compute = -1;
    for (uint32_t i = 0; i < family_count; i++) {
        if (fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            compute = (int)i;
            break;
        }
    }
    if (compute < 0) die("no compute queue family");

    printf("Queue family %d (compute, queues=%u, flags=0x%x)\n", compute,
           fams[compute].queueCount, fams[compute].queueFlags);

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = (uint32_t)compute,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
    };
    VkDevice device = VK_NULL_HANDLE;
    check(vkCreateDevice(pdev, &dci, NULL, &device), "vkCreateDevice");

    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(device, (uint32_t)compute, 0, &queue);

    *family_out = (uint32_t)compute;
    *queue_out = queue;
    free(fams);
    return device;
}

typedef struct {
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *map;
    size_t size;
} Buffer;

static Buffer create_buffer(VkDevice device, VkPhysicalDevice pdev, size_t size) {
    Buffer b = {0};
    b.size = size;
    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    check(vkCreateBuffer(device, &bi, NULL, &b.buffer), "vkCreateBuffer");

    VkMemoryRequirements rq;
    vkGetBufferMemoryRequirements(device, b.buffer, &rq);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = rq.size,
        .memoryTypeIndex = pick_memory_type(pdev, rq.memoryTypeBits,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
    };
    check(vkAllocateMemory(device, &ai, NULL, &b.memory), "vkAllocateMemory");
    check(vkBindBufferMemory(device, b.buffer, b.memory, 0), "vkBindBufferMemory");
    check(vkMapMemory(device, b.memory, 0, size, 0, &b.map), "vkMapMemory");
    return b;
}

static void destroy_buffer(VkDevice device, Buffer *b) {
    if (b->map) vkUnmapMemory(device, b->memory);
    if (b->buffer) vkDestroyBuffer(device, b->buffer, NULL);
    if (b->memory) vkFreeMemory(device, b->memory, NULL);
    b->buffer = VK_NULL_HANDLE;
    b->memory = VK_NULL_HANDLE;
    b->map = NULL;
}

typedef struct {
    VkShaderModule module;
    VkPipelineLayout layout;
    VkPipeline pipeline;
    VkDescriptorSetLayout set_layout;
    VkDescriptorPool pool;
    VkDescriptorSet set;
    Buffer out;
    VkCommandPool pool_cmd;
    VkCommandBuffer cmd;
} Resources;

static uint8_t *read_file(const char *path, size_t *len_out) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "FAIL: cannot open %s\n", path);
        exit(2);
    }
    if (fseek(f, 0, SEEK_END) != 0) die("fseek");
    long n = ftell(f);
    if (n <= 0) die("empty shader binary");
    rewind(f);
    uint8_t *buf = malloc((size_t)n);
    if (!buf) die("oom");
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) die("fread");
    fclose(f);
    *len_out = (size_t)n;
    return buf;
}

static int run_variant(const char *variant, const char *spv_path) {
    Ctx ctx = {0};
    Resources r = {0};
    int ok = 0;

    ctx.instance = create_instance();
    ctx.pdev = select_device(ctx.instance, getenv("DEVICE_INDEX"), getenv("DEVICE_NAME"));
    vkGetPhysicalDeviceProperties(ctx.pdev, &ctx.props);
    ctx.device = create_device(ctx.pdev, &ctx.family, &ctx.queue);

    size_t spv_len = 0;
    uint8_t *spv = read_file(spv_path, &spv_len);

    check(vkCreateShaderModule(ctx.device,
                              &(VkShaderModuleCreateInfo){
                                  .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                  .codeSize = spv_len,
                                  .pCode = (const uint32_t *)spv,
                              },
                              NULL, &r.module), "vkCreateShaderModule");

    int dataflow = strcmp(variant, "dataflow") == 0;
    if (dataflow) {
        VkDescriptorSetLayoutBinding binding = {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
        VkDescriptorSetLayoutCreateInfo sli = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1,
            .pBindings = &binding,
        };
        check(vkCreateDescriptorSetLayout(ctx.device, &sli, NULL, &r.set_layout),
              "vkCreateDescriptorSetLayout");

        VkPipelineLayoutCreateInfo pli = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &r.set_layout,
        };
        check(vkCreatePipelineLayout(ctx.device, &pli, NULL, &r.layout),
              "vkCreatePipelineLayout");
    } else {
        VkPipelineLayoutCreateInfo pli = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 0,
            .pSetLayouts = NULL,
            .pushConstantRangeCount = 0,
            .pPushConstantRanges = NULL,
        };
        check(vkCreatePipelineLayout(ctx.device, &pli, NULL, &r.layout),
              "vkCreatePipelineLayout");
    }

    VkPipelineShaderStageCreateInfo stage = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = r.module,
        .pName = "main",
    };
    VkComputePipelineCreateInfo pi = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = stage,
        .layout = r.layout,
    };
    check(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &pi, NULL, &r.pipeline),
          "vkCreateComputePipelines");

    if (dataflow) {
        r.out = create_buffer(ctx.device, ctx.pdev, ELEMENTS * sizeof(uint32_t));
        memset(r.out.map, 0, ELEMENTS * sizeof(uint32_t));

        VkDescriptorPoolSize ds = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
        VkDescriptorPoolCreateInfo pci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &ds,
        };
        check(vkCreateDescriptorPool(ctx.device, &pci, NULL, &r.pool), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo dai = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = r.pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &r.set_layout,
        };
        check(vkAllocateDescriptorSets(ctx.device, &dai, &r.set), "vkAllocateDescriptorSets");

        VkDescriptorBufferInfo db = {r.out.buffer, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet ws = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = r.set,
            .dstBinding = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .pBufferInfo = &db,
        };
        vkUpdateDescriptorSets(ctx.device, 1, &ws, 0, NULL);
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = ctx.family,
    };
    check(vkCreateCommandPool(ctx.device, &cpci, NULL, &r.pool_cmd), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = r.pool_cmd,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    check(vkAllocateCommandBuffers(ctx.device, &cbi, &r.cmd), "vkAllocateCommandBuffers");

    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    check(vkBeginCommandBuffer(r.cmd, &bi), "vkBeginCommandBuffer");
    vkCmdBindPipeline(r.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.pipeline);
    if (dataflow) {
        vkCmdBindDescriptorSets(r.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.layout, 0, 1,
                                &r.set, 0, NULL);
    }
    vkCmdDispatch(r.cmd, GROUPS, 1, 1);
    check(vkEndCommandBuffer(r.cmd), "vkEndCommandBuffer");

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &r.cmd,
    };
    check(vkQueueSubmit(ctx.queue, 1, &si, VK_NULL_HANDLE), "vkQueueSubmit");
    check(vkQueueWaitIdle(ctx.queue), "vkQueueWaitIdle");

    if (dataflow) {
        const uint32_t *got = r.out.map;
        uint32_t bad = 0;
        for (uint32_t i = 0; i < ELEMENTS; i++)
            if (got[i] != i * 3u + 1u) bad++;
        if (bad != 0) {
            fprintf(stderr, "FAIL: dataflow mismatch: %u/%u elements wrong\n", bad, ELEMENTS);
            goto cleanup;
        }
        printf("Dataflow: %u/%u elements exact (data[i] = i*3+1)\n", ELEMENTS, ELEMENTS);
    }

    printf("RESULT PASS variant=%s device=%s dispatch=%ux%u\n", variant,
           ctx.props.deviceName, GROUPS, LOCAL_X);
    ok = 1;

cleanup:
    if (r.cmd) vkFreeCommandBuffers(ctx.device, r.pool_cmd, 1, &r.cmd);
    if (r.pool_cmd) vkDestroyCommandPool(ctx.device, r.pool_cmd, NULL);
    if (r.pool) vkDestroyDescriptorPool(ctx.device, r.pool, NULL);
    if (r.set_layout) vkDestroyDescriptorSetLayout(ctx.device, r.set_layout, NULL);
    if (r.out.buffer) destroy_buffer(ctx.device, &r.out);
    if (r.pipeline) vkDestroyPipeline(ctx.device, r.pipeline, NULL);
    if (r.layout) vkDestroyPipelineLayout(ctx.device, r.layout, NULL);
    if (r.module) vkDestroyShaderModule(ctx.device, r.module, NULL);
    free(spv);
    vkDestroyDevice(ctx.device, NULL);
    if (g_messenger) {
        PFN_vkDestroyDebugUtilsMessengerEXT destroy =
            (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(
                ctx.instance, "vkDestroyDebugUtilsMessengerEXT");
        if (destroy) destroy(ctx.instance, g_messenger, NULL);
        g_messenger = VK_NULL_HANDLE;
    }
    vkDestroyInstance(ctx.instance, NULL);
    return ok ? 0 : 2;
}

int main(int argc, char **argv) {
    const char *variant = "primary";
    const char *spv = NULL;
    int have_spv = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--variant") == 0 && i + 1 < argc)
            variant = argv[++i];
        else if (strcmp(argv[i], "--spv") == 0 && i + 1 < argc) {
            spv = argv[++i];
            have_spv = 1;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("usage: %s [--variant primary|dataflow] [--spv FILE]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "FAIL: unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    if (strcmp(variant, "primary") != 0 && strcmp(variant, "dataflow") != 0) {
        fprintf(stderr, "FAIL: unknown variant %s\n", variant);
        return 2;
    }
    if (!have_spv)
        spv = (strcmp(variant, "dataflow") == 0) ? "build/dataflow.spv" : "build/trivial.spv";

    return run_variant(variant, spv);
}
