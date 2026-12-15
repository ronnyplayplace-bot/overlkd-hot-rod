/* BCQ P7 Vulkan kernel parity & speed harness on BC-250.
 * Loads real packed BCQ tensors + golden NumPy reference vectors exported by tests/bcq_vk_parity_gen.py,
 * runs all 6 production BCQ SPIR-V shaders on the BC-250 GPU (wave32), checks rel_rms vs CPU oracle,
 * and reports per-layer MoE decode GPU time.
 */
#include <vulkan/vulkan.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, "%s:%d %s = %d\n", __FILE__, __LINE__, #x, r_); exit(1); } } while (0)

typedef struct {
    VkInstance inst;
    VkPhysicalDevice pd;
    VkDevice dev;
    VkQueue q;
    VkCommandPool pool;
    VkCommandBuffer cb;
    VkFence fence;
    VkQueryPool qp;
    double ns_per_tick;
} vk_ctx;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *map;
    VkDeviceSize size;
} vk_buf;

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline pipe;
    VkDescriptorPool dp;
    VkDescriptorSet ds;
    uint32_t n_bind;
    uint32_t pc_bytes;
} vk_kern;

static uint32_t find_memtype(VkPhysicalDevice pd, uint32_t bits, int host) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const VkMemoryPropertyFlags want[2] = {
        host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        host ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
    };
    for (int w = 0; w < 2; w++)
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want[w]) == want[w]) return i;
    fprintf(stderr, "no matching memory type (host=%d)\n", host);
    exit(5);
}

static vk_buf mk_buf(vk_ctx *c, VkDeviceSize sz, int host) {
    vk_buf b = {0};
    b.size = sz < 64 ? 64 : sz;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = b.size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CK(vkCreateBuffer(c->dev, &bi, 0, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(c->dev, b.buf, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size,
        .memoryTypeIndex = find_memtype(c->pd, mr.memoryTypeBits, host)};
    CK(vkAllocateMemory(c->dev, &ai, 0, &b.mem));
    CK(vkBindBufferMemory(c->dev, b.buf, b.mem, 0));
    if (host) CK(vkMapMemory(c->dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.map));
    return b;
}

static void free_buf(vk_ctx *c, vk_buf *b) {
    if (b->map) vkUnmapMemory(c->dev, b->mem);
    if (b->buf) vkDestroyBuffer(c->dev, b->buf, 0);
    if (b->mem) vkFreeMemory(c->dev, b->mem, 0);
    memset(b, 0, sizeof(*b));
}

static void upload_buf(vk_ctx *c, vk_buf *dst, const void *src, VkDeviceSize n) {
    vk_buf st = mk_buf(c, n, 1);
    memcpy(st.map, src, n);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CK(vkResetCommandBuffer(c->cb, 0));
    CK(vkBeginCommandBuffer(c->cb, &bi));
    VkBufferCopy cp = {0, 0, n};
    vkCmdCopyBuffer(c->cb, st.buf, dst->buf, 1, &cp);
    CK(vkEndCommandBuffer(c->cb));
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cb};
    CK(vkResetFences(c->dev, 1, &c->fence));
    CK(vkQueueSubmit(c->q, 1, &si, c->fence));
    CK(vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, ~0ull));
    free_buf(c, &st);
}

static void download_buf(vk_ctx *c, void *dst, vk_buf *src, VkDeviceSize n) {
    vk_buf st = mk_buf(c, n, 1);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CK(vkResetCommandBuffer(c->cb, 0));
    CK(vkBeginCommandBuffer(c->cb, &bi));
    VkBufferCopy cp = {0, 0, n};
    vkCmdCopyBuffer(c->cb, src->buf, st.buf, 1, &cp);
    CK(vkEndCommandBuffer(c->cb));
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cb};
    CK(vkResetFences(c->dev, 1, &c->fence));
    CK(vkQueueSubmit(c->q, 1, &si, c->fence));
    CK(vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, ~0ull));
    memcpy(dst, st.map, n);
    free_buf(c, &st);
}

static vk_kern load_kern(vk_ctx *c, const char *spv_path, uint32_t n_bind, uint32_t pc_bytes) {
    FILE *f = fopen(spv_path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", spv_path); exit(3); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    uint32_t *code = malloc(sz);
    if (fread(code, 1, sz, f) != (size_t)sz) exit(3);
    fclose(f);

    vk_kern k = {.n_bind = n_bind, .pc_bytes = pc_bytes};
    VkDescriptorSetLayoutBinding binds[8];
    for (uint32_t i = 0; i < n_bind; i++)
        binds[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = n_bind, .pBindings = binds};
    CK(vkCreateDescriptorSetLayout(c->dev, &dl, 0, &k.dsl));
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
    VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &k.dsl,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    CK(vkCreatePipelineLayout(c->dev, &pl, 0, &k.pl));
    VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = code};
    VkShaderModule mod;
    CK(vkCreateShaderModule(c->dev, &sm, 0, &mod));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = 32};
    VkComputePipelineCreateInfo cp = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &rss, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"},
        .layout = k.pl};
    CK(vkCreateComputePipelines(c->dev, 0, 1, &cp, 0, &k.pipe));
    vkDestroyShaderModule(c->dev, mod, 0);
    free(code);

    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, n_bind};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    CK(vkCreateDescriptorPool(c->dev, &dpi, 0, &k.dp));
    VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = k.dp, .descriptorSetCount = 1, .pSetLayouts = &k.dsl};
    CK(vkAllocateDescriptorSets(c->dev, &dai, &k.ds));
    return k;
}

static void bind_kern(vk_ctx *c, vk_kern *k, VkBuffer *bufs) {
    VkDescriptorBufferInfo dbi[8];
    for (uint32_t i = 0; i < k->n_bind; i++) dbi[i] = (VkDescriptorBufferInfo){bufs[i], 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wds = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = k->ds, .descriptorCount = k->n_bind,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = dbi};
    vkUpdateDescriptorSets(c->dev, 1, &wds, 0, 0);
}

static double run_kern(vk_ctx *c, vk_kern *k, const void *pc, uint32_t gx, uint32_t gy, uint32_t gz, int reps) {
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CK(vkResetCommandBuffer(c->cb, 0));
    CK(vkBeginCommandBuffer(c->cb, &bi));
    vkCmdResetQueryPool(c->cb, c->qp, 0, 2);
    vkCmdBindPipeline(c->cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->pipe);
    vkCmdBindDescriptorSets(c->cb, VK_PIPELINE_BIND_POINT_COMPUTE, k->pl, 0, 1, &k->ds, 0, 0);
    vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->qp, 0);
    for (int r = 0; r < reps; r++) {
        if (r) {
            VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(c->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
        }
        vkCmdPushConstants(c->cb, k->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, k->pc_bytes, pc);
        vkCmdDispatch(c->cb, gx, gy, gz);
    }
    vkCmdWriteTimestamp(c->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->qp, 1);
    CK(vkEndCommandBuffer(c->cb));
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cb};
    CK(vkResetFences(c->dev, 1, &c->fence));
    CK(vkQueueSubmit(c->q, 1, &si, c->fence));
    CK(vkWaitForFences(c->dev, 1, &c->fence, VK_TRUE, ~0ull));
    uint64_t ts[2];
    CK(vkGetQueryPoolResults(c->dev, c->qp, 0, 2, sizeof(ts), ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return (ts[1] - ts[0]) * c->ns_per_tick / 1000.0 / reps;
}

static void *read_bin(const char *dir, const char *name, size_t *out_sz) {
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", p); exit(4); }
    fseek(f, 0, SEEK_END);
    size_t sz = (size_t)ftell(f);
    rewind(f);
    void *buf = malloc(sz);
    if (fread(buf, 1, sz, f) != sz) exit(4);
    fclose(f);
    if (out_sz) *out_sz = sz;
    return buf;
}

static void check_f32(const char *label, const float *got, const float *ref, size_t n, double tol) {
    double se = 0, sr = 0, mxd = 0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)got[i] - (double)ref[i];
        se += d * d;
        sr += (double)ref[i] * (double)ref[i];
        if (fabs(d) > mxd) mxd = fabs(d);
    }
    double rel = sqrt(se / (sr > 1e-30 ? sr : 1e-30));
    printf("  %-34s rel_rms=%.3e  max_abs=%.3e  %s\n", label, rel, mxd, rel < tol ? "PASS" : "FAIL");
    if (!(rel < tol)) exit(6);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <fixture_dir>\n", argv[0]); return 2; }
    const char *dir = argv[1];

    vk_ctx c = {0};
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    CK(vkCreateInstance(&ici, 0, &c.inst));
    uint32_t pc_cnt = 1;
    vkEnumeratePhysicalDevices(c.inst, &pc_cnt, &c.pd);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(c.pd, &props);
    c.ns_per_tick = props.limits.timestampPeriod;
    printf("BCQ Vulkan parity on %s\n", props.deviceName);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .subgroupSizeControl = VK_TRUE};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .shaderFloat16 = VK_TRUE};
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE};
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci};
    CK(vkCreateDevice(c.pd, &dci, 0, &c.dev));
    vkGetDeviceQueue(c.dev, 0, 0, &c.q);
    VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    CK(vkCreateCommandPool(c.dev, &cpi, 0, &c.pool));
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = c.pool, .commandBufferCount = 1};
    CK(vkAllocateCommandBuffers(c.dev, &cai, &c.cb));
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    CK(vkCreateFence(c.dev, &fci, 0, &c.fence));
    VkQueryPoolCreateInfo qpi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
    CK(vkCreateQueryPool(c.dev, &qpi, 0, &c.qp));

    vk_kern k_wht  = load_kern(&c, "vulkan/bcq_wht32.spv", 3, 16);
    vk_kern k_q8r  = load_kern(&c, "vulkan/bcq_dense_q8r.spv", 4, 32);
    vk_kern k_q6r  = load_kern(&c, "vulkan/bcq_dense_q6r.spv", 4, 32);
    vk_kern k_nf4b = load_kern(&c, "vulkan/bcq_dense_nf4b.spv", 4, 32);
    vk_kern k_mgu  = load_kern(&c, "vulkan/bcq_moe_gate_up.spv", 6, 16);
    vk_kern k_mdn  = load_kern(&c, "vulkan/bcq_moe_down.spv", 7, 16);

    /* Load global codebooks CB[128] u32 */
    size_t cb_sz;
    void *cb_h = read_bin(dir, "cb.bin", &cb_sz);
    vk_buf b_cb = mk_buf(&c, cb_sz, 0);
    upload_buf(&c, &b_cb, cb_h, cb_sz);
    free(cb_h);

    /* ---- Dense tests (meta_dense.bin: array of uint32[8] = {codec, N, K, M, hi_off, sc_off, lpr, do_rot}) ---- */
    size_t dm_sz;
    uint32_t *dm = read_bin(dir, "dense_meta.bin", &dm_sz);
    size_t n_dense = dm_sz / (8 * sizeof(uint32_t));
    for (size_t i = 0; i < n_dense; i++) {
        uint32_t codec = dm[i*8+0], N = dm[i*8+1], K = dm[i*8+2], M = dm[i*8+3];
        uint32_t hi_w = dm[i*8+4], sc_w = dm[i*8+5], lpr = dm[i*8+6], do_rot = dm[i*8+7];
        char fw[64], fx[64], fs[64], fy[64], lab[64];
        snprintf(fw, sizeof(fw), "dense_%zu_w.bin", i);
        snprintf(fx, sizeof(fx), "dense_%zu_x.bin", i);
        snprintf(fs, sizeof(fs), "dense_%zu_s.bin", i);
        snprintf(fy, sizeof(fy), "dense_%zu_yref.bin", i);
        snprintf(lab, sizeof(lab), "dense[%zu] c=%u %ux%u M=%u rot=%u", i, codec, N, K, M, do_rot);

        size_t w_sz, x_sz, s_sz, y_sz;
        void *w_h = read_bin(dir, fw, &w_sz);
        void *x_h = read_bin(dir, fx, &x_sz);
        void *s_h = read_bin(dir, fs, &s_sz);
        float *yref = read_bin(dir, fy, &y_sz);

        vk_buf b_w = mk_buf(&c, w_sz, 0), b_x32 = mk_buf(&c, x_sz, 0), b_s = mk_buf(&c, s_sz, 0);
        vk_buf b_x16 = mk_buf(&c, (VkDeviceSize)M * K * 2, 0), b_y = mk_buf(&c, y_sz, 0);
        upload_buf(&c, &b_w, w_h, w_sz);
        upload_buf(&c, &b_x32, x_h, x_sz);
        upload_buf(&c, &b_s, s_h, s_sz);

        VkBuffer bwht[3] = {b_x32.buf, b_s.buf, b_x16.buf};
        bind_kern(&c, &k_wht, bwht);
        uint32_t pc_wht[4] = {M, K, do_rot, 0};
        uint32_t wht_wgs = ((M * (K / 32u)) + 7u) / 8u;
        run_kern(&c, &k_wht, pc_wht, wht_wgs, 1, 1, 1);

        vk_kern *kd = codec == 8 ? &k_q8r : (codec == 7 ? &k_q6r : &k_nf4b);
        VkBuffer bd[4] = {b_w.buf, b_x16.buf, b_y.buf, b_cb.buf};
        bind_kern(&c, kd, bd);
        uint32_t pc_d[8] = {0, N, K, M, hi_w, sc_w, lpr, 0};
        uint32_t gx = (N * lpr + 255u) / 256u;
        run_kern(&c, kd, pc_d, gx, M, 1, 1);

        float *ygot = malloc(y_sz);
        download_buf(&c, ygot, &b_y, y_sz);
        check_f32(lab, ygot, yref, (size_t)M * N, 2e-3);

        free(w_h); free(x_h); free(s_h); free(yref); free(ygot);
        free_buf(&c, &b_w); free_buf(&c, &b_x32); free_buf(&c, &b_s); free_buf(&c, &b_x16); free_buf(&c, &b_y);
    }
    free(dm);

    /* ---- Fused MoE test (mixed pv2 + pv25 + nf4b on real experts_00.safetensors!) ---- */
    size_t mm_sz;
    uint32_t *mm = read_bin(dir, "moe_meta.bin", &mm_sz); /* M, K, I, top_k */
    uint32_t M = mm[0], K = mm[1], I = mm[2], top_k = mm[3];
    free(mm);
    size_t blob_sz, et_sz, tk_sz, tw_sz, x_sz, sgu_sz, sdn_sz, aref_sz, yref_sz;
    void *blob_h = read_bin(dir, "moe_blob.bin", &blob_sz);
    void *et_h   = read_bin(dir, "moe_et.bin", &et_sz);
    void *tk_h   = read_bin(dir, "moe_tk.bin", &tk_sz);
    void *tw_h   = read_bin(dir, "moe_tw.bin", &tw_sz);
    void *x_h    = read_bin(dir, "moe_x.bin", &x_sz);
    void *sgu_h  = read_bin(dir, "moe_sgu.bin", &sgu_sz);
    void *sdn_h  = read_bin(dir, "moe_sdn.bin", &sdn_sz);
    float *aref  = read_bin(dir, "moe_act_ref.bin", &aref_sz);
    float *yref  = read_bin(dir, "moe_y_ref.bin", &yref_sz);

    vk_buf b_blob = mk_buf(&c, blob_sz, 0), b_et = mk_buf(&c, et_sz, 0);
    vk_buf b_tk = mk_buf(&c, tk_sz, 0), b_tw = mk_buf(&c, tw_sz, 0);
    vk_buf b_x32 = mk_buf(&c, x_sz, 0), b_x16 = mk_buf(&c, (VkDeviceSize)M * K * 2, 0);
    vk_buf b_sgu = mk_buf(&c, sgu_sz, 0), b_sdn = mk_buf(&c, sdn_sz, 0);
    vk_buf b_act32 = mk_buf(&c, aref_sz, 0), b_act16 = mk_buf(&c, (VkDeviceSize)M * top_k * I * 2, 0);
    vk_buf b_y = mk_buf(&c, yref_sz, 0);
    upload_buf(&c, &b_blob, blob_h, blob_sz);
    upload_buf(&c, &b_et, et_h, et_sz);
    upload_buf(&c, &b_tk, tk_h, tk_sz);
    upload_buf(&c, &b_tw, tw_h, tw_sz);
    upload_buf(&c, &b_x32, x_h, x_sz);
    upload_buf(&c, &b_sgu, sgu_h, sgu_sz);
    upload_buf(&c, &b_sdn, sdn_h, sdn_sz);

    /* 1. WHT-32 on x -> x16 */
    VkBuffer bw1[3] = {b_x32.buf, b_sgu.buf, b_x16.buf};
    bind_kern(&c, &k_wht, bw1);
    uint32_t pc_w1[4] = {M, K, 1, 0};
    run_kern(&c, &k_wht, pc_w1, (M * (K / 32u) + 7u) / 8u, 1, 1, 1);

    /* 2. Fused MoE gate_up + SwiGLU */
    VkBuffer bmgu[6] = {b_blob.buf, b_et.buf, b_tk.buf, b_x16.buf, b_act32.buf, b_cb.buf};
    bind_kern(&c, &k_mgu, bmgu);
    uint32_t pc_gu[4] = {M, K, I, top_k};
    run_kern(&c, &k_mgu, pc_gu, I / 8u, top_k, M, 1);

    float *agot = malloc(aref_sz);
    download_buf(&c, agot, &b_act32, aref_sz);
    check_f32("moe_gate_up+SwiGLU (mixed 8 exp)", agot, aref, (size_t)M * top_k * I, 2e-3);

    /* 3. WHT-32 on act -> act16 */
    VkBuffer bw2[3] = {b_act32.buf, b_sdn.buf, b_act16.buf};
    bind_kern(&c, &k_wht, bw2);
    uint32_t pc_w2[4] = {M * top_k, I, 1, 0};
    run_kern(&c, &k_wht, pc_w2, (M * top_k * (I / 32u) + 7u) / 8u, 1, 1, 1);

    /* 4. Fused MoE down + weighted sum */
    VkBuffer bmdn[7] = {b_blob.buf, b_et.buf, b_tk.buf, b_tw.buf, b_act16.buf, b_y.buf, b_cb.buf};
    bind_kern(&c, &k_mdn, bmdn);
    uint32_t pc_dn[4] = {M, K, I, top_k};
    run_kern(&c, &k_mdn, pc_dn, K / 32u, M, 1, 1);

    float *ygot = malloc(yref_sz);
    download_buf(&c, ygot, &b_y, yref_sz);
    check_f32("moe_down+sum (mixed 8 exp)", ygot, yref, (size_t)M * K, 2e-3);

    /* Quick warm timing of M=1 decode gate_up and down on real mixed experts */
    uint32_t pc_gu1[4] = {1, K, I, top_k}, pc_dn1[4] = {1, K, I, top_k};
    run_kern(&c, &k_mgu, pc_gu1, I / 8u, top_k, 1, 128);
    double us_gu = run_kern(&c, &k_mgu, pc_gu1, I / 8u, top_k, 1, 64);
    run_kern(&c, &k_mdn, pc_dn1, K / 32u, 1, 1, 128);
    double us_dn = run_kern(&c, &k_mdn, pc_dn1, K / 32u, 1, 1, 64);
    printf("  M=1 mixed-8-expert warm timing: gate_up=%.1f us, down=%.1f us (40 layers = %.2f ms)\n",
           us_gu, us_dn, 40.0 * (us_gu + us_dn) / 1000.0);

    printf("ALL BCQ VULKAN KERNEL PARITY CHECKS PASSED!\n");
    return 0;
}
