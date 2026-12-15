/* BCQ P0 microbench harness (adapted from karpathy/evidence/raw/ink-moe-down-split-20261123/bw.c).
 * usage: bcq_bench SPV CODEC N K N_MAT LPR T XSHARED
 *   CODEC 0 raw, 1 q4s, 2 pv2, 3 pv25, 4 u2, 5 n2 (must match the -DCODEC the SPV was built with)
 * Fills a 1 GiB pool with random packed matrices, checks one dispatch against a CPU
 * decode, then times n_mat-matrix dispatches whose base rotates through the pool so
 * the 4 MiB L2 cannot serve the weights. Timed reps are chains of 48 dispatches with
 * barriers (the decode shape; one isolated dispatch tops out near 280 GB/s from ramp
 * and drain alone). Prints one result line. */
#include <vulkan/vulkan.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define CK(x) do { VkResult r_ = (x); if (r_) { fprintf(stderr, #x " = %d\n", r_); exit(1); } } while (0)
#define POOL_BYTES (1024ull << 20)

static VkDevice dev; static VkPhysicalDevice pd;

/* Weights live in DEVICE_LOCAL-only memory: host-visible coherent memory is read by
 * the GPU at ~240 GB/s on this APU versus ~430 for device-local (measured here). */
static uint32_t memtype(uint32_t bits, int host) {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    const VkMemoryPropertyFlags want[2] = {
        host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT
             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        host ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT};
    for (int w = 0; w < 2; w++)
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want[w]) == want[w]) return i;
    exit(5);
}
static VkBuffer mkbuf(VkDeviceSize sz, void **map) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkBuffer b; CK(vkCreateBuffer(dev, &bi, 0, &b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = memtype(mr.memoryTypeBits, map != 0)};
    VkDeviceMemory m; CK(vkAllocateMemory(dev, &ai, 0, &m)); CK(vkBindBufferMemory(dev, b, m, 0));
    if (map) CK(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, map));
    return b;
}

static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static uint16_t f2h(float f) { /* round-to-nearest f32 -> f16 for normal small values */
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u; int e = (int)((u >> 23) & 0xff) - 127 + 15; uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t)s;
    uint32_t h = s | ((uint32_t)e << 10) | (m >> 13); if (m & 0x1000u) h++; return (uint16_t)h;
}
static float h2f(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (!e) u = s; else u = s | ((e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}
static float frand(float lo, float hi) { return lo + (hi - lo) * (float)(rnd() / 4294967296.0); }

static double now_s(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    if (argc != 9) { fprintf(stderr, "usage: %s SPV CODEC N K N_MAT LPR T XSHARED\n", argv[0]); return 2; }
    const int codec = atoi(argv[2]);
    const uint32_t N = atoi(argv[3]), K = atoi(argv[4]), n_mat = atoi(argv[5]), LPR = atoi(argv[6]), T = atoi(argv[7]);
    const int xshared = atoi(argv[8]);
    const int four = codec <= 1 || codec == 6;   /* 4-bit codes: q4s, nf4b */
    const uint32_t wpl = four ? 32 : 64;
    if (K != LPR * T * wpl) { fprintf(stderr, "K must equal LPR*T*WPL (%u)\n", LPR * T * wpl); return 2; }

    FILE *f = fopen(argv[1], "rb"); if (!f) return 3;
    fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
    uint32_t *code = malloc(n); if (fread(code, 1, n, f) != (size_t)n) return 3; fclose(f);

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance inst; CK(vkCreateInstance(&ici, 0, &inst));
    uint32_t pc = 1; vkEnumeratePhysicalDevices(inst, &pc, &pd);
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(pd, &props);
    const double ns_per_tick = props.limits.timestampPeriod;
    float prio = 1;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &prio};
    VkPhysicalDeviceVulkan13Features f13 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .subgroupSizeControl = VK_TRUE};
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .shaderFloat16 = VK_TRUE};
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE};
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f11, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci};
    CK(vkCreateDevice(pd, &dci, 0, &dev));
    VkQueue q; vkGetDeviceQueue(dev, 0, 0, &q);

    /* matrix layout, in words */
    const uint32_t rw = K * (four ? 4 : 2) / 32;
    const uint32_t hi_off = N * rw;
    const uint32_t hi_words = codec == 3 ? N * (K / 64) : 0;
    const uint32_t sc_off = hi_off + hi_words;
    const uint32_t used_words = sc_off + N * (K / 128);
    const uint32_t mat_words = (used_words + 63) & ~63u;
    const uint64_t pool_words = POOL_BYTES / 4;

    /* BCQ_LAYOUT 0 nat, 1 xcoal, 2 rpl (must match -DLAYOUT); BCQ_WG must match -DWG */
    const int lay = getenv("BCQ_LAYOUT") ? atoi(getenv("BCQ_LAYOUT")) : 0;
    const uint32_t wg = getenv("BCQ_WG") ? (uint32_t)atoi(getenv("BCQ_WG")) : 256;
    void *ym, *sm_;
    enum { STAGE = 64u << 20 };
    const VkDeviceSize xbytes = (VkDeviceSize)n_mat * K * 2 + 64;
    /* host copies: filled here, uploaded to DEVICE_LOCAL buffers, kept for the CPU check */
    uint32_t *W = malloc(POOL_BYTES); uint16_t *X = calloc(1, xbytes); uint32_t CBk[64] = {0};
    VkBuffer Wb = mkbuf(POOL_BYTES, 0), Sb = mkbuf(STAGE, &sm_), Xb = mkbuf(xbytes, 0),
             Yb = mkbuf((VkDeviceSize)n_mat * N * 4, &ym), Cb = mkbuf(256, 0);
    float *Y = ym;

    /* random fill: codes are arbitrary bits; scales are small positive f16 */
    for (uint64_t i = 0; i < pool_words; i++) W[i] = rnd() | ((uint32_t)rnd() << 16);
    for (uint64_t mb = 0; mb + mat_words <= pool_words; mb += mat_words)
        for (uint32_t i = 0; i < N * (K / 128); i++) W[mb + sc_off + i] = f2h(frand(0.01f, 0.05f));
    for (uint32_t i = 0; i < n_mat * K; i++) X[i] = f2h(frand(-1.f, 1.f));
    for (int i = 0; i < 32; i++) CBk[i] = f2h(frand(-2.f, 2.f)) | ((uint32_t)f2h(frand(-2.f, 2.f)) << 16);
    if (codec == 5) {   /* odd cubic through the N(0,1) Lloyd-Max levels +-0.4528, +-1.5104 */
        CBk[0] = f2h(8 * 0.05067f) | ((uint32_t)f2h(0.f) << 16);   /* coefficients in t' = t/2 */
        CBk[1] = f2h(2 * 0.89293f) | ((uint32_t)f2h(0.f) << 16);
    }

    /* pipeline */
    VkDescriptorSetLayoutBinding b[4];
    for (int i = 0; i < 4; i++) b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = b};
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &dl, 0, &dsl));
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPipelineLayoutCreateInfo pl = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkPipelineLayout layout; CK(vkCreatePipelineLayout(dev, &pl, 0, &layout));
    VkShaderModuleCreateInfo sm = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = n, .pCode = code};
    VkShaderModule mod; CK(vkCreateShaderModule(dev, &sm, 0, &mod));
    /* BCQ_WAVE=32|64 pins the subgroup size (RADV_PERFTEST=cswave32 is ignored here) */
    const char *wave = getenv("BCQ_WAVE");
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = wave ? (uint32_t)atoi(wave) : 64};
    VkComputePipelineCreateInfo cp = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = wave ? &rss : 0, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"}, .layout = layout};
    VkPipeline pipe; CK(vkCreateComputePipelines(dev, 0, 1, &cp, 0, &pipe));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
    VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
    VkDescriptorSetAllocateInfo dai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl};
    VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dai, &ds));
    VkDescriptorBufferInfo dbi[4] = {{Wb, 0, VK_WHOLE_SIZE}, {Xb, 0, VK_WHOLE_SIZE}, {Yb, 0, VK_WHOLE_SIZE}, {Cb, 0, VK_WHOLE_SIZE}};
    VkWriteDescriptorSet wds = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .descriptorCount = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = dbi};
    vkUpdateDescriptorSets(dev, 1, &wds, 0, 0);
    VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    VkCommandPool pool; CK(vkCreateCommandPool(dev, &cpi, 0, &pool));
    VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1};
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; VkFence fence; CK(vkCreateFence(dev, &fci, 0, &fence));
    VkQueryPoolCreateInfo qpi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2};
    VkQueryPool qp; CK(vkCreateQueryPool(dev, &qpi, 0, &qp));

    struct { VkBuffer b; const void *h; uint64_t n; } up[3] = {{Wb, W, POOL_BYTES}, {Xb, X, xbytes}, {Cb, CBk, 256}};
    for (int u = 0; u < 3; u++) for (uint64_t off = 0; off < up[u].n; off += STAGE) {   /* upload */
        const uint64_t len = up[u].n - off < STAGE ? up[u].n - off : STAGE;
        memcpy(sm_, (const char *)up[u].h + off, len);
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        CK(vkResetCommandBuffer(cb, 0)); CK(vkBeginCommandBuffer(cb, &bi));
        VkBufferCopy bc = {0, off, len}; vkCmdCopyBuffer(cb, Sb, up[u].b, 1, &bc);
        CK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        CK(vkResetFences(dev, 1, &fence)); CK(vkQueueSubmit(q, 1, &si, fence));
        CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull));
    }
    const uint32_t rows = getenv("BCQ_ROWS") ? (uint32_t)atoi(getenv("BCQ_ROWS")) : 1;   /* must match -DROWS */
    const uint32_t threads = lay == 2 ? n_mat * N : n_mat * N * LPR / rows, wgs = threads / wg;
    if (threads % wg) { fprintf(stderr, "thread count must be a multiple of the workgroup size\n"); return 2; }
    const uint64_t set_words = (uint64_t)n_mat * mat_words;
    const uint64_t slots = pool_words / set_words;

    enum { CH = 48, REPS = 21 };
    double t[REPS];
    /* r = -2: one dispatch at base 0, checked against the CPU decode.
     * r = -1: chained warm-up repeated for 1.5 s so the SMU governor reaches its top clock
     *         (40 short dispatches left it low and the same config read 21-37 us). */
    double warm_t0 = 0;
    for (int r = -2; r < REPS; r++) {
        const int is_check = r == -2;   /* fixed before the warm-up loop rewinds r */
        VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        CK(vkResetCommandBuffer(cb, 0)); CK(vkBeginCommandBuffer(cb, &bi));
        vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ds, 0, 0);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        const int nd = is_check ? 1 : CH;
        for (int d = 0; d < nd; d++) {
            const uint32_t base = (uint32_t)(r < 0 ? 0 : ((uint64_t)((r * CH + d) * (getenv("BCQ_SEQ") ? 1 : 7) + 1) % slots) * set_words);
            uint32_t pcv[8] = {base, N, K, n_mat, mat_words, xshared ? 0 : K, hi_off, sc_off};
            if (d) {
                VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
            }
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pcv);
            vkCmdDispatch(cb, wgs, 1, 1);
        }
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        CK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        CK(vkResetFences(dev, 1, &fence)); CK(vkQueueSubmit(q, 1, &si, fence));
        CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, ~0ull));
        uint64_t ts[2]; CK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        if (r >= 0) t[r] = (ts[1] - ts[0]) * ns_per_tick / 1000.0 / CH;
        if (r == -1) { if (warm_t0 == 0) warm_t0 = now_s(); if (now_s() - warm_t0 < 1.5) r--; }
        if (is_check && codec != 0) {    /* correctness: base 0 vs CPU decode */
            double se = 0, sr = 0;
            for (uint32_t m = 0; m < n_mat; m++) for (uint32_t row = 0; row < N; row++) {
                const uint32_t *M = W + (uint64_t)m * mat_words;
                const uint16_t *xv = X + (xshared ? 0 : (uint64_t)m * K);
                double acc = 0;
                const uint32_t nl = K / wpl, ppw = four ? 4 : 8, xpl = four ? 4 : 8;
                const uint32_t tile = row / 32, lane = row % 32;
                for (uint32_t li = 0; li < nl; li++) {
                    const uint32_t g = li * wpl / 128;
                    const float d = h2f(M[sc_off + (lay == 2 ? (tile * (K / 128) + g) * 32 + lane : row * (K / 128) + g)] & 0xffff);
                    const uint32_t hw = codec == 3 ? M[hi_off + (lay == 2 ? (tile * nl + li) * 32 + lane : row * (K / 64) + li)] : 0;
                    for (uint32_t q = 0; q < 4; q++) {
                        const uint32_t w = M[lay == 2 ? ((tile * nl + li) * 32 + lane) * 4 + q : row * rw + li * 4 + q];
                        for (uint32_t p = 0; p < ppw; p++) {
                            float v0, v1;
                            if (codec == 1) {
                                v0 = (float)((w >> (4 * p)) & 15) - 8; v1 = (float)((w >> (16 + 4 * p)) & 15) - 8;
                            } else if (codec == 6) {
                                v0 = h2f(CBk[(w >> (4 * p)) & 15] & 0xffff); v1 = h2f(CBk[(w >> (16 + 4 * p)) & 15] & 0xffff);
                            } else if (codec >= 4) {
                                float t0 = 0.5f * ((float)((w >> (2 * p)) & 3) - 1.5f), t1 = 0.5f * ((float)((w >> (16 + 2 * p)) & 3) - 1.5f);
                                if (codec == 4) { t0 *= 2; t1 *= 2; }
                                if (codec == 5) {
                                    const float c3 = h2f(CBk[0] & 0xffff), c2 = h2f(CBk[0] >> 16), c1 = h2f(CBk[1] & 0xffff), c0 = h2f(CBk[1] >> 16);
                                    t0 = ((c3 * t0 + c2) * t0 + c1) * t0 + c0; t1 = ((c3 * t1 + c2) * t1 + c1) * t1 + c0;
                                }
                                v0 = t0; v1 = t1;
                            } else {
                                uint32_t idx = (w >> (4 * p)) & 15;
                                if (codec == 3) idx |= ((hw >> (q * 8 + p)) & 1) << 4;
                                v0 = h2f(CBk[idx] & 0xffff); v1 = h2f(CBk[idx] >> 16);
                            }
                            const uint32_t e = four ? q : 2 * q + p / 4, sp = four ? p : p % 4;
                            const uint32_t G = lay == 1 ? ((li / LPR) * xpl + e) * LPR + li % LPR : li * xpl + e;
                            acc += d * (v0 * h2f(xv[G * 8 + 2 * sp]) + v1 * h2f(xv[G * 8 + 2 * sp + 1]));
                        }
                    }
                }
                const double e = Y[m * N + row] - acc; se += e * e; sr += acc * acc;
            }
            fprintf(stderr, "check: rel rms err %.2e\n", sqrt(se / sr));
            if (!getenv("BCQ_NOCHECK") && !(sqrt(se / sr) < 5e-3)) {   /* BCQ_NOCHECK: timing-only probes */ fprintf(stderr, "CHECK FAILED\n"); return 4; }
        }
    }
    int mhz = 0; FILE *fq = fopen("/sys/class/drm/card0/device/hwmon/hwmon1/freq1_input", "r");
    if (fq) { long hz = 0; if (fscanf(fq, "%ld", &hz) == 1) mhz = (int)(hz / 1000000); fclose(fq); }
    qsort(t, REPS, sizeof t[0], cmpd);
    const double us = t[REPS / 2], bytes = (double)n_mat * used_words * 4;
    printf("lay=%d wg=%u rows=%u wave=%s codec=%d N=%u K=%u n_mat=%u LPR=%u T=%u  %.1f us  %.1f GB/s  %.1f Gw/s  bpw=%.3f  sclk=%d\n",
           lay, wg, rows, wave ? wave : "def", codec, N, K, n_mat, LPR, T, us, bytes / (us * 1e3), (double)n_mat * N * K / (us * 1e3), bytes * 8 / ((double)n_mat * N * K), mhz);
    return 0;
}
