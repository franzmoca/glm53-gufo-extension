// SPDX-License-Identifier: MIT
// Model-private HIP runtime helpers for the imported ggml matrix templates.

#include "common.hip.hpp"   // pulls in glm53_ggml_stubs.h via redirect headers

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <vector>

// Device properties are queried once and shared by the matrix dispatchers.
const glm53_ggml_hip_device_info & glm53_ggml_hip_info() {
    static glm53_ggml_hip_device_info info;
    static std::once_flag once;
    std::call_once(once, []{
        int count = 0;
        hipError_t err = hipGetDeviceCount(&count);
        if (err != hipSuccess) {
            fprintf(stderr, "glm53_ggml_hip_info: hipGetDeviceCount failed: %s\n", hipGetErrorString(err));
            count = 0;
        }
        if (count > GLM53_GGML_HIP_MAX_DEVICES) count = GLM53_GGML_HIP_MAX_DEVICES;
        info.device_count = count;
        for (int i = 0; i < count; i++) {
            hipDeviceProp_t p;
            GLM53_HIP_CHECK(hipGetDeviceProperties(&p, i));
            unsigned arch = 0;
            if (sscanf(p.gcnArchName, "gfx%x", &arch) != 1) {
                fprintf(stderr, "glm53_ggml_hip_info: unsupported HIP architecture '%s'\n", p.gcnArchName);
            }
            info.devices[i].cc                          = GLM53_GGML_HIP_CC_OFFSET_AMD + (int)arch;
            info.devices[i].nsm                         = p.multiProcessorCount;
            info.devices[i].smpb                        = p.sharedMemPerBlock;
            info.devices[i].smpbo                       = p.sharedMemPerBlockOptin;
            info.devices[i].integrated                  = p.integrated != 0;
            info.devices[i].vmm                         = false;
            info.devices[i].vmm_granularity             = 0;
            info.devices[i].total_vram                  = p.totalGlobalMem;
            info.devices[i].warp_size                   = p.warpSize;
            info.devices[i].supports_cooperative_launch = p.cooperativeLaunch != 0;
        }
    });
    return info;
}

// glm53_ggml_hip_get_device / glm53_ggml_hip_set_device are declared (not defined) in
// common.hip.hpp. We provide thin wrappers.

int glm53_ggml_hip_get_device() {
    int dev = 0;
    hipGetDevice(&dev);
    return dev;
}

void glm53_ggml_hip_set_device(int device) {
    int cur = -1;
    hipGetDevice(&cur);
    if (cur != device) {
        GLM53_HIP_CHECK(hipSetDevice(device));
    }
}

// ----------------------------------------------------------------------------
// glm53_ggml_hip_error: invoked by the GLM53_HIP_CHECK / GLM53_HIPBLAS_CHECK macros defined
// in common.hip.hpp on the error path. Marked [[noreturn]] in the declaration
// (common.hip.hpp:155) - abort() satisfies that contract.
// ----------------------------------------------------------------------------

[[noreturn]] void glm53_ggml_hip_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    fprintf(stderr, "HIP error: %s\n  call: %s\n  in: %s at %s:%d\n", msg, stmt, func, file, line);
    fflush(stderr);
    abort();
}

// ----------------------------------------------------------------------------
// Concrete pool wrapping hipMallocAsync / hipFreeAsync.
// ----------------------------------------------------------------------------

namespace {

/* Thread-local stream that glm53_naive_pool uses for hipMallocAsync /
 * hipFreeAsync.  Defaults to hipStreamPerThread (preserves prior
 * behaviour).  Step 8 / CUDA Graphs sets this to the capture stream
 * before allocating, so the alloc node lives on the captured stream
 * and capture is not invalidated.  Set via glm53_pool_set_stream() from
 * glm53_mmq.cu wrappers; an explicit stream=0 means the legacy default
 * stream so pool ops stay ordered with legacy-stream kernels. */
static thread_local hipStream_t t_glm53_pool_stream = hipStreamPerThread;

} // anonymous namespace

extern "C" void glm53_pool_set_stream(hipStream_t stream) {
    t_glm53_pool_stream = stream;
}

namespace {

/* Freed buffers stay cached for reuse on the stream that freed them: work on
 * one stream runs in order, so a later call on that stream cannot overlap the
 * previous user. hipFreeAsync cost ~0.45 ms of host time per call and the
 * pool's first allocation after a synchronize ~0.9 ms, enough to drain the
 * single-token decode queue. */
struct glm53_cached_buffer {
    void * ptr;
    size_t size;
    hipStream_t stream;
    int device;
};

std::mutex g_glm53_pool_mutex;
std::vector<glm53_cached_buffer> g_glm53_pool_free;
constexpr size_t kDs41PoolMaxCached = 16;

struct glm53_naive_pool : public glm53_ggml_hip_pool {
    int device;

    explicit glm53_naive_pool(int device) : device(device) {}

    void * alloc(size_t size, size_t * actual_size) override {
        {
            std::lock_guard<std::mutex> lock(g_glm53_pool_mutex);
            size_t best = g_glm53_pool_free.size();
            for (size_t i = 0; i < g_glm53_pool_free.size(); ++i) {
                const glm53_cached_buffer & b = g_glm53_pool_free[i];
                if (b.device == device && b.stream == t_glm53_pool_stream && b.size >= size &&
                    (best == g_glm53_pool_free.size() || b.size < g_glm53_pool_free[best].size)) {
                    best = i;
                }
            }
            if (best < g_glm53_pool_free.size()) {
                const glm53_cached_buffer b = g_glm53_pool_free[best];
                g_glm53_pool_free.erase(g_glm53_pool_free.begin() + best);
                if (actual_size) *actual_size = b.size;
                return b.ptr;
            }
        }
        glm53_ggml_hip_set_device(device);
        void * ptr = nullptr;
        GLM53_HIP_CHECK(hipMallocAsync(&ptr, size, t_glm53_pool_stream));
        if (actual_size) *actual_size = size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        if (!ptr) return;
        {
            std::lock_guard<std::mutex> lock(g_glm53_pool_mutex);
            if (g_glm53_pool_free.size() < kDs41PoolMaxCached) {
                g_glm53_pool_free.push_back({ptr, size, t_glm53_pool_stream, device});
                return;
            }
        }
        glm53_ggml_hip_set_device(device);
        GLM53_HIP_CHECK(hipFreeAsync(ptr, t_glm53_pool_stream));
    }
};

} // anonymous namespace

extern "C" void glm53_pool_release_cached(void) {
    std::lock_guard<std::mutex> lock(g_glm53_pool_mutex);
    for (const glm53_cached_buffer & b : g_glm53_pool_free) {
        glm53_ggml_hip_set_device(b.device);
        (void)hipFreeAsync(b.ptr, b.stream);
    }
    g_glm53_pool_free.clear();
}

std::unique_ptr<glm53_ggml_hip_pool> glm53_ggml_hip_context::new_pool_for_device(int device, int /*stream_no*/) {
    return std::unique_ptr<glm53_ggml_hip_pool>(new glm53_naive_pool(device));
}

glm53_ggml_hip_context::~glm53_ggml_hip_context() {
    if (copy_event) {
        hipEventDestroy(copy_event);
        copy_event = nullptr;
    }
    // streams[][], hipblas_handles[], and pools[][] are owned-by-value
    // (hipStream_t and hipblasHandle_t are opaque handles - destroying the
    // context "should" tear them down, but in our shim ds4 manages streams
    // externally and we leave them alone. The pools auto-destruct via
    // unique_ptr.).
}
