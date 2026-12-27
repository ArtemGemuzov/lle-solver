// /usr/local/cuda-11.8/bin/nvcc -O2 -arch=sm_89 experiments/15_pinn-reproducibility/check_tanh.cu -o /tmp/check_tanh
// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 /tmp/check_tanh
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); return 1; \
} } while (0)

constexpr int size = 33536 * 64;
constexpr int repeats = 32;

template<int mode>
__global__ void evaluate(const float* x, float* y, unsigned* sm) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    unsigned id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    sm[i] = id;
    float a = x[i], b;
    if (mode == 0) b = tanhf(a);
    if (mode == 1) asm("tanh.approx.f32 %0, %1;" : "=f"(b) : "f"(a));
    if (mode == 2) b = float(tanh(double(a)));
    y[i] = b;
}

int main() {
    int count;
    CHECK(cudaGetDeviceCount(&count));
    if (!count) return 1;
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<float> x(size), ref(size), y(size), first(size);
    std::vector<unsigned> sm(size);
    for (int i = 0; i < size; ++i) {
        x[i] = normal(rng);
        ref[i] = float(std::tanh(double(x[i])));
    }
    const char* names[] = {"tanhf", "ptx", "double"};
    for (int device = 0; device < count; ++device) {
        CHECK(cudaSetDevice(device));
        char bus[32];
        CHECK(cudaDeviceGetPCIBusId(bus, sizeof(bus), device));
        float *a, *b;
        unsigned* ids;
        CHECK(cudaMalloc(&a, size * sizeof(float)));
        CHECK(cudaMalloc(&b, size * sizeof(float)));
        CHECK(cudaMalloc(&ids, size * sizeof(unsigned)));
        CHECK(cudaMemcpy(a, x.data(), size * sizeof(float), cudaMemcpyHostToDevice));
        for (int mode = 0; mode < 3; ++mode) {
            int bad = 0, batches = 0, changed = 0;
            float worst = 0;
            std::map<unsigned, int> errors, lanes, work;
            for (int j = 0; j < repeats; ++j) {
                int blocks = (size + 255) / 256;
                if (mode == 0) evaluate<0><<<blocks,256>>>(a,b,ids);
                if (mode == 1) evaluate<1><<<blocks,256>>>(a,b,ids);
                if (mode == 2) evaluate<2><<<blocks,256>>>(a,b,ids);
                CHECK(cudaGetLastError());
                CHECK(cudaMemcpy(y.data(), b, size * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK(cudaMemcpy(sm.data(), ids, size * sizeof(unsigned), cudaMemcpyDeviceToHost));
                if (!j) first = y;
                for (int i = 0; i < size; i += 256) work[sm[i]] += 256;
                int before = bad;
                for (int i = 0; i < size; ++i) {
                    float diff = std::abs(y[i] - ref[i]);
                    if (!std::isfinite(y[i]) || diff > 1e-5f) {
                        ++bad;
                        ++errors[sm[i]];
                        ++lanes[i % 32];
                    }
                    worst = std::max(worst, diff);
                    changed += first[i] != y[i];
                }
                batches += bad != before;
            }
            printf("device=%d bus=%s mode=%s errors=%d batches=%d max_abs=%.9g changed=%d",
                   device, bus, names[mode], bad, batches, worst, changed);
            printf(" active_sms=%zu", work.size());
            for (auto v : errors) printf(" sm%u=%d/%d", v.first, v.second, work[v.first]);
            for (auto v : lanes) printf(" lane%u=%d", v.first, v.second);
            printf("\n");
        }
        CHECK(cudaMemcpy(y.data(), a, size * sizeof(float), cudaMemcpyDeviceToHost));
        if (x != y) { fprintf(stderr, "Input changed\n"); return 1; }
        CHECK(cudaFree(a));
        CHECK(cudaFree(b));
        CHECK(cudaFree(ids));
    }
}
