// ncx_igpu_expert.cpp - see ncx_igpu_expert.hpp. OpenCL.dll is loaded at run time, so nothing new is linked.
#include "ncx_igpu_expert.hpp"
#include "ncx_igpu_kernels.hpp"
#include "ncx_iq_codec.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <immintrin.h>
#endif
namespace ncx {
#if defined(_WIN32)
namespace {
using H = void*;
struct Cl {
    HMODULE m = nullptr;
#define NCX_CL(ret, name, ...) ret(__stdcall* name)(__VA_ARGS__) = nullptr;
    NCX_CL(int, clGetPlatformIDs, unsigned, H*, unsigned*)
    NCX_CL(int, clGetPlatformInfo, H, unsigned, size_t, void*, size_t*)
    NCX_CL(int, clGetDeviceIDs, H, uint64_t, unsigned, H*, unsigned*)
    NCX_CL(int, clGetDeviceInfo, H, unsigned, size_t, void*, size_t*)
    NCX_CL(H, clCreateContext, void*, unsigned, H*, void*, void*, int*)
    NCX_CL(H, clCreateCommandQueue, H, H, uint64_t, int*)
    NCX_CL(H, clCreateProgramWithSource, H, unsigned, const char**, size_t*, int*)
    NCX_CL(int, clBuildProgram, H, unsigned, H*, const char*, void*, void*)
    NCX_CL(H, clCreateKernel, H, const char*, int*)
    NCX_CL(H, clCreateBuffer, H, uint64_t, size_t, void*, int*)
    NCX_CL(void*, clSVMAlloc, H, uint64_t, size_t, unsigned)
    NCX_CL(int, clSetKernelArgSVMPointer, H, unsigned, const void*)
    NCX_CL(int, clSetKernelArg, H, unsigned, size_t, const void*)
    NCX_CL(int, clEnqueueNDRangeKernel, H, H, unsigned, size_t*, size_t*, size_t*, unsigned, void*, void*)
    NCX_CL(int, clFlush, H)
    NCX_CL(int, clFinish, H)
    NCX_CL(int, clReleaseMemObject, H)
#undef NCX_CL
    bool load() {
        m = LoadLibraryA("OpenCL.dll");
        if (!m) return false;
        bool good = true;
#define NCX_GET(n) n = reinterpret_cast<decltype(n)>(GetProcAddress(m, #n)); good = good && n;
        NCX_GET(clGetPlatformIDs) NCX_GET(clGetPlatformInfo) NCX_GET(clGetDeviceIDs) NCX_GET(clGetDeviceInfo) NCX_GET(clCreateContext)
        NCX_GET(clCreateCommandQueue) NCX_GET(clCreateProgramWithSource) NCX_GET(clBuildProgram) NCX_GET(clCreateKernel) NCX_GET(clCreateBuffer)
        NCX_GET(clSVMAlloc) NCX_GET(clSetKernelArgSVMPointer) NCX_GET(clSetKernelArg) NCX_GET(clEnqueueNDRangeKernel) NCX_GET(clFlush) NCX_GET(clFinish) NCX_GET(clReleaseMemObject)
#undef NCX_GET
        return good;
    }
};
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int ggml_type(int c) { return c == DC_IQ1_S ? 19 : c == DC_IQ1_M ? 29 : c == DC_IQ2_XXS ? 16 : c == DC_IQ2_XS ? 17 : c == DC_IQ2_S ? 22 : c == DC_IQ3_XXS ? 18 : 0; }
std::string table64(const char* name, const uint64_t* t, int n) {
    std::string s = std::string("constant uint2 ") + name + "[" + std::to_string(n) + "]={";
    for (int i = 0; i < n; ++i) s += (i ? ",(uint2)(" : "(uint2)(") + std::to_string((uint32_t)t[i]) + "u," + std::to_string((uint32_t)(t[i] >> 32)) + "u)";
    return s + "};\n";
}
constexpr int MAXJ = 96, SLOTS = 16, LATN = 768, FFN = 4096;
constexpr size_t PAGE = 4096;
constexpr uint32_t NOT_READY = 0x7fc0dead;  // a NaN no kernel produces: marks a result the integrated GPU has not written yet
}  // namespace
struct NcxIgpuExpertPool::Impl {
    NcxCpuExpertPool* cpu = nullptr;
    Cl cl;
    H dev = nullptr, ctx = nullptr, q = nullptr, kpages = nullptr, buf[2] = {nullptr, nullptr};
    struct Prog { H k1 = nullptr, k2 = nullptr; };
    std::map<int, Prog> progs;
    const uint8_t* base = nullptr;
    size_t bytes = 0, start[2] = {0, 0}, len[2] = {0, 0};
    uint32_t* E = nullptr; float *X = nullptr, *Hh = nullptr, *Y = nullptr; uint64_t* O = nullptr;
    bool alive = false, cpu_pending = false;
    int min_jobs = 3;
    std::vector<NcxCpuExpertJob> mine, rest;
    uint64_t n_igpu = 0, n_cpu = 0, batches = 0;
    void die(const char* why, int code) { if (alive) std::fprintf(stderr, "[ncx] integrated GPU experts: %s (%d); the CPU takes over\n", why, code); alive = false; }
    template <class T> T* svm(size_t b) { return static_cast<T*>(cl.clSVMAlloc(ctx, 1 | (1 << 10), b, 0)); }
    bool init() {
        if (!cl.load()) { std::fprintf(stderr, "[ncx] integrated GPU experts: OpenCL not found\n"); return false; }
        H ps[8] = {}; unsigned n = 0; cl.clGetPlatformIDs(8, ps, &n);
        for (unsigned i = 0; i < n && i < 8 && !dev; ++i) {
            char b[256] = {}; cl.clGetPlatformInfo(ps[i], 0x0902, sizeof b, b, nullptr);
            if (std::strncmp(b, "AMD", 3)) continue;
            H ds[8] = {}; unsigned nd = 0; cl.clGetDeviceIDs(ps[i], 4, 8, ds, &nd);
            for (unsigned d = 0; d < nd && d < 8; ++d) { unsigned uma = 0; cl.clGetDeviceInfo(ds[d], 0x1035, 4, &uma, nullptr); if (uma) { dev = ds[d]; break; } }
        }
        if (!dev) { std::fprintf(stderr, "[ncx] integrated GPU experts: no AMD integrated GPU found\n"); return false; }
        char name[256] = {}; cl.clGetDeviceInfo(dev, 0x4038, sizeof name - 1, name, nullptr);  // CL_DEVICE_BOARD_NAME_AMD
        std::fprintf(stderr, "[ncx] integrated GPU: %s\n", name);
        int e = 0; ctx = cl.clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &e); if (e) return false;
        q = cl.clCreateCommandQueue(ctx, dev, 0, &e); if (e) return false;
        E = svm<uint32_t>(4096); X = svm<float>(SLOTS * LATN * 4); Hh = svm<float>((size_t)MAXJ * FFN * 4); Y = svm<float>((size_t)MAXJ * LATN * 4); O = svm<uint64_t>(4096);
        return E && X && Hh && Y && O;
    }
    Prog* prog(int code) {
        const int t = ggml_type(code); if (!t) return nullptr;
        auto it = progs.find(t); if (it != progs.end()) return it->second.k1 ? &it->second : nullptr;
        Prog p; std::string s;
        if (t == 16) s += table64("G", iqtab::iq2xxs_grid, 256);
        if (t == 17) s += table64("G2", iqtab::iq2xs_grid, 512);
        if (t == 22) s += table64("GS", iqtab::iq2s_grid, 1024);
        if (t == 19 || t == 29) s += table64("G1", iqtab::iq1s_grid, 2048);
        if (t == 18) { s += "constant uint G3[256]={"; for (int i = 0; i < 256; ++i) s += (i ? "," : "") + std::to_string(iqtab::iq3xxs_grid[i]) + "u"; s += "};\n"; }
        s += kNcxIgpuCl; const char* sp = s.c_str(); int e = 0;
        H pr = cl.clCreateProgramWithSource(ctx, 1, &sp, nullptr, &e);
        const std::string o = "-cl-std=CL2.0 -cl-fast-relaxed-math -cl-mad-enable -DFMT=" + std::to_string(t);
        if (!e) e = cl.clBuildProgram(pr, 1, &dev, o.c_str(), nullptr, nullptr);
        if (!e) {
            int a = 0, b = 0; p.k1 = cl.clCreateKernel(pr, "expert_a", &a); p.k2 = cl.clCreateKernel(pr, "expert_b", &b);
            if (a || b) p.k1 = nullptr;
            if (!kpages) kpages = cl.clCreateKernel(pr, "pages", &b);
            if (p.k1) for (H k : {p.k1, p.k2}) { cl.clSetKernelArg(k, 0, 8, &buf[0]); cl.clSetKernelArg(k, 1, 8, &buf[1]); cl.clSetKernelArgSVMPointer(k, 2, E); }
            if (p.k1) { cl.clSetKernelArgSVMPointer(p.k1, 3, X); cl.clSetKernelArgSVMPointer(p.k1, 4, Hh); cl.clSetKernelArgSVMPointer(p.k2, 3, Hh); cl.clSetKernelArgSVMPointer(p.k2, 4, Y); }
        } else std::fprintf(stderr, "[ncx] integrated GPU experts: format %d did not build (%d)\n", t, e);
        return (progs[t] = p).k1 ? &progs[t] : nullptr;
    }
    // Block and page of `ptr` (n bytes must fit in one block); false when outside.
    bool place(const uint8_t* ptr, size_t n, uint32_t& v) const {
        if (ptr < base || ptr + n > base + bytes) return false;
        const size_t o = (size_t)(ptr - base); if (o % PAGE) return false;
        for (uint32_t b = 0; b < 2; ++b) if (buf[b] && o >= start[b] && o + n <= start[b] + len[b]) { v = (uint32_t)((o - start[b]) / PAGE) | (b << 31); return true; }
        return false;
    }
    bool covers(const NcxCpuExpertJob& j) const {
        uint32_t a, b; const int t1 = ggml_type(j.c1), t2 = ggml_type(j.c2);
        if (!alive || !t1 || !t2 || j.flags || j.w2_ptr) return false;
        return place(j.slab, (size_t)FFN * 3 * iq_sb_bytes(j.c1), a) && place(j.slab + j.w2off, (size_t)LATN * 16 * iq_sb_bytes(j.c2), b);
    }
};
NcxIgpuExpertPool::NcxIgpuExpertPool(NcxCpuExpertPool* cpu) : p_(new Impl) { p_->cpu = cpu; p_->alive = p_->init(); }
NcxIgpuExpertPool::~NcxIgpuExpertPool() { if (p_->q) p_->cl.clFinish(p_->q); }
bool NcxIgpuExpertPool::ok() const { return p_->alive; }
void NcxIgpuExpertPool::set_min_jobs(int n) { p_->min_jobs = n; }
uint64_t NcxIgpuExpertPool::igpu_jobs() const { return p_->n_igpu; }
uint64_t NcxIgpuExpertPool::cpu_jobs() const { return p_->n_cpu; }
bool NcxIgpuExpertPool::covers(const NcxCpuExpertJob& j) const { return p_->covers(j); }
bool NcxIgpuExpertPool::attach(const uint8_t* base, size_t bytes) {
    Impl& I = *p_; if (!I.alive) return false;
    bytes &= ~(PAGE - 1); const size_t overlap = (size_t)8 << 20, cap = (size_t)8 << 30;
    I.base = base; I.bytes = bytes; I.start[0] = 0; I.len[0] = std::min(bytes, bytes > cap ? bytes / 2 / PAGE * PAGE + overlap : bytes);
    if (I.len[0] < bytes) { I.start[1] = I.len[0] - overlap; I.len[1] = bytes - I.start[1]; }
    for (int b = 0; b < 2; ++b) {
        int e = 0;
        if (!I.len[b]) { I.buf[b] = I.buf[0]; continue; }
        if (I.len[b] > ((size_t)9 << 30)) { I.die("RAM window too large", 0); return false; }
        I.buf[b] = I.cl.clCreateBuffer(I.ctx, (1 << 3) | (1 << 2), I.len[b], const_cast<uint8_t*>(base) + I.start[b], &e);
        if (e) { I.die("could not share RAM", e); return false; }
    }
    if (!I.prog(DC_IQ2_XXS)) { I.die("kernels did not build", 0); return false; }
    // Read every page back: over-committed shared memory returns wrong bytes without an error.
    for (int b = 0; b < 2; ++b) {
        if (!I.len[b]) continue;
        uint64_t n = I.len[b] / PAGE, want = 0, got = 0; const uint64_t* a = reinterpret_cast<const uint64_t*>(base + I.start[b]);
        for (uint64_t i = 0; i < n; ++i) want += a[i * 512] + a[i * 512 + 511];
        size_t g = 256; I.cl.clSetKernelArg(I.kpages, 0, 8, &I.buf[b]); I.cl.clSetKernelArgSVMPointer(I.kpages, 1, I.O); I.cl.clSetKernelArg(I.kpages, 2, 8, &n);
        int e = I.cl.clEnqueueNDRangeKernel(I.q, I.kpages, 1, nullptr, &g, nullptr, 0, nullptr, nullptr); if (!e) e = I.cl.clFinish(I.q);
        for (int i = 0; i < 256; ++i) got += I.O[i];
        if (e || got != want) { I.die("shared RAM read back wrong", e); return false; }
    }
    if (!I.len[1]) I.start[1] = I.bytes;
    return true;
}
void NcxIgpuExpertPool::submit(const NcxCpuExpertJob* jobs, int n) {
    Impl& I = *p_; wait(); I.mine.clear(); I.rest.clear();
    const float* slot[SLOTS] = {}; int ns = 0;
    for (int i = 0; i < n; ++i) {
        const NcxCpuExpertJob& j = jobs[i]; int s = 0;
        while (s < ns && slot[s] != j.z) ++s;
        const bool same = I.mine.empty() || (j.c1 == I.mine[0].c1 && j.c2 == I.mine[0].c2);
        if (s >= SLOTS || (int)I.mine.size() >= MAXJ || !same || !I.covers(j)) { I.rest.push_back(j); continue; }
        if (s == ns) { slot[ns++] = j.z; std::memcpy(I.X + (size_t)s * LATN, j.z, LATN * 4); }
        uint32_t a = 0, b = 0; I.place(j.slab, 1, a); I.place(j.slab, (size_t)FFN * 3 * iq_sb_bytes(j.c1), a); I.place(j.slab + j.w2off, (size_t)LATN * 16 * iq_sb_bytes(j.c2), b);
        uint32_t* E = I.E + I.mine.size() * 4; E[0] = a; E[1] = (uint32_t)s; E[2] = b; I.mine.push_back(j);
    }
    Impl::Prog *p1 = nullptr, *p2 = nullptr;
    if ((int)I.mine.size() >= I.min_jobs) { p1 = I.prog(I.mine[0].c1); p2 = I.prog(I.mine[0].c2); }
    if (p1 && p2) {
        size_t m = I.mine.size(), g1 = m * 6144, l1 = 192, g2 = m * 12288, l2 = 128;
        std::fill_n(reinterpret_cast<uint32_t*>(I.Y), m * LATN, NOT_READY);
        int e = I.cl.clEnqueueNDRangeKernel(I.q, p1->k1, 1, nullptr, &g1, &l1, 0, nullptr, nullptr);
        if (!e) e = I.cl.clEnqueueNDRangeKernel(I.q, p2->k2, 1, nullptr, &g2, &l2, 0, nullptr, nullptr);
        if (!e) e = I.cl.clFlush(I.q);
        if (e) { I.die("could not start work", e); p1 = nullptr; }
    } else p1 = nullptr;
    if (!p1) { I.rest.insert(I.rest.end(), I.mine.begin(), I.mine.end()); I.mine.clear(); }
    I.n_igpu += I.mine.size(); I.n_cpu += I.rest.size(); ++I.batches;
    if (I.batches % 5000 == 0) std::fprintf(stderr, "[ncx] integrated GPU experts: %.1f%% of missed experts so far (%.1f per batch)\n", 100.0 * I.n_igpu / (double)(I.n_igpu + I.n_cpu), (double)(I.n_igpu + I.n_cpu) / I.batches);
    if (!I.rest.empty()) { I.cpu->submit(I.rest.data(), (int)I.rest.size()); I.cpu_pending = true; }
}
void NcxIgpuExpertPool::wait() {
    Impl& I = *p_;
    if (I.cpu_pending) { I.cpu->wait(); I.cpu_pending = false; }
    if (I.mine.empty()) return;
    // Wait for the results themselves: a "done" flag can reach the CPU before the last of them (seen in 0.7% of batches).
    const volatile uint32_t* y = reinterpret_cast<const volatile uint32_t*>(I.Y);
    const double t = now_ms(); bool late = false; uint32_t spins = 0;
    for (size_t i = 0; i < I.mine.size() * LATN && !late; ++i)
        while (y[i] == NOT_READY) { _mm_pause(); if ((++spins & 4095) == 0 && now_ms() - t > 2000.0) { late = true; break; } }
    if (late) { I.die("no answer within 2 s", 0); I.cpu->run(I.mine.data(), (int)I.mine.size()); }
    else for (size_t i = 0; i < I.mine.size(); ++i) std::memcpy(I.mine[i].y, I.Y + i * LATN, LATN * 4);
    I.mine.clear();
}
#else
struct NcxIgpuExpertPool::Impl { NcxCpuExpertPool* cpu = nullptr; };
NcxIgpuExpertPool::NcxIgpuExpertPool(NcxCpuExpertPool* cpu) : p_(new Impl) { p_->cpu = cpu; }
NcxIgpuExpertPool::~NcxIgpuExpertPool() = default;
bool NcxIgpuExpertPool::ok() const { return false; }
void NcxIgpuExpertPool::set_min_jobs(int) {}
uint64_t NcxIgpuExpertPool::igpu_jobs() const { return 0; }
uint64_t NcxIgpuExpertPool::cpu_jobs() const { return 0; }
bool NcxIgpuExpertPool::covers(const NcxCpuExpertJob&) const { return false; }
bool NcxIgpuExpertPool::attach(const uint8_t*, size_t) { return false; }
void NcxIgpuExpertPool::submit(const NcxCpuExpertJob* j, int n) { p_->cpu->submit(j, n); }
void NcxIgpuExpertPool::wait() { p_->cpu->wait(); }
#endif
}  // namespace ncx
