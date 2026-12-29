// ncx_igpu_expert.hpp - opt-in (NCX_IGPU=1, Windows): an AMD integrated GPU computes the routed experts that miss VRAM,
// straight from ordinary host RAM through OpenCL. Same submit()/wait() contract as NcxCpuExpertPool; whatever the
// integrated GPU cannot take (format, RAM outside its window, too few jobs, any error) goes to the CPU pool.
#pragma once
#include "ncx_cpu_expert.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
namespace ncx {
class NcxIgpuExpertPool {
public:
    explicit NcxIgpuExpertPool(NcxCpuExpertPool* cpu);
    ~NcxIgpuExpertPool();
    // Shares [base, base+bytes) (4 KiB aligned, not CUDA-pinned) and checks that the integrated GPU reads the same bytes.
    bool attach(const uint8_t* base, size_t bytes);
    bool covers(const NcxCpuExpertJob& j) const;
    void submit(const NcxCpuExpertJob* jobs, int n);
    void wait();
    bool ok() const;
    void set_min_jobs(int n);
    uint64_t igpu_jobs() const;
    uint64_t cpu_jobs() const;
private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};
}  // namespace ncx
