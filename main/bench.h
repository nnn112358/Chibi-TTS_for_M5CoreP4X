#pragma once
// PIE / 行列積 / PSRAM マイクロベンチマーク

namespace corep4x {

struct BenchResult {
    double c_1core_gmacs = 0;
    double pie_1core_gmacs = 0;
    double pie_2core_gmacs = 0;
    double raw_pie_1c_gmacs = 0;
    double raw_pie_2c_gmacs = 0;
    double psram_copy_mbs = 0;
};

BenchResult run_matmul_bench();

}  // namespace corep4x
