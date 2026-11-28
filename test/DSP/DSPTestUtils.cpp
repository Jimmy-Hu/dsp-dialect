// ------------------------------------------------------------------
// C++ Utility library for verifying MLIR JIT execution results.
// Uses a single generic C++23 template as the Single Source of Truth,
// exposed via thin extern "C" ABI wrappers for f32 and f64.
// ------------------------------------------------------------------

#include <cmath>
#include <concepts>
#include <cstdint>
#include <iostream>
#include <string_view>

namespace
{

// ------------------------------------------------------------------
// Compile-time tolerance configuration per floating-point precision.
// f64 enforces a much stricter epsilon than f32.
// ------------------------------------------------------------------
template <std::floating_point T>
constexpr T kTolerance{static_cast<T>(1e-12)};

template <>
constexpr float kTolerance<float>{1e-4f};

// ------------------------------------------------------------------
// Generic verification core (Single Source of Truth).
// Works for any floating-point type T and any square NxN matrix size.
// For an NxN input matrix filled with 1.0, the 2D DCT-II yields:
//   - DC component [0, 0] = N
//   - All AC components   = 0.0
// ------------------------------------------------------------------
template <std::floating_point T>
int32_t verifyDctResultImpl(
    const T* const aligned,
    const intptr_t offset,
    const intptr_t size0,
    const intptr_t size1,
    const intptr_t stride0,
    const intptr_t stride1,
    const std::string_view typeLabel)
{
    const T epsilon{kTolerance<T>};
    const T* const data{aligned + offset};

    // For a square NxN matrix of all 1.0s, the exact DC value is N.
    const T expectedDc{static_cast<T>(size0)};

    bool passed{true};

    for (intptr_t i{0}; i < size0; ++i)
    {
        for (intptr_t j{0}; j < size1; ++j)
        {
            const T actualValue{data[i * stride0 + j * stride1]};
            const T expectedValue{(i == 0 && j == 0) ? expectedDc : static_cast<T>(0.0)};

            if (std::abs(actualValue - expectedValue) > epsilon)
            {
                std::cerr << "[" << typeLabel << "] Mismatch at [" << i << ", " << j << "]: "
                          << "Expected " << expectedValue << ", but got " << actualValue
                          << " (diff = " << std::abs(actualValue - expectedValue)
                          << ", tolerance = " << epsilon << ")\n";
                passed = false;
            }
        }
    }

    if (passed)
    {
        // Flush stdout explicitly so the output ordering stays deterministic
        // before mlir-runner prints the main() return code.
        std::cout << "VERIFICATION_" << typeLabel << "_SUCCESS" << std::endl;
        return 0;
    }

    std::cout << "VERIFICATION_" << typeLabel << "_FAILED" << std::endl;
    return 1;
}

} // anonymous namespace

extern "C"
{

// ------------------------------------------------------------------
// Thin C ABI wrapper for f32 (32-bit float) MemRef<NxNxf32>
// ------------------------------------------------------------------
int32_t verify_dct_result_f32(
    [[maybe_unused]] float* allocated,
    float* aligned,
    intptr_t offset,
    intptr_t size0,
    intptr_t size1,
    intptr_t stride0,
    intptr_t stride1)
{
    return verifyDctResultImpl<float>(
        aligned, offset, size0, size1, stride0, stride1, "F32");
}

// ------------------------------------------------------------------
// Thin C ABI wrapper for f64 (64-bit double) MemRef<NxNxf64>
// ------------------------------------------------------------------
int32_t verify_dct_result_f64(
    [[maybe_unused]] double* allocated,
    double* aligned,
    intptr_t offset,
    intptr_t size0,
    intptr_t size1,
    intptr_t stride0,
    intptr_t stride1)
{
    return verifyDctResultImpl<double>(
        aligned, offset, size0, size1, stride0, stride1, "F64");
}

} // extern "C"