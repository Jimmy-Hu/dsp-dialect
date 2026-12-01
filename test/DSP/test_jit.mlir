// RUN: dsp-opt %s --convert-dsp-to-linalg \
// RUN:   --one-shot-bufferize="bufferize-function-boundaries" \
// RUN:   --convert-linalg-to-loops \
// RUN:   --lower-affine \
// RUN:   --convert-scf-to-cf \
// RUN:   --convert-cf-to-llvm \
// RUN:   --expand-strided-metadata \
// RUN:   --finalize-memref-to-llvm \
// RUN:   --convert-math-to-llvm \
// RUN:   --convert-arith-to-llvm \
// RUN:   --convert-index-to-llvm \
// RUN:   --convert-func-to-llvm \
// RUN:   --reconcile-unrealized-casts | \
// RUN: mlir-runner -e main -entry-point-result=i32 \
// RUN:   -shared-libs=%dsp_obj_root/test/libDSPTestUtils%shlibext | FileCheck %s

// ------------------------------------------------------------------
// End-to-end JIT verification test for BOTH f32 and f64 precision.
// ------------------------------------------------------------------

// 1. Declare external C verification hooks for both f32 and f64.
// Bufferization will automatically lower these tensor arguments into unpacked MemRefs.
func.func private @verify_dct_result_f32(tensor<8x8xf32>) -> i32
func.func private @verify_dct_result_f64(tensor<8x8xf64>) -> i32

// 2. Define main() to run and verify both f32 and f64 in a single execution.
func.func @main() -> i32 {
    // --- Test 1: f32 (single precision) ---
    %cst_input_f32 = arith.constant dense<1.0> : tensor<8x8xf32>
    %dct_result_f32 = dsp.dct %cst_input_f32 : tensor<8x8xf32>
    %exit_f32 = func.call @verify_dct_result_f32(%dct_result_f32) : (tensor<8x8xf32>) -> i32

    // --- Test 2: f64 (double precision) ---
    %cst_input_f64 = arith.constant dense<1.0> : tensor<8x8xf64>
    %dct_result_f64 = dsp.dct %cst_input_f64 : tensor<8x8xf64>
    %exit_f64 = func.call @verify_dct_result_f64(%dct_result_f64) : (tensor<8x8xf64>) -> i32

    // Combine both exit codes via bitwise OR:
    // returns 0 ONLY if both f32 and f64 verifications succeeded.
    %exit_code = arith.ori %exit_f32, %exit_f64 : i32
    return %exit_code : i32
}

// 3. Verify that both precision paths passed and main() returned 0.
// CHECK: VERIFICATION_F32_SUCCESS
// CHECK-NEXT: VERIFICATION_F64_SUCCESS
// CHECK-NEXT: 0