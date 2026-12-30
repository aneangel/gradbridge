// Register a CUDA dispatch kernel so compiled PyTorch calls do not enter Python.
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

extern "C" int gradbridge_solve(void*, int, int, int, void*, void*, void*, void*, void*, void*);

namespace {
using at::Tensor;

std::tuple<Tensor, Tensor, Tensor> Solve(const Tensor& a, const Tensor& b, const Tensor& w, int64_t kind) {
  TORCH_CHECK(kind >= 0 && kind <= 2 && a.is_cuda() && a.device() == b.device() && a.device() == w.device(),
              "expected one CUDA device and a valid solver");
  TORCH_CHECK((a.scalar_type() == at::kFloat || a.scalar_type() == at::kDouble) &&
              a.scalar_type() == b.scalar_type() && a.scalar_type() == w.scalar_type(), "invalid solver dtype");
  TORCH_CHECK(b.sizes() == w.sizes() && (kind == 2 ? a.sizes() == b.sizes() :
              (a.dim() == 3 && a.size(1) == 16 && a.size(2) == 16 &&
               b.dim() == 3 && b.size(0) == a.size(0) && b.size(1) == 16 && b.size(2) == 2)),
              "invalid solver dimensions");
  int64_t n = kind == 2 ? a.numel() : a.size(0);
  TORCH_CHECK(n > 0 && n <= INT32_MAX / 256, "invalid solver batch size");
  c10::cuda::CUDAGuard guard(a.device());
  auto x = at::empty(b.sizes(), b.options());
  auto da = at::empty(a.sizes(), a.options());
  auto db = at::empty(b.sizes(), b.options());
  auto stream = c10::cuda::getCurrentCUDAStream();
  int rc = gradbridge_solve(stream.stream(), kind, n, a.scalar_type() == at::kDouble,
                            a.contiguous().data_ptr(), b.contiguous().data_ptr(), w.contiguous().data_ptr(),
                            x.data_ptr(), da.data_ptr(), db.data_ptr());
  TORCH_CHECK(rc == 0, "gradbridge solver launch failed, CUDA status ", rc);
  return {x, da, db};
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(gradbridge, m) {
  m.def("solver_vjp(Tensor a, Tensor b, Tensor w, int kind) -> (Tensor, Tensor, Tensor)");
  m.impl("solver_vjp", c10::DispatchKey::CUDA, &Solve);
}
