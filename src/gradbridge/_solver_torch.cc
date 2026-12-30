// Register a CUDA dispatch kernel so compiled PyTorch calls do not enter Python.
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

extern "C" int gradbridge_solve(void*, int, int, int, int, void*, void*, void*, void*, void*, void*);

namespace {
using at::Tensor;

std::tuple<Tensor, Tensor, Tensor> Solve(const Tensor& a, const Tensor& b, const Tensor& w, int64_t kind) {
  TORCH_CHECK(kind >= 0 && kind <= 6 && a.is_cuda() && a.device() == b.device() && a.device() == w.device(),
              "expected one CUDA device and a valid solver");
  TORCH_CHECK((a.scalar_type() == at::kFloat || a.scalar_type() == at::kDouble) &&
              a.scalar_type() == b.scalar_type() && a.scalar_type() == w.scalar_type(), "invalid solver dtype");
  TORCH_CHECK(b.sizes() == w.sizes() && a.numel() > 0 && a.numel() <= INT32_MAX,
              "invalid solver dimensions");
  int64_t n = kind == 2 ? a.numel() : a.size(0);
  int64_t size = 16;
  bool valid = false;
  if (kind == 2) {
    valid = a.sizes() == b.sizes() && n <= INT32_MAX / 256;
  } else if (kind == 4 || kind == 5) {
    size = a.size(0);
    n = a.size(2);
    valid = a.dim() == 3 && a.size(1) == 3 &&
            (kind == 5 ? b.numel() == 1 : b.sizes() == at::IntArrayRef({size,2,n}));
  } else if (kind == 6) {
    valid = a.sizes() == at::IntArrayRef({n,16,5}) && b.sizes() == at::IntArrayRef({n,16});
  } else {
    if (kind == 3) size = a.size(1);
    valid = size > 0 && size <= 128 && a.sizes() == at::IntArrayRef({n,size,size+(kind == 3)}) &&
            b.sizes() == at::IntArrayRef({n,size,2});
  }
  TORCH_CHECK(valid, "invalid solver dimensions");
  c10::cuda::CUDAGuard guard(a.device());
  auto x = at::empty(b.sizes(), b.options());
  auto da = at::empty(a.sizes(), a.options());
  auto db = at::empty(b.sizes(), b.options());
  auto stream = c10::cuda::getCurrentCUDAStream();
  int rc = gradbridge_solve(stream.stream(), kind, n, size, a.scalar_type() == at::kDouble,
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
