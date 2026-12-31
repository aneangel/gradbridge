// Register a CUDA dispatch kernel so compiled PyTorch calls do not enter Python.
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

extern "C" int gradbridge_solve(void*, int, int, int, int, void*, void*, void*, void*, void*, void*);

extern "C" int gradbridge_resident(void*, int, int, int, void*, void*, void*, void*, void*, void*);

namespace {
using at::Tensor;

std::tuple<Tensor, Tensor, Tensor> Solve(const Tensor& a, const Tensor& b, const Tensor& w, int64_t kind) {
  TORCH_CHECK(kind >= 0 && kind <= 11 && a.is_cuda() && a.device() == b.device() && a.device() == w.device(),
              "expected one CUDA device and a valid solver");
  TORCH_CHECK((b.scalar_type() == at::kFloat || b.scalar_type() == at::kDouble) &&
              a.scalar_type() == (kind >= 8 ? at::kDouble : b.scalar_type()) &&
              (kind != 8 || b.scalar_type() == at::kDouble) && b.scalar_type() == w.scalar_type(), "invalid solver dtype");
  if (kind == 10 || kind == 11) {
    bool prep = kind == 10;
    TORCH_CHECK(a.dim() == 3 && a.scalar_type() == at::kDouble && b.scalar_type() == at::kDouble &&
                a.numel() > 0 && a.numel() <= INT32_MAX && b.numel() > 0 && b.numel() <= INT32_MAX,
                "expected nonempty FP64 resident inputs");
    int64_t batch = a.size(0), n = a.size(1);
    TORCH_CHECK((n == 32 || n == 64 || n == 128) && a.size(2) == n + !prep,
                "invalid resident matrix dimensions");
    TORCH_CHECK(prep ? (b.numel() == batch && w.numel() == batch) :
                (b.dim() == 4 && b.size(0) == batch && b.size(2) == n && b.size(3) == 2 &&
                 w.sizes() == at::IntArrayRef({batch,2,n,2})), "invalid trajectory dimensions");
    c10::cuda::CUDAGuard guard(a.device());
    TORCH_CHECK(prep || b.numel() + batch*2*n <= INT32_MAX, "resident history too large");
    auto x = prep ? at::empty(b.sizes(), a.options()) :
                    at::empty({batch*(b.size(1)+1),n,2}, a.options());
    auto da = at::empty({batch,n,n+prep}, a.options());
    auto db = at::empty(b.sizes(), a.options());
    auto stream = c10::cuda::getCurrentCUDAStream();
    int rc = gradbridge_resident(stream.stream(), batch, n, prep ? 0 : b.size(1),
        a.contiguous().data_ptr(), b.contiguous().data_ptr(), w.contiguous().data_ptr(),
        x.data_ptr(), da.data_ptr(), db.data_ptr());
    TORCH_CHECK(rc == 0, "resident solver launch failed, CUDA status ", rc);
    return {x, da, db};
  }
  TORCH_CHECK(b.sizes() == w.sizes() && a.numel() > 0 && a.numel() <= INT32_MAX,
              "invalid solver dimensions");
  int64_t n = kind == 2 ? a.numel() : a.size(0);
  int64_t size = 16;
  bool valid = false;
  if (kind >= 8) {
    size = a.size(1);
    valid = (size == 32 || size == 64 || size == 128) && a.sizes() == at::IntArrayRef({n,size,size}) &&
            (kind == 8 ? b.numel() == n : b.sizes() == at::IntArrayRef({n,size,2}));
  } else if (kind == 2) {
    valid = a.sizes() == b.sizes() && n <= INT32_MAX / 256;
  } else if (kind == 4 || kind == 5) {
    size = a.size(0);
    n = a.size(2);
    valid = a.dim() == 3 && a.size(1) == 3 &&
            (kind == 5 ? b.numel() == 1 : b.sizes() == at::IntArrayRef({size,2,n}));
  } else if (kind == 6) {
    valid = a.sizes() == at::IntArrayRef({n,16,5}) && b.sizes() == at::IntArrayRef({n,16});
  } else {
    if (kind == 3 || kind == 7) size = a.size(1);
    valid = size > 0 && size <= (kind == 7 ? 64 : 128) && a.sizes() == at::IntArrayRef({n,size,size+(kind == 3)}) &&
            b.sizes() == at::IntArrayRef({n,size,2});
  }
  TORCH_CHECK(valid, "invalid solver dimensions");
  c10::cuda::CUDAGuard guard(a.device());
  auto x = at::empty(b.sizes(), b.options());
  auto da = at::empty(a.sizes(), b.options());
  auto db = at::empty(b.sizes(), b.options());
  auto stream = c10::cuda::getCurrentCUDAStream();
  int rc = gradbridge_solve(stream.stream(), kind, n, size, b.scalar_type() == at::kDouble,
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
