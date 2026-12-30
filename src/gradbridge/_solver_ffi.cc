// Bind the fused CUDA value and VJP to XLA's stream.
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Buffer = ffi::AnyBuffer;
extern "C" int gradbridge_solve(void*, int, int, int, int, void*, void*, void*, void*, void*, void*);

namespace {
ffi::Error Solve(void* stream, int64_t kind, Buffer a, Buffer b, Buffer w,
                 ffi::Result<Buffer> x, ffi::Result<Buffer> da, ffi::Result<Buffer> db) {
  auto dtype = a.element_type();
  auto dims = a.dimensions();
  if (kind < 0 || kind > 6 || a.element_count() == 0 || a.element_count() > INT32_MAX ||
      (kind != 2 && dims.size() != 3) || (dtype != ffi::F32 && dtype != ffi::F64) ||
      da->element_count() != a.element_count() || da->element_type() != dtype)
    return ffi::Error::InvalidArgument("invalid gradbridge solver dimensions or dtype");
  size_t n = kind == 2 ? a.element_count() : dims[0];
  size_t size = 16;
  bool valid;
  if (kind == 2) {
    valid = b.element_count() == n && n <= INT32_MAX / 256;
  } else if (kind == 4 || kind == 5) {
    size = dims[0];
    n = dims[2];
    valid = dims[1] == 3 && b.element_count() == (kind == 5 ? 1 : size*2*n);
  } else if (kind == 6) {
    valid = dims[1] == 16 && dims[2] == 5 && b.element_count() == n*16;
  } else {
    if (kind == 3) size = dims[1];
    valid = size <= 128 && dims[1] == size && dims[2] == size+(kind == 3) && b.element_count() == n*size*2;
  }
  if (!valid) return ffi::Error::InvalidArgument("invalid gradbridge solver shape");
  for (auto t : {b, w, *x, *db}) {
    if (t.element_count() != b.element_count() || t.element_type() != dtype)
      return ffi::Error::InvalidArgument("inconsistent gradbridge solver buffers");
  }
  int rc = gradbridge_solve(stream, kind, n, size, dtype == ffi::F64, a.untyped_data(), b.untyped_data(),
                            w.untyped_data(), x->untyped_data(), da->untyped_data(), db->untyped_data());
  if (rc) return ffi::Error::Internal("gradbridge solver CUDA launch failed");
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(GradbridgeSolver, Solve,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<void*>>().Attr<int64_t>("kind")
        .Arg<Buffer>().Arg<Buffer>().Arg<Buffer>().Ret<Buffer>().Ret<Buffer>().Ret<Buffer>());
