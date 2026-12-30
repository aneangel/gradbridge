// Bind the fused CUDA value and VJP to XLA's stream.
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Buffer = ffi::AnyBuffer;
extern "C" int gradbridge_solve(void*, int, int, int, void*, void*, void*, void*, void*, void*);

namespace {
ffi::Error Solve(void* stream, int64_t kind, Buffer a, Buffer b, Buffer w,
                 ffi::Result<Buffer> x, ffi::Result<Buffer> da, ffi::Result<Buffer> db) {
  auto dtype = a.element_type();
  size_t n = a.element_count() / (kind == 2 ? 1 : 256);
  if (kind < 0 || kind > 2 || n == 0 || n > INT32_MAX / 256 ||
      (dtype != ffi::F32 && dtype != ffi::F64) ||
      a.element_count() != n * (kind == 2 ? 1 : 256) ||
      b.element_count() != n * (kind == 2 ? 1 : 32) || da->element_count() != a.element_count() ||
      da->element_type() != dtype)
    return ffi::Error::InvalidArgument("invalid gradbridge solver dimensions or dtype");
  for (auto t : {b, w, *x, *db}) {
    if (t.element_count() != b.element_count() || t.element_type() != dtype)
      return ffi::Error::InvalidArgument("inconsistent gradbridge solver buffers");
  }
  int rc = gradbridge_solve(stream, kind, n, dtype == ffi::F64, a.untyped_data(), b.untyped_data(),
                            w.untyped_data(), x->untyped_data(), da->untyped_data(), db->untyped_data());
  if (rc) return ffi::Error::Internal("gradbridge solver CUDA launch failed");
  return ffi::Error::Success();
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(GradbridgeSolver, Solve,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<void*>>().Attr<int64_t>("kind")
        .Arg<Buffer>().Arg<Buffer>().Arg<Buffer>().Ret<Buffer>().Ret<Buffer>().Ret<Buffer>());
