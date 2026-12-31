// Bind the fused CUDA value and VJP to XLA's stream.
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Buffer = ffi::AnyBuffer;
extern "C" int gradbridge_solve(void*, int, int, int, int, void*, void*, void*, void*, void*, void*);

extern "C" int gradbridge_resident(void*, int, int, int, void*, void*, void*, void*, void*, void*);

namespace {
ffi::Error Solve(void* stream, int64_t kind, Buffer a, Buffer b, Buffer w,
                 ffi::Result<Buffer> x, ffi::Result<Buffer> da, ffi::Result<Buffer> db) {
  auto dtype = b.element_type();
  auto dims = a.dimensions();
  if (kind == 10 || kind == 11) {
    bool prep = kind == 10;
    if (dims.size() != 3 || !a.element_count() || a.element_count() > INT32_MAX ||
        !b.element_count() || b.element_count() > INT32_MAX)
      return ffi::Error::InvalidArgument("invalid resident inputs");
    size_t batch = dims[0], n = dims[1];
    auto shape = b.dimensions();
    if ((n != 32 && n != 64 && n != 128) || dims[2] != n + !prep ||
        da->element_count() != batch*n*(n+prep) || x->element_count() != b.element_count() + (prep ? 0 : batch*2*n) ||
        x->element_count() > INT32_MAX ||
        db->element_count() != b.element_count() ||
        (prep ? (b.element_count() != batch || w.element_count() != batch) :
         (shape.size() != 4 || shape[0] != batch || shape[2] != n || shape[3] != 2 ||
          w.element_count() != batch*4*n)))
      return ffi::Error::InvalidArgument("invalid trajectory dimensions");
    for (auto t : {a, b, w, *x, *da, *db})
      if (t.element_type() != ffi::F64)
        return ffi::Error::InvalidArgument("expected resident FP64 buffers");
    int rc = gradbridge_resident(stream, batch, n, prep ? 0 : shape[1], a.untyped_data(), b.untyped_data(),
                                w.untyped_data(), x->untyped_data(), da->untyped_data(), db->untyped_data());
    if (rc) return ffi::Error::Internal("resident solver launch failed");
    return ffi::Error::Success();
  }
  if (kind < 0 || kind > 9 || a.element_count() == 0 || a.element_count() > INT32_MAX ||
      (kind != 2 && dims.size() != 3) || (dtype != ffi::F32 && dtype != ffi::F64) ||
      a.element_type() != (kind >= 8 ? ffi::F64 : dtype) || (kind == 8 && dtype != ffi::F64) ||
      da->element_count() != a.element_count() || da->element_type() != dtype)
    return ffi::Error::InvalidArgument("invalid gradbridge solver dimensions or dtype");
  size_t n = kind == 2 ? a.element_count() : dims[0];
  size_t size = 16;
  bool valid;
  if (kind >= 8) {
    size = dims[1];
    valid = (size == 32 || size == 64 || size == 128) && dims[2] == size &&
            b.element_count() == (kind == 8 ? n : n*size*2);
  } else if (kind == 2) {
    valid = b.element_count() == n && n <= INT32_MAX / 256;
  } else if (kind == 4 || kind == 5) {
    size = dims[0];
    n = dims[2];
    valid = dims[1] == 3 && b.element_count() == (kind == 5 ? 1 : size*2*n);
  } else if (kind == 6) {
    valid = dims[1] == 16 && dims[2] == 5 && b.element_count() == n*16;
  } else {
    if (kind == 3 || kind == 7) size = dims[1];
    valid = size <= (kind == 7 ? 64 : 128) && dims[1] == size && dims[2] == size+(kind == 3) && b.element_count() == n*size*2;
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
        .Arg<Buffer>().Arg<Buffer>().Arg<Buffer>().Ret<Buffer>().Ret<Buffer>().Ret<Buffer>(),
    {ffi::Traits::kCmdBufferCompatible});
