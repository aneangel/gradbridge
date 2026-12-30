// One half warp per system. Keep the row in registers and transpose the
// factors once in shared memory for the adjoint solve.
#include <cuda_runtime.h>
#include <cmath>

namespace {
constexpr unsigned mask = 0xffff;

template <typename T>
__device__ T get(T value, int lane) {
  return __shfl_sync(mask, value, lane);
}

template <typename T, bool springs>
__global__ void Linear(const T* a, const T* b, const T* w, T* x, T* da, T* db) {
  __shared__ T lu[16][17];
  int i = threadIdx.x;
  int row = blockIdx.x * 16 + i;
  T r[16], off = 0, diag = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    T z = a[row * 16 + j];
    r[j] = springs ? T(i == j) - z : z;
    if (i == j) diag = fabs(r[j]);
    else off += fabs(r[j]);
  }
  // No pivoting. Reject unsupported systems uniformly across the warp.
  if (!__all_sync(mask, isfinite(diag) && diag > off)) {
    x[2*row] = x[2*row+1] = db[2*row] = db[2*row+1] = NAN;
    for (int j = 0; j < 16; ++j) da[16*row+j] = NAN;
    return;
  }
  T y = b[2*row], z = b[2*row+1];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    T m = r[k] / get(r[k], k);
    T p = get(y, k), q = get(z, k);
    if (i > k) {
      r[k] = m;
      y -= m * p;
      z -= m * q;
    }
#pragma unroll
    for (int j = k+1; j < 16; ++j) {
      T u = get(r[j], k);
      if (i > k) r[j] -= m * u;
    }
  }
#pragma unroll
  for (int j = 0; j < 16; ++j) lu[i][j] = r[j];
  __syncwarp(mask);
#pragma unroll
  for (int k = 15; k >= 0; --k) {
    if (i == k) {
      y /= r[k];
      z /= r[k];
    }
    T p = get(y, k), q = get(z, k);
    if (i < k) {
      y -= r[k] * p;
      z -= r[k] * q;
    }
  }
  T v = w[2*row], u = w[2*row+1];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    if (i == k) {
      v /= r[k];
      u /= r[k];
    }
    T p = get(v, k), q = get(u, k);
    if (i > k) {
      v -= lu[k][i] * p;
      u -= lu[k][i] * q;
    }
  }
#pragma unroll
  for (int k = 15; k > 0; --k) {
    T p = get(v, k), q = get(u, k);
    if (i < k) {
      v -= lu[k][i] * p;
      u -= lu[k][i] * q;
    }
  }
  x[2*row] = y;
  x[2*row+1] = z;
  db[2*row] = v;
  db[2*row+1] = u;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    T g = v * get(y, j) + u * get(z, j);
    da[row*16+j] = springs ? g : -g;
  }
}

template <typename T>
__global__ void Pendulum(int n, const T* a, const T* b, const T* w, T* x, T* da, T* db) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  T c = a[i], t = b[i], y = t;
#pragma unroll
  for (int k = 0; k < (sizeof(T) == 4 ? 3 : 4); ++k) {
    y -= ((y - t) + c * sin(y)) / (1 + c * cos(y));
  }
  // Check one more Newton correction near the edge of the contraction domain.
  T s = sin(y), d = 1 + c * cos(y);
  if (fabs(c) > T(0.25)) {
    y -= ((y - t) + c * s) / d;
    s = sin(y);
    d = 1 + c * cos(y);
  }
  T v = w[i] / d;
  T tol = sizeof(T) == 4 ? 5e-7 : 1e-15;
  if (!(fabs(c) <= T(0.5) && fabs((y - t) + c * s) <= tol * (1 + fabs(t)))) {
    y = v = NAN;
  }
  x[i] = y;
  da[i] = -v * s;
  db[i] = v;
}

template <typename T>
void Launch(cudaStream_t stream, int kind, int n, const T* a, const T* b, const T* w, T* x, T* da, T* db) {
  if (kind == 0) Linear<T, false><<<n, 16, 0, stream>>>(a,b,w,x,da,db);
  else if (kind == 1) Linear<T, true><<<n, 16, 0, stream>>>(a,b,w,x,da,db);
  else Pendulum<<<(n+255)/256, 256, 0, stream>>>(n,a,b,w,x,da,db);
}
}  // namespace

extern "C" int gradbridge_solve(cudaStream_t stream, int kind, int n, int wide, void* a, void* b,
                                void* w, void* x, void* da, void* db) {
  if (wide) Launch(stream,kind,n,(double*)a,(double*)b,(double*)w,(double*)x,(double*)da,(double*)db);
  else Launch(stream,kind,n,(float*)a,(float*)b,(float*)w,(float*)x,(float*)da,(float*)db);
  return cudaGetLastError();
}
