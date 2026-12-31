// One half warp per system. Keep the row in registers and transpose the
// factors once in shared memory for the adjoint solve.
#include <cuda_runtime.h>
#include <cmath>
#include <cfloat>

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

// Compensate long FP32 triangular updates, including the product residual.
template <typename T>
__device__ void Subtract(T& sum, T& error, T a, T b) {
  if constexpr (sizeof(T) == 4) {
    T product = __fmul_rn(a, b);
    T delta = __fsub_rn(error, product);
    T next = __fadd_rn(sum, delta);
    error = __fsub_rn(delta, __fsub_rn(next, sum)) - fmaf(a, b, -product);
    sum = next;
  } else {
    sum -= a*b;
  }
}

// Mirrored Cholesky factors let both sweeps read a contiguous row.
// The four columns share the same pivot and triangular updates.
template <typename T, int rows>
__global__ void Positive(int n, const T* f, const T* b, const T* w, T* x, T* da, T* db) {
  int lane = threadIdx.x;
  int base = blockIdx.x * n;
  f += base * n;
  __shared__ T sol[32*rows][4];
  T y[rows][4];
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    int i = lane+32*r;
    for (int h = 0; h < 2; ++h) {
      y[r][h] = i < n ? b[2*(base+i)+h] : 0;
      y[r][h+2] = i < n ? w[2*(base+i)+h] : 0;
    }
  }
  for (int pass = 0; pass < 2; ++pass) {
    T error[rows][4] = {};
    for (int k = 0; k < n; ++k) {
      int j = pass ? n-1-k : k;
      T pivot = f[j*n+j], p[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        T z = 0;
#pragma unroll
        for (int r = 0; r < rows; ++r)
          if (j/32 == r) z = y[r][h];
        p[h] = __shfl_sync(0xffffffff, z, j%32) * pivot;
      }
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        int i = lane+32*r;
        if (i == j) {
          for (int h = 0; h < 4; ++h) y[r][h] = p[h];
        } else if (i < n && (pass ? i < j : i > j)) {
          T l = f[j*n+i];
          for (int h = 0; h < 4; ++h) Subtract(y[r][h], error[r][h], l, p[h]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    int i = lane+32*r;
    if (i < n) {
      for (int h = 0; h < 2; ++h) {
        x[2*(base+i)+h] = sol[i][h] = y[r][h];
        db[2*(base+i)+h] = sol[i][h+2] = y[r][h+2];
      }
    }
  }
  __syncwarp();
  for (int i = 0; i < n; ++i)
    for (int j = lane; j < n; j += 32)
      da[(base+i)*n+j] = -sol[i][2]*sol[j][0] - sol[i][3]*sol[j][1];
}

// Each lane owns up to four rows. Apply the pivot sequence to B and
// scatter the adjoint back through the inverse permutation.
template <typename T, int rows>
__device__ void DensePair(int n, const T* lu, const T* b, const T* w, T* x, T* db, const T* inc) {
  int lane = threadIdx.x;
  __shared__ int perm[128];
  T y[rows][2], v[rows][2];
  for (int i = lane; i < n; i += 32) perm[i] = i;
  __syncwarp();
  if (lane == 0) {
    for (int i = 0; i < n; ++i) {
      int j = int(lu[i*(n+1)+n]);
      if (j >= i && j < n) {
        int tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    int i = lane + 32*r;
    for (int h = 0; h < 2; ++h) {
      y[r][h] = i < n ? b[2*perm[i]+h] + (inc ? inc[2*perm[i]+h] : 0) : 0;
      v[r][h] = i < n ? w[2*i+h] : 0;
    }
  }
  // L then U for the primal, U^T then L^T for the adjoint.
  for (int pass = 0; pass < 2; ++pass) {
    T ey[rows][2] = {}, ev[rows][2] = {};
    for (int k = 0; k < n; ++k) {
      int j = pass ? n-1-k : k;
      T pivot = lu[j*(n+2)];
      T p[2], q[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        T a = 0, c = 0;
#pragma unroll
        for (int r = 0; r < rows; ++r) {
          if (j/32 == r) { a = y[r][h]; c = v[r][h]; }
        }
        p[h] = __shfl_sync(0xffffffff, a, j%32);
        q[h] = __shfl_sync(0xffffffff, c, j%32);
        if (pass) p[h] /= pivot;
        else q[h] /= pivot;
      }
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        int i = lane + 32*r;
        if (i == j) {
          for (int h = 0; h < 2; ++h) {
            y[r][h] = p[h];
            v[r][h] = q[h];
          }
        } else if (i < n && (pass ? i < j : i > j)) {
          T l = lu[i*(n+1)+j], u = lu[j*(n+1)+i];
          for (int h = 0; h < 2; ++h) {
            Subtract(y[r][h], ey[r][h], l, p[h]);
            Subtract(v[r][h], ev[r][h], u, q[h]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    int i = lane + 32*r;
    if (i < n) {
      for (int h = 0; h < 2; ++h) {
        x[2*i+h] = y[r][h];
        db[2*perm[i]+h] = v[r][h];
      }
    }
  }
  __syncwarp();
}

template <typename T, int rows>
__global__ void Dense(int n, const T* lu, const T* b, const T* w, T* x, T* da, T* db) {
  int base = blockIdx.x*n;
  DensePair<T,rows>(n,lu+base*(n+1),b+2*base,w+2*base,x+2*base,db+2*base,nullptr);
  for (int i = 0; i < n; ++i) {
    for (int j = threadIdx.x; j < n; j += 32)
      da[(base+i)*(n+1)+j] = -db[2*(base+i)]*x[2*(base+j)] - db[2*(base+i)+1]*x[2*(base+j)+1];
    if (!threadIdx.x) da[(base+i)*(n+1)+n] = 0;
  }
}

// Store the batch dimension last for coalesced Thomas sweeps.
template <typename T>
__global__ void FactorBands(int batch, int n, const T* a, T* f) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= batch) return;
  T d = 1;
  for (int i = 0; i < n; ++i) {
    int j = 3*i*batch+t;
    T l = i ? a[j] : 0;
    T u = i+1 < n ? a[j+2*batch] : 0;
    T diag = a[j+batch];
    T m = l / d;
    d = diag - (i ? m*a[j-batch] : 0);
    if (!(isfinite(diag) && fabs(diag) > fabs(l)+fabs(u))) d = NAN;
    f[j] = m;
    f[j+batch] = d;
    f[j+2*batch] = u;
  }
}

template <typename T>
__global__ void Bands(int batch, int n, const T* f, const T* b, const T* w, T* x, T* da, T* db) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= batch) return;
  T y[2] = {}, v[2] = {};
  for (int i = 0; i < n; ++i) {
    int j = 3*i*batch+t;
    T l = f[j], d = f[j+batch], u = i ? f[j-batch] : 0;
    for (int h = 0; h < 2; ++h) {
      int k = (2*i+h)*batch+t;
      x[k] = y[h] = b[k] - l*y[h];
      db[k] = v[h] = (w[k] - u*v[h])/d;
    }
  }
  T next[2] = {}, adj[2] = {};
  for (int i = n-1; i >= 0; --i) {
    int j = 3*i*batch+t;
    T u = f[j+2*batch], d = f[j+batch], l = i+1 < n ? f[j+3*batch] : 0;
    T diag = 0, upper = 0, lower = 0;
    for (int h = 0; h < 2; ++h) {
      int k = (2*i+h)*batch+t;
      T p = (x[k] - u*next[h])/d, q = db[k] - l*adj[h];
      diag -= p*q;
      upper -= next[h]*q;
      lower -= p*adj[h];
      x[k] = next[h] = p;
      db[k] = adj[h] = q;
    }
    da[j+batch] = diag;
    da[j+2*batch] = upper;
    if (i+1 < n) da[j+3*batch] = lower;
    if (!i) da[j] = 0;
  }
}

// Each thread solves four rows as an affine function of its incoming
// pair of values. Compose chunk boundaries with a parallel prefix scan.
template <typename T>
__global__ void ScanBands(int batch, int n, const T* f, const T* b, const T* w, T* x, T* da, T* db) {
  __shared__ T buf[6][256];
  int lane = threadIdx.x, chunk = lane / 8, sys = blockIdx.x*8 + lane%8;
  T y[4][2], v[4][2], left[4], right[4], diag[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    int i = chunk*4+r;
    bool valid = sys < batch && i < n;
    int j = 3*i*batch+sys;
    diag[r] = valid ? f[j+batch] : 1;
    left[r] = valid ? -f[j] : 0;
    right[r] = valid && i ? -f[j-batch]/diag[r] : 0;
    for (int h = 0; h < 2; ++h) {
      int k = (2*i+h)*batch+sys;
      y[r][h] = valid ? b[k] : 0;
      v[r][h] = valid ? w[k]/diag[r] : 0;
    }
  }
#pragma unroll
  for (int reverse = 0; reverse < 2; ++reverse) {
    T p[4], q[4];
    int sign = reverse ? -1 : 1;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      int r = reverse ? 3-k : k;
      if (reverse) {
        int i = chunk*4+r;
        bool valid = sys < batch && i+1 < n;
        int j = 3*i*batch+sys;
        left[r] = valid ? -f[j+2*batch]/diag[r] : 0;
        right[r] = valid ? -f[j+3*batch] : 0;
        for (int h = 0; h < 2; ++h) y[r][h] /= diag[r];
      }
      p[r] = left[r];
      q[r] = right[r];
      if (k) {
        for (int h = 0; h < 2; ++h) {
          y[r][h] += left[r]*y[r-sign][h];
          v[r][h] += right[r]*v[r-sign][h];
        }
        p[r] *= p[r-sign];
        q[r] *= q[r-sign];
      }
    }
    int end = reverse ? 0 : 3;
    T m[6] = {y[end][0], y[end][1], v[end][0], v[end][1], p[end], q[end]};
#pragma unroll
    for (int step = 1; step <= 16; step *= 2) {
      __syncthreads();
      for (int h = 0; h < 6; ++h) buf[h][lane] = m[h];
      __syncthreads();
      int src = lane - sign*step*8;
      if (src >= 0 && src < 256) {
        for (int h = 0; h < 4; ++h) m[h] += m[4+h/2]*buf[h][src];
        m[4] *= buf[4][src];
        m[5] *= buf[5][src];
      }
    }
    __syncthreads();
    for (int h = 0; h < 4; ++h) buf[h][lane] = m[h];
    __syncthreads();
    int prev = lane-sign*8;
    if (prev >= 0 && prev < 256) {
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        for (int h = 0; h < 2; ++h) {
          y[r][h] += p[r]*buf[h][prev];
          v[r][h] += q[r]*buf[2+h][prev];
        }
      }
    }
  }
  __syncthreads();
  for (int h = 0; h < 2; ++h) {
    buf[h][lane] = y[0][h];
    buf[h+2][lane] = y[3][h];
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    int i = chunk*4+r;
    if (sys < batch && i < n) {
      T lo = 0, d = 0, up = 0;
      for (int h = 0; h < 2; ++h) {
        int k = (2*i+h)*batch+sys;
        x[k] = y[r][h];
        db[k] = v[r][h];
        d -= v[r][h]*y[r][h];
        if (i) lo -= v[r][h]*(r ? y[r-1][h] : buf[h+2][lane-8]);
        if (i+1 < n) up -= v[r][h]*(r < 3 ? y[r+1][h] : buf[h][lane+8]);
      }
      int j = 3*i*batch+sys;
      da[j] = lo;
      da[j+batch] = d;
      da[j+2*batch] = up;
    }
  }
}

// Absolute link angles measured from downward vertical. Each tip mass
// contributes to every upstream link. Positive armatures keep M SPD.
template <typename T>
__global__ void Chain(const T* a, const T* b, const T* w, T* x, T* da, T* db) {
  int i = threadIdx.x, row = blockIdx.x*16+i;
  a += 5*row;
  da += 5*row;
  T c = cos(a[0]), s = sin(a[0]), speed = a[1], len = a[2], tail = a[3], arm = a[4];
  if (!__all_sync(mask, len > 0 && tail > 0 && arm > 0)) {
    x[row] = db[row] = NAN;
    for (int j = 0; j < 5; ++j) da[j] = NAN;
    return;
  }
  for (int h = 1; h < 16; h *= 2) {
    T m = __shfl_down_sync(mask, tail, h, 16);
    if (i+h < 16) tail += m;
  }
  T g = T(9.81);
  T r[16], y = b[row] - g*tail*len*s, z = w[row];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    T cj = get(c,j), sj = get(s,j), vj = get(speed,j);
    T scale = len * get(len,j) * get(tail,max(i,j));
    r[j] = scale*(c*cj+s*sj) + (i == j ? arm : 0);
    y -= scale*(s*cj-c*sj)*vj*vj;
  }
  // Symmetry lets us eliminate both the acceleration and adjoint together.
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    T m = r[k] / get(r[k],k), p = get(y,k), q = get(z,k);
    if (i > k) { y -= m*p; z -= m*q; }
#pragma unroll
    for (int j = k+1; j < 16; ++j) {
      T u = get(r[j],k);
      if (i > k) r[j] -= m*u;
    }
  }
#pragma unroll
  for (int k = 15; k >= 0; --k) {
    if (i == k) { y /= r[k]; z /= r[k]; }
    T p = get(y,k), q = get(z,k);
    if (i < k) { y -= r[k]*p; z -= r[k]*q; }
  }
  x[row] = y;
  db[row] = z;
  T dq = -g*tail*len*c*z, dv = 0, dl = -g*tail*s*z;
  T px = 0, py = 0, ax = 0, ay = g;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    T cj = get(c,j), sj = get(s,j), vj = get(speed,j), lj = get(len,j);
    T yj = get(y,j), zj = get(z,j), mass = get(tail,max(i,j));
    T co = c*cj+s*sj, si = s*cj-c*sj, d = lj*mass;
    dq += len*d*(z*(si*yj-co*vj*vj) + zj*(si*y+co*speed*speed));
    dv += 2*speed*len*d*si*zj;
    dl -= d*(z*(co*yj+si*vj*vj) + zj*(co*y-si*speed*speed));
    if (j <= i) {
      px += lj*zj*cj;
      py += lj*zj*sj;
      ax += lj*(cj*yj-sj*vj*vj);
      ay += lj*(sj*yj+cj*vj*vj);
    }
  }
  da[0] = dq;
  da[1] = dv;
  da[2] = dl;
  da[3] = -px*ax-py*ay;
  da[4] = -z*y;
}

// Keep a symmetric sweep in registers. A complete sweep gives -A^{-1}.
// Only publish the result for symmetric positive diagonally dominant inputs.
template <int N, int threads, bool packed = false>
__global__ void __launch_bounds__(threads) Sweep(const double* a, double* inverse, double* bound, double* valid) {
  constexpr int stride = threads/N, rows = N/stride;
  int t = threadIdx.x, j = t%N, first = t/N;
  a += blockIdx.x*N*N;
  inverse += blockIdx.x*N*(N+packed);
  if (packed && t < N) inverse[t*(N+1)+N] = -1;
  __shared__ double pivot[N], sums[N][N/32], diag[N], scale;
  double u[rows];
  bool ok = true, diagonal = true;
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    int i = first+r*stride;
    u[r] = a[i*N+j];
    ok &= isfinite(u[r]) && u[r] == a[j*N+i];
    diagonal &= i == j || u[r] == 0;
    if (i == j) diag[i] = u[r];
    double s = fabs(u[r]);
    for (int k = 16; k; k /= 2) s += __shfl_down_sync(0xffffffff, s, k);
    if (!(j%32)) sums[i][j/32] = s;
  }
  int good = __syncthreads_and(ok);
  if (t < N) {
    double s = 0;
    for (int k = 0; k < N/32; ++k) s += sums[t][k];
    pivot[t] = s;
    diag[t] -= s - diag[t];
    ok = diag[t] > 0 && isfinite(s);
  }
  good &= __syncthreads_and(ok);
  if (t == 0) {
    double lo = diag[0], hi = pivot[0];
    for (int i = 1; i < N; ++i) {
      lo = fmin(lo, diag[i]);
      hi = fmax(hi, pivot[i]);
    }
    bound[blockIdx.x] = good ? hi/lo : -1;
  }
  __syncthreads();
  if (!good) {
    if (!t) valid[blockIdx.x] = 0;
    for (int k = t; k < N*N; k += threads) inverse[k] = 0;
    return;
  }
  for (int k = 0; k < N; ++k) {
    if (first == k%stride) {
      double v = 0;
#pragma unroll
      for (int r = 0; r < rows; ++r)
        if (first+r*stride == k) v = u[r];
      pivot[j] = j == k ? -1 : v;
      if (j == k) scale = 1/v;
    }
    __syncthreads();
    double p = pivot[j]*scale;
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      int i = first+r*stride;
      double q = pivot[i];
      double old = i == k || j == k ? 0 : u[r];
      u[r] = old - p*q;
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    ok &= isfinite(u[r]);
    inverse[(first+r*stride)*(N+packed)+j] = -u[r];
  }
  if (packed && __syncthreads_and(diagonal) && !t) inverse[N] = -2;
  int done = __syncthreads_and(ok);
  if (!t) valid[blockIdx.x] = done;
}

// Keep small LU panels in shared memory. The last column records the
// final permutation so each rollout can gather or scatter directly.
template <int N>
__device__ void FactorPanel(const double* a, double* f, double* status) {
  int t = threadIdx.x;
  __shared__ double local[N <= 64 ? N*(N+1) : 1];
  double* panel = N <= 64 ? local : f;
  __shared__ int pivot;
  __shared__ double column[N], row[N], scale, magnitude[N];
  if (t < N) {
    double m = 0;
    for (int i = 0; i < N; ++i) m = fmax(m, fabs(a[i*N+t]));
    magnitude[t] = m;
    panel[t*(N+1)+N] = t;
  }
  bool ok = true;
  for (int i = t; i < N*N; i += blockDim.x) {
    ok &= isfinite(a[i]);
    panel[i+i/N] = a[i];
  }
  int good = __syncthreads_and(ok);
  for (int k = 0; good && k < N; ++k) {
    if (t < 32) {
      double best = -1;
      int p = N;
      for (int r = k+t; r < N; r += 32) {
        double value = fabs(panel[r*(N+1)+k]);
        if (value > best) { best = value; p = r; }
      }
      // Match the serial pivot rule on ties.
      for (int d = 16; d; d /= 2) {
        double other = __shfl_down_sync(0xffffffff, best, d);
        int index = __shfl_down_sync(0xffffffff, p, d);
        if (other > best || (other == best && index < p)) { best = other; p = index; }
      }
      if (!t) {
        pivot = p;
        scale = p < N ? panel[p*(N+1)+k] : NAN;
      }
    }
    __syncthreads();
    if (!isfinite(scale) || fabs(scale) <= DBL_EPSILON*magnitude[k]) {
      good = 0;
      break;
    }
    if (t <= N) {
      double v = panel[pivot*(N+1)+t];
      panel[pivot*(N+1)+t] = panel[k*(N+1)+t];
      panel[k*(N+1)+t] = v;
      if (t < N) row[t] = v;
    }
    __syncthreads();
    if (t > k && t < N) column[t] = (panel[t*(N+1)+k] /= scale);
    __syncthreads();
    for (int i = t; i < N*N; i += blockDim.x)
      if (i/N > k && i%N > k) panel[i+i/N] -= column[i/N]*row[i%N];
    __syncthreads();
  }
  for (int i = t; i < N*N; i += blockDim.x) ok &= isfinite(panel[i+i/N]);
  int finite = __syncthreads_and(ok);
  if (!good || !finite) {
    for (int i = t; i < N*(N+1); i += blockDim.x) f[i] = NAN;
  } else if (N <= 64) {
    for (int i = t; i < N*(N+1); i += blockDim.x) f[i] = panel[i];
  }
  if (!t) *status = good && finite ? 0 : -1;
}

__global__ void Fallback(int n, const double* a, double* f, double* bound, double* status) {
  int id = blockIdx.x;
  if (status[id] > 0 && bound[id] >= 1 && bound[id] <= 32) return;
  a += id*n*n;
  f += id*n*(n+1);
  if (n == 32) FactorPanel<32>(a, f, status+id);
  else if (n == 64) FactorPanel<64>(a, f, status+id);
  else FactorPanel<128>(a, f, status+id);
}

// Independent warps solve each RHS, using opposite triangular factors
// for the transpose. Broadcast each pivot within its warp.
template <int N, int threads>
__device__ void SolveHistory(int steps, const double* f, const double* inc, const double* ends,
                             double* x, double* v, double* last) {
  constexpr int rows = N/32;
  int lane = threadIdx.x%32;
  for (int h = threadIdx.x/32; h < 4; h += threads/32) {
    bool adj = h >= 2;
    int perm[rows];
#pragma unroll
    for (int r = 0; r < rows; ++r) perm[r] = int(f[(lane+32*r)*(N+1)+N]);
    for (int k = 0; k < steps; ++k) {
      double y[rows];
      int offset = (adj ? steps-1-k : k)*2*N+h%2;
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        int j = 2*(adj ? lane+32*r : perm[r]);
        if (!k) y[r] = ends[(adj ? 2*N : 0)+j+h%2];
        else if (adj) y[r] = v[offset+2*N+j];
        else y[r] = x[offset-2*N+j]+inc[offset-2*N+j];
      }
      for (int pass = 0; pass < 2; ++pass) {
        for (int col = 0; col < N; ++col) {
          int j = pass ? N-1-col : col;
          double val = 0;
#pragma unroll
          for (int r = 0; r < rows; ++r)
            if (j/32 == r) val = y[r];
          if (pass != adj) val /= f[j*(N+2)];
          val = __shfl_sync(0xffffffff, val, j%32);
#pragma unroll
          for (int r = 0; r < rows; ++r) {
            int i = lane+32*r;
            if (i == j) y[r] = val;
            else if (pass ? i < j : i > j)
              y[r] -= val * f[adj ? j*(N+1)+i : i*(N+1)+j];
          }
        }
      }
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        int j = 2*(adj ? perm[r] : lane+32*r);
        if (adj) v[offset+j] = y[r];
        else {
          x[offset+j] = y[r];
          if (k == steps-1) last[j+h] = y[r]+inc[offset+j];
        }
      }
      __syncwarp();
    }
  }
}

// Keep the low part when large terms cancel in a later step.
__device__ double Roundoff(double a, double b, double sum) {
  double z = sum-a;
  return (a-(sum-z)) + (b-z);
}

// Advance the primal from the start and the adjoint from the end.
// Store both in primal time order for the final matrix contraction.
template <int N, int threads>
__global__ void Trajectory(int steps, const double* f, const double* inc, const double* ends,
                           double* x, double* v) {
  int id = blockIdx.x, t = threadIdx.x;
  f += id*N*(N+1);
  inc += id*steps*2*N;
  ends += id*4*N;
  double* last = x + gridDim.x*steps*2*N + id*2*N;
  x += id*steps*2*N;
  v += id*steps*2*N;
  if (f[N] == -2) {
    for (int lane = t; lane < 2*N; lane += threads) {
      double inv = f[(lane/2)*(N+2)], state = ends[lane], g = ends[2*N+lane], low = 0;
      for (int k = 0; k < steps; ++k) {
        int a = k*2*N+lane;
        double y = __dmul_rn(inv, state);
        low = fma(inv, state, -y) + inv*low;
        x[a] = y+low;
        double sum = y+inc[a];
        low += Roundoff(y, inc[a], sum);
        state = sum+low;
        low = Roundoff(sum, low, state);
        g *= inv;
        v[(steps-1-k)*2*N+lane] = g;
      }
      last[lane] = state;
    }
    return;
  }
  if (!isfinite(f[N])) {
    for (int i = t; i < 2*N; i += threads) last[i] = NAN;
    for (int k = t; k < steps*2*N; k += threads) x[k] = v[k] = NAN;
    return;
  }
  if (f[N] >= 0) {
    SolveHistory<N,threads>(steps, f, inc, ends, x, v, last);
    return;
  }
  // Each row has its own group of lanes. Keep the matrix in registers
  // and alternate shared buffers at the single barrier between steps.
  constexpr int width = threads/N, terms = N/width;
  int i = t/width, col = t%width;
  double matrix[terms];
#pragma unroll
  for (int r = 0; r < terms; ++r) matrix[r] = f[i*(N+1)+col+r*width];
  __shared__ double rhs[2][4][N];
  if (t < N) {
    for (int h = 0; h < 4; ++h) rhs[0][h][t] = ends[(h/2)*2*N+2*t+h%2];
  }
  __syncthreads();
  for (int k = 0; k < steps; ++k) {
    int a = k*2*N+2*i, z = (steps-1-k)*2*N+2*i;
    int prev = k%2, next = 1-prev;
    double dx = inc[a], dy = inc[a+1], y[4] = {};
#pragma unroll
    for (int r = 0; r < terms; ++r)
      for (int h = 0; h < 4; ++h) y[h] += matrix[r]*rhs[prev][h][col+r*width];
#pragma unroll
    for (int d = width/2; d; d /= 2)
      for (int h = 0; h < 4; ++h) y[h] += __shfl_down_sync(0xffffffff, y[h], d, width);
    if (!col) {
      x[a] = y[0];
      x[a+1] = y[1];
      v[z] = y[2];
      v[z+1] = y[3];
      rhs[next][0][i] = y[0]+dx;
      rhs[next][1][i] = y[1]+dy;
      rhs[next][2][i] = y[2];
      rhs[next][3][i] = y[3];
    }
    __syncthreads();
  }
  for (int k = t; k < 2*N; k += threads) last[k] = rhs[steps%2][k%2][k/2];
}

__device__ __noinline__ double ScaledPair(double a, double b, double c, double d) {
  // Opposing products can cancel even when each exceeds FP64 range.
  int ea, eb, ec, ed;
  double ma = frexp(a,&ea), mb = frexp(b,&eb), mc = frexp(c,&ec), md = frexp(d,&ed);
  int e = max(ea+eb,ec+ed);
  ma = ldexp(ma,ea+eb-e);
  mc = ldexp(mc,ec+ed-e);
  double u = __dmul_rn(ma,mb), z = __dmul_rn(mc,md);
  return ldexp((u+z)+(fma(ma,mb,-u)+fma(mc,md,-z)),e);
}

__device__ double Correction(double a, double b, double sum) {
  bool first = fabs(a) >= fabs(b);
  double large = first ? a : b, small = first ? b : a;
  return (large-sum)+small;
}

__device__ __forceinline__ double2 PartialDot(int n, int steps, int id, int i, int j, int first, int end,
                                              const double2* xv, const double2* vv) {
  double g = 0, low = 0;
#pragma unroll 4
  for (int k = first; k < end; ++k) {
    int base = (id*steps+k)*n;
    double2 u = vv[base+i], w = xv[base+j];
    double p = __dmul_rn(u.x,w.x), q = __dmul_rn(u.y,w.y);
    double term = p+q;
    if (isfinite(term)) {
      low += Correction(p,q,term) + (fma(u.x,w.x,-p)+fma(u.y,w.y,-q));
    } else if (isfinite(u.x) && isfinite(u.y) && isfinite(w.x) && isfinite(w.y)) {
      term = ScaledPair(u.x,w.x,u.y,w.y);
    }
    double sum = g+term;
    low += Correction(g,term,sum);
    g = sum;
  }
  return make_double2(g,low);
}

// Each warp owns the same 4 by 8 output tile over a different time slice.
// Merge both parts of each partial sum in a fixed order.
template <int slices>
__global__ void Contract(int n, int steps, const double* x, const double* v, double* da) {
  int id = blockIdx.x, slice = threadIdx.z;
  int i = blockIdx.y*blockDim.y+threadIdx.y, j = blockIdx.z*blockDim.x+threadIdx.x;
  int first = steps/slices*slice, end = slice == slices-1 ? steps : first+steps/slices;
  const double2* xv = reinterpret_cast<const double2*>(x);
  const double2* vv = reinterpret_cast<const double2*>(v);
  double2 total = PartialDot(n,steps,id,i,j,first,end,xv,vv);
  double g = total.x, low = total.y;
  if constexpr (slices > 1) {
    __shared__ double2 partial[slices][32];
    int lane = threadIdx.y*8+threadIdx.x;
    partial[slice][lane] = total;
    __syncthreads();
    if (slice) return;
#pragma unroll
    for (int k = 1; k < slices; ++k) {
      double2 part = partial[k][lane];
      double sum = g+part.x;
      low += part.y+Correction(g,part.x,sum);
      g = sum;
    }
    // A slice may overflow even when the ordered accumulation stays finite.
    if (!isfinite(g+low)) {
      total = PartialDot(n,steps,id,i,j,0,steps,xv,vv);
      g = total.x;
      low = total.y;
    }
  }
  da[(id*n+i)*n+j] = -(g+low);
}

// Each warp evaluates four dot products per row before sharing X and V.
template <typename T, int N, int threads>
__global__ void ApplyMap(const double* f, const T* b, const T* w, T* x, T* da, T* db) {
  int t = threadIdx.x, lane = t%32, base = blockIdx.x*N;
  __shared__ T y[4][N];
  f += base*N;
  for (int i = t/32; i < N; i += threads/32) {
    double z[4] = {};
#pragma unroll
    for (int k = 0; k < N; k += 32) {
      int j = lane+k;
      double a = f[i*N+j];
      for (int h = 0; h < 2; ++h) {
        z[h] += a*b[(base+j)*2+h];
        z[h+2] += a*w[(base+j)*2+h];
      }
    }
#pragma unroll
    for (int k = 16; k; k /= 2)
      for (int h = 0; h < 4; ++h) z[h] += __shfl_down_sync(0xffffffff, z[h], k);
    if (!lane) {
      for (int h = 0; h < 2; ++h) {
        x[(base+i)*2+h] = y[h][i] = T(z[h]);
        db[(base+i)*2+h] = y[h+2][i] = T(z[h+2]);
      }
    }
  }
  __syncthreads();
  for (int k = t; k < N*N; k += threads) {
    int i = k/N, j = k%N;
    da[base*N+k] = -y[2][i]*y[0][j] - y[3][i]*y[1][j];
  }
}

template <typename T>
void Launch(cudaStream_t stream, int kind, int n, int size, const T* a, const T* b, const T* w, T* x, T* da, T* db) {
  if (kind == 0) Linear<T, false><<<n, 16, 0, stream>>>(a,b,w,x,da,db);
  else if (kind == 1) Linear<T, true><<<n, 16, 0, stream>>>(a,b,w,x,da,db);
  else if (kind == 8) {
    if constexpr (sizeof(T) == 8) {
      if (size == 32) Sweep<32,256><<<n,256,0,stream>>>(a,da,x,db);
      else if (size == 64) Sweep<64,512><<<n,512,0,stream>>>(a,da,x,db);
      else Sweep<128,1024><<<n,1024,0,stream>>>(a,da,x,db);
    }
  }
  else if (kind == 9) {
    auto f = reinterpret_cast<const double*>(a);
    if (size == 32) ApplyMap<T,32,256><<<n,256,0,stream>>>(f,b,w,x,da,db);
    else if (size == 64) ApplyMap<T,64,512><<<n,512,0,stream>>>(f,b,w,x,da,db);
    else ApplyMap<T,128,512><<<n,512,0,stream>>>(f,b,w,x,da,db);
  }
  else if (kind == 7) {
    if (size <= 32) Positive<T,1><<<n,32,0,stream>>>(size,a,b,w,x,da,db);
    else Positive<T,2><<<n,32,0,stream>>>(size,a,b,w,x,da,db);
  }
  else if (kind == 3) {
    if (size <= 32) Dense<T,1><<<n,32,0,stream>>>(size,a,b,w,x,da,db);
    else if (size <= 64) Dense<T,2><<<n,32,0,stream>>>(size,a,b,w,x,da,db);
    else Dense<T,4><<<n,32,0,stream>>>(size,a,b,w,x,da,db);
  } else if (kind == 4 && size <= 128) ScanBands<<<(n+7)/8,256,0,stream>>>(n,size,a,b,w,x,da,db);
  else if (kind == 4) Bands<<<(n+127)/128,128,0,stream>>>(n,size,a,b,w,x,da,db);
  else if (kind == 5) {
    FactorBands<<<(n+127)/128,128,0,stream>>>(n,size,a,da);
    cudaMemsetAsync(x,0,sizeof(T),stream);
    cudaMemsetAsync(db,0,sizeof(T),stream);
  }
  else if (kind == 6) Chain<<<n,16,0,stream>>>(a,b,w,x,da,db);
  else Pendulum<<<(n+255)/256, 256, 0, stream>>>(n,a,b,w,x,da,db);
}
}  // namespace

extern "C" int gradbridge_solve(cudaStream_t stream, int kind, int n, int size, int wide, void* a, void* b,
                                void* w, void* x, void* da, void* db) {
  if (wide) Launch(stream,kind,n,size,(double*)a,(double*)b,(double*)w,(double*)x,(double*)da,(double*)db);
  else Launch(stream,kind,n,size,(float*)a,(float*)b,(float*)w,(float*)x,(float*)da,(float*)db);
  return cudaGetLastError();
}

extern "C" int gradbridge_resident(cudaStream_t stream, int batch, int n, int steps, const double* a,
                                   const double* b, const double* w, double* x, double* da, double* db) {
  if (!steps) {
    if (n == 32) Sweep<32,256,true><<<batch,256,0,stream>>>(a,da,x,db);
    else if (n == 64) Sweep<64,512,true><<<batch,512,0,stream>>>(a,da,x,db);
    else Sweep<128,1024,true><<<batch,1024,0,stream>>>(a,da,x,db);
    Fallback<<<batch,256,0,stream>>>(n,a,da,x,db);
  } else {
    if (n == 32) Trajectory<32,256><<<batch,256,0,stream>>>(steps,a,b,w,x,db);
    else if (n == 64 && batch >= 512 && steps >= 64)
      Trajectory<64,64><<<batch,64,0,stream>>>(steps,a,b,w,x,db);
    else if (n == 64) Trajectory<64,128><<<batch,128,0,stream>>>(steps,a,b,w,x,db);
    else Trajectory<128,512><<<batch,512,0,stream>>>(steps,a,b,w,x,db);
    if (steps >= 128 && batch <= 32)
      Contract<4><<<dim3(batch,n/4,n/8),dim3(8,4,4),0,stream>>>(n,steps,x,db,da);
    else
      Contract<1><<<dim3(batch,n/16,n/16),dim3(16,16),0,stream>>>(n,steps,x,db,da);
  }
  return cudaGetLastError();
}
