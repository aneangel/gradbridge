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

// Each lane owns up to four rows. Apply the pivot sequence to B and
// scatter the adjoint back through the inverse permutation.
template <typename T, int rows>
__global__ void Dense(int n, const T* lu, const T* b, const T* w, T* x, T* da, T* db) {
  int lane = threadIdx.x;
  int base = blockIdx.x * n;
  lu += base * (n+1);
  da += base * (n+1);
  __shared__ int perm[128];
  __shared__ T sol[128][2];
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
      y[r][h] = i < n ? b[2*(base+perm[i])+h] : 0;
      v[r][h] = i < n ? w[2*(base+i)+h] : 0;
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
        x[2*(base+i)+h] = sol[i][h] = y[r][h];
        db[2*(base+perm[i])+h] = v[r][h];
      }
    }
  }
  __syncwarp();
  for (int i = 0; i < n; ++i) {
    int row = perm[i];
    for (int j = lane; j < n; j += 32)
      da[row*(n+1)+j] = -db[2*(base+row)] * sol[j][0] - db[2*(base+row)+1] * sol[j][1];
    if (!lane) da[row*(n+1)+n] = 0;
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

template <typename T>
void Launch(cudaStream_t stream, int kind, int n, int size, const T* a, const T* b, const T* w, T* x, T* da, T* db) {
  if (kind == 0) Linear<T, false><<<n, 16, 0, stream>>>(a,b,w,x,da,db);
  else if (kind == 1) Linear<T, true><<<n, 16, 0, stream>>>(a,b,w,x,da,db);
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
