#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

struct Args {
 const void *q,*k,*v; float* out; const int *qlen,*klen;
 int B,H,Hk,M,N,D,causal; float scale;
};
template<class T> __device__ float as_float(T x) { return float(x); }
template<> __device__ float as_float(__half x) { return __half2float(x); }
template<> __device__ float as_float(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ int q_length(Args a,int b){return a.qlen?a.qlen[b]:a.M;}
__device__ int k_length(Args a,int b){return a.klen?a.klen[b]:a.N;}
__device__ bool valid(Args a,int b,int i,int j){return i<q_length(a,b)&&j<k_length(a,b)&&(!a.causal||j<=i+k_length(a,b)-q_length(a,b));}
__device__ long qbase(Args a,int b,int h,int i){return ((long(b)*a.H+h)*a.M+i)*a.D;}
__device__ long kvbase(Args a,int b,int h,int j){return ((long(b)*a.Hk+h/(a.H/a.Hk))*a.N+j)*a.D;}

template<class T> __global__ void materialize_qk(Args a,float* s){
 long idx=long(blockIdx.x)*blockDim.x+threadIdx.x;
 if(idx>=long(a.B)*a.H*a.M*a.N)return;
 int j=idx%a.N; long row=idx/a.N; int i=row%a.M,h=(row/a.M)%a.H,b=row/(a.M*a.H);
 float dot=0;
 if(valid(a,b,i,j)) { const T* q=(const T*)a.q+qbase(a,b,h,i);const T* k=(const T*)a.k+kvbase(a,b,h,j);for(int d=0;d<a.D;d++)dot=fmaf(as_float(q[d]),as_float(k[d]),dot); }
 s[idx]=valid(a,b,i,j)?dot*a.scale:-INFINITY;
}
__global__ void materialize_softmax(Args a,const float*s,float*p){
 long row=blockIdx.x;const float* r=s+row*a.N;float* o=p+row*a.N;
 __shared__ float work[128];float m=-INFINITY;
 for(int j=threadIdx.x;j<a.N;j+=blockDim.x)m=fmaxf(m,r[j]);
 work[threadIdx.x]=m;__syncthreads();for(int k=64;k;k>>=1){if(threadIdx.x<k)work[threadIdx.x]=fmaxf(work[threadIdx.x],work[threadIdx.x+k]);__syncthreads();}m=work[0];__syncthreads();
 float sum=0;for(int j=threadIdx.x;j<a.N;j+=blockDim.x){float e=isfinite(m)?expf(r[j]-m):0;o[j]=e;sum+=e;}
 work[threadIdx.x]=sum;__syncthreads();for(int k=64;k;k>>=1){if(threadIdx.x<k)work[threadIdx.x]+=work[threadIdx.x+k];__syncthreads();}sum=work[0];
 for(int j=threadIdx.x;j<a.N;j+=blockDim.x)o[j]=sum?o[j]/sum:0;
}
template<class T> __global__ void materialize_pv(Args a,const float*p){
 long idx=long(blockIdx.x)*blockDim.x+threadIdx.x;if(idx>=long(a.B)*a.H*a.M*a.D)return;
 int d=idx%a.D;long row=idx/a.D;int i=row%a.M,h=(row/a.M)%a.H,b=row/(a.M*a.H);
 float val=0;for(int j=0;j<a.N;j++)val=fmaf(p[row*a.N+j],as_float(((const T*)a.v)[kvbase(a,b,h,j)+d]),val);a.out[idx]=val;
}

// Small N: all K and V resident together; full score row stays in shared memory.
template<class T> __global__ void small_allkv(Args a){
 int row=blockIdx.x,i=row%a.M,h=(row/a.M)%a.H,b=row/(a.M*a.H);
 extern __shared__ unsigned char raw[];T* ks=(T*)raw;T* vs=ks+a.N*a.D;float* scores=(float*)(vs+a.N*a.D);
 __shared__ float red[128];
 for(int t=threadIdx.x;t<a.N*a.D;t+=128){int j=t/a.D,d=t%a.D;ks[t]=((const T*)a.k)[kvbase(a,b,h,j)+d];vs[t]=((const T*)a.v)[kvbase(a,b,h,j)+d];}__syncthreads();
 for(int j=0;j<a.N;j++){
  float s=0;for(int d=threadIdx.x;d<a.D;d+=128)s=fmaf(as_float(((const T*)a.q)[qbase(a,b,h,i)+d]),as_float(ks[j*a.D+d]),s);
  red[threadIdx.x]=s;__syncthreads();for(int z=64;z;z>>=1){if(threadIdx.x<z)red[threadIdx.x]+=red[threadIdx.x+z];__syncthreads();}
  if(threadIdx.x==0)scores[j]=valid(a,b,i,j)?red[0]*a.scale:-INFINITY;__syncthreads();
 }
 if(threadIdx.x==0){float m=-INFINITY,l=0;for(int j=0;j<a.N;j++)m=fmaxf(m,scores[j]);for(int j=0;j<a.N;j++){scores[j]=isfinite(m)?expf(scores[j]-m):0;l+=scores[j];}for(int j=0;j<a.N;j++)scores[j]=l?scores[j]/l:0;}__syncthreads();
 for(int d=threadIdx.x;d<a.D;d+=128){float out=0;for(int j=0;j<a.N;j++)out=fmaf(scores[j],as_float(vs[j*a.D+d]),out);a.out[qbase(a,b,h,i)+d]=out;}
}

__device__ void cp_async_16(void*dst,const void*src,bool predicate){
 unsigned addr=__cvta_generic_to_shared(dst);int bytes=predicate?16:0;
 asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"::"r"(addr),"l"(src),"r"(bytes));
}
template<class T,int TILE> __device__ void stage_kv(Args a,T*sm,int b,int h,int start,bool async){
 int elements=TILE*a.D;
 if(async){
  constexpr int vec=16/sizeof(T);
  for(int x=threadIdx.x;x<2*elements/vec;x+=blockDim.x){int off=x*vec;bool vv=off>=elements;int t=vv?off-elements:off;int j=start+t/a.D,d=t%a.D;const T*src=(const T*)(vv?a.v:a.k)+kvbase(a,b,h,j)+d;cp_async_16(sm+off,src,j<a.N);}
  asm volatile("cp.async.commit_group;");
 }else for(int x=threadIdx.x;x<2*elements;x+=blockDim.x){bool vv=x>=elements;int t=vv?x-elements:x,j=start+t/a.D,d=t%a.D;sm[x]=j<a.N?((const T*)(vv?a.v:a.k))[kvbase(a,b,h,j)+d]:T(0.f);}
}
// Four or 32 lanes cooperate on each Q row. Q/m/l/O live in registers.
// Stage 2 is synchronous, stage 3 enables actual cp.async double buffering.
template<class T,int GROUP,bool ASYNC,bool FAST,bool CONDITIONAL> __global__ void online(Args a){
 constexpr int TILE=32,ROWS=128/GROUP,MAXR=256/GROUP;
 int lane=threadIdx.x%GROUP,g=threadIdx.x/GROUP;
 int i=blockIdx.x*ROWS+g,h=blockIdx.y,b=blockIdx.z;
 extern __shared__ unsigned char raw[];T* sm=(T*)raw;
 float qr[MAXR],out[MAXR];
 #pragma unroll
 for(int r=0;r<MAXR;r++){int d=r*GROUP+lane;qr[r]=(i<a.M&&d<a.D)?as_float(((const T*)a.q)[qbase(a,b,h,i)+d]):0;out[r]=0;}
 float m=-INFINITY,l=0;
 int blocks=(a.N+TILE-1)/TILE;
 if(blocks)stage_kv<T,TILE>(a,sm,b,h,0,ASYNC);
 for(int tile=0;tile<blocks;tile++){
  int buf=ASYNC?(tile&1):0;
  if(ASYNC)asm volatile("cp.async.wait_group 0;");__syncthreads();
  if(ASYNC&&tile+1<blocks)stage_kv<T,TILE>(a,sm+(1-buf)*2*TILE*a.D,b,h,(tile+1)*TILE,true);
  T*ks=sm+buf*2*TILE*a.D;T*vs=ks+TILE*a.D;
  for(int j=0;j<TILE&&tile*TILE+j<a.N;j++){
   float dot=0;
   #pragma unroll
   for(int r=0;r<MAXR;r++){int d=r*GROUP+lane;if(d<a.D)dot=fmaf(qr[r],as_float(ks[j*a.D+d]),dot);}
   #pragma unroll
   for(int z=GROUP/2;z;z>>=1)dot+=__shfl_xor_sync(0xffffffff,dot,z,GROUP);
   bool ok=i<a.M&&valid(a,b,i,tile*TILE+j);float s=ok?dot*a.scale:-INFINITY;
   float nm=fmaxf(m,s),alpha=0,p=0;
   if(isfinite(nm)){alpha=isfinite(m)?(FAST?__expf(m-nm):expf(m-nm)):0;p=ok?(FAST?__expf(s-nm):expf(s-nm)):0;}
   #pragma unroll
   for(int r=0;r<MAXR;r++){int d=r*GROUP+lane;if(d<a.D){if(!CONDITIONAL||nm!=m)out[r]*=alpha;out[r]=fmaf(p,as_float(vs[j*a.D+d]),out[r]);}}
   l=l*alpha+p;m=nm;
  }
  __syncthreads();if(!ASYNC&&tile+1<blocks)stage_kv<T,TILE>(a,sm,b,h,(tile+1)*TILE,false);
 }
 #pragma unroll
 for(int r=0;r<MAXR;r++){int d=r*GROUP+lane;if(i<a.M&&d<a.D)a.out[qbase(a,b,h,i)+d]=l?out[r]/l:0;}
}

template<class T> int launch_type(int step,Args a,float*s,float*p,cudaStream_t stream){
 long rows=long(a.B)*a.H*a.M;if(rows==0)return 0;
 if(step==0){if(a.N==0){return int(cudaMemsetAsync(a.out,0,rows*a.D*sizeof(float),stream));}materialize_qk<T><<<(rows*a.N+127)/128,128,0,stream>>>(a,s);materialize_softmax<<<rows,128,0,stream>>>(a,s,p);materialize_pv<T><<<(rows*a.D+127)/128,128,0,stream>>>(a,p);}
 else if(step==1){size_t bytes=2*size_t(a.N)*a.D*sizeof(T)+a.N*sizeof(float);int max=0;cudaDeviceGetAttribute(&max,cudaDevAttrMaxSharedMemoryPerBlockOptin,0);if(bytes>size_t(max))return -2;cudaFuncSetAttribute(small_allkv<T>,cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes));small_allkv<T><<<rows,128,bytes,stream>>>(a);}
 else if(step==2){size_t bytes=2*32*a.D*sizeof(T);auto rc=cudaFuncSetAttribute(online<T,32,false,false,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(rc!=cudaSuccess)return int(rc);online<T,32,false,false,false><<<dim3((a.M+3)/4,a.H,a.B),128,bytes,stream>>>(a);}
 else if(step==3){if((a.D*sizeof(T))%16||reinterpret_cast<uintptr_t>(a.k)%16||reinterpret_cast<uintptr_t>(a.v)%16)return -3;size_t bytes=4*32*a.D*sizeof(T);int max_shared=0;cudaDeviceGetAttribute(&max_shared,cudaDevAttrMaxSharedMemoryPerBlockOptin,0);if(bytes>size_t(max_shared))return -2;auto rc=cudaFuncSetAttribute(online<T,4,true,false,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(rc!=cudaSuccess)return int(rc);online<T,4,true,false,false><<<dim3((a.M+31)/32,a.H,a.B),128,bytes,stream>>>(a);}
 else if(step==4){if((a.D*sizeof(T))%16||reinterpret_cast<uintptr_t>(a.k)%16||reinterpret_cast<uintptr_t>(a.v)%16)return -3;size_t bytes=4*32*a.D*sizeof(T);int max_shared=0;cudaDeviceGetAttribute(&max_shared,cudaDevAttrMaxSharedMemoryPerBlockOptin,0);if(bytes>size_t(max_shared))return -2;auto rc=cudaFuncSetAttribute(online<T,4,true,true,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);if(rc!=cudaSuccess)return int(rc);online<T,4,true,true,true><<<dim3((a.M+31)/32,a.H,a.B),128,bytes,stream>>>(a);}
 else return -4;
 return int(cudaGetLastError());
}
extern "C" int attention_forward(int step,int dtype,const void*q,const void*k,const void*v,float*out,const int*ql,const int*kl,int B,int H,int Hk,int M,int N,int D,int causal,float*s,float*p,void*stream){
 if(B<0||H<=0||Hk<=0||H%Hk||M<0||N<0||D<=0||D>256)return -1;
 Args a{q,k,v,out,ql,kl,B,H,Hk,M,N,D,causal,1.f/sqrtf(float(D))};
 if(dtype==0)return launch_type<float>(step,a,s,p,(cudaStream_t)stream);
 if(dtype==1)return launch_type<__half>(step,a,s,p,(cudaStream_t)stream);
 if(dtype==2)return launch_type<__nv_bfloat16>(step,a,s,p,(cudaStream_t)stream);
 return -5;
}
