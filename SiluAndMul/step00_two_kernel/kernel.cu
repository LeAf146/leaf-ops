#include "../common/ops.cuh"
using namespace sm;
template<class T> __global__ void activate(const T* in,T* scratch,int rows,int d,int stride,Params p,const int* valid){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*d)return;int row=i/d,col=i%d;if(valid&&!valid[row])return;float g,u;load_pair(in,row,col,d,stride,p.layout,g,u);
    // Set multiplier to one: the activation result is materialized in input dtype.
    scratch[i]=t<T>(gate_activation(g,p));
}
template<class T> __global__ void multiply(const T* in,const T* scratch,T* out,int rows,int d,int stride,int ostride,Params p,const int* valid){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*d)return;int row=i/d,col=i%d;if(valid&&!valid[row])return;float g,u;load_pair(in,row,col,d,stride,p.layout,g,u);
    if(p.act==1||p.act==2)u=fminf(fmaxf(u,-p.limit),p.limit)+p.beta;else if(p.act==3)u=p.linear_beta*tanhf(u/p.linear_beta);
    out[(int64_t)row*ostride+col]=t<T>(f(scratch[i])*u);
}
SM_EXPORT{SM_BODY;if(!scratch||narrow!=1)return int(cudaErrorInvalidValue);SM_DISPATCH(
    activate<T><<<(rows*d+255)/256,256,0,st>>>((const T*)input,(T*)scratch,rows,d,istride,p,valid);
    multiply<T><<<(rows*d+255)/256,256,0,st>>>((const T*)input,(const T*)scratch,(T*)output,rows,d,istride,ostride,p,valid);
);}
