#include "../common/ops.cuh"
using namespace sm;
template<class T> __global__ void fused(const T* in,T* out,int rows,int d,int stride,int ostride,Params p,const int* valid){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*d)return;int row=i/d,col=i%d;if(valid&&!valid[row])return;float g,u;load_pair(in,row,col,d,stride,p.layout,g,u);out[(int64_t)row*ostride+col]=activation<T>(g,u,p);
}
SM_EXPORT{SM_BODY;SM_DISPATCH(fused<T><<<(rows*d+255)/256,256,0,st>>>((const T*)input,(T*)output,rows,d,istride,ostride,p,valid););}
