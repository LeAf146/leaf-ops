#include "../common/ops.cuh"
using namespace sm;
// Dedicated variant stage: model formula and precision remain runtime choices;
// each block handles multiple rows and skips invalid padded MoE tokens.
template<class T> __global__ void variants(const T* in,T* out,int rows,int d,int stride,int ostride,Params p,const int* valid){
    int warp=threadIdx.x/32,lane=threadIdx.x%32,row=blockIdx.x*4+warp;if(row>=rows||(valid&&!valid[row]))return;
    for(int col=lane;col<d;col+=32){float g,u;load_pair(in,row,col,d,stride,p.layout,g,u);out[(int64_t)row*ostride+col]=activation<T>(g,u,p);}
}
SM_EXPORT{SM_BODY;SM_DISPATCH(variants<T><<<(rows+3)/4,128,0,st>>>((const T*)input,(T*)output,rows,d,istride,ostride,p,valid););}
