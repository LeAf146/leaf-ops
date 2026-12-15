#include "../common/ops.cuh"
using namespace sm;
template<class T> __global__ void split_row(const T* in,T* out,int rows,int d,int stride,int ostride,int split,Params p,const int* valid){
    int row=blockIdx.x/split,chunk=blockIdx.x%split;if(row>=rows||(valid&&!valid[row]))return;
    int begin=int((int64_t)d*chunk/split),end=int((int64_t)d*(chunk+1)/split);
    for(int col=begin+threadIdx.x;col<end;col+=blockDim.x){float g,u;load_pair(in,row,col,d,stride,p.layout,g,u);out[(int64_t)row*ostride+col]=activation<T>(g,u,p);}
}
SM_EXPORT{SM_BODY;if(split<1||split>64)return int(cudaErrorInvalidValue);SM_DISPATCH(split_row<T><<<rows*split,128,0,st>>>((const T*)input,(T*)output,rows,d,istride,ostride,split,p,valid););}
