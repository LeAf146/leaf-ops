#include "../common/ops.cuh"
using namespace sm;
template<class T,int V> __global__ void row_kernel(const T* in,T* out,int d,int stride,int ostride,Params p,const int* valid){
    int row=blockIdx.x;if(valid&&!valid[row])return;
    for(int col=threadIdx.x;col<(d+V-1)/V;col+=blockDim.x){
        if constexpr(V==8){
            auto g=reinterpret_cast<const Pack<T,8>*>(in+(int64_t)row*stride+(p.layout==1?d:0))[col];auto u=reinterpret_cast<const Pack<T,8>*>(in+(int64_t)row*stride+(p.layout==1?0:d))[col];Pack<T,8> y;
#pragma unroll
            for(int k=0;k<8;k+=2){float2 gf=pair_float(g.e+k),uf=pair_float(u.e+k);y.e[k]=activation<T>(gf.x,uf.x,p);y.e[k+1]=activation<T>(gf.y,uf.y,p);}
            reinterpret_cast<Pack<T,8>*>(out+(int64_t)row*ostride)[col]=y;
        }else{float g,u;load_pair(in,row,col,d,stride,p.layout,g,u);out[(int64_t)row*ostride+col]=activation<T>(g,u,p);}
    }
}
SM_EXPORT{SM_BODY;bool vec=d%8==0&&istride%8==0&&ostride%8==0&&aligned(input,16)&&aligned(output,16)&&layout!=2;
SM_DISPATCH(
    if(vec)row_kernel<T,8><<<rows,min(1024,max(32,((d/8+31)/32)*32)),0,st>>>((const T*)input,(T*)output,d,istride,ostride,p,valid);
    else row_kernel<T,1><<<rows,256,0,st>>>((const T*)input,(T*)output,d,istride,ostride,p,valid);
);}
