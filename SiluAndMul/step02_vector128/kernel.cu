#include "../common/ops.cuh"
using namespace sm;
template<class T,int V> __global__ void vector_flat(const T* in,T* out,int rows,int d,int stride,int ostride,Params p,const int* valid){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=rows*(d/V))return;int row=i/(d/V),col=i%(d/V);if(valid&&!valid[row])return;
    auto g=reinterpret_cast<const Pack<T,V>*>(in+(int64_t)row*stride+(p.layout==1?d:0))[col];
    auto u=reinterpret_cast<const Pack<T,V>*>(in+(int64_t)row*stride+(p.layout==1?0:d))[col];Pack<T,V> y;
#pragma unroll
    for(int k=0;k<V;k+=2){float2 gf=pair_float(g.e+k),uf=pair_float(u.e+k);y.e[k]=activation<T>(gf.x,uf.x,p);y.e[k+1]=activation<T>(gf.y,uf.y,p);}
    reinterpret_cast<Pack<T,V>*>(out+(int64_t)row*ostride)[col]=y;
}
SM_EXPORT{SM_BODY;if(d%8||istride%8||ostride%8||!aligned(input,16)||!aligned(output,16)||layout==2)return int(cudaErrorInvalidValue);SM_DISPATCH(vector_flat<T,8><<<(rows*(d/8)+255)/256,256,0,st>>>((const T*)input,(T*)output,rows,d,istride,ostride,p,valid););}
