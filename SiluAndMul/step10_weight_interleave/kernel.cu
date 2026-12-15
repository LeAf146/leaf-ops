#include "../common/projection.cuh"
GEMM_EXPORT(1)
template<class T> __global__ void reorder(const T* input,T* output,int k,int d){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<k*2*d){int row=i/(2*d),col=i%(2*d);int channel=col/2,half=col%2;output[i]=input[(int64_t)row*2*d+half*d+channel];}
}
extern "C" int reorder_weights(const void* input,void* output,int k,int d,int dtype,void* stream){
    if(!input||!output||input==output||k<1||d<1||dtype<0||dtype>1)return int(cudaErrorInvalidValue);
    if(dtype==0)reorder<__nv_bfloat16><<<(k*2*d+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>((const __nv_bfloat16*)input,(__nv_bfloat16*)output,k,d);
    else reorder<half><<<(k*2*d+255)/256,256,0,static_cast<cudaStream_t>(stream)>>>((const half*)input,(half*)output,k,d);
    return int(cudaGetLastError());
}
