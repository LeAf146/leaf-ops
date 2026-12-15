#include "../common/attention.cuh"
// Cody-Waite reduction around nearest integer gives f in [-.5,.5]. The minimax
// cubic is used for a configurable subset; the rest use MUFU __exp2f.
__device__ float cubic_exp2(float x){
    if(x<=-126.f)return 0.f;if(x>=127.f)return INFINITY;
    float nearest=nearbyintf(x),f=x-nearest;int n=int(nearest);
    float poly=fmaf(f,fmaf(f,fmaf(f,.05517177488f,.2426113822f),.6932609703f),.9999280254f);
    return __int_as_float((n+127)<<23)*poly;
}
template<class T> __global__ void partial_exp_attention(Args a,int fraction,int lpt){
    int tile=lpt?(gridDim.x-1-blockIdx.x):blockIdx.x;
    int head=(blockIdx.y+blockIdx.z)%a.H,b=blockIdx.z,lane=threadIdx.x%4,row=tile*32+threadIdx.x/4;
    float q[64],out[64];
#pragma unroll
    for(int k=0;k<64;k++){int d=k*4+lane;q[k]=row<a.M&&d<a.D?as_float(((const T*)a.q)[qbase(a,b,head,row)+d]):0;out[k]=0;}
    float maximum=-INFINITY,denom=0;
    for(int key=0;key<a.N;key++){
        float score=0;
#pragma unroll
        for(int k=0;k<64;k++){int d=k*4+lane;if(d<a.D)score=fmaf(q[k],as_float(((const T*)a.k)[kvbase(a,b,head,key)+d]),score);}
        score+=__shfl_xor_sync(0xffffffff,score,2,4);score+=__shfl_xor_sync(0xffffffff,score,1,4);
        bool ok=row<a.M&&valid(a,b,row,key);score=ok?score*a.scale:-INFINITY;float next=fmaxf(maximum,score),alpha=isfinite(maximum)?__expf(maximum-next):0;
        float z=(score-next)*1.4426950408889634f;
        float prob=ok?((key%100<fraction)?cubic_exp2(z):exp2f(z)):0;
#pragma unroll
        for(int k=0;k<64;k++){int d=k*4+lane;if(d<a.D){if(next!=maximum)out[k]*=alpha;out[k]=fmaf(prob,as_float(((const T*)a.v)[kvbase(a,b,head,key)+d]),out[k]);}}
        denom=denom*alpha+prob;maximum=next;
    }
#pragma unroll
    for(int k=0;k<64;k++){int d=k*4+lane;if(row<a.M&&d<a.D)a.out[qbase(a,b,head,row)+d]=denom?out[k]/denom:0;}
}
extern "C" int partial_exp_forward(int dtype,Args a,int fraction,int lpt,void* stream){
    if(dtype<1||dtype>2||a.B<0||a.H<1||a.Hk<1||a.H%a.Hk||a.M<0||a.N<0||a.D<1||a.D>256||fraction<0||fraction>100)return int(cudaErrorInvalidValue);
    if(!a.B||!a.M)return 0;dim3 grid((a.M+31)/32,a.H,a.B);
    if(dtype==1)partial_exp_attention<__half><<<grid,128,0,(cudaStream_t)stream>>>(a,fraction,lpt);
    else partial_exp_attention<__nv_bfloat16><<<grid,128,0,(cudaStream_t)stream>>>(a,fraction,lpt);
    return int(cudaGetLastError());
}
extern "C" int validate_exp2(float* input,float* output,int count,void* stream);
__global__ void exp2_array(const float* in,float*out,int count){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)out[i]=cubic_exp2(in[i]);}
extern "C" int validate_exp2(float* input,float* output,int count,void* stream){exp2_array<<<(count+255)/256,256,0,(cudaStream_t)stream>>>(input,output,count);return int(cudaGetLastError());}
