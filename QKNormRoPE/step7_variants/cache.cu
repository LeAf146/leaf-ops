#include "../common/kernels.cuh"
using namespace qkr;
// Cache is per-token (positions have already selected the rows), [T,R/2,2].
// section widths count rotary pairs. interleaved mRoPE cycles through axes
// while honoring each axis budget instead of concatenating their sections.
__device__ int axis_for(int pair,int pairs,int mode,const int* sections){
    if(mode==0)return 0;
    if(mode==1)return pair<sections[0]?0:pair<sections[0]+sections[1]?1:2;
    int used[3]={0,0,0},seen=0;
    for(int round=0;round<pairs;round++)for(int axis=0;axis<3;axis++)if(used[axis]<sections[axis]){if(seen==pair)return axis;used[axis]++;seen++;}
    return 0;
}
template<class C> __global__ void make_cache(const int* position,const float* factors,const int* sections,C* cs,int tokens,int rotary,float base,int mode,int scheme,float position_scale,float attention_factor,float beta_fast,float beta_slow,int original_context){
    int i=blockIdx.x*blockDim.x+threadIdx.x,pairs=rotary/2;if(i>=tokens*pairs)return;int token=i/pairs,pair=i%pairs;
    int axis=axis_for(pair,pairs,mode,sections);float pos=float(position[token*3+axis]);
    float inv=powf(base,-float(pair)/pairs);
    if(scheme==1){
        // YaRN interpolates low-frequency channels and extrapolates high-frequency
        // channels; transition is linear in channel index between beta bounds.
        float low=float(rotary)*logf(float(original_context)/(beta_fast*2.f*3.14159265358979323846f))/(2.f*logf(base));
        float high=float(rotary)*logf(float(original_context)/(beta_slow*2.f*3.14159265358979323846f))/(2.f*logf(base));
        float ramp=fminf(fmaxf((pair-floorf(low))/fmaxf(ceilf(high)-floorf(low),1.f),0.f),1.f);
        inv=inv*(1.f-ramp)+inv/position_scale*ramp;
    }else if(scheme==2)inv/=factors[pair];
    float angle=pos*inv;cs[i*2]=C(cosf(angle)*attention_factor);cs[i*2+1]=C(sinf(angle)*attention_factor);
}
extern "C" int qkr_build_cache(const int* positions,const float* factors,const int* sections,void* output,int tokens,int rotary,int cache_dtype,float base,int mode,int scheme,float position_scale,float attention_factor,float beta_fast,float beta_slow,int original_context,void* stream){
    if(tokens<0||rotary<0||rotary%2||base<=1||mode<0||mode>2||scheme<0||scheme>2||cache_dtype<0||cache_dtype>2||position_scale<=0||attention_factor<=0||beta_fast<=0||beta_slow<=0||original_context<1)return int(cudaErrorInvalidValue);
    if(!tokens||!rotary)return 0;if(!positions||!output||(scheme==2&&!factors)||(mode&&!sections))return int(cudaErrorInvalidValue);
    int blocks=(tokens*(rotary/2)+255)/256;cudaStream_t st=static_cast<cudaStream_t>(stream);
#define RUN(C) make_cache<C><<<blocks,256,0,st>>>(positions,factors,sections,(C*)output,tokens,rotary,base,mode,scheme,position_scale,attention_factor,beta_fast,beta_slow,original_context)
    if(cache_dtype==0){RUN(float);}else if(cache_dtype==1){RUN(__half);}else{RUN(__nv_bfloat16);}
#undef RUN
    return int(cudaGetLastError());
}
