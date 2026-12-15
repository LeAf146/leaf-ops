#include "../common/attention.cuh"
extern "C" int run_attention(int dtype,const void* q,const void* k,const void* v,float* out,const int* ql,const int* kl,int B,int H,int Hk,int M,int N,int D,int causal,float* scores,float* probabilities,void* stream){
    return attention_forward(3,dtype,q,k,v,out,ql,kl,B,H,Hk,M,N,D,causal,scores,probabilities,stream);
}
