#include "../common/attention.cuh"
#include <type_traits>
// PTX m16n8k16 fragments: each group of four lanes owns two query rows.
// P is converted in its C-fragment registers straight into the A operand of
// PV. No P tensor, shared or global, exists in this kernel.
template<class T> __device__ unsigned bits2(T a,T b){
    unsigned x,y;
    if constexpr(std::is_same_v<T,__half>){x=__half_as_ushort(a);y=__half_as_ushort(b);}
    else{x=__bfloat16_as_ushort(a);y=__bfloat16_as_ushort(b);}
    return x|(y<<16);
}
template<class T> __device__ void mma(float (&c)[4],const unsigned (&a)[4],const unsigned (&b)[2]){
    if constexpr(std::is_same_v<T,__half>)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
    else
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};":"+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
template<class T> __device__ T qget(Args a,int b,int h,int row,int d){return row<a.M?((const T*)a.q)[qbase(a,b,h,row)+d]:T(0.f);}
template<class T> __device__ T kvget(Args a,const void* ptr,int b,int h,int key,int d){return key<a.N?((const T*)ptr)[kvbase(a,b,h,key)+d]:T(0.f);}
template<class T,int D> __global__ void register_p(Args a){
    extern __shared__ __align__(16) unsigned char raw[];
    T* shared=reinterpret_cast<T*>(raw);
    int lane=threadIdx.x%32,warp=threadIdx.x/32,rg=lane/4,lc=lane%4;
    int first=(blockIdx.x*4+warp)*16,h=blockIdx.y,b=blockIdx.z;
    unsigned qr[D/16][4];
#pragma unroll
    for(int dk=0;dk<D/16;dk++){
        int col=dk*16+lc*2;
        qr[dk][0]=bits2(qget<T>(a,b,h,first+rg,col),qget<T>(a,b,h,first+rg,col+1));
        qr[dk][1]=bits2(qget<T>(a,b,h,first+rg+8,col),qget<T>(a,b,h,first+rg+8,col+1));
        qr[dk][2]=bits2(qget<T>(a,b,h,first+rg,col+8),qget<T>(a,b,h,first+rg,col+9));
        qr[dk][3]=bits2(qget<T>(a,b,h,first+rg+8,col+8),qget<T>(a,b,h,first+rg+8,col+9));
    }
    float output[D/8][4]={};float maximum[2]={-INFINITY,-INFINITY},denom[2]={0,0};
    if(a.N)stage_kv<T,16>(a,shared,b,h,0,true);
    for(int start=0;start<a.N;start+=16){
        int buffer=(start/16)&1;
        asm volatile("cp.async.wait_group 0;":::"memory");__syncthreads();
        if(start+16<a.N)stage_kv<T,16>(a,shared+(1-buffer)*32*D,b,h,start+16,true);
        T* staged_k=shared+buffer*32*D;
        T* staged_v=staged_k+16*D;
        float score[2][4]={};
#pragma unroll
        for(int dk=0;dk<D/16;dk++){
#pragma unroll
            for(int nk=0;nk<2;nk++){
                int key=start+nk*8+rg,col=dk*16+lc*2;
                unsigned kr[2]={bits2(staged_k[(key-start)*D+col],staged_k[(key-start)*D+col+1]),bits2(staged_k[(key-start)*D+col+8],staged_k[(key-start)*D+col+9])};
                mma<T>(score[nk],qr[dk],kr);
            }
        }
        float alpha[2];
#pragma unroll
        for(int r=0;r<2;r++){
            int row=first+rg+8*r;float local=-INFINITY;
#pragma unroll
            for(int nk=0;nk<2;nk++)for(int j=0;j<2;j++){
                int key=start+nk*8+lc*2+j,index=r*2+j;
                score[nk][index]=row<a.M&&key<a.N&&valid(a,b,row,key)?score[nk][index]*a.scale:-INFINITY;
                local=fmaxf(local,score[nk][index]);
            }
            local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,2,4));local=fmaxf(local,__shfl_xor_sync(0xffffffff,local,1,4));
            float next=fmaxf(maximum[r],local);alpha[r]=isfinite(maximum[r])?__expf(maximum[r]-next):0.f;float sum=0.f;
#pragma unroll
            for(int nk=0;nk<2;nk++)for(int j=0;j<2;j++){int index=r*2+j;float p=isfinite(score[nk][index])?__expf(score[nk][index]-next):0.f;score[nk][index]=p;sum+=p;}
            sum+=__shfl_xor_sync(0xffffffff,sum,2,4);sum+=__shfl_xor_sync(0xffffffff,sum,1,4);denom[r]=denom[r]*alpha[r]+sum;maximum[r]=next;
        }
        unsigned pr[4]={bits2(T(score[0][0]),T(score[0][1])),bits2(T(score[0][2]),T(score[0][3])),bits2(T(score[1][0]),T(score[1][1])),bits2(T(score[1][2]),T(score[1][3]))};
#pragma unroll
        for(int tile=0;tile<D/8;tile++){
            output[tile][0]*=alpha[0];output[tile][1]*=alpha[0];output[tile][2]*=alpha[1];output[tile][3]*=alpha[1];
            int d=tile*8+rg,key=start+lc*2;
            unsigned vr[2]={bits2(staged_v[(key-start)*D+d],staged_v[(key-start+1)*D+d]),bits2(staged_v[(key-start+8)*D+d],staged_v[(key-start+9)*D+d])};
            mma<T>(output[tile],pr,vr);
        }
        __syncthreads(); // all consumers finish before a stage is recycled
    }
#pragma unroll
    for(int tile=0;tile<D/8;tile++)for(int r=0;r<2;r++)for(int j=0;j<2;j++){
        int row=first+rg+8*r,d=tile*8+lc*2+j;if(row<a.M)a.out[qbase(a,b,h,row)+d]=denom[r]?output[tile][r*2+j]/denom[r]:0.f;
    }
}
extern "C" int register_p_attention(int dtype,Args a,void* stream){
    if(dtype<1||dtype>2||a.B<0||a.H<1||a.Hk<1||a.H%a.Hk||a.M<0||a.N<0||(a.D!=64&&a.D!=128))return int(cudaErrorInvalidValue);
    if(!a.B||!a.M)return 0;
    if(!a.out)return int(cudaErrorInvalidValue);
    if(!a.N)return int(cudaMemsetAsync(a.out,0,size_t(a.B)*a.H*a.M*a.D*sizeof(float),(cudaStream_t)stream));
    if(!a.q||!a.k||!a.v||reinterpret_cast<uintptr_t>(a.k)%16||reinterpret_cast<uintptr_t>(a.v)%16)return int(cudaErrorInvalidValue);dim3 grid((a.M+63)/64,a.H,a.B);cudaStream_t st=(cudaStream_t)stream;
#define RUN(T) if(a.D==64)register_p<T,64><<<grid,128,4*16*64*sizeof(T),st>>>(a);else register_p<T,128><<<grid,128,4*16*128*sizeof(T),st>>>(a)
    if(dtype==1){RUN(__half);}else{RUN(__nv_bfloat16);}
#undef RUN
    return int(cudaGetLastError());
}
