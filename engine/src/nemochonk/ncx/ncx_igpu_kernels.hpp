// OpenCL source of the integrated-GPU expert kernels (reads the GGUF layout in place).
#pragma once
static const char* const kNcxIgpuCl = R"CL(#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define BLK(c) ((c)==16?33:(c)==17?37:(c)==22?41:(c)==18?49:(c)==19?25:28) // block size in 16-bit words
#define ACT(h) ({float t=16.0f*tanh(max((h),0.0f)*0.0625f);t*t;})
#define LOADX(d,p) for(int q_=0;q_<8;q_++)d[q_]=vload4(q_,p)
#define PAR(s) ((s)|((popcount(s)&1)<<7)) // 7 stored sign bits; the 8th makes the count even
#define U4(p) ((uint)(p)[0]|((uint)(p)[1]<<16))
// 8 weights: size pattern g, 8 sign bits s, inputs a and b
inline float eight(uint2 g,uint s,float4 a,float4 b){uint4 m0=(uint4)(s<<31,(s>>1)<<31,(s>>2)<<31,(s>>3)<<31),m1=(uint4)((s>>4)<<31,(s>>5)<<31,(s>>6)<<31,(s>>7)<<31);
 return dot(convert_float4(as_uchar4(g.x)),as_float4(as_uint4(a)^m0))+dot(convert_float4(as_uchar4(g.y)),as_float4(as_uint4(b)^m1));}
// 8 weights of the 1-bit formats: values -1, 0, 1 plus a small shift
inline float tern(uint2 g,float shift,float4 a,float4 b){return dot(convert_float4(as_char4(g.x))+shift,a)+dot(convert_float4(as_char4(g.y))+shift,b);}
// 32 weights = group j of the 256-weight block at b
inline float group32(int fmt,global const ushort*b,int j,const float4*x){float p=0,h[2]={0,0};
#if FMT==16
 if(fmt==16){uint a=U4(b+1+j*4),t=U4(b+3+j*4);for(int i=0;i<4;i++)p+=eight(G[(a>>(8*i))&255],PAR((t>>(7*i))&127),x[2*i],x[2*i+1]);return p*(float)(2*(t>>28)+1)*0.125f*vload_half(0,(global const half*)b);}
#endif
#if FMT==17
 if(fmt==17){uint lv=b[33+(j>>1)]>>((j&1)*8);for(int i=0;i<4;i++){uint v=b[1+j*4+i];h[i>>1]+=eight(G2[v&511],PAR(v>>9),x[2*i],x[2*i+1]);}return (h[0]*(float)(2*(lv&15)+1)+h[1]*(float)(2*((lv>>4)&15)+1))*0.125f*vload_half(0,(global const half*)b);}
#endif
#if FMT==22
 if(fmt==22){uint a=U4(b+1+j*2),sg=U4(b+17+j*2),sh=(j&1)*8,hb=(b[33+(j>>1)]>>sh)&255,lv=b[37+(j>>1)]>>sh;for(int i=0;i<4;i++)h[i>>1]+=eight(GS[((a>>(8*i))&255)|((hb<<(8-2*i))&0x300)],(sg>>(8*i))&255,x[2*i],x[2*i+1]);return (h[0]*(float)(2*(lv&15)+1)+h[1]*(float)(2*((lv>>4)&15)+1))*0.125f*vload_half(0,(global const half*)b);}
#endif
#if FMT==18
 if(fmt==18){uint t=U4(b+33+j*2);for(int i=0;i<4;i++){uint v=b[1+j*4+i];p+=eight((uint2)(G3[v&255],G3[v>>8]),PAR((t>>(7*i))&127),x[2*i],x[2*i+1]);}return p*(float)(2*(t>>28)+1)*0.25f*vload_half(0,(global const half*)b);}
#endif
#if FMT==19
 if(fmt==19){uint a=U4(b+1+j*2),t=b[17+j];float sh=(t&0x8000)?-0.125f:0.125f;for(int i=0;i<4;i++)p+=tern(G1[((a>>(8*i))&255)|(((t>>(3*i))&7)<<8)],sh,x[2*i],x[2*i+1]);return p*(float)(2*((t>>12)&7)+1)*vload_half(0,(global const half*)b);}
#endif
#if FMT==29
 if(fmt==29){uint a=U4(b+j*2),q=b[16+j],sw=b[24+(j>>1)]>>(6*(j&1));for(int i=0;i<4;i++){uint n=(q>>(4*i))&15;h[i>>1]+=tern(G1[((a>>(8*i))&255)|((n&7)<<8)],(n&8)?-0.125f:0.125f,x[2*i],x[2*i+1]);}
  ushort d=(ushort)((b[24]>>12)|((b[25]>>8)&0xF0)|((b[26]>>4)&0xF00)|(b[27]&0xF000));return (h[0]*(float)(2*(sw&7)+1)+h[1]*(float)(2*((sw>>3)&7)+1))*convert_float(as_half(d));}
#endif
 return 0;}
// E per job: [0] first half offset, [1] input slot, [2] second half offset. Offsets are in 4 KiB pages; the top bit picks the RAM block.
#define BASE(v) ((((v)>>31)?W1:W0)+(size_t)((v)&0x7fffffffu)*2048u)
kernel __attribute__((reqd_work_group_size(192,1,1))) void expert_a(global const ushort*W0,global const ushort*W1,global const uint*E,global const float*X,global float*H){int wg=get_group_id(0),l=get_local_id(0),e=wg>>5,gr=l%24,rr=l/24;int r0=(wg&31)*128+rr;local float L[192];global const ushort*w=BASE(E[e*4]);float4 xx[8];LOADX(xx,X+E[e*4+1]*768+gr*32);
 for(int i=0;i<16;i++){L[l]=group32(FMT,w+(size_t)(r0+i*8)*3*BLK(FMT)+(gr>>3)*BLK(FMT),gr&7,xx);barrier(CLK_LOCAL_MEM_FENCE);if(gr==0){float a=0;for(int j=0;j<24;j++)a+=L[l+j];H[e*4096+r0+i*8]=ACT(a);}barrier(CLK_LOCAL_MEM_FENCE);}}
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
kernel __attribute__((reqd_work_group_size(128,1,1))) void expert_b(global const ushort*W0,global const ushort*W1,global const uint*E,global const float*H,global float*Y){int wg=get_group_id(0),l=get_local_id(0),e=wg/96;int r0=(wg%96)*8;global const ushort*w=BASE(E[e*4+2]);float4 xx[8];LOADX(xx,H+e*4096+l*32);
 for(int i=0;i<8;i++){float a=work_group_reduce_add(group32(FMT,w+(size_t)(r0+i)*16*BLK(FMT)+(l>>3)*BLK(FMT),l&7,xx));if(l==0)Y[e*768+r0+i]=a;}}
kernel void done(global volatile int*F,global const uint*E){F[0]=(int)E[1023];}
kernel void pages(global const ulong*A,global ulong*O,ulong n){ulong g=get_global_id(0),t=0;for(ulong i=g;i<n;i+=256)t+=A[i*512]+A[i*512+511];O[g]=t;}
)CL";
