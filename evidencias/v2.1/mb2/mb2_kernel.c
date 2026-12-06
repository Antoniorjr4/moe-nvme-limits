// MB2 parte 4: GEMV de pesos de 2 bits (planos de sinal, grupos de 64, escala por linha e grupo).
// Compara dois kernels AVX2 sobre os mesmos pesos:
//   LUT    : tabela de 16 somas por grupo de 4 ativacoes (estilo T-MAC), vpshufb, acumulacao int16
//   UNPACK : desempacota 2 bits -> int8 e usa vpmaddubsw + vpmaddwd
// Saida: GB/s de pesos processados e Gpesos/s, para lote 1, 2 e 4, e erro contra a referencia escalar.
// Compilar: python -m ziglang cc -O3 -mavx2 -mfma -target x86_64-windows-gnu mb2_kernel.c -o mb2_kernel.exe
//           (Linux: cc -O3 -mavx2 -mfma -pthread mb2_kernel.c -o mb2_kernel)
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
static double now(void){LARGE_INTEGER f,c;QueryPerformanceFrequency(&f);QueryPerformanceCounter(&c);return (double)c.QuadPart/f.QuadPart;}
typedef HANDLE thr_t;
#define THR_FN DWORD WINAPI
static void thr_start(thr_t*t,LPTHREAD_START_ROUTINE fn,void*a){*t=CreateThread(0,0,fn,a,0,0);}
static void thr_join(thr_t t){WaitForSingleObject(t,INFINITE);CloseHandle(t);}
static void*amalloc(size_t n){return _aligned_malloc(n,64);}
#else
#include <pthread.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef pthread_t thr_t;
#define THR_FN void*
static void thr_start(thr_t*t,void*(*fn)(void*),void*a){pthread_create(t,0,fn,a);}
static void thr_join(thr_t t){pthread_join(t,0);}
static void*amalloc(size_t n){void*p;posix_memalign(&p,64,n);return p;}
#endif

#define R 1536      // linhas por matriz (gate+up de um especialista do Qwen3-30B-A3B: 2*768)
#define C 2048      // colunas (hidden)
#define G 64
#define NEXP 48     // matrizes distintas (> L3) para medir banda real
#define MAXB 4

static uint8_t *lutw;   // [NEXP][R/64][C/4][2][32]
static uint8_t *unpw;   // [NEXP][R][C/4]  2 bits por peso, colunas intercaladas por bloco de 128
static float *scl;      // [NEXP][R][C/G]
static int8_t *codes;   // referencia: [NEXP][R][C] nivel em {-3,-1,1,3}

static int8_t act6[MAXB][C];   // ativacoes 6 bits (LUT precisa caber somas de 4 em int8)
static int8_t act8i[MAXB][C];  // mesma ativacao, ordem intercalada para o UNPACK
static int32_t asum[MAXB][C/G];
static int8_t tabs[MAXB][C/4][32];
static float out_l[MAXB][NEXP*R], out_u[MAXB][NEXP*R], out_r[MAXB][NEXP*R];

static void build_tables(int nb){
  for(int b=0;b<nb;b++) for(int j=0;j<C/4;j++) for(int n=0;n<16;n++){
    int s=0; for(int i=0;i<4;i++) s += ((n>>i)&1)? act6[b][4*j+i] : -act6[b][4*j+i];
    tabs[b][j][n]=(int8_t)s; tabs[b][j][n+16]=(int8_t)s;
  }
}

static void ref_gemv(int nb){
  for(int e=0;e<NEXP;e++) for(int r=0;r<R;r++) for(int b=0;b<nb;b++){
    float acc=0; for(int g=0;g<C/G;g++){ int s=0; for(int c=g*G;c<(g+1)*G;c++) s+=codes[((size_t)e*R+r)*C+c]*act6[b][c];
      acc+=s*scl[((size_t)e*R+r)*(C/G)+g]; }
    out_r[b][e*R+r]=acc; }
}

// ---------------- LUT ----------------
static void lut_block(int e,int rb,int nb){
  const uint8_t *w = lutw + (((size_t)e*(R/64)+rb)*(C/4))*64;
  const float *sc = scl + ((size_t)e*R + rb*64)*(C/G);
  __m256 o[MAXB][8];
  for(int b=0;b<nb;b++) for(int q=0;q<8;q++) o[b][q]=_mm256_setzero_ps();
  const __m256i m4=_mm256_set1_epi8(0x0F);
  for(int g=0;g<C/G;g++){
    __m256i acc[MAXB][2][4];
    for(int b=0;b<nb;b++) for(int k=0;k<2;k++) for(int q=0;q<4;q++) acc[b][k][q]=_mm256_setzero_si256();
    for(int jj=0;jj<G/4;jj++){
      int j=g*(G/4)+jj;
      for(int k=0;k<2;k++){
        __m256i v=_mm256_load_si256((const __m256i*)(w+((size_t)j*2+k)*32));
        __m256i lo=_mm256_and_si256(v,m4), hi=_mm256_and_si256(_mm256_srli_epi16(v,4),m4);
        for(int b=0;b<nb;b++){
          __m256i T=_mm256_load_si256((const __m256i*)tabs[b][j]);
          __m256i sl=_mm256_shuffle_epi8(T,lo), sh=_mm256_shuffle_epi8(T,hi);
          acc[b][k][0]=_mm256_add_epi16(acc[b][k][0],_mm256_cvtepi8_epi16(_mm256_castsi256_si128(sl)));
          acc[b][k][1]=_mm256_add_epi16(acc[b][k][1],_mm256_cvtepi8_epi16(_mm256_extracti128_si256(sl,1)));
          acc[b][k][2]=_mm256_add_epi16(acc[b][k][2],_mm256_cvtepi8_epi16(_mm256_castsi256_si128(sh)));
          acc[b][k][3]=_mm256_add_epi16(acc[b][k][3],_mm256_cvtepi8_epi16(_mm256_extracti128_si256(sh,1)));
        }
      }
    }
    // escalas do grupo para as 64 linhas (linhas q*16..q*16+15)
    float sv[64]; for(int r=0;r<64;r++) sv[r]=sc[(size_t)r*(C/G)+g];
    for(int b=0;b<nb;b++) for(int q=0;q<4;q++){
      __m256i v=_mm256_add_epi16(_mm256_slli_epi16(acc[b][0][q],1),acc[b][1][q]);
      __m256 f0=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v)));
      __m256 f1=_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(v,1)));
      o[b][2*q]=_mm256_fmadd_ps(f0,_mm256_loadu_ps(sv+q*16),o[b][2*q]);
      o[b][2*q+1]=_mm256_fmadd_ps(f1,_mm256_loadu_ps(sv+q*16+8),o[b][2*q+1]);
    }
  }
  for(int b=0;b<nb;b++) for(int q=0;q<8;q++) _mm256_storeu_ps(&out_l[b][e*R+rb*64+q*8],o[b][q]);
}

// ---------------- UNPACK ----------------
static float hsum(__m256 v){__m128 a=_mm_add_ps(_mm256_castps256_ps128(v),_mm256_extractf128_ps(v,1));a=_mm_hadd_ps(a,a);a=_mm_hadd_ps(a,a);return _mm_cvtss_f32(a);}
static void unp_row(int e,int r,int nb){
  const uint8_t *w = unpw + ((size_t)e*R+r)*(C/4);
  const float *sc = scl + ((size_t)e*R+r)*(C/G);
  const __m256i m3=_mm256_set1_epi8(3), one=_mm256_set1_epi16(1);
  __m256 o[MAXB]; for(int b=0;b<nb;b++) o[b]=_mm256_setzero_ps();
  for(int blk=0;blk<C/128;blk++){
    __m256i v=_mm256_loadu_si256((const __m256i*)(w+blk*32));
    __m256i c0=_mm256_and_si256(v,m3), c1=_mm256_and_si256(_mm256_srli_epi16(v,2),m3);
    __m256i c2=_mm256_and_si256(_mm256_srli_epi16(v,4),m3), c3=_mm256_and_si256(_mm256_srli_epi16(v,6),m3);
    __m256 s=_mm256_setr_ps(sc[2*blk],sc[2*blk],sc[2*blk],sc[2*blk],sc[2*blk+1],sc[2*blk+1],sc[2*blk+1],sc[2*blk+1]);
    for(int b=0;b<nb;b++){
      const int8_t *a=act8i[b]+blk*128;
      __m256i p=_mm256_maddubs_epi16(c0,_mm256_loadu_si256((const __m256i*)(a)));
      p=_mm256_add_epi16(p,_mm256_maddubs_epi16(c1,_mm256_loadu_si256((const __m256i*)(a+32))));
      p=_mm256_add_epi16(p,_mm256_maddubs_epi16(c2,_mm256_loadu_si256((const __m256i*)(a+64))));
      p=_mm256_add_epi16(p,_mm256_maddubs_epi16(c3,_mm256_loadu_si256((const __m256i*)(a+96))));
      __m256i d=_mm256_madd_epi16(p,one);                       // sum code*a, 8 int32 (4 por grupo)
      o[b]=_mm256_fmadd_ps(_mm256_cvtepi32_ps(d),s,o[b]);
    }
  }
  for(int b=0;b<nb;b++){
    float corr=0; for(int g=0;g<C/G;g++) corr+=sc[g]*asum[b][g];
    out_u[b][e*R+r]=2*hsum(o[b])-3*corr;                         // valor = 2*code-3
  }
}

typedef struct{int t,nt,nb,kind;}targ;
static THR_FN worker(void*p){
  targ*a=(targ*)p;
  if(a->kind==0){ int tot=NEXP*(R/64); for(int i=a->t;i<tot;i+=a->nt) lut_block(i/(R/64),i%(R/64),a->nb); }
  else { int tot=NEXP*R; for(int i=a->t;i<tot;i+=a->nt) unp_row(i/R,i%R,a->nb); }
  return 0;
}
static double run(int kind,int nb,int nt,int reps){
  thr_t th[64]; targ ar[64]; double best=1e9;
  for(int it=0;it<reps;it++){
    if(kind==0) build_tables(nb);
    double t0=now();
    for(int i=0;i<nt;i++){ar[i]=(targ){i,nt,nb,kind};thr_start(&th[i],worker,&ar[i]);}
    for(int i=0;i<nt;i++) thr_join(th[i]);
    double dt=now()-t0; if(dt<best) best=dt;
  }
  return best;
}

int main(int argc,char**argv){
  int nt = argc>1? atoi(argv[1]) : 4;
  size_t nw=(size_t)NEXP*R*C;
  codes=amalloc(nw); scl=amalloc((size_t)NEXP*R*(C/G)*4);
  lutw=amalloc(nw/4); unpw=amalloc(nw/4);
  srand(1);
  for(size_t i=0;i<nw;i++){ int u=rand()%10; codes[i]= u<2?-3: u<5?-1: u<8?1:3; }
  for(size_t i=0;i<(size_t)NEXP*R*(C/G);i++) scl[i]=0.001f*(1+rand()%100);
  // empacota LUT: bit=1 -> +1. plano3 = sinal de (2p3+p2): nivel>0 ; plano2: nivel in {3,-1} -> p2=+1
  memset(lutw,0,nw/4);
  for(int e=0;e<NEXP;e++) for(int r=0;r<R;r++) for(int c=0;c<C;c++){
    int lv=codes[((size_t)e*R+r)*C+c]; int p3=lv>0, p2=(lv==3||lv==-1);
    int rb=r/64, rr=r%64, j=c/4, i=c%4;
    for(int k=0;k<2;k++){ int bit= k==0? p3:p2; if(!bit) continue;
      uint8_t *byte=lutw+((((size_t)e*(R/64)+rb)*(C/4)+j)*2+k)*32+(rr%32);
      *byte |= (uint8_t)(1<<(i+4*(rr/32))); }
  }
  // empacota UNPACK: codigo (lv+3)/2 em 0..3; bloco de 128 colunas: byte bb guarda colunas 4bb..4bb+3? nao:
  // byte bb, campo f (bits 2f) = coluna blk*128 + (bb/16)*64 + f*16 + bb%16 (casa com act8i intercalada)
  memset(unpw,0,nw/4);
  for(int e=0;e<NEXP;e++) for(int r=0;r<R;r++) for(int c=0;c<C;c++){
    int lv=codes[((size_t)e*R+r)*C+c]; int cd=(lv+3)/2; int blk=c/128, off=c%128;
    int half=off/64, f=(off%64)/16, bb=half*16+off%16;   // bytes 0-15 -> grupo par, 16-31 -> impar
    unpw[((size_t)e*R+r)*(C/4)+blk*32+bb] |= (uint8_t)(cd<<(2*f));
  }
  for(int b=0;b<MAXB;b++){ for(int c=0;c<C;c++){ act6[b][c]=(int8_t)(rand()%63-31); }
    for(int g=0;g<C/G;g++){int s=0;for(int c=g*G;c<(g+1)*G;c++) s+=act6[b][c]; asum[b][g]=s;}
    for(int c=0;c<C;c++){ int blk=c/128,off=c%128,half=off/64,f=(off%64)/16,bb=half*16+off%16; act8i[b][blk*128+f*32+bb]=act6[b][c]; } }
  // aviso: no UNPACK, a coluna (blk,f,bb) pertence ao grupo (blk*128+f*32+bb)/64; o fma usa lanes 0-3 -> grupo 2blk
  // e 4-7 -> grupo 2blk+1, o que so vale se bb<16 <-> grupo par. Por isso as escalas sao checadas no teste.
  ref_gemv(MAXB);
  double gb = nw/4.0/1e9;
  printf("pesos: %d matrizes %dx%d, %.1f MB de 2 bits; threads=%d\n",NEXP,R,C,nw/4.0/1e6,nt);
  for(int nb=1;nb<=4;nb*=2){
    for(int kind=0;kind<2;kind++){
      double t=run(kind,nb,nt,7);
      float (*o)[NEXP*R]= kind==0? out_l: out_u; double err=0,ref=0;
      for(int b=0;b<nb;b++) for(int i=0;i<NEXP*R;i++){ double d=o[b][i]-out_r[b][i]; err+=d*d; ref+=out_r[b][i]*out_r[b][i]; }
      printf("%-6s lote %d: %6.2f ms  %6.2f GB/s de pesos  %6.1f Gpesos/s  erro rel %.2e\n", kind==0?"LUT":"UNPACK", nb, t*1e3, gb/t, nw/t/1e9, sqrt(err/ref));
    }
  }
  return 0;
}
