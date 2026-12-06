// MB2 parte 2: reproduz no NVMe a sequencia REAL de faltas de especialistas (rastro do OLMoE, cache LRU simulado).
// Arquivo de extensoes: [camada][especialista] -> base 2 bits (1.769.472 B) + refinamento (1.572.864 B), alinhado a 4 KiB.
// Rastro (trace.bin): int32 n; depois n registros {int32 token, int16 camada, int16 esp, int32 bytes}.
// Modos:
//   camada Q : para cada (token, camada), dispara todas as faltas da camada juntas (fila ate Q) e espera todas.
//              E o caso sem prefetch: mede quanto tempo cada camada fica parada esperando o disco.
//   fluxo  Q : mantem Q leituras em voo continuamente (prefetch perfeito). E o teto do pipeline.
// Uso: mb2_io create <arquivo>      (grava 3,4 GB)
//      mb2_io run <arquivo> <trace.bin> <camada|fluxo> <Q>
// Windows: FILE_FLAG_NO_BUFFERING + IOCP. Compilar: python -m ziglang cc -O2 -target x86_64-windows-gnu mb2_io.c -o mb2_io.exe
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <windows.h>

#define NL 16
#define NE 64
#define BASE 1769472u
#define REF  1572864u
#define EXT  (BASE+REF)
#define MAXQ 64

typedef struct { int32_t tok; int16_t layer, exp; int32_t bytes; } rec_t;
static double now(void){LARGE_INTEGER f,c;QueryPerformanceFrequency(&f);QueryPerformanceCounter(&c);return (double)c.QuadPart/f.QuadPart;}
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}

static int create(const char*fn){
  HANDLE h=CreateFileA(fn,GENERIC_WRITE,0,0,CREATE_ALWAYS,FILE_FLAG_NO_BUFFERING|FILE_FLAG_SEQUENTIAL_SCAN,0);
  if(h==INVALID_HANDLE_VALUE){printf("erro criando %s\n",fn);return 1;}
  size_t chunk=EXT; uint8_t*buf=VirtualAlloc(0,chunk,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);
  for(size_t i=0;i<chunk;i++) buf[i]=(uint8_t)(i*2654435761u>>13);
  for(int i=0;i<NL*NE;i++){DWORD w; buf[0]=(uint8_t)i; if(!WriteFile(h,buf,(DWORD)chunk,&w,0)){printf("erro escrita\n");return 1;}}
  CloseHandle(h); printf("ok: %.2f GB\n",(double)NL*NE*EXT/1e9); return 0;
}

typedef struct { OVERLAPPED ov; uint8_t*buf; double t0; int used; } slot_t;

int main(int argc,char**argv){
  if(argc>=3&&!strcmp(argv[1],"create")) return create(argv[2]);
  if(argc<6){printf("uso: mb2_io create <arq> | run <arq> <trace.bin> <camada|fluxo> <Q>\n");return 1;}
  const char*fn=argv[2]; int Q=atoi(argv[5]); int fluxo=!strcmp(argv[4],"fluxo"); if(Q>MAXQ)Q=MAXQ;
  FILE*tf=fopen(argv[3],"rb"); int32_t n; fread(&n,4,1,tf); rec_t*rc=malloc(sizeof(rec_t)*n); fread(rc,sizeof(rec_t),n,tf); fclose(tf);
  HANDLE h=CreateFileA(fn,GENERIC_READ,FILE_SHARE_READ,0,OPEN_EXISTING,FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED,0);
  if(h==INVALID_HANDLE_VALUE){printf("erro abrindo\n");return 1;}
  HANDLE cp=CreateIoCompletionPort(h,0,0,1);
  slot_t sl[MAXQ]; for(int i=0;i<Q;i++){sl[i].buf=VirtualAlloc(0,EXT,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE);sl[i].used=0;}
  double*lat=malloc(sizeof(double)*n); int nl=0; double bytes=0, stall=0; int nstall=0;
  double T0=now(); int i=0, inflight=0;
  #define SUBMIT() do{ int s_=0; while(sl[s_].used) s_++; \
    uint64_t off=(uint64_t)(rc[i].layer*NE+rc[i].exp)*EXT; \
    memset(&sl[s_].ov,0,sizeof(OVERLAPPED)); sl[s_].ov.Offset=(DWORD)off; sl[s_].ov.OffsetHigh=(DWORD)(off>>32); \
    DWORD len=(DWORD)((rc[i].bytes+4095)&~4095); sl[s_].used=1; sl[s_].t0=now(); \
    if(!ReadFile(h,sl[s_].buf,len,0,&sl[s_].ov) && GetLastError()!=ERROR_IO_PENDING){printf("erro leitura %lu\n",GetLastError());return 1;} \
    inflight++; bytes+=len; i++; }while(0)
  #define REAP() do{ DWORD got; ULONG_PTR key; OVERLAPPED*ov; \
    if(!GetQueuedCompletionStatus(cp,&got,&key,&ov,INFINITE)){printf("erro IOCP %lu\n",GetLastError());return 1;} \
    slot_t*s_=(slot_t*)ov; lat[nl++]=now()-s_->t0; s_->used=0; inflight--; }while(0)
  if(fluxo){
    while(i<n||inflight){ while(i<n&&inflight<Q) SUBMIT(); REAP(); }
  } else {
    while(i<n){
      int lim=i; while(lim<n && rc[lim].tok==rc[i].tok && rc[lim].layer==rc[i].layer) lim++;
      double tg=now();
      while(i<lim||inflight){ while(i<lim&&inflight<Q) SUBMIT(); REAP(); }
      stall+=now()-tg; nstall++;
    }
  }
  double dt=now()-T0;
  qsort(lat,nl,sizeof(double),cmpd);
  int ntok=rc[n-1].tok-rc[0].tok+1;
  printf("modo=%s Q=%d leituras=%d  %.2f GB em %.2f s = %.2f GB/s  lat p50 %.2f ms p99 %.2f ms\n",
    fluxo?"fluxo":"camada",Q,nl,bytes/1e9,dt,bytes/1e9/dt,lat[nl/2]*1e3,lat[nl*99/100]*1e3);
  printf("tokens no rastro=%d  MB por token=%.1f  tempo de I/O por token=%.1f ms",ntok,bytes/1e6/ntok,dt*1e3/ntok);
  if(!fluxo) printf("  espera media por camada com falta=%.2f ms",stall*1e3/nstall);
  printf("\n");
  return 0;
}
