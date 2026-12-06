"""MB2 (alternativa sem .exe): reproduz o rastro real de faltas no NVMe usando so Python + ctypes.
Leitura sem cache do Windows (FILE_FLAG_NO_BUFFERING), Q threads com ReadFile posicional (o ctypes solta o GIL).
Uso: python mb2_io.py create ext.bin
     python mb2_io.py run ext.bin trace_c25.bin camada 32
     python mb2_io.py run ext.bin trace_c25.bin fluxo 16
"""
import ctypes, ctypes.wintypes as wt, struct, sys, threading, time, os, statistics

NL, NE = 16, 64
BASE, REF = 1769472, 1572864
EXT = BASE + REF
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
OPEN_EXISTING, CREATE_ALWAYS = 3, 2
NO_BUF = 0x20000000
k32.CreateFileW.restype = wt.HANDLE
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]


class OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                ("Offset", wt.DWORD), ("OffsetHigh", wt.DWORD), ("hEvent", wt.HANDLE)]


def openf(fn, write=False):
    h = k32.CreateFileW(fn, GENERIC_WRITE if write else GENERIC_READ, 1, None,
                        CREATE_ALWAYS if write else OPEN_EXISTING, NO_BUF, None)
    if h in (None, wt.HANDLE(-1).value):
        raise OSError(ctypes.get_last_error())
    return h


def abuf(n):
    return k32.VirtualAlloc(None, n, 0x3000, 0x04)


def create(fn):
    h = openf(fn, True)
    b = abuf(EXT)
    ctypes.memmove(b, os.urandom(4096) * (EXT // 4096), EXT)
    w = wt.DWORD()
    for _ in range(NL * NE):
        if not k32.WriteFile(h, ctypes.c_void_p(b), EXT, ctypes.byref(w), None):
            raise OSError(ctypes.get_last_error())
    k32.CloseHandle(h)
    print(f"ok: {NL*NE*EXT/1e9:.2f} GB")


def read_one(h, buf, layer, exp, nbytes, lat):
    off = (layer * NE + exp) * EXT
    ov = OVERLAPPED(0, 0, off & 0xFFFFFFFF, off >> 32, None)
    got = wt.DWORD()
    n = (nbytes + 4095) & ~4095
    t = time.perf_counter()
    if not k32.ReadFile(h, ctypes.c_void_p(buf), n, ctypes.byref(got), ctypes.byref(ov)):
        raise OSError(ctypes.get_last_error())
    lat.append(time.perf_counter() - t)
    return n


def run(fn, tracefn, mode, Q):
    data = open(tracefn, "rb").read()
    n = struct.unpack_from("<i", data)[0]
    recs = [struct.unpack_from("<ihhi", data, 4 + 12 * i) for i in range(n)]
    h = openf(fn)
    bufs = [abuf(EXT) for _ in range(Q)]
    lat, total = [], [0]
    lock = threading.Lock()

    def worker(items, buf):
        s = 0
        for (_, l, e, b) in items:
            s += read_one(h, buf, l, e, b, lat)
        with lock:
            total[0] += s

    def parallel(items):
        th = [threading.Thread(target=worker, args=(items[q::Q], bufs[q])) for q in range(min(Q, len(items)))]
        for x in th: x.start()
        for x in th: x.join()

    t0 = time.perf_counter(); stall, nst = 0.0, 0
    if mode == "fluxo":
        parallel(recs)
    else:
        i = 0
        while i < n:
            j = i
            while j < n and recs[j][0] == recs[i][0] and recs[j][1] == recs[i][1]:
                j += 1
            tg = time.perf_counter(); parallel(recs[i:j]); stall += time.perf_counter() - tg; nst += 1
            i = j
    dt = time.perf_counter() - t0
    lat.sort(); ntok = recs[-1][0] - recs[0][0] + 1
    print(f"modo={mode} Q={Q} leituras={len(lat)} {total[0]/1e9:.2f} GB em {dt:.2f} s = {total[0]/1e9/dt:.2f} GB/s "
          f"lat p50 {lat[len(lat)//2]*1e3:.2f} ms p99 {lat[len(lat)*99//100]*1e3:.2f} ms")
    msg = f"tokens={ntok} MB/token={total[0]/1e6/ntok:.1f} I/O por token={dt*1e3/ntok:.1f} ms"
    if mode != "fluxo":
        msg += f" espera media por camada com falta={stall*1e3/nst:.2f} ms"
    print(msg)


if __name__ == "__main__":
    if sys.argv[1] == "create":
        create(sys.argv[2])
    else:
        run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
