"""Usage: python pythia/startcheck.py pythia-160m@step0 pythia-160m-data-seed1@step0 ... (prints md5 of the first 4 KB of the
first six weight storages of each checkpoint, read with HTTP range requests; see PREREG.md, Addendum K)."""
# Compare checkpoint weights without downloading whole files: read the zip directory and a few tensor
# blocks of pytorch_model.bin with HTTP range requests.
import struct, sys, hashlib, time, requests
def url(m, rev): return f"https://huggingface.co/EleutherAI/{m}/resolve/{rev}/pytorch_model.bin"
def rng(u, a, b):
    for i in range(5):
        r = requests.get(u, headers={"Range": f"bytes={a}-{b}"}, timeout=60, allow_redirects=True)
        if r.status_code in (200, 206): return r.content
        time.sleep(3 * (i + 1))
    raise RuntimeError(r.status_code)
def entries(m, rev):
    u = url(m, rev)
    h = requests.head(u, allow_redirects=True, timeout=60)
    size = int(h.headers["Content-Length"]); fu = h.url
    tail = rng(fu, size - 65536, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    if cd_off == 0xFFFFFFFF:  # zip64
        j = tail.rfind(b"PK\x06\x06")
        cd_size, cd_off = struct.unpack("<QQ", tail[j + 40:j + 56])
    cd = rng(fu, cd_off, cd_off + cd_size - 1)
    out, p = {}, 0
    while cd[p:p + 4] == b"PK\x01\x02":
        csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        off = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nlen].decode()
        extra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        q = 0
        while q < len(extra):  # zip64 extra field
            hid, hl = struct.unpack("<HH", extra[q:q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hl // 8), extra[q + 4:q + 4 + hl])); k = 0
                if usize == 0xFFFFFFFF: usize = vals[k]; k += 1
                if csize == 0xFFFFFFFF: csize = vals[k]; k += 1
                if off == 0xFFFFFFFF: off = vals[k]
            q += 4 + hl
        out[name] = (off, usize)
        p += 46 + nlen + elen + clen
    return fu, out
def block(fu, off, n=4096):
    lh = rng(fu, off, off + 29)
    nlen, elen = struct.unpack("<HH", lh[26:30])
    s = off + 30 + nlen + elen
    return rng(fu, s, s + n - 1)
res = {}
for m, rev in [(a.split("@")[0], a.split("@")[1]) for a in sys.argv[1:]]:
    fu, E = entries(m, rev)
    keys = sorted([k for k in E if "/data/" in k], key=lambda k: int(k.rsplit("/", 1)[1]))
    res[(m, rev)] = {k.rsplit("/", 1)[1]: (E[k][1], hashlib.md5(block(fu, E[k][0])).hexdigest()[:10]) for k in keys[:6]}
    print(m, rev, len(keys), "storages;", res[(m, rev)], flush=True)
    time.sleep(2)
