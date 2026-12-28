# Which tensors are the first six storages ('data/0'..'data/5') of a Pythia pytorch_model.bin?
# (startcheck.py hashes the first 4 KB of each of these.)  Local file only, no download.
import sys, zipfile, pickle, collections
path = sys.argv[1]
z = zipfile.ZipFile(path)
names = z.namelist()
pkl = [n for n in names if n.endswith("data.pkl")][0]
order = []
class U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == "torch._utils" and name == "_rebuild_tensor_v2":
            def rebuild(storage, offset, size, stride, *a):
                return ("T", storage, offset, tuple(size))
            return rebuild
        if mod == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if mod == "torch":
            return lambda *a, **k: (mod, name)
        return lambda *a, **k: (mod, name, a)
    def persistent_load(self, pid):
        # pid = ('storage', storage_type, key, location, numel)
        return ("S", pid[2], str(pid[1]), pid[4])
sd = U(z.open(pkl)).load()
rows = []
for k, v in sd.items():
    if isinstance(v, tuple) and v and v[0] == "T":
        rows.append((int(v[1][1]), k, v[1][2], v[3], v[2]))
seen = {}
for key, name, typ, size, off in rows:
    seen.setdefault(key, []).append((name, typ, size, off))
for key in sorted(seen)[:8]:
    print(key, seen[key])
print("total storages", len(seen))
