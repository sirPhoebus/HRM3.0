from app.data.arc import build_arc_batch
from app import config
b = build_arc_batch()
assert b is not None, "ARC: no examples found (check data_dir/subdirs/index)"
print({"inputs": tuple(b["inputs"].shape), "targets": tuple(b["targets"].shape)})