"""
One-time patch: rescale the NEIGHBOUR OFFSETS inside the first EdgeConv.

Problem: features are normalised by 80 m / 45 m/s, so a neighbour 4 m away differs by only
~0.05 - tiny next to the node's own absolute features, so the network barely sees local geometry.
Fix: multiply the first layer's neighbour differences by [20, 20, 9, 1]  (a 4 m offset -> 1.0,
a 5 m/s velocity difference -> 1.0).

Usage (repo root):   python apply_scale_patch.py      then check:  git diff
Undo:                git checkout src/models/pagnn_stage1.py
"""
from pathlib import Path

p = Path("src/models/pagnn_stage1.py")
s = p.read_text()
if "diff_scale" in s:
    raise SystemExit("Already patched.")

edits = [
    ("    def __init__(self, input_dim, output_dim):\n\n        super().__init__()\n",
     "    def __init__(self, input_dim, output_dim, diff_scale=None):\n\n        super().__init__()\n\n"
     "        if diff_scale is None:\n            diff_scale = [1.0] * input_dim\n"
     "        self.register_buffer(\"diff_scale\", torch.tensor(diff_scale, dtype=torch.float32))\n"),
    ("        neighbour_difference = x[source] - x[destination]\n",
     "        neighbour_difference = (x[source] - x[destination]) * self.diff_scale\n"),
    ("        self.edge_conv1 = EdgeConv(\n            input_dim,\n            hidden_dim\n        )",
     "        self.edge_conv1 = EdgeConv(\n            input_dim,\n            hidden_dim,\n"
     "            diff_scale=[20.0, 20.0, 9.0, 1.0]\n        )"),
]
for old, new in edits:
    if s.count(old) != 1:
        raise SystemExit(f"Cannot find (exactly once) the text to patch:\n{old}")
    s = s.replace(old, new)
p.write_text(s)
print("Patched", p, "- now run:  git diff")
