"""Shared Stage 2 training / evaluation helpers (Radar Ghost Dataset and VoD)."""
import random
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score

from src.graph.reflection_hypotheses import EDGE_DIM
from src.models.pagnn_stage2_v2 import PAGNNStage2V2

# reflection: "3rd" = cached mirror-image edges, "all" = 2nd + 3rd order hypotheses, "none" = removed
VARIANTS = {
    "original":      dict(self_loops=False, log_amp=False, reflection="3rd", shuffle=False),
    "fix":           dict(self_loops=True, log_amp=False, reflection="3rd", shuffle=False),
    "fix_train":     dict(self_loops=True, log_amp=True, reflection="3rd", shuffle=True),
    "no_reflection": dict(self_loops=True, log_amp=True, reflection="none", shuffle=True),
    "physics":       dict(self_loops=True, log_amp=True, reflection="all", shuffle=True),
    # Ding et al. 2026, Eq. (4)-(8): edges to all three ghost positions, one consistency value per edge, exact occlusion score,
    # checkpoint by validation mAP. "paper": message ghost candidate -> source object, as Eq. (7)/(8) are written.
    # "paper_rev": the same edges in the direction source object -> ghost candidate.
    "paper":         dict(self_loops=True, log_amp=True, reflection="paper", shuffle=True, occlusion="paper", select="mAP"),
    "paper_rev":     dict(self_loops=True, log_amp=True, reflection="paper_rev", shuffle=True, occlusion="paper", select="mAP"),
}


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def make_model(cfg, input_channels=8):
    full = cfg["reflection"] == "all"
    return PAGNNStage2V2(input_channels, 64, EDGE_DIM if full else 1, null_option=full, self_loops=cfg["self_loops"],
                         always_output=cfg["shuffle"] and cfg["reflection"] != "none")


def features(record, cfg):
    x = record["X"].float().clone()
    if cfg["log_amp"]:                       # raw amplitude spans 1e5..1e8; z-scoring it leaves almost no contrast
        x[:, 3] = torch.log1p(x[:, 3].clamp_min(0))
    if cfg.get("occlusion") == "paper":
        if "occlusion_paper" not in record:
            raise SystemExit("Exact occlusion score missing: run  python -m scripts.add_paper_occlusion")
        x[:, 7] = record["occlusion_paper"].float()
    return x


def paper_edges(record):
    """One edge per (source object, ghost candidate) with e = exp(-distance to the nearest of the three ghost positions)."""
    e, a = record["hyp_edges"], record["hyp_attr"]
    if not e.shape[1]:
        return e, torch.zeros((0, 1))
    pairs, index = torch.unique(e, dim=1, return_inverse=True)
    return pairs, torch.zeros(pairs.shape[1]).scatter_reduce(0, index, a[:, 0].float(), reduce="amax", include_self=False).reshape(-1, 1)


def collate(records, cfg, mean, std):
    """Disjoint union of several frame graphs; no edge ever connects two frames."""
    X, Y, R, S, E, A, offset = [], [], [], [], [], [], 0
    for r in records:
        X.append((features(r, cfg) - mean) / std); Y.append(r["Y"]); R.append(r["ranges"]); S.append(r["spatial"] + offset)
        if cfg["reflection"] == "3rd":
            E.append(r["reflection"] + offset); A.append(r["consistency"].reshape(-1, 1).float())
        elif cfg["reflection"] == "all":
            E.append(r["hyp_edges"] + offset); A.append(r["hyp_attr"].float())
        elif cfg["reflection"] in ("paper", "paper_rev"):
            e, a = paper_edges(r); E.append((e.flip(0) if cfg["reflection"] == "paper" else e) + offset); A.append(a)
        offset += len(r["X"])
    E = torch.cat(E, 1) if E else torch.zeros((2, 0), dtype=torch.long)
    A = torch.cat(A) if A else torch.zeros((0, 1))
    return [t.to(device()) for t in (torch.cat(X), torch.cat(Y), torch.cat(S, 1), E, A)] + [torch.cat(R)]


def usable(records):
    return [r for r in records if len(r["X"]) and bool((r["Y"] >= 0).any())]


def focal(logits, y, alpha=0.75, gamma=2.0):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    pt = torch.exp(-bce)
    return ((alpha * y + (1 - alpha) * (1 - y)) * (1 - pt) ** gamma * bce).mean()


def eval_batch(cfg):
    """Models trained frame by frame must also be evaluated frame by frame (see always_output in pagnn_stage2_v2.py)."""
    return 256 if cfg["shuffle"] else 1


@torch.no_grad()
def predict(model, records, cfg, mean, std, batch=None):
    batch = batch or eval_batch(cfg)
    model.eval(); ys, ps, rs = [], [], []
    for k in range(0, len(records), batch):
        x, y, s, e, a, r = collate(records[k:k + batch], cfg, mean, std)
        m = (y >= 0).cpu()
        ps.append(torch.sigmoid(model(x, s, e, a)["ghost_logits"]).cpu()[m]); ys.append(y.cpu()[m]); rs.append(r[m])
    return torch.cat(ys).numpy(), torch.cat(ps).numpy().astype(float), torch.cat(rs).numpy()


def train(train_records, val_records, cfg, seed, epochs=20, lr=1e-3, log=print):
    seed_all(seed)
    train_records, val_records = usable(train_records), usable(val_records)
    values = torch.cat([features(r, cfg)[r["Y"] >= 0] for r in train_records])
    mean, std = values.mean(0), values.std(0).clamp_min(1e-6)
    model = make_model(cfg, values.shape[1]).to(device())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    batch, best, order, start = (16 if cfg["shuffle"] else 1), None, list(range(len(train_records))), time.time()
    for epoch in range(1, epochs + 1):
        model.train(); total = 0.0
        if cfg["shuffle"]:
            random.shuffle(order)
        for k in range(0, len(order), batch):
            x, y, s, e, a, _ = collate([train_records[i] for i in order[k:k + batch]], cfg, mean, std)
            m = y >= 0
            loss = focal(model(x, s, e, a)["ghost_logits"][m], y[m].float())
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); total += float(loss) * batch
        y, p, _ = predict(model, val_records, cfg, mean, std)
        ap = float(average_precision_score(y, p))
        if cfg.get("select") == "mAP":
            ap = 0.5 * (ap + float(average_precision_score(1 - y, 1 - p)))
        log(f"  epoch {epoch:2d}/{epochs} loss {total / len(order):.4f} val {cfg.get("select", "ghost AP")} {ap:.4f} ({time.time() - start:.0f}s)", flush=True)
        if best is None or ap > best["val_ap"]:
            best = {"val_ap": ap, "epoch": epoch, "cfg": cfg, "seed": seed, "mean": mean, "std": std,
                    "input_channels": int(values.shape[1]), "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return best


def load(ckpt):
    model = make_model(ckpt["cfg"], ckpt["input_channels"]); model.load_state_dict(ckpt["model"])
    return model.to(device()).eval()


def pick_threshold(y, p):
    pr, rc, t = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    return float(t[int(np.argmax(f1))])


def scores(y, p, threshold):
    pred = p >= threshold
    out = {"objects": int(len(y)), "ghosts": int(y.sum()), "ghost_precision": float(precision_score(y, pred, zero_division=0)),
           "ghost_recall": float(recall_score(y, pred, zero_division=0)), "ghost_f1": float(f1_score(y, pred, zero_division=0)),
           "object_f1": float(f1_score(1 - y, ~pred, zero_division=0))}
    out["macro_f1"] = 0.5 * (out["ghost_f1"] + out["object_f1"])
    if 0 < y.sum() < len(y):
        out["ghost_ap"] = float(average_precision_score(y, p)); out["object_ap"] = float(average_precision_score(1 - y, 1 - p))
        out["mAP"] = 0.5 * (out["ghost_ap"] + out["object_ap"])
    return out


def by_range(y, p, ranges, threshold):
    bins = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 1e9)]
    return {f"{lo}-{hi if hi < 1e8 else 'inf'}": scores(y[m], p[m], threshold)
            for lo, hi in bins if (m := (ranges >= lo) & (ranges < hi)).any()}


def by_type(y, p, codes, threshold):
    return {str(int(c)): {"ghosts": int(m.sum()), "recall": float((p[m] >= threshold).mean())}
            for c in np.unique(codes[y == 1]) if (m := (y == 1) & (codes == c)).any()}
