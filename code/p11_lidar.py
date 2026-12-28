"""
Phase 11 W1b - LiDAR perception (LIDAR), S-train from scratch on KITTI Object (training split, first --frames frames, frame id % 5 == 0 = test).
Light re-implementations of the core operator of each paper (small width, no tuning), not the official code.
  dgcnn pointcnn pointmlp pointnext : 512-point object crops (points inside the 3D box; Car / Pedestrian / Cyclist / background box of the same
      sizes without a labelled object), unit sphere, random yaw + jitter. value = class-balanced accuracy, chance 0.25; pass >= 0.35
  squeezeseg : 64x512 front-view range image (x y z intensity range), labels from the 3D boxes, Fire modules + recurrent bilateral CRF.
      value = mean IoU of car / pedestrian / cyclist; pass >= 'every valid pixel is car' reference + 0.05
Loss rule: last-10% <= 0.8 x first-10%.
"""
import argparse
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P

K = Path(os.environ.get("P11_KITTI", P.DATA / "Physical_AI" / "KITTI_Object" / "training"))
CLS = {"Car": 0, "Pedestrian": 1, "Cyclist": 2}


def frame(i):
    p = np.fromfile(K / "velodyne" / f"{i}.bin", np.float32).reshape(-1, 4); c = {}
    for l in open(K / "calib" / f"{i}.txt"):
        if ":" in l:
            k, v = l.split(":", 1); c[k] = np.array(v.split(), float)
    R = np.eye(4); R[:3, :3] = c["R0_rect"].reshape(3, 3); T = np.eye(4); T[:3] = c["Tr_velo_to_cam"].reshape(3, 4); M = R @ T; b = []
    for l in open(K / "label_2" / f"{i}.txt"):
        q = l.split()
        if q[0] in CLS:
            b.append((CLS[q[0]], *map(float, q[8:15])))
    return p, p[:, :3] @ M[:3, :3].T + M[:3, 3], b


def inside(c, b):
    _, h, w, l, x, y, z, ry = b; dx, dz = c[:, 0] - x, c[:, 2] - z; s, k = np.sin(ry), np.cos(ry); u, v = k * dx - s * dz, s * dx + k * dz
    return (abs(u) < l / 2) & (abs(v) < w / 2) & (c[:, 1] < y + .05) & (c[:, 1] > y - h)


def prep(n):
    f = P.P2_ROOT / "datasets" / f"p11_kitti_lidar_{n}.npz"
    if f.exists():
        return np.load(f)
    ids = sorted(p.stem for p in (K / "velodyne").glob("*.bin"))[:n]
    if len(ids) < 10:
        raise FileNotFoundError(f"missing: {K / 'velodyne'}")
    rng = np.random.RandomState(777); X, Y, Te, I, L, Ti = [], [], [], [], [], []
    for i in ids:
        p, c, bs = frame(i); te = int(i) % 5 == 0; lab = np.zeros(len(p), np.uint8); allb = np.zeros(len(p), bool)
        for b in bs:
            m = inside(c, b); lab[m] = b[0] + 1; allb |= m
            if m.sum() >= 30:
                X.append(c[m][rng.choice(m.sum(), 512, m.sum() < 512)]); Y.append(b[0]); Te.append(te)
        for _ in range(8):                      # background: a box of a random class size placed on a random LiDAR point
            q = c[rng.randint(len(c))]; h, w, l = [(1.5, 1.6, 3.9), (1.75, .7, .8), (1.75, .6, 1.8)][rng.randint(3)]
            if not 3 < q[2] < 45:
                continue
            m = inside(c, (0, h, w, l, q[0], q[1] + rng.uniform(0, h), q[2], rng.uniform(-3, 3)))
            if m.sum() >= 30 and not (m & allb).any():
                X.append(c[m][rng.choice(m.sum(), 512, m.sum() < 512)]); Y.append(3); Te.append(te); break
        r = np.linalg.norm(p[:, :3], axis=1) + 1e-6; az = np.degrees(np.arctan2(p[:, 1], p[:, 0])); el = np.degrees(np.arcsin(p[:, 2] / r)); k = abs(az) < 45; u = ((45 - az[k]) / 90 * 512).astype(int).clip(0, 511); v = ((3 - el[k]) / 28 * 64).astype(int).clip(0, 63)
        o = np.argsort(-r[k]); im = np.zeros((5, 64, 512), np.float16); la = np.full((64, 512), 255, np.uint8); a = np.c_[p[k], r[k]][o]; im[:, v[o], u[o]] = (a / [20, 20, 3, 1, 20]).T; la[v[o], u[o]] = lab[k][o]; I.append(im); L.append(la); Ti.append(te)
    np.savez(f, X=np.stack(X).astype(np.float32), Y=np.array(Y), Te=np.array(Te), I=np.stack(I), L=np.stack(L), Ti=np.array(Ti)); return np.load(f)


def mlp(*c, act=True):
    m = []
    for i in range(len(c) - 1):
        m += [nn.Conv1d(c[i], c[i + 1], 1, bias=False), nn.BatchNorm1d(c[i + 1]), nn.ReLU()]
    return nn.Sequential(*(m if act else m[:-1]))


def mlp2(*c):
    m = []
    for i in range(len(c) - 1):
        m += [nn.Conv2d(c[i], c[i + 1], 1, bias=False), nn.BatchNorm2d(c[i + 1]), nn.LeakyReLU(.2)]
    return nn.Sequential(*m)


def gather(x, i):                               # x B,N,C ; i B,...
    B = len(x); return x[torch.arange(B, device=x.device).view(B, *[1] * (i.dim() - 1)), i]


def fps(x, n):
    B, N, _ = x.shape; d = x.new_full((B, N), 1e9); f = torch.zeros(B, dtype=torch.long, device=x.device); o = []
    for _ in range(n):
        o.append(f); d = torch.minimum(d, ((x - gather(x, f[:, None])) ** 2).sum(2)); f = d.argmax(1)
    return torch.stack(o, 1)


def knn(q, x, k):
    return torch.cdist(q, x).topk(k, largest=False)[1]


class Head(nn.Module):
    def __init__(s, c):
        super().__init__(); s.f = nn.Sequential(nn.Linear(c, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(.4), nn.Linear(256, 4))

    def forward(s, x):
        return s.f(x)


class DGCNN(nn.Module):                         # EdgeConv with the graph recomputed in feature space
    def __init__(s, k=20):
        super().__init__(); s.k = k; s.e = nn.ModuleList([mlp2(6, 64), mlp2(128, 64), mlp2(128, 128), mlp2(256, 256)]); s.o = mlp(512, 512); s.h = Head(1024)

    def forward(s, x):
        o = []
        for e in s.e:
            n = gather(x, knn(x, x, s.k)); c = x[:, :, None].expand_as(n); x = e(torch.cat([n - c, c], 3).permute(0, 3, 1, 2)).amax(3).transpose(1, 2); o.append(x)
        y = s.o(torch.cat(o, 2).transpose(1, 2)); return s.h(torch.cat([y.amax(2), y.mean(2)], 1))


class XConv(nn.Module):                         # PointCNN: learned K x K transform of the lifted neighbourhood, then a convolution over K
    def __init__(s, i, o, k, n):
        super().__init__(); d = o // 4; s.k, s.n = k, n; s.l = mlp2(3, d, d); s.x = nn.Sequential(nn.Linear(3 * k, k * k), nn.ELU(), nn.Linear(k * k, k * k)); s.c = nn.Sequential(nn.Conv1d((i + d) * k, o, 1, groups=1, bias=False), nn.BatchNorm1d(o), nn.ELU())

    def forward(s, p, f):
        q = p if s.n >= p.shape[1] else gather(p, fps(p, s.n)); i = knn(q, p, s.k); r = gather(p, i) - q[:, :, None]; u = s.l(r.permute(0, 3, 1, 2)).permute(0, 2, 3, 1); u = u if f is None else torch.cat([u, gather(f, i)], 3); X = s.x(r.flatten(2)).view(*i.shape, s.k); return q, s.c((X @ u).flatten(2).transpose(1, 2)).transpose(1, 2)


class PointCNN(nn.Module):
    def __init__(s):
        super().__init__(); s.a = nn.ModuleList([XConv(0, 64, 8, 512), XConv(64, 128, 12, 192), XConv(128, 256, 16, 64), XConv(256, 512, 16, 32)]); s.h = Head(512)

    def forward(s, p):
        f = None
        for a in s.a:
            p, f = a(p, f)
        return s.h(f.mean(1))


class Res(nn.Module):
    def __init__(s, c, e=1):
        super().__init__(); s.f = mlp(c, c * e, c, act=False)

    def forward(s, x):
        return F.relu(x + s.f(x))


class PointMLP(nn.Module):                      # geometric affine normalisation + residual MLPs before and after neighbourhood pooling
    def __init__(s, c=48):
        super().__init__(); s.e = mlp(3, c); s.a = nn.ParameterList(); s.b = nn.ParameterList(); s.t, s.pre, s.pos = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(3):
            s.a.append(nn.Parameter(torch.ones(c))); s.b.append(nn.Parameter(torch.zeros(c))); s.t.append(mlp(2 * c, 2 * c)); c *= 2; s.pre.append(Res(c)); s.pos.append(nn.Sequential(Res(c), Res(c)))
        s.h = Head(c)

    def forward(s, p):
        f = s.e(p.transpose(1, 2)).transpose(1, 2)
        for l in range(3):
            i = fps(p, p.shape[1] // 2); q, c = gather(p, i), gather(f, i); g = gather(f, knn(q, p, 16)) - c[:, :, None]; g = s.a[l] * g / (g.flatten(1).std(1)[:, None, None, None] + 1e-5) + s.b[l]
            B, n, k, _ = g.shape; g = torch.cat([g, c[:, :, None].expand_as(g)], 3).view(B * n, k, -1).transpose(1, 2); f = s.pos[l](s.pre[l](s.t[l](g)).amax(2).view(B, n, -1).transpose(1, 2)).transpose(1, 2); p = q
        return s.h(f.amax(1))


class PointNeXt(nn.Module):                     # set abstraction with radius-normalised offsets + inverted residual MLP blocks (InvResMLP)
    def __init__(s, c=32):
        super().__init__(); s.e = mlp(3, c); s.r = [.15, .3, .6]; s.s, s.l, s.i = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(3):
            s.s.append(mlp2(c + 3, 2 * c)); c *= 2; s.l.append(mlp2(c + 3, c)); s.i.append(Res(c, 4))
        s.g = mlp(c + 3, 512); s.h = Head(512)

    def grp(s, q, p, f, r, k):
        i = knn(q, p, k); o = (gather(p, i) - q[:, :, None]); far = o.norm(dim=3) > r; i = torch.where(far, i[:, :, :1], i); o = (gather(p, i) - q[:, :, None]) / r; return torch.cat([o, gather(f, i)], 3).permute(0, 3, 1, 2)

    def forward(s, p):
        f = s.e(p.transpose(1, 2)).transpose(1, 2)
        for l, r in enumerate(s.r):
            q = gather(p, fps(p, p.shape[1] // 2)); f = s.s[l](s.grp(q, p, f, r, 24)).amax(3).transpose(1, 2); p = q; y = s.l[l](s.grp(p, p, f, r, 16)).amax(3); f = s.i[l](f.transpose(1, 2) + y).transpose(1, 2)
        return s.h(s.g(torch.cat([p, f], 2).transpose(1, 2)).amax(2))


class Fire(nn.Module):
    def __init__(s, i, q, e, up=False):
        super().__init__(); s.q = nn.Sequential(nn.Conv2d(i, q, 1), nn.BatchNorm2d(q), nn.ReLU()); s.u = nn.Sequential(nn.ConvTranspose2d(q, q, (1, 4), (1, 2), (0, 1)), nn.ReLU()) if up else nn.Identity(); s.a, s.b = nn.Conv2d(q, e, 1), nn.Conv2d(q, e, 3, 1, 1); s.n = nn.BatchNorm2d(2 * e)

    def forward(s, x):
        x = s.u(s.q(x)); return F.relu(s.n(torch.cat([s.a(x), s.b(x)], 1)))


class SqueezeSeg(nn.Module):
    def __init__(s):
        super().__init__(); pl = lambda: nn.MaxPool2d(3, (1, 2), 1); s.c1 = nn.Sequential(nn.Conv2d(5, 64, 3, (1, 2), 1), nn.BatchNorm2d(64), nn.ReLU()); s.sk = nn.Conv2d(5, 64, 1); s.f2 = nn.Sequential(pl(), Fire(64, 16, 64), Fire(128, 16, 64)); s.f4 = nn.Sequential(pl(), Fire(128, 32, 128), Fire(256, 32, 128)); s.f6 = nn.Sequential(pl(), Fire(256, 48, 192), Fire(384, 64, 256))
        s.d1, s.d2, s.d3, s.d4 = Fire(512, 64, 128, True), Fire(256, 32, 64, True), Fire(128, 16, 32, True), Fire(64, 16, 32, True); s.o = nn.Conv2d(64, 4, 3, 1, 1); s.cp = nn.Conv2d(4, 4, 1, bias=False); nn.init.constant_(s.cp.weight, .1)

    def forward(s, x):
        a = s.c1(x); b = s.f2(a); c = s.f4(b); d = s.f6(c); y = s.d1(d) + c; y = s.d2(y) + b; y = s.d3(y) + a; u = q = s.o(F.dropout2d(s.d4(y) + s.sk(x), .3, s.training))
        B, _, H, W = x.shape; nb = lambda z: F.unfold(z, (3, 5), padding=(1, 2)).view(B, z.shape[1], 15, H, W); w = torch.exp(-((nb(x[:, :3]) - x[:, :3, None]) ** 2).sum(1, keepdim=True) / .02) * (nb(x[:, 4:5]) > 0)
        for _ in range(3):                      # recurrent CRF: bilateral message passing in 3D space
            q = u + s.cp((nb(q.softmax(1)) * w).sum(2))
        return q


M = {"dgcnn": DGCNN, "pointcnn": PointCNN, "pointmlp": PointMLP, "pointnext": PointNeXt, "squeezeseg": SqueezeSeg}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=list(M)); ap.add_argument("--name", required=True); ap.add_argument("--frames", type=int, default=3000); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--minutes", type=float, default=25); ap.add_argument("--bs", type=int, default=32); a = ap.parse_args(); seg = a.model == "squeezeseg"

    def body(job):
        torch.manual_seed(P.SEED); rng = np.random.RandomState(P.SEED); dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); z = prep(a.frames); X, Y, te = (z["I"], z["L"], z["Ti"]) if seg else (z["X"], z["Y"], z["Te"]); tr, ts = np.where(~te)[0], np.where(te)[0]; m = M[a.model]().to(dev); a.bs = min(a.bs, 16) if seg else a.bs
        opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.01); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps); by = [tr[Y[tr] == c] for c in range(4)] if not seg else None; cw = torch.tensor([.2, 1., 3., 3.], device=dev); t0 = time.time(); st = 0
        job.extra(params=sum(p.numel() for p in m.parameters()), n_train=len(tr), n_test=len(ts), frames=a.frames, data="KITTI Object", light_reimplementation=True, seed=P.SEED, class_counts=None if seg else np.bincount(Y, minlength=4).tolist())

        def norm(x):
            x = x - x.mean(1, keepdim=True); return x / x.norm(dim=2).amax(1)[:, None, None].clamp(min=1e-6)
        while st < a.steps and time.time() - t0 < a.minutes * 60:
            i = rng.choice(tr, a.bs) if seg else np.concatenate([rng.choice(b, a.bs // 4) for b in by if len(b)]); x = torch.from_numpy(X[i]).to(dev).float(); y = torch.from_numpy(Y[i].astype(np.int64)).to(dev)
            if seg:
                if rng.rand() < .5:
                    x, y = x.flip(3), y.flip(2); x[:, 1] *= -1
                l = F.cross_entropy(m(x), y, weight=cw, ignore_index=255)
            else:
                th = torch.rand(len(x), device=dev) * 6.2832; c, s = th.cos()[:, None], th.sin()[:, None]; x = norm(x); x = torch.stack([c * x[..., 0] + s * x[..., 2], x[..., 1], -s * x[..., 0] + c * x[..., 2]], 2) * (torch.rand(len(x), 1, 1, device=dev) * .4 + .8) + torch.randn_like(x) * .01; l = F.cross_entropy(m(x), y, label_smoothing=.1)
            opt.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5.); opt.step(); sch.step(); job.log_step(st, 0, l.item()); st += 1
            if st % 500 == 0:
                print(st, round(l.item(), 4), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        m.eval(); C = np.zeros((4, 4))
        with torch.no_grad():
            for i in np.array_split(ts, max(1, len(ts) // 32)):
                x = torch.from_numpy(X[i]).to(dev).float(); p = m(x if seg else norm(x)).argmax(1).cpu().numpy(); y = Y[i]; k = y != 255; C += np.bincount(y[k].astype(int) * 4 + p[k], minlength=16).reshape(4, 4)
        torch.save(m.state_dict(), job.dir / "model.pth"); job.extra(confusion=C.astype(int).tolist(), train_min=round((time.time() - t0) / 60, 1))
        if seg:
            iou = [C[c, c] / max(1, C[c].sum() + C[:, c].sum() - C[c, c]) for c in (1, 2, 3)]; ref = C[1].sum() / C.sum() / 3; job.res["criteria"]["metric_min"] = round(float(ref) + .05, 4); job.res["baseline"] = float(ref); job.extra(iou_car=iou[0], iou_ped=iou[1], iou_cyc=iou[2]); v = np.mean(iou)
        else:
            ok = C.sum(1) > 0; v = (np.diag(C)[ok] / C.sum(1)[ok]).mean()
        job.finish(float(v))
    P.run_guarded(lambda: P.Job(a.name, "LIDAR", "S-train", "mIoU_3cls" if seg else "balanced_acc_4cls", baseline=.25, criteria={"loss_drop": .8, "metric_min": .35}), body)
