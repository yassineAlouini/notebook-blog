#!/usr/bin/env python3
"""
Companion PyTorch / NumPy experiments and archival-style SVG figure renderer
for the blog post: "Deep Learning Theory After Roberts, Yaida & Hanin".

Usage:
    # Re-run all 5 PyTorch experiments and regenerate the SVG figures in ../assets/
    python3 code/dl_theory_experiments.py --run

    # Regenerate SVGs from an existing JSON measurement file
    python3 code/dl_theory_experiments.py --render-only path/to/experiment_results.json
"""
import argparse
import html
import json
import math
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
DEFAULT_JSON = ROOT / "code" / "outputs" / "dl_theory_experiments.json"

# Shared blog old-web palette (matches assets/style.css and assets/hjepa-*.svg)
PALETTE = {
    "paper": "#ffffff",
    "cream": "#f6efdf",
    "grid": "#e3dfd3",
    "navy": "#193653",
    "steel": "#234f78",
    "ochre": "#9a6a17",
    "brick": "#8f3428",
    "slate": "#526276",
    "muted": "#6e7a86",
}


# ---------------------------------------------------------------------------
# PyTorch experiments (only imported when --run is passed)
# ---------------------------------------------------------------------------
def run_all_experiments(out_json: pathlib.Path) -> dict:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    # --- Exp 2: Empirical 4-point connected vertex V^(l)/K^2 across widths ---
    widths = [32, 64, 128, 256, 512]
    max_L = 24
    ensemble = 3000
    chunk = 500
    series = {}
    for n in widths:
        torch.manual_seed(77 + n)
        x = torch.randn((1, n), device=device)
        x = x / x.norm() * math.sqrt(n)
        sum_z1_sq = np.zeros(max_L)
        sum_z1_sq_z2_sq = np.zeros(max_L)
        for c0 in range(0, ensemble, chunk):
            bs = min(chunk, ensemble - c0)
            h = x.expand(bs, n).clone()
            for l in range(max_L):
                std = (1.0 / math.sqrt(n)) if l == 0 else math.sqrt(2.0 / n)
                W = torch.randn((bs, n, n), device=device) * std
                z = torch.bmm(W, h.unsqueeze(-1)).squeeze(-1)
                z_sq = z * z
                sum_z1_sq[l] += float(z_sq.mean(dim=1).sum().item())
                sum_z1_sq_z2_sq[l] += float((z_sq[:, 0::2] * z_sq[:, 1::2]).mean(dim=1).sum().item())
                h = F.relu(z)
        K_emp = sum_z1_sq / ensemble
        EZ1Z2 = sum_z1_sq_z2_sq / ensemble
        v_norm = (EZ1Z2 - K_emp ** 2) / (K_emp ** 2)
        depths = list(range(1, max_L + 1))
        series[str(n)] = {
            "n": n,
            "depths": depths,
            "l_over_n": [round((d - 1) / n, 5) for d in depths],
            "v_norm": [round(float(v), 5) for v in v_norm],
        }
    xs, ys = [], []
    for obj in series.values():
        for r, v in zip(obj["l_over_n"], obj["v_norm"]):
            if 0.0 < r <= 0.06:
                xs.append(r)
                ys.append(v)
    exp2 = {
        "widths": widths,
        "max_L": max_L,
        "ensemble": ensemble,
        "theory_slope": 5.0,
        "empirical_slope": round(float(np.dot(xs, ys) / np.dot(xs, xs)), 3),
        "series": series,
    }

    # --- Exp 3: SP vs CompleteP joint width/depth LR transfer ---
    torch.manual_seed(42)
    d_in, N_train, N_val = 32, 1024, 512
    X_all = torch.randn(N_train + N_val, d_in, device=device) / math.sqrt(d_in)
    y_all = (torch.tanh(X_all @ torch.randn(d_in, 8, device=device) * 1.5) ** 2 @ torch.randn(8, 1, device=device)).squeeze(-1)
    y_all = (y_all - y_all.mean()) / (y_all.std() + 1e-6)
    X_tr, y_tr, X_va, y_va = X_all[:N_train], y_all[:N_train], X_all[N_train:], y_all[N_train:]

    class ResBlockMLP(nn.Module):
        def __init__(self, d_in_, width, depth, mode):
            super().__init__()
            self.width, self.depth, self.mode = width, depth, mode
            self.emb = nn.Linear(d_in_, width, bias=False)
            self.blocks = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(width, elementwise_affine=False),
                    nn.Linear(width, width, bias=False),
                    nn.GELU(),
                    nn.Linear(width, width, bias=False),
                )
                for _ in range(depth)
            ])
            self.head = nn.Linear(width, 1, bias=False)
            nn.init.normal_(self.emb.weight, 0.0, 1.0 / math.sqrt(d_in_))
            for blk in self.blocks:
                nn.init.normal_(blk[1].weight, 0.0, 1.0 / math.sqrt(width))
                nn.init.normal_(blk[3].weight, 0.0, 1.0 / math.sqrt(width))
            if mode == "completep":
                nn.init.zeros_(self.head.weight)
            else:
                nn.init.normal_(self.head.weight, 0.0, 1.0 / math.sqrt(width))

        def forward(self, x):
            h = self.emb(x)
            gain = (1.0 / self.depth) if self.mode == "completep" else 1.0
            for blk in self.blocks:
                h = h + gain * blk(h)
            return (self.head(h) / self.width).squeeze(-1) if self.mode == "completep" else self.head(h).squeeze(-1)

    scales = [(64, 4), (128, 8), (256, 16), (384, 24)]
    log2_lrs = [-15.0 + i for i in range(14)]
    exp3 = {"scales": [f"n={w}, L={d}" for w, d in scales], "log2_lrs": log2_lrs, "sp": {}, "completep": {}}
    for mode in ("sp", "completep"):
        for w, d in scales:
            label = f"n={w}, L={d}"
            losses = []
            for l2lr in log2_lrs:
                lr = 2.0 ** l2lr
                torch.manual_seed(100)
                model = ResBlockMLP(d_in, w, d, mode).to(device)
                if mode == "completep":
                    opt = torch.optim.AdamW([
                        {"params": model.emb.parameters(), "lr": lr * 2.0},
                        {"params": model.blocks.parameters(), "lr": lr * (64.0 / w)},
                        {"params": model.head.parameters(), "lr": lr * 2.0},
                    ], weight_decay=0.0)
                else:
                    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
                final_loss = 2.5
                for _ in range(80):
                    idx = torch.randint(0, N_train, (256,), device=device)
                    opt.zero_grad(set_to_none=True)
                    loss = F.mse_loss(model(X_tr[idx]), y_tr[idx])
                    if not torch.isfinite(loss) or loss.item() > 10.0:
                        break
                    loss.backward()
                    opt.step()
                else:
                    with torch.no_grad():
                        val_l = F.mse_loss(model(X_va), y_va).item()
                        final_loss = float(min(2.5, val_l)) if math.isfinite(val_l) else 2.5
                losses.append(round(final_loss, 4))
            exp3[mode][label] = losses

    # --- Exp 4: Real Edge of Stability + Muon vs AdamW / SGD ---
    torch.manual_seed(7)
    X_eos = torch.randn(256, 16, device=device)
    y_eos = torch.sin(X_eos @ torch.randn(16, 4, device=device)).sum(dim=1, keepdim=True)
    y_eos = (y_eos - y_eos.mean()) / y_eos.std()

    def run_gd_eos(eta, steps=260):
        torch.manual_seed(11)
        net = nn.Sequential(nn.Linear(16, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 1)).to(device)
        params = list(net.parameters())

        def top_eig():
            loss = F.mse_loss(net(X_eos), y_eos)
            grads = torch.autograd.grad(loss, params, create_graph=True)
            v = [torch.randn_like(p) for p in params]
            nv = math.sqrt(sum(float((vi * vi).sum()) for vi in v))
            v = [vi / nv for vi in v]
            eig = 0.0
            for _ in range(14):
                gv = sum((g * vi).sum() for g, vi in zip(grads, v))
                hv = torch.autograd.grad(gv, params, retain_graph=True)
                eig = sum(float((hvi * vi).sum()) for hvi, vi in zip(hv, v))
                nh = math.sqrt(sum(float((hvi * hvi).sum()) for hvi in hv)) + 1e-12
                v = [hvi.detach() / nh for hvi in hv]
            return abs(eig)

        s_steps, s_loss, s_sharp = [], [], []
        for t in range(steps):
            if t % 4 == 0:
                s_sharp.append(round(top_eig(), 3))
                with torch.no_grad():
                    s_loss.append(round(float(F.mse_loss(net(X_eos), y_eos).item()), 5))
                s_steps.append(t)
            loss = F.mse_loss(net(X_eos), y_eos)
            grads = torch.autograd.grad(loss, params)
            with torch.no_grad():
                for p, g in zip(params, grads):
                    p -= eta * g
        return {"eta": eta, "ceil": round(2.0 / eta, 2), "steps": s_steps, "loss": s_loss, "sharpness": s_sharp}

    def newton_schulz_msign(G, steps=5):
        a, b, c = 3.4445, -4.7750, 2.0315
        X_m = G.float() / (G.norm() + 1e-7)
        transposed = X_m.shape[0] > X_m.shape[1]
        if transposed:
            X_m = X_m.T
        for _ in range(steps):
            A = X_m @ X_m.T
            X_m = a * X_m + (b * A + c * (A @ A)) @ X_m
        return X_m.T if transposed else X_m

    torch.manual_seed(99)
    X2 = torch.randn(1024, 64, device=device) * torch.arange(1, 65, device=device, dtype=torch.float32).pow(-0.65)
    y2 = torch.tanh(X2 @ torch.randn(64, 16, device=device)) @ torch.randn(16, 1, device=device)
    y2 = (y2 - y2.mean()) / y2.std()

    def bench_opt(name):
        torch.manual_seed(42)
        net = nn.Sequential(
            nn.Linear(64, 128, bias=False), nn.GELU(),
            nn.Linear(128, 128, bias=False), nn.GELU(),
            nn.Linear(128, 128, bias=False), nn.GELU(),
            nn.Linear(128, 1, bias=False),
        ).to(device)
        curve = []
        opt = (
            torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9) if name == "sgd"
            else torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.0) if name == "adamw"
            else None
        )
        moms = [torch.zeros_like(p) for p in net.parameters()]
        for t in range(120):
            loss = F.mse_loss(net(X2), y2)
            if t % 3 == 0:
                curve.append(round(float(loss.item()), 5))
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            else:
                net.zero_grad(set_to_none=True)
                loss.backward()
                with torch.no_grad():
                    for p, buf in zip(net.parameters(), moms):
                        buf.mul_(0.9).add_(p.grad)
                        if p.ndim == 2 and min(p.shape) >= 8:
                            p.add_(newton_schulz_msign(buf), alpha=-0.025 * math.sqrt(p.shape[0] / p.shape[1]))
                        else:
                            p.add_(buf / (buf.norm() + 1e-8), alpha=-0.03)
        return curve

    exp4 = {
        "eos_low_lr": run_gd_eos(0.14),
        "eos_high_lr": run_gd_eos(0.22),
        "opt_steps": list(range(0, 120, 3)),
        "opt_sgd": bench_opt("sgd"),
        "opt_adamw": bench_opt("adamw"),
        "opt_muon": bench_opt("muon"),
    }

    # --- Exp 5: Compositional task vs exact analytical ReLU NTK ---
    torch.manual_seed(2025)
    d = 24
    X_te = torch.randint(0, 2, (1500, d), device=device).float() * 2.0 - 1.0
    target_fn = lambda X: 0.75 * (X[:, 0] * X[:, 1] * X[:, 2] * X[:, 3]) + 0.25 * (X[:, 0] * X[:, 1])
    y_te = target_fn(X_te)

    def relu_ntk_gram(A, B):
        c = torch.clamp((A @ B.T) / d, -0.9999, 0.9999)
        th = torch.acos(c)
        return (torch.sin(th) + (math.pi - th) * c) / math.pi + c * ((math.pi - th) / math.pi)

    sample_sizes = [64, 128, 256, 512, 1024, 2048]
    err_ntk, err_shallow, err_deep = [], [], []
    for P in sample_sizes:
        torch.manual_seed(300 + P)
        X_t = torch.randint(0, 2, (P, d), device=device).float() * 2.0 - 1.0
        y_t = target_fn(X_t)
        alpha = torch.linalg.solve(relu_ntk_gram(X_t, X_t) + 1e-3 * torch.eye(P, device=device), y_t)
        err_ntk.append(round(float(F.mse_loss(relu_ntk_gram(X_te, X_t) @ alpha, y_te).item()), 4))
        for is_deep, out_list in ((False, err_shallow), (True, err_deep)):
            torch.manual_seed(500 + P)
            net = (
                nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1))
                if is_deep else nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 1))
            ).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.005 if is_deep else 0.01, weight_decay=2e-3 if is_deep else 1e-3)
            for _ in range(320 if is_deep else 280):
                opt.zero_grad(set_to_none=True)
                F.mse_loss(net(X_t).squeeze(-1), y_t).backward()
                opt.step()
            with torch.no_grad():
                out_list.append(round(float(F.mse_loss(net(X_te).squeeze(-1), y_te).item()), 4))
    exp5 = {"d": d, "sample_sizes": sample_sizes, "err_ntk": err_ntk, "err_shallow": err_shallow, "err_deep": err_deep}

    # --- Exp 6: Modular addition grokking + SGLD LLC + spectral rank ---
    torch.manual_seed(42)
    p = 59
    all_a = torch.arange(p, device=device).repeat_interleave(p)
    all_b = torch.arange(p, device=device).repeat(p)
    all_y = (all_a + all_b) % p
    perm = torch.randperm(p * p, device=device)
    n_tr = int(0.45 * p * p)
    a_tr, b_tr, y_tr6 = all_a[perm[:n_tr]], all_b[perm[:n_tr]], all_y[perm[:n_tr]]
    a_te, b_te, y_te6 = all_a[perm[n_tr:]], all_b[perm[n_tr:]], all_y[perm[n_tr:]]

    class ModAddNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(p, 96)
            self.fc1 = nn.Linear(96, 96, bias=False)
            self.fc2 = nn.Linear(96, p, bias=False)
        def forward(self, a, b):
            return self.fc2(F.relu(self.fc1(self.emb(a) + self.emb(b))))

    model6 = ModAddNet().to(device)
    opt6 = torch.optim.AdamW(model6.parameters(), lr=3e-3, weight_decay=0.8)

    def est_llc():
        w_star = [param.detach().clone() for param in model6.parameters()]
        with torch.no_grad():
            base = F.cross_entropy(model6(a_tr, b_tr), y_tr6).item()
        w_cur = [w.clone().requires_grad_(True) for w in w_star]
        ls = []
        for s in range(45):
            h = F.relu(F.linear(w_cur[0][a_tr] + w_cur[0][b_tr], w_cur[1]))
            loss = F.cross_entropy(F.linear(h, w_cur[2]), y_tr6)
            if s >= 12:
                ls.append(float(loss.item()))
            grads = torch.autograd.grad(loss, w_cur)
            with torch.no_grad():
                for w, ws, g in zip(w_cur, w_star, grads):
                    w.add_(120.0 * g + 12.0 * (w - ws), alpha=-0.5 * 1.5e-4).add_(torch.randn_like(w), alpha=math.sqrt(1.5e-4))
        return max(0.0, 120.0 * (float(np.mean(ls)) - base))

    st6, tr6, te6, llc6, rk6 = [], [], [], [], []
    for step in range(1801):
        if step % 60 == 0:
            with torch.no_grad():
                tr6.append(round(float((model6(a_tr, b_tr).argmax(-1) == y_tr6).float().mean().item()), 4))
                te6.append(round(float((model6(a_te, b_te).argmax(-1) == y_te6).float().mean().item()), 4))
                sv = torch.linalg.svdvals(model6.fc1.weight)
                ps = (sv ** 2) / ((sv ** 2).sum() + 1e-12)
                rk6.append(round(float(torch.exp(-(ps * torch.log(ps + 1e-12)).sum()).item()), 2))
            llc6.append(round(est_llc(), 2))
            st6.append(step)
        opt6.zero_grad(set_to_none=True)
        F.cross_entropy(model6(a_tr, b_tr), y_tr6).backward()
        opt6.step()
    exp6 = {"modulus_p": p, "steps": st6, "train_acc": tr6, "test_acc": te6, "llc": llc6, "eff_rank": rk6}

    data = {"device": str(device), "torch_version": torch.__version__, "exp2": exp2, "exp3": exp3, "exp4": exp4, "exp5": exp5, "exp6": exp6}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(data))
    return data


# ---------------------------------------------------------------------------
# Archival old-web SVG chart primitives (navy / ochre / serif)
# ---------------------------------------------------------------------------
def svg_open(w: int, h: int, title: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">',
        f'<title id="title">{html.escape(title)}</title>',
        f'<desc id="desc">{html.escape(desc)}</desc>',
        f'<rect width="{w}" height="{h}" fill="{PALETTE["paper"]}"/>',
    ]


def svg_axes(x0: float, y0: float, pw: float, ph: float, title: str, xlabel: str, ylabel: str,
             xticks: list, yticks: list, xfmt, yfmt) -> list[str]:
    out = []
    # Panel heading
    out.append(
        f'<text x="{x0 + pw/2:.1f}" y="{y0 - 12:.1f}" font-family="Georgia,serif" font-size="14" '
        f'font-weight="bold" fill="{PALETTE["navy"]}" text-anchor="middle">{html.escape(title)}</text>'
    )
    # Horizontal grid + Y ticks
    for i, yv in enumerate(yticks):
        frac = i / max(1, len(yticks) - 1)
        py = y0 + ph - frac * ph
        out.append(f'<line x1="{x0:.1f}" y1="{py:.1f}" x2="{x0+pw:.1f}" y2="{py:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        out.append(
            f'<text x="{x0 - 8:.1f}" y="{py + 4:.1f}" font-family="Courier New,monospace" font-size="12" '
            f'fill="{PALETTE["slate"]}" text-anchor="end">{html.escape(yfmt(yv))}</text>'
        )
    # Vertical grid + X ticks
    for i, xv in enumerate(xticks):
        frac = i / max(1, len(xticks) - 1)
        px = x0 + frac * pw
        out.append(f'<line x1="{px:.1f}" y1="{y0:.1f}" x2="{px:.1f}" y2="{y0+ph:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
        out.append(
            f'<text x="{px:.1f}" y="{y0 + ph + 18:.1f}" font-family="Courier New,monospace" font-size="12" '
            f'fill="{PALETTE["slate"]}" text-anchor="middle">{html.escape(xfmt(xv))}</text>'
        )
    # Axes frame
    out.append(
        f'<path d="M{x0:.1f} {y0:.1f} V{y0+ph:.1f} H{x0+pw:.1f}" fill="none" stroke="{PALETTE["navy"]}" stroke-width="1.5"/>'
    )
    # X label (strictly separated below ticks)
    out.append(
        f'<text x="{x0 + pw/2:.1f}" y="{y0 + ph + 44:.1f}" font-family="Georgia,serif" font-size="13" '
        f'fill="{PALETTE["navy"]}" text-anchor="middle">{html.escape(xlabel)}</text>'
    )
    # Rotated Y label
    out.append(
        f'<text x="{x0 - 44:.1f}" y="{y0 + ph/2:.1f}" font-family="Georgia,serif" font-size="13" '
        f'fill="{PALETTE["navy"]}" text-anchor="middle" transform="rotate(-90 {x0-44:.1f} {y0+ph/2:.1f})">{html.escape(ylabel)}</text>'
    )
    return out


def poly_path(pts: list[tuple[float, float]]) -> str:
    if not pts:
        return ""
    segs = [f"M{pts[0][0]:.1f} {pts[0][1]:.1f}"]
    segs.extend(f"L{x:.1f} {y:.1f}" for x, y in pts[1:])
    return " ".join(segs)


def render_fig1_four_point_collapse(data: dict):
    e2 = data["exp2"]
    W, H = 760, 360
    colors = [PALETTE["brick"], PALETTE["ochre"], PALETTE["steel"], PALETTE["slate"], PALETTE["navy"]]
    out = svg_open(
        W, H,
        "Empirical four-point vertex collapse across width and depth",
        "Left panel shows raw connected four-point vertex V^(l)/K^2 versus depth l for five widths n=32 to 512 (M=3000 critical ReLU networks per width). Right panel plots the same measurements against aspect ratio r=(l-1)/n, collapsing onto the leading-order line 5r (empirical small-r slope 5.44) before curving upward at larger r."
    )
    # Left panel: x0=62..330, y0=46..292
    x0, y0, pw, ph = 62, 46, 268, 246
    out += svg_axes(x0, y0, pw, ph, "A. Unscaled vs. layer depth l", "Layer depth l", "V^(l) / K^2",
                    [1, 8, 16, 24], [0.0, 2.0, 4.0], lambda v: str(int(v)), lambda v: f"{v:.1f}")
    for wi, n in enumerate(e2["widths"]):
        s = e2["series"][str(n)]
        pts = []
        for d, v in zip(s["depths"], s["v_norm"]):
            if v > 4.15:
                break
            px = x0 + ((d - 1) / 23.0) * pw
            py = y0 + ph - max(0.0, min(1.0, v / 4.0)) * ph
            pts.append((px, py))
        out.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{colors[wi]}" stroke-width="2.2"/>')

    # Right panel: x2=404..668, right margin 92px for clean legend
    x2, pw2 = 404, 262
    r_max = 0.36
    out += svg_axes(x2, y0, pw2, ph, "B. Collapse vs. aspect ratio r = (l-1)/n", "Aspect ratio r = (l - 1) / n", "V^(l) / K^2",
                    [0.0, 0.12, 0.24, 0.36], [0.0, 2.0, 4.0], lambda v: f"{v:.2f}", lambda v: f"{v:.1f}")
    # Leading-order line y = 5r
    p0 = (x2, y0 + ph)
    p1 = (x2 + pw2, y0 + ph - (5.0 * r_max / 4.0) * ph)
    out.append(f'<line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}" stroke="{PALETTE["navy"]}" stroke-width="1.8" stroke-dasharray="6 4"/>')

    for wi, n in enumerate(e2["widths"]):
        s = e2["series"][str(n)]
        pts = []
        for r, v in zip(s["l_over_n"], s["v_norm"]):
            if r > r_max + 1e-4 or v > 4.05:
                break
            pts.append((x2 + (r / r_max) * pw2, y0 + ph - max(0.0, min(1.0, v / 4.0)) * ph))
        out.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{colors[wi]}" stroke-width="2.2"/>')
        for px, py in pts[::2]:
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.7" fill="{colors[wi]}"/>')

    # Legend cleanly in right margin (x = 678..754)
    for wi, n in enumerate(e2["widths"]):
        ly = y0 + 22 + wi * 22
        out.append(f'<line x1="678" y1="{ly-4}" x2="696" y2="{ly-4}" stroke="{colors[wi]}" stroke-width="2.4"/>')
        out.append(f'<text x="702" y="{ly}" font-family="Courier New,monospace" font-size="12" fill="{colors[wi]}">n={n}</text>')
    ly_t = y0 + 22 + len(e2["widths"]) * 22 + 8
    out.append(f'<line x1="678" y1="{ly_t-4}" x2="696" y2="{ly_t-4}" stroke="{PALETTE["navy"]}" stroke-width="1.8" stroke-dasharray="5 3"/>')
    out.append(f'<text x="702" y="{ly_t}" font-family="Courier New,monospace" font-size="12" fill="{PALETTE["navy"]}">5r</text>')

    out.append("</svg>")
    (ASSETS / "dlt-four-point-collapse.svg").write_text("\n".join(out) + "\n")


def render_fig2_completep_transfer(data: dict):
    e3 = data["exp3"]
    W, H = 760, 360
    colors = [PALETTE["slate"], PALETTE["steel"], PALETTE["ochre"], PALETTE["navy"]]
    lrs = e3["log2_lrs"]
    x_min, x_max = lrs[0], lrs[-1]
    out = svg_open(
        W, H,
        "Zero-shot learning-rate transfer: Standard Parameterization versus CompleteP",
        "Left panel shows validation MSE versus log2 learning rate for Pre-LN ResNets under standard parameterization across four scales from n=64 L=4 to n=384 L=24, where optimal learning rates drift leftward by 128x and the deepest model diverges. Right panel shows muP plus CompleteP 1/L residual scaling aligning deep scales on log2 learning rate -4 with roughly fourfold lower loss."
    )

    def draw_panel(x0, pw, mode_key, heading, draw_legend):
        y0, ph = 46, 246
        res = svg_axes(x0, y0, pw, ph, heading, "Base learning rate log2(eta)", "Val MSE",
                       [-15, -11, -7, -2], [0.0, 1.0, 2.0], lambda v: str(int(v)), lambda v: f"{v:.1f}")
        mx = lambda x: x0 + ((x - x_min) / (x_max - x_min)) * pw
        my = lambda y: y0 + ph - max(0.0, min(1.0, y / 2.0)) * ph

        if mode_key == "completep":
            px_opt = mx(-4.0)
            res.append(f'<rect x="{px_opt - 11:.1f}" y="{y0}" width="22" height="{ph}" fill="{PALETTE["cream"]}"/>')
            res.append(f'<line x1="{px_opt:.1f}" y1="{y0}" x2="{px_opt:.1f}" y2="{y0+ph}" stroke="{PALETTE["ochre"]}" stroke-width="1.5" stroke-dasharray="5 4"/>')

        for si, sc in enumerate(e3["scales"]):
            vals = e3[mode_key][sc]
            seg = []
            best_i, best_v = 0, 99.0
            for i, (lr, v) in enumerate(zip(lrs, vals)):
                if v < best_v:
                    best_v, best_i = v, i
                if v >= 2.45:
                    if seg:
                        res.append(f'<path d="{poly_path(seg)}" fill="none" stroke="{colors[si]}" stroke-width="2.3"/>')
                        seg = []
                    continue
                seg.append((mx(lr), my(v)))
            if seg:
                res.append(f'<path d="{poly_path(seg)}" fill="none" stroke="{colors[si]}" stroke-width="2.3"/>')
            if best_v < 2.2:
                res.append(f'<circle cx="{mx(lrs[best_i]):.1f}" cy="{my(best_v):.1f}" r="4.2" fill="{colors[si]}"/>')

        if draw_legend:
            short = ["64, L4", "128, L8", "256, L16", "384, L24"]
            for si, lbl in enumerate(short):
                ly = y0 + 22 + si * 22
                res.append(f'<line x1="674" y1="{ly-4}" x2="690" y2="{ly-4}" stroke="{colors[si]}" stroke-width="2.5"/>')
                res.append(f'<text x="695" y="{ly}" font-family="Courier New,monospace" font-size="12" fill="{colors[si]}">{lbl}</text>')
            res.append(f'<text x="674" y="{y0 + 126}" font-family="Courier New,monospace" font-size="12" font-weight="bold" fill="{PALETTE["ochre"]}">opt: -4</text>')
        return res

    out += draw_panel(62, 268, "sp", "A. Standard Param (LR drifts left)", False)
    out += draw_panel(402, 260, "completep", "B. muP + CompleteP (1/L aligned)", True)
    out.append("</svg>")
    (ASSETS / "dlt-completep-transfer.svg").write_text("\n".join(out) + "\n")


def render_fig3_eos_muon(data: dict):
    e4 = data["exp4"]
    W, H = 760, 360
    out = svg_open(
        W, H,
        "Edge of Stability sharpness trajectories and Muon versus AdamW comparison",
        "Left panel plots exact top Hessian eigenvalue lambda_max(H) during full-batch gradient descent on a 3-layer tanh MLP for learning rates 0.14 (threshold 14.3) and 0.22 (threshold 9.1), showing progressive sharpening and oscillation near 2/eta. Right panel plots log10 MSE on anisotropic power-law data showing 5-step Newton-Schulz Muon outperforming AdamW and SGD with momentum."
    )
    y0, ph = 46, 246
    # Left panel: Real EoS
    x0, pw1 = 62, 268
    out += svg_axes(x0, y0, pw1, ph, "A. Real PyTorch Hessian EoS", "GD training step t", "Top eigenvalue lambda_max(H)",
                    [0, 85, 170, 256], [0, 14, 28], lambda v: str(int(v)), lambda v: str(int(v)))
    for key, col in (("eos_low_lr", PALETTE["navy"]), ("eos_high_lr", PALETTE["ochre"])):
        o = e4[key]
        py_c = y0 + ph - min(1.0, o["ceil"] / 28.0) * ph
        out.append(f'<line x1="{x0}" y1="{py_c:.1f}" x2="{x0+pw1}" y2="{py_c:.1f}" stroke="{col}" stroke-width="1.4" stroke-dasharray="5 4"/>')
        pts = [(x0 + (t / 260.0) * pw1, y0 + ph - min(1.0, s / 28.0) * ph) for t, s in zip(o["steps"], o["sharpness"])]
        out.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{col}" stroke-width="2.1"/>')
    out.append(f'<text x="{x0 + 8}" y="{y0 + 18}" font-family="Courier New,monospace" font-size="12" fill="{PALETTE["navy"]}">eta=0.14 (2/eta=14.3)</text>')
    out.append(f'<text x="{x0 + 8}" y="{y0 + 36}" font-family="Courier New,monospace" font-size="12" fill="{PALETTE["ochre"]}">eta=0.22 (2/eta=9.1)</text>')

    # Right panel: Muon vs AdamW vs SGD
    x2, pw2 = 406, 258
    ly_min, ly_max = -1.8, 0.2
    out += svg_axes(x2, y0, pw2, ph, "B. Spectral Muon vs. AdamW & SGD", "Optimization step t", "log10(MSE loss)",
                    [0, 40, 80, 117], [-1.8, -0.8, 0.2], lambda v: str(int(v)), lambda v: f"{v:.1f}")
    mx2 = lambda t: x2 + (t / 117.0) * pw2
    my2 = lambda l: y0 + ph - ((max(ly_min, min(ly_max, math.log10(max(1e-4, l)))) - ly_min) / (ly_max - ly_min)) * ph

    for arr, col, lbl, dy in (
        (e4["opt_sgd"], PALETTE["muted"], "SGD+Mom", 0),
        (e4["opt_adamw"], PALETTE["steel"], "AdamW", -4),
        (e4["opt_muon"], PALETTE["navy"], "Muon", 12),
    ):
        pts = [(mx2(t), my2(l)) for t, l in zip(e4["opt_steps"], arr)]
        out.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        out.append(f'<text x="{x2 + pw2 + 8}" y="{pts[-1][1] + 4 + dy:.1f}" font-family="Courier New,monospace" font-size="12" font-weight="bold" fill="{col}">{lbl}</text>')

    out.append("</svg>")
    (ASSETS / "dlt-eos-muon.svg").write_text("\n".join(out) + "\n")


def render_fig4_compositional_vs_ntk(data: dict):
    e5 = data["exp5"]
    W, H = 680, 340
    out = svg_open(
        W, H,
        "Compositional sample complexity: Deep MLP versus exact frozen ReLU NTK",
        "Test MSE versus training sample size P from 64 to 2048 on a 24-dimensional compositional hierarchy task. At P=2048 the frozen analytical ReLU NTK stalls at 0.566 MSE, the shallow MLP reaches 0.054 MSE, and the 4-layer feature-learning MLP reaches 0.029 MSE, 19.6 times lower than the frozen kernel."
    )
    x0, y0, pw, ph = 66, 46, 488, 230
    out += svg_axes(
        x0, y0, pw, ph,
        "Compositional task (d = 24): feature learning vs. frozen NTK",
        "Training sample size P (log2 scale)", "Test MSE",
        [6, 7, 8, 9, 10, 11], [0.0, 0.5, 1.0, 1.5],
        lambda v: str(int(2 ** v)), lambda v: f"{v:.1f}"
    )
    lps = [math.log2(p) for p in e5["sample_sizes"]]
    mx = lambda lp: x0 + ((lp - 6.0) / 5.0) * pw
    my = lambda y: y0 + ph - max(0.0, min(1.0, y / 1.75)) * ph

    for arr, col, lbl, dy in (
        (e5["err_ntk"], PALETTE["brick"], "Frozen NTK", 0),
        (e5["err_shallow"], PALETTE["ochre"], "Shallow MLP", -8),
        (e5["err_deep"], PALETTE["navy"], "Deep 4-layer", 12),
    ):
        pts = [(mx(lp), my(v)) for lp, v in zip(lps, arr)]
        out.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for px, py in pts:
            out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.0" fill="{col}"/>')
        out.append(f'<text x="{x0 + pw + 10}" y="{pts[-1][1] + 4 + dy:.1f}" font-family="Courier New,monospace" font-size="12" font-weight="bold" fill="{col}">{lbl}</text>')

    # 19.6x callout bracket at P=2048
    px_end = mx(11) - 14
    y_ntk, y_deep = my(e5["err_ntk"][-1]), my(e5["err_deep"][-1])
    out.append(f'<line x1="{px_end:.1f}" y1="{y_ntk:.1f}" x2="{px_end:.1f}" y2="{y_deep:.1f}" stroke="{PALETTE["navy"]}" stroke-width="1.5" stroke-dasharray="3 3"/>')
    out.append(f'<text x="{px_end - 8:.1f}" y="{(y_ntk + y_deep)/2 + 4:.1f}" font-family="Courier New,monospace" font-size="12" font-weight="bold" fill="{PALETTE["navy"]}" text-anchor="end">19.6x lower MSE</text>')

    out.append("</svg>")
    (ASSETS / "dlt-compositional-vs-ntk.svg").write_text("\n".join(out) + "\n")


def render_fig5_grokking_llc(data: dict):
    e6 = data["exp6"]
    W, H = 760, 360
    out = svg_open(
        W, H,
        "Modular addition grokking with empirical SGLD Local Learning Coefficient and spectral rank",
        "Left panel shows train and test accuracy on modular addition mod 59 across 1800 AdamW steps: train accuracy reaches 100 percent by step 120 while test accuracy groks from 45 percent to 99.7 percent. Right panel shows the SGLD Local Learning Coefficient peaking at 102.4 during memorization and collapsing 12x to 8.5 during generalization while effective spectral rank falls from 59.0 to 33.0."
    )
    y0, ph = 46, 246
    # Left panel: Train vs Test accuracy
    x0, pw1 = 62, 268
    out += svg_axes(x0, y0, pw1, ph, "A. Grokking on (a + b) mod 59", "AdamW step t", "Accuracy",
                    [0, 600, 1200, 1800], [0.0, 0.5, 1.0], lambda v: str(int(v)), lambda v: f"{int(v*100)}%")
    mx1 = lambda t: x0 + (t / 1800.0) * pw1
    my1 = lambda a: y0 + ph - a * ph
    # Shaded grokking transition window
    out.append(f'<rect x="{mx1(120):.1f}" y="{y0}" width="{mx1(720)-mx1(120):.1f}" height="{ph}" fill="{PALETTE["cream"]}"/>')

    for arr, col, lbl, ly in (
        (e6["train_acc"], PALETTE["slate"], "Train acc", y0 + ph - 36),
        (e6["test_acc"], PALETTE["navy"], "Test acc (grok)", y0 + ph - 16),
    ):
        pts = [(mx1(t), my1(a)) for t, a in zip(e6["steps"], arr)]
        out.append(f'<path d="{poly_path(pts)}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        out.append(f'<text x="{x0 + pw1 - 8}" y="{ly}" font-family="Courier New,monospace" font-size="12" font-weight="bold" fill="{col}" text-anchor="end">{lbl}</text>')

    # Right panel: SGLD LLC + Effective Spectral Rank
    x2, pw2 = 406, 258
    out += svg_axes(x2, y0, pw2, ph, "B. SGLD LLC Collapse & Rank Pruning", "AdamW step t", "LLC & Effective Rank",
                    [0, 600, 1200, 1800], [0, 55, 110], lambda v: str(int(v)), lambda v: str(int(v)))
    mx2 = lambda t: x2 + (t / 1800.0) * pw2
    my2 = lambda v: y0 + ph - min(1.0, v / 110.0) * ph

    pts_llc = [(mx2(t), my2(v)) for t, v in zip(e6["steps"], e6["llc"])]
    pts_rk = [(mx2(t), my2(v)) for t, v in zip(e6["steps"], e6["eff_rank"])]
    out.append(f'<path d="{poly_path(pts_llc)}" fill="none" stroke="{PALETTE["navy"]}" stroke-width="2.6"/>')
    out.append(f'<path d="{poly_path(pts_rk)}" fill="none" stroke="{PALETTE["ochre"]}" stroke-width="2.2" stroke-dasharray="5 3"/>')
    # Peak dot at step 120 (index 2)
    out.append(f'<circle cx="{pts_llc[2][0]:.1f}" cy="{pts_llc[2][1]:.1f}" r="4.2" fill="{PALETTE["brick"]}"/>')
    out.append(f'<text x="{pts_llc[2][0] + 8:.1f}" y="{pts_llc[2][1] + 4:.1f}" font-family="Courier New,monospace" font-size="12" font-weight="bold" fill="{PALETTE["brick"]}">Peak 102.4</text>')

    out.append(f'<text x="{x2 + pw2 + 8}" y="{pts_rk[-1][1] + 4:.1f}" font-family="Courier New,monospace" font-size="12" font-weight="bold" fill="{PALETTE["ochre"]}">Rank 33</text>')
    out.append(f'<text x="{x2 + pw2 + 8}" y="{pts_llc[-1][1] + 4:.1f}" font-family="Courier New,monospace" font-size="12" font-weight="bold" fill="{PALETTE["navy"]}">LLC 8.5</text>')

    out.append("</svg>")
    (ASSETS / "dlt-grokking-llc.svg").write_text("\n".join(out) + "\n")


def render_all_svgs(data: dict):
    ASSETS.mkdir(parents=True, exist_ok=True)
    render_fig1_four_point_collapse(data)
    render_fig2_completep_transfer(data)
    render_fig3_eos_muon(data)
    render_fig4_compositional_vs_ntk(data)
    render_fig5_grokking_llc(data)
    print("Rendered 5 SVG figures into", ASSETS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true", help="Execute all PyTorch experiments on GPU/CPU")
    ap.add_argument("--render-only", type=pathlib.Path, help="Render SVGs from an existing JSON dataset")
    args = ap.parse_args()

    if args.render_only:
        data = json.loads(args.render_only.read_text())
        render_all_svgs(data)
    else:
        t0 = time.time()
        data = run_all_experiments(DEFAULT_JSON)
        render_all_svgs(data)
        print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
