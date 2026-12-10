"""v3.29 part 3, text-size series on a subset (deviation: Qwen3.5-4B at 1,000 people did not finish under memory pressure).
All three Qwen3.5 sizes on the first 300 IPIP-4 test people: every layer, mean over tokens, same text as v329.textlayers.
CKA minus permutation mean with the history and C kernels, by layer; and the best-layer-pair alignment with two vision
readers (DINOv2-L and MAE-H on bars), minus the max-matched null, on the same 300 people."""
import json, sys
import numpy as np
import v329 as v
r = v.r; NS = 300


def extract4b():
    v.NA = NS; v.TEXTLM["qwen3.5-4b"] = "Qwen/Qwen3.5-4B"; v.textlayers("qwen3.5-4b")


def analyse():
    train, test, st, H = v.v.data(); T = test[:NS]; cos = lambda X: (lambda Z: Z @ Z.T)((X - X.mean(0)) / np.linalg.norm(X - X.mean(0), axis=1, keepdims=True).clip(1e-9))
    ans = [(cos(T[:, c]), cos(T[:, r.T])) for c in H]; o = {"n_people": NS, "text": {}, "vision_text": {}}
    L = {m: [np.load(v.W / f"T-{m}-h{h}.npy")[:NS] for h in range(2)] for m in ("qwen3.5-0.8b", "qwen3.5-2b", "qwen3.5-4b")}
    for m, F in L.items():
        hist = [float(np.mean([v.v.align(cos(F[h][:, l]), ans[h][0], reps=30)["cka_minus_null"] for h in range(2)])) for l in range(F[0].shape[1])]
        cc = [float(np.mean([v.v.align(cos(F[h][:, l]), ans[h][1], reps=30)["cka_minus_null"] for h in range(2)])) for l in range(F[0].shape[1])]
        o["text"][m] = {"layers": F[0].shape[1], "history_best": max(hist), "history_last": hist[-1], "C_best": max(cc), "C_last": cc[-1], "history": hist, "C": cc}
        print(m, round(max(hist), 3), round(hist[-1], 3), round(max(cc), 3), flush=True)
    def cka(A, B): c = lambda X: X - X.mean(0) - X.mean(1)[:, None] + X.mean(); A, B = c(A), c(B); return float((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B)))
    perms = [np.random.default_rng(1111 + i).permutation(NS) for i in range(5)]
    for vm in ("dinov2-l", "mae-h"):
        Vl = [np.load(v.W / f"L-{vm}-bars-h{h}.npy")[:NS] for h in range(2)]
        for m, F in L.items():
            res = []
            for h in range(2):
                ia = np.unique(np.linspace(1, Vl[h].shape[1] - 1, 6).round().astype(int)); ib = np.unique(np.linspace(1, F[h].shape[1] - 1, 6).round().astype(int))
                KA = [cos(Vl[h][:, i]) for i in ia]; KB = [cos(F[h][:, j]) for j in ib]
                M = np.array([[cka(a, b) for b in KB] for a in KA]); Z = np.array([[[cka(a, b[np.ix_(p, p)]) for b in KB] for a in KA] for p in perms])
                res.append(float(M.max() - Z.max((1, 2)).mean()))
            o["vision_text"][f"{vm}|bars~{m}"] = float(np.mean(res)); print(vm, m, round(np.mean(res), 3), flush=True)
    (r.HERE / "v329-textscale.json").write_text(json.dumps(o, indent=1) + "\n")


if __name__ == "__main__":
    {"extract4b": extract4b, "analyse": analyse}[sys.argv[1]]()
