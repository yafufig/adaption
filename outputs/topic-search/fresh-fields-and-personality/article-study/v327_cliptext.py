"""Exploratory (open IPIP-4): the person's history written as text, encoded by the CLIP ViT-L/14 TEXT tower (the image-aligned
space), read by the same kernel ridge as v3.27 (penalty by cohort CV), against P4-CV, P1, the sentence encoder (v3.27 'text')
and the best picture cell (MAE IGTD grid). CLIP's text tower accepts 77 tokens, so the history is written compactly
('item: rating' with item texts truncated) and checked for truncation."""
import json
import numpy as np
import v327_pictures as v
r = v.r


def main():
    import torch, transformers as tf
    train, test, st, H = v.data(); A = np.concatenate([train, test]); n = len(train)
    tok = tf.CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14"); m = tf.CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-large-patch14", use_safetensors=True).eval()
    short = [" ".join(str(s).replace("I ", "").split()[:3]) for s in st]; F = []; trunc = 0
    for h, c in enumerate(H):
        out = []
        for i in range(0, len(A), 128):
            txt = ["; ".join(f"{short[j]} {int(a[j])}" for j in c) for a in A[i:i + 128]]; b = tok(txt, padding=True, truncation=True, max_length=77, return_tensors="pt")
            trunc += int((tok(txt, padding=True, return_tensors="pt")["input_ids"].shape[1] > 77))
            with torch.no_grad(): out.append(m(**b).text_embeds.numpy())
        F.append(np.concatenate(out))
    y = test[:, r.T]; Y = train[:, r.T]; fold = np.random.default_rng(0).permutation(n) % 5; pm = lambda P: np.mean([np.square(p - y).mean(1) for p in P], 0)
    cv = pm([r.tuned(train[:, c], Y, test[:, c], fold) for c in H]); p1 = pm([Y.mean(0)] * 2)
    P = [v.cvfit(v.kern(F[h], n), Y, n, fold)[1] for h in range(2)]; e = pm(P); B = len(y); dr = np.random.default_rng(42).integers(B, size=(10000, B))
    s = lambda d: {"mean": float(d.mean()), "ci95": np.quantile(d[dr].mean(1), [.025, .975]).tolist()}
    o = {"status": "exploratory, open IPIP-4", "truncated_batches": trunc, "mse": {"P1": float(p1.mean()), "P4CV": float(cv.mean()), "CLIPtext": float(e.mean())},
         "CLIPtext_minus_P4CV": s(e - cv), "CLIPtext_minus_P1": s(e - p1)}
    pic = json.loads((r.HERE / "v327-pictures.json").read_text())["cells"]; o["reference"] = {"mpnet_text_minus_P4CV": pic["text|text|mean"]["minus_P4CV"], "best_picture_minus_P4CV": pic["mae-h|igtd|grid"]["minus_P4CV"]}
    (r.HERE / "v327-cliptext.json").write_text(json.dumps(o, indent=1) + "\n"); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
