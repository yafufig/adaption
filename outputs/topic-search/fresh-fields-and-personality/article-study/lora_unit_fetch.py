"""Re-download the T5 adapter checkpoints from Adaption (best iteration artefacts) for the weight analysis (2026-12-13).
status: check every run in t5-runs.json / t5x-runs*.json for download_available (prints no keys).
fetch NAME [NAME ...]: stream the archive to work/t5/weights/<name>.archive, extract adapter_model.safetensors next to it, and compare
its SHA-256 with work/t5/adapters/ADAPTER_WEIGHTS_SHA256.txt when listed. Run through tools/adaption_env.py --slot N --."""
import hashlib, json, sys, tarfile, zipfile
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parents[3]; OUT = ROOT / "work/t5/weights"
def runs():
    r = {}
    for f in ("t5-runs.json", "t5x-runs.json", "t5x-runs-s2.json", "t5x-runs-s3.json"):
        for k, v in json.load(open(HERE / f)).items():
            if v.get("run_id"): r[k.replace("t5-", "")] = v["run_id"]
    return r
def known():
    d = {}
    for line in (ROOT / "work/t5/adapters/ADAPTER_WEIGHTS_SHA256.txt").read_text().splitlines():
        h, p = line.split(None, 1); d[p.strip().split("adapters/")[1].split("/")[0]] = h
    return d
def main():
    from adaption import Adaption
    c = Adaption(); R = runs()
    if sys.argv[1] == "status":
        for k, rid in R.items():
            try: run = c.autoscientist.get(rid); print(k, run.status, "download_available", getattr(run, "download_available", None))
            except Exception as e: print(k, "ERROR", type(e).__name__, str(e)[:120])
        return
    OUT.mkdir(parents=True, exist_ok=True); K = known()
    for k in sys.argv[2:]:
        a = OUT / f"{k}.archive"
        if not a.exists():
            with c.autoscientist.with_streaming_response.download(R[k]) as resp: resp.stream_to_file(str(a))
        d = OUT / k; d.mkdir(exist_ok=True)
        if tarfile.is_tarfile(a):
            with tarfile.open(a) as t:
                m = [x for x in t.getmembers() if x.name.endswith("adapter_model.safetensors") or x.name.endswith("adapter_config.json")]
                for x in m: x.name = Path(x.name).name; t.extract(x, d)
        elif zipfile.is_zipfile(a):
            with zipfile.ZipFile(a) as z:
                for n in z.namelist():
                    if n.endswith(("adapter_model.safetensors", "adapter_config.json")): (d / Path(n).name).write_bytes(z.read(n))
        else:
            (d / "adapter_model.safetensors").write_bytes(a.read_bytes())
        st = d / "adapter_model.safetensors"; h = hashlib.sha256(st.read_bytes()).hexdigest() if st.exists() else None
        print(k, "size", st.stat().st_size if st.exists() else None, "sha_match", (K.get(k) == h) if k in K else "not listed", flush=True)
main()
