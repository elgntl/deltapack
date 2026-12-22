"""Image-generation test: SD1.5 UNet base pack + fine-tune delta packs (CPU).

For each fine-tune and each variant (plain 4-bit of the fine-tune, base pack + delta
by method, base alone) measures against the real fine-tune:
  * eps error: UNet noise prediction on fixed latents/prompts/timesteps,
    reported as ||eps_v - eps_ft|| / ||eps_ft||, and as "gap left":
    ||eps_v - eps_ft|| / ||eps_base16 - eps_ft|| (1.0 = no better than the base).
  * images: same seed and sampler; PSNR to the fine-tune's image, plus a contact sheet.
Text encoder and VAE are SD1.5's for every variant: only the UNet is under test.

usage: python scripts/eval_image.py OUT_DIR
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modeldelta import methods as M, pack as P, st  # noqa: E402

ROOT = "models"
SD = f"{ROOT}/stable-diffusion-v1-5__stable-diffusion-v1-5"
BASE_UNET = f"{SD}/unet/diffusion_pytorch_model.fp16.safetensors"
FTS = {
    "dreamshaper8": f"{ROOT}/Lykon__dreamshaper-8/unet/diffusion_pytorch_model.fp16.safetensors",
    "realvis51": f"{ROOT}/SG161222__Realistic_Vision_V5.1_noVAE/unet/diffusion_pytorch_model.safetensors",
}
METHODS = ["auto", "grid4", "sign1"]
PROMPTS = [
    "a portrait photo of an old fisherman, detailed face, soft light",
    "a cozy wooden cabin in a snowy forest at dusk, warm windows",
    "a red sports car on a coastal road, cinematic",
    "a bowl of ramen on a wooden table, top view, food photography",
]
NEG = "blurry, low quality"
STEPS, SIZE, CFG, SEED = 20, 512, 7.0, 1234
TIMESTEPS = [101, 301, 501, 701, 901]
torch.set_grad_enabled(False)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def state_from_file(path):
    m = st.open_model(path)
    return {n: torch.from_numpy(np.ascontiguousarray(st.to_f32(m[n].get(n)))) for n in m}


def state_from_pack(path):
    p = P.Pack(path)
    return {n: torch.from_numpy(np.ascontiguousarray(p.tensor_f32(n))) for n in p.tensors}


def state_from_delta(base, delta):
    """apply + verify into a temporary pack (disk is tight), load, delete."""
    a = delta[:-4] + ".tmp.mbp"
    t = time.time()
    P.apply_delta(base, delta, a)
    P.Pack(a).verify()
    log(f"  apply+verify {os.path.basename(delta)} {time.time() - t:.0f}s")
    try:
        return state_from_pack(a)
    finally:
        os.remove(a)


def build_packs(out):
    """base pack, plain 4-bit of each fine-tune, and one delta per method."""
    packs = {"base_q4": f"{out}/sd15.mbp"}
    if not os.path.exists(packs["base_q4"]):
        t = time.time()
        P.pack_base(BASE_UNET, packs["base_q4"], source="sd15-unet")
        log(f"pack-base {time.time() - t:.0f}s")
    sizes = {"base_q4": os.path.getsize(packs["base_q4"])}
    for ft, path in FTS.items():
        q4 = f"{out}/{ft}_q4.mbp"
        if not os.path.exists(q4):
            P.pack_base(path, q4, source=ft)
        packs[f"{ft}/q4"] = q4
        sizes[f"{ft}/q4"] = os.path.getsize(q4)
        for m in METHODS:
            d = f"{out}/{ft}_{m}.mdp"
            if not os.path.exists(d):
                t = time.time()
                meta = P.pack_delta(packs["base_q4"], path, d, target_id=ft, method=m,
                                    base_weights=BASE_UNET)
                log(f"{ft} {m}: {os.path.getsize(d) / 1e6:.1f} MB kinds={meta['kinds']} "
                    f"pack {time.time() - t:.0f}s")
            packs[f"{ft}/{m}"] = d
            sizes[f"{ft}/{m}"] = os.path.getsize(d)
    return packs, sizes


def main(out):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    packs, sizes = build_packs(out)
    pipe = StableDiffusionPipeline.from_pretrained(SD, variant="fp16", torch_dtype=torch.float32,
                                                   safety_checker=None, feature_extractor=None,
                                                   requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    unet = pipe.unet

    # fixed eps-probe inputs
    g = torch.Generator().manual_seed(0)
    emb = pipe.encode_prompt(PROMPTS, "cpu", 1, False)[0]
    lat = torch.randn(len(PROMPTS), 4, SIZE // 8, SIZE // 8, generator=g)

    def eps():
        outs = []
        for t in TIMESTEPS:
            outs.append(unet(lat, torch.full((len(PROMPTS),), t), emb).sample)
        return torch.stack(outs)

    def images():
        ims = []
        for p in PROMPTS:
            ims.append(np.asarray(pipe(p, negative_prompt=NEG, num_inference_steps=STEPS,
                                       guidance_scale=CFG, height=SIZE, width=SIZE,
                                       generator=torch.Generator().manual_seed(SEED)).images[0]))
        return np.stack(ims)

    cache = f"{out}/cache"
    os.makedirs(cache, exist_ok=True)

    def run(tag, state_fn):
        f = f"{cache}/{tag.replace('/', '__')}.npz"
        if os.path.exists(f):
            z = np.load(f)
            return torch.from_numpy(z["eps"]), z["img"]
        t = time.time()
        unet.load_state_dict(state_fn(), strict=True)
        e = eps()
        im = images()
        np.savez(f, eps=e.numpy(), img=im)
        log(f"{tag}: {time.time() - t:.0f}s")
        return e, im

    base16 = run("base16", lambda: state_from_file(BASE_UNET))
    baseq4 = run("base_q4", lambda: state_from_pack(packs["base_q4"]))
    results = {"sizes_bytes": sizes, "settings": {"steps": STEPS, "size": SIZE, "cfg": CFG,
                                                  "seed": SEED, "timesteps": TIMESTEPS,
                                                  "prompts": PROMPTS}, "pairs": {}}
    sheet_rows = []
    for ft, path in FTS.items():
        ref = run(f"{ft}/ref", lambda: state_from_file(path))
        variants = {"base fp16": base16, "base 4-bit": baseq4}
        variants[f"plain 4-bit ({sizes[f'{ft}/q4'] / 1e6:.0f} MB)"] = run(
            f"{ft}/q4", lambda: state_from_pack(packs[f"{ft}/q4"]))
        for m in METHODS:
            variants[f"delta {m} ({sizes[f'{ft}/{m}'] / 1e6:.0f} MB)"] = run(
                f"{ft}/{m}", lambda: state_from_delta(packs["base_q4"], packs[f"{ft}/{m}"]))
        e_ref, im_ref = ref
        gap = float((base16[0] - e_ref).norm())
        rows = {}
        for name, (e, im) in variants.items():
            err = float((e - e_ref).norm())
            mse = np.mean((im.astype(np.float64) - im_ref.astype(np.float64)) ** 2, axis=(1, 2, 3))
            psnr = 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-12))
            rows[name] = {"eps_rel_err": err / float(e_ref.norm()), "eps_gap_left": err / gap,
                          "psnr_db_mean": float(np.mean(psnr)),
                          "psnr_db": [float(x) for x in psnr]}
            log(f"{ft:12s} {name:28s} eps_rel {rows[name]['eps_rel_err']:.4f} "
                f"gap_left {rows[name]['eps_gap_left']:.3f} psnr {rows[name]['psnr_db_mean']:.1f}")
        results["pairs"][ft] = rows
        sheet_rows.append((ft, ["fine-tune (ref)"] + list(variants),
                           [im_ref] + [v[1] for v in variants.values()]))
    with open(f"{out}/image_eval.json", "w") as f:
        json.dump(results, f, indent=1)
    contact_sheet(sheet_rows, out)


def contact_sheet(sheet_rows, out, thumb=192):
    from PIL import Image, ImageDraw
    for ft, names, ims in sheet_rows:
        n_p, cols = ims[0].shape[0], len(names)
        W, H = cols * thumb, n_p * thumb + 28
        sheet = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(sheet)
        for c, (name, im) in enumerate(zip(names, ims)):
            d.text((c * thumb + 4, 8), name[:30], fill="black")
            for r in range(n_p):
                sheet.paste(Image.fromarray(im[r]).resize((thumb, thumb)), (c * thumb, 28 + r * thumb))
        sheet.save(f"{out}/sheet_{ft}.jpg", quality=88)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models/sd")
