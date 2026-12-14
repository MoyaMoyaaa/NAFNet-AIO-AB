"""Inference-only paired SIDD evaluation matching Version 14 tensor validation."""
import argparse
import copy
import csv
import hashlib
import inspect
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lmdb
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw
from basicsr.data.paired_image_dataset import PairedImageDataset
from basicsr.models.archs import define_network
from basicsr.utils import tensor2img
import basicsr.metrics.psnr_ssim as metrics

SMOKE = [f'ValidationBlocksSrgb_{i}' for i in (0, 1, 43, 150, 319, 639, 959, 1279)]
HISTORY = {'self': {'psnr': 39.771222, 'ssim': .958645},
           'official': {'psnr': 39.967217, 'ssim': .959863}}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT/'options/test/SIDD/NAFNet-width32-dual.yml')
    p.add_argument('--val-root', type=Path, default=ROOT/'datasets/SIDD/val')
    p.add_argument('--self-weight', type=Path, required=True)
    p.add_argument('--official-weight', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--smoke-only', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    torch.manual_seed(10)
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu --smoke-only or run on Kaggle GPU')
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = yaml.safe_load(a.config.read_text())
    assert cfg['network_g']['type'] == 'NAFNet' and cfg['network_g']['width'] == 32
    opt = copy.deepcopy(cfg['datasets']['val'])
    opt.update(phase='val', scale=1)
    indexes = []
    for kind, name in [('lq', 'input_crops.lmdb'), ('gt', 'gt_crops.lmdb')]:
        folder = a.val_root/name
        opt['dataroot_'+kind] = str(folder)
        keys = [s.split('.')[0] for s in (folder/'meta_info.txt').read_text().splitlines()]
        assert len(keys) == len(set(keys)) == 1280
        with lmdb.open(str(folder), readonly=True, lock=False) as env, env.begin() as txn:
            actual = {k.decode() for k in txn.cursor().iternext(values=False)}
        assert actual == set(keys)
        indexes.append(actual)
    assert indexes[0] == indexes[1]
    ds = PairedImageDataset(opt)
    lookup = {x['lq_path']: i for i, x in enumerate(ds.paths)}
    assert len(lookup) == len(ds) == 1280
    assert all(x['lq_path'] == x['gt_path'] for x in ds.paths)
    models, weights = {}, {}
    for label, path in [('self', a.self_weight), ('official', a.official_weight)]:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model = define_network(copy.deepcopy(cfg['network_g']))
        result = model.load_state_dict(checkpoint['params'], strict=True)
        models[label] = model.to(a.device).eval()
        weights[label] = dict(path=str(path.resolve()), sha256=digest(path),
                              dictionary_keys=list(checkpoint), param_key='params', strict=True,
                              missing_keys=result.missing_keys, unexpected_keys=result.unexpected_keys)
    # Only device transfers change on CPU; metric arithmetic is verbatim repository code.
    source = inspect.getsource(metrics)
    if a.device == 'cpu':
        assert source.count('.cuda()') == 3
        source = source.replace('.cuda()', '.cpu()')
    metric_ns = {}
    exec(compile(source, 'evaluation_metrics.py', 'exec'), metric_ns)
    (a.out/'evaluation_metrics.py').write_text(source)
    manifest = dict(status='running', device=a.device, torch=torch.__version__, python=platform.python_version(),
                    weights=weights, config=cfg, val_root=str(a.val_root.resolve()), smoke_keys=SMOKE,
                    metric_source_sha256=digest(Path(metrics.__file__)), cuda_available=torch.cuda.is_available(),
                    protocol='Version14: RGB float32 [0,1], tensor2img in-place clamp, no metric quantization, crop=0, SSIM3D',
                    total_pairs=1280)
    write_json(a.out/'manifest.json', manifest)
    checks = []

    @torch.inference_mode()
    def evaluate(key, images=False):
        sample = ds[lookup[key]]
        x, gt = sample['lq'].unsqueeze(0), sample['gt'].unsqueeze(0)
        assert x.shape == gt.shape == (1, 3, 256, 256)
        assert all(torch.isfinite(t).all() and 0 <= t.min() <= t.max() <= 1 for t in (x, gt))
        outputs = {'noisy': x}
        raw_ranges = {}
        for label, model in models.items():
            y = model(x.to(a.device)).detach().cpu()
            assert y.shape == gt.shape and torch.isfinite(y).all()
            raw_ranges[label] = [float(y.min()), float(y.max())]
            # Execute the actual validation side effect, before tensor metrics.
            tensor2img([y], rgb2bgr=True)
            assert 0 <= y.min() <= y.max() <= 1
            outputs[label] = y
        tensor2img([gt], rgb2bgr=True)
        row = {'key': key}
        for label, y in outputs.items():
            for name, spec in cfg['val']['metrics'].items():
                args = dict(spec)
                fn = args.pop('type')
                row[label+'_'+name] = float(metric_ns[fn](y, gt, **args))
        for name in ('psnr', 'ssim'):
            row['official_minus_self_'+name] = row['official_'+name] - row['self_'+name]
        assert all(np.isfinite(v) for k, v in row.items() if k != 'key')
        if key in SMOKE:
            checks.append(dict(key=key, lq_path=sample['lq_path'], gt_path=sample['gt_path'],
                               shape=list(x.shape), raw_output_ranges=raw_ranges,
                               lq_tensor_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                               gt_tensor_sha256=hashlib.sha256(gt.numpy().tobytes()).hexdigest()))
        return row, [x, outputs['self'], outputs['official'], gt] if images else None

    start = time.monotonic()
    rows = []
    for key in SMOKE:
        row, _ = evaluate(key)
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_csv(a.out/'smoke_per_patch.csv', rows)
    write_json(a.out/'smoke_pair_checks.json', checks)
    if a.smoke_only:
        write_json(a.out/'summary.json', dict(status='smoke_only', samples=8, full_evaluation_completed=False,
                   history_comparison=None, reason='No CUDA GPU; full run available through the same entry point',
                   means={k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != 'key'},
                   seconds=time.monotonic()-start))
        manifest['status'] = 'smoke_passed'
        write_json(a.out/'manifest.json', manifest)
        return
    # Reuse smoke results: each validation key occurs exactly once in the final CSV.
    with (a.out/'per_patch.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows); f.flush()
        for key in sorted(set(lookup)-set(SMOKE)):
            row, _ = evaluate(key)
            rows.append(row); w.writerow(row); f.flush()
            if len(rows) % 20 == 0:
                print(f'{len(rows)}/1280 elapsed={time.monotonic()-start:.1f}s', flush=True)
    assert len(rows) == len({r['key'] for r in rows}) == 1280
    rows.sort(key=lambda r: r['key'])
    write_csv(a.out/'per_patch.csv', rows)
    means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != 'key'}
    delta = np.array([r['official_minus_self_psnr'] for r in rows])
    deviations = {label: {k: means[label+'_'+k]-v for k, v in ref.items()} for label, ref in HISTORY.items()}
    tolerance = {'psnr': 1e-4, 'ssim': 1e-5}
    mismatch = any(abs(v) > tolerance[k] for vals in deviations.values() for k, v in vals.items())
    summary = dict(status='history_mismatch_requires_review' if mismatch else 'complete', samples=1280,
                   full_evaluation_completed=True, means=means, history=HISTORY, history_deviation=deviations,
                   numerical_tolerance=tolerance, psnr_difference_median=float(np.median(delta)),
                   psnr_difference_quantiles={str(q): float(np.quantile(delta, q)) for q in (0,.05,.25,.5,.75,.95,1)},
                   self_leading_ratio=float(np.mean(delta < 0)), ties=int(np.sum(delta == 0)),
                   version14_float32_sum_means={k: float(np.float32(sum(r[k] for r in rows)))/1280 for k in means},
                   seconds=time.monotonic()-start)
    write_json(a.out/'summary.json', summary)
    selected = [('official_leads', max(rows, key=lambda r: r['official_minus_self_psnr'])),
                ('median', min(rows, key=lambda r: abs(r['official_minus_self_psnr']-np.median(delta))))]
    if delta.min() < 0:
        selected.append(('self_leads', min(rows, key=lambda r: r['official_minus_self_psnr'])))
    selections = []
    for category, row in selected:
        _, tensors = evaluate(row['key'], images=True)
        canvas = Image.new('RGB', (1024, 300), 'white'); draw = ImageDraw.Draw(canvas)
        draw.text((8, 4), f"{row['key']} | official-self PSNR {row['official_minus_self_psnr']:+.6f} dB | crop x96 y96 64x64", fill='black')
        for j, (label, t) in enumerate(zip(['Noisy', 'Self', 'Official', 'GT'], tensors)):
            im = Image.fromarray((t[0].permute(1,2,0).numpy()*255).round().astype(np.uint8))
            canvas.paste(im.crop((96,96,160,160)).resize((256,256), Image.Resampling.NEAREST), (j*256,44))
            draw.text((j*256+8,25), label, fill='black')
        canvas.save(a.out/(category+'.png'))
        selections.append(dict(category=category, **row, crop_xyxy=[96,96,160,160]))
    write_json(a.out/'representatives.json', selections)
    manifest['status'] = summary['status']; write_json(a.out/'manifest.json', manifest)
    print(json.dumps(summary, indent=2), flush=True)
    if mismatch:
        raise RuntimeError('History deviation exceeds tolerance: inspect manifest/protocol and summary before accepting results')


if __name__ == '__main__':
    main()
