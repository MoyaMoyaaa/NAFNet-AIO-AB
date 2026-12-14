"""NAFNet A/B course experiment: denoising, deraining and dehazing.

python aio_ab.py                         # reproduce tables without GPU/data
python aio_ab.py smoke --seed 20         # 60 updates per model
python aio_ab.py formal --seed 20        # 12,000 updates per model

Adapted from the Kaggle training cells. The CLI combines seeds 10/20/30
in one uninterrupted runner. The original seed 10 run resumed at 8k.
Requires upstream https://github.com/megvii-research/NAFNet (Chen et al.,
ECCV 2022, MIT) on PYTHONPATH, PyTorch CUDA, Pillow, NumPy, 7zz and the
original private V3 data mount. No weights or dataset files included.
"""
import argparse
import statistics
import time

# Original evaluation means, shape: seed, model, checkpoint, task, metric.
# Tasks: CBSD68 sigma 15/25/50, Rain100L, SOTS-Outdoor. Metrics: PSNR, SSIM.
SCORES = [[[[[32.56587485162512, 0.9522395265453002],
    [29.89656679606034, 0.9182280714021009],
    [26.195386082562223, 0.8311621669460746],
    [33.46025416645038, 0.9757621937990189],
    [23.179402022317156, 0.890335312128067]],
   [[32.99262951021104, 0.9552502500660279],
    [30.314591107512722, 0.9236504794920192],
    [26.819305868203237, 0.8485232503975139],
    [34.688639244597354, 0.9814743059873581],
    [24.632711027508353, 0.9228277322053909]],
   [[33.20492600161408, 0.9589210424353095],
    [30.486333268845048, 0.9293358396081364],
    [27.036788847148998, 0.8594407737255096],
    [35.00127018090122, 0.9810730719566345],
    [25.103604170403063, 0.8917813265323639]]],
  [[[32.535950463391686, 0.9518613219261169],
    [29.76146926376191, 0.9161722765249365],
    [26.031920564080554, 0.8261123694041196],
    [33.27703421293654, 0.9750572419166565],
    [23.29211654491911, 0.8767721477746964]],
   [[32.98820395706181, 0.9557984260951772],
    [30.352611463600063, 0.9248309845433516],
    [26.877468363527253, 0.8502475855981603],
    [33.550287833085655, 0.9777472525835037],
    [24.044142468694854, 0.8831675789356231]],
   [[33.13853970820622, 0.958805089487749],
    [30.52181897743297, 0.9294325726873734],
    [27.111000672225284, 0.861500183449072],
    [34.807837974018746, 0.9838538849353791],
    [25.131368431547976, 0.9200944608449936]]]],
 [[[[32.73464665803829, 0.9522367672008627],
    [29.981415819786122, 0.9202033921199686],
    [26.198553562641994, 0.8383367815438438],
    [32.6259990264717, 0.9742461901903152],
    [24.778477489554426, 0.9158054661750793]],
   [[33.03924173641678, 0.9571601222543156],
    [30.308379648630225, 0.9262358896872577],
    [26.741850208773503, 0.8529174433035009],
    [34.693605460269, 0.9822367614507675],
    [24.997918318096563, 0.9131026352643967]],
   [[33.168057926347686, 0.9575986607986338],
    [30.43594284049197, 0.9254041445605895],
    [26.911956820034725, 0.850631487720153],
    [35.265317662710366, 0.9835020208358765],
    [24.785330643515746, 0.920799853682518]]],
  [[[32.6820006113622, 0.9535075689063353],
    [29.871909808867358, 0.920279381906285],
    [26.07557701625396, 0.835850204615032],
    [32.810649216055886, 0.9748708313703537],
    [24.27205176715719, 0.9219314070940018]],
   [[32.93575815684652, 0.9572254734880784],
    [30.26094115718266, 0.9249091832076802],
    [26.69012532105086, 0.8490564297227299],
    [34.52993566541026, 0.9817290943861008],
    [22.98597214788966, 0.9009762798547745]],
   [[33.18928292082503, 0.957681762821534],
    [30.498974298669314, 0.9260986745357513],
    [27.05075952551818, 0.8564678737345863],
    [35.44622084773705, 0.9850935006141662],
    [24.05782995862396, 0.9228969874382019]]]],
 [[[[32.63725734433247, 0.9514446723110536],
    [29.821224999623585, 0.9149023355806575],
    [26.01197988648709, 0.8220218332374797],
    [32.6293561573048, 0.9720384258031846],
    [23.668108622211147, 0.9003438785076141]],
   [[32.76433616864632, 0.9554703034022275],
    [30.209129521295388, 0.9234222682083354],
    [26.686100338186762, 0.8461017056423075],
    [34.304254541568326, 0.9804716527462005],
    [24.91999207018204, 0.9267171310186386]],
   [[33.1886291130538, 0.9582072873325909],
    [30.49230153031662, 0.9281129214693519],
    [26.9549380589441, 0.8565798401832581],
    [35.32334301609433, 0.9839421147108078],
    [24.404465033924836, 0.9163905481100082]]],
  [[[32.62991030321711, 0.9514608137747821],
    [29.78378177868088, 0.9148800706162172],
    [25.85606330304633, 0.8240680668283912],
    [32.28061158271647, 0.9715288424491882],
    [23.896432228779897, 0.9056303446292877]],
   [[33.09358931901494, 0.9571418323937584],
    [30.412369811465023, 0.9259330893264097],
    [26.800156569100714, 0.8480279954040751],
    [34.097422612277775, 0.9790165793895721],
    [25.556332126357916, 0.9273924300670624]],
   [[33.20504329995802, 0.9583325570120531],
    [30.494233113043016, 0.9281508265172734],
    [26.883407038349073, 0.8534723336205763],
    [34.81246424587728, 0.9825865119695664],
    [25.618713188776102, 0.9248473477363587]]]]]

def report():
    mean = statistics.mean
    for k, step in enumerate((4000, 8000, 12000)):
        print("Step", step)
        pairs = []
        for seed, models in zip((10, 20, 30), SCORES):
            def average(model):
                data = model[k]
                noise = [mean(group) for group in zip(*data[:3])]
                tasks = [noise, *data[3:]]
                return tasks + [[mean(group) for group in zip(*tasks)]]
            a, b = map(average, models)
            diff = [[x-y for x,y in zip(u,v)] for u,v in zip(b,a)]
            pairs.append(diff)
            print(f"Seed {seed}, B-A: {diff[-1][0]:+.4f} dB / {diff[-1][1]:+.6f}")
        for name, values in zip(("Denoise","Derain","Dehaze","Overall"),zip(*pairs)):
            psnr, ssim = zip(*values)
            print(f"{name}: {mean(psnr):+.4f} dB / {mean(ssim):+.6f}, SD {statistics.stdev(psnr):.4f} dB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="report", choices=["report","smoke","formal"])
    parser.add_argument("--seed", type=int, choices=[10,20,30], default=20)
    args = parser.parse_args()
    if args.mode == "report":
        report()
        raise SystemExit(0)
    SEED = args.seed
else:
    SEED = 20

SESSION_START = time.time()
import csv,hashlib,io,json,shutil,subprocess,tarfile,urllib.request,zipfile
from pathlib import Path
from PIL import Image

BASE=Path('/tmp/aio-verified-data')
SUMS={'all-in-one-ab-initial.zip.bin': '6072f126b747824aabbff5c72310e776c4fff7a9424519713ed61dae7a391462', 'WED.rar.bin': '2bb83f313a7b3a82543bb3734a491fda3121afd5a4d5111a8a6b157b42983cf7', 'WED-train.csv': 'b0311417f44e2c58436796d0501bb46407d7e39cc14c21520dace9506498f95c', 'OTS-train.csv': '6a19076555c7b71a37127d295f2553d5fedcd89d9c72c408e5aba8291579ce8a', 'OTS-excluded-0462.csv': '17ffe7fcb3b3934dd630c76d6058af447926f15dd45ffe9947a14b7a770395d2', 'OTS.tar.gz.part-aa': '23417b1645988b95d7914396c9f7d99dd75e3a699d05f0eb6eea101c1986db61', 'OTS.tar.gz.part-ab': '13865ea0a351cc8bdb75dd5d50fa7a18904ffe68c299b393a7d6c42ebb8c4ab0', 'OTS.tar.gz.part-ac': 'b5955f79042c70e570c636bf3c52ae323060d20d62c2967c528f2d0b878a7c2f'}
ROOT='datasets/'
SPECS=[('bsd','BSD400/bsds500-train-test','train',400),('noise_test','CBSD68/ffdnet','test',68),
       ('rain','Rain100L/recderain','train',200),('rain_test','Rain100L/local-test','test',100),
       ('haze_test','RESIDE-beta/official','test',500)]

def csv_file(p):
    return list(csv.DictReader(p.open()))

def rgb_meta(p):
    with Image.open(p) as im:
        rgb=im.convert('RGB'); w,h=rgb.size
        return (w,h,hashlib.sha256(f'{w}x{h}:'.encode()+rgb.tobytes()).hexdigest())

def prepare(verify_pixels=True):
    paths=list(Path('/kaggle/input').rglob('OTS-train.csv'))
    assert len(paths)==1,paths
    mount=paths[0].parent
    print('Mounted:',mount,flush=True)
    for name,digest in SUMS.items():
        with (mount/name).open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==digest, name
    assert {name:digest for digest,name in map(str.split,(mount/'SHA256SUMS').read_text().splitlines())}==SUMS
    BASE.mkdir(exist_ok=False)
    assert shutil.disk_usage(BASE).free>18*2**30, 'Insufficient scratch space'
    splits={}
    with zipfile.ZipFile(mount/'all-in-one-ab-initial.zip.bin') as z:
        for key,sub,split,n in SPECS:
            path=f'{ROOT}{sub}/manifests/{split}.csv'
            rows=list(csv.DictReader(io.StringIO(z.read(path).decode())))
            assert len(rows)==n
            for x in rows:
                for side in ('path',) if 'path' in x else ('degraded','gt'):
                    rel=x[side]
                    assert rel.startswith(f'{ROOT}{sub}/raw/') and '..' not in Path(rel).parts
                    z.extract(rel,BASE)
                    x[side]=str(BASE/rel)
            splits[key]=rows
    wed=csv_file(mount/'WED-train.csv')
    ots=csv_file(mount/'OTS-train.csv')
    assert len(wed)==4735 and all(x['mode']=='RGB' for x in wed)
    assert len(ots)==69475 and not any(x['clear_id']=='0462' for x in ots)
    assert not {x['gt_rgb_sha256'] for x in ots}&{x['gt_rgb_sha256'] for x in splits['haze_test']}
    exe=shutil.which('7zz')
    if not exe: raise RuntimeError('Install 7zz first')
    prefix='datasets/WED/waterloo/raw/'
    members=[x['path'].removeprefix(prefix) for x in wed]
    assert all(x.startswith('exploration_database_and_code/pristine_images/') and '..' not in Path(x).parts for x in members)
    (BASE/'wed-members').write_text('\n'.join(members)+'\n')
    subprocess.run([str(exe),'x','-tRAR','-y',f'-o{BASE}',str(mount/'WED.rar.bin'),'@'+str(BASE/'wed-members')],check=True)
    for row,member in zip(wed,members,strict=True): row['path']=str(BASE/member)
    need={r[k] for r in ots for k in ('degraded_member','gt_member')}
    assert all(p.startswith('OTS/') and '..' not in Path(p).parts for p in need)
    parts=[str(mount/f'OTS.tar.gz.part-a{i}') for i in 'abc']
    with subprocess.Popen(['cat',*parts],stdout=subprocess.PIPE) as cat:
        with tarfile.open(fileobj=cat.stdout,mode='r|gz') as z:
            for member in z:
                if member.name in need:
                    assert member.isfile()
                    path=BASE/member.name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    with path.open('wb') as f: shutil.copyfileobj(z.extractfile(member),f)
                    need.remove(member.name)
        while cat.stdout.read(2**20): pass
        assert cat.wait()==0 and not need
    for row in ots: row['degraded']=str(BASE/row['degraded_member']);row['gt']=str(BASE/row['gt_member'])
    splits.update(wed=wed,haze=ots)
    checks={}
    cache={}
    for key,rows in splits.items():
        for row in rows if verify_pixels else ():
            fields=(('path','rgb_sha256'),) if 'path' in row else (('degraded','input_rgb_sha256'),('gt','gt_rgb_sha256'))
            for col,h in fields:
                p=row[col]
                if p not in cache: cache[p]=rgb_meta(p)
                assert cache[p]==(int(row['width']),int(row['height']),row[h]),p
        checks[key]=len(rows)
        print(key,len(rows),'verified',flush=True)
    return splits,dict(status='passed',mount=str(mount),counts=checks,sha256=SUMS,unique_decoded=len(cache))

import hashlib,json,math,os,random,shutil,time
from pathlib import Path
from PIL import Image
from collections import defaultdict
import numpy as np,torch
from torch.utils.data import DataLoader,Dataset
from basicsr.models.archs.NAFNet_arch import NAFNet
from basicsr.models.losses.losses import PSNRLoss
from basicsr.metrics.psnr_ssim import calculate_psnr,calculate_ssim

PATCH=256
SIGMAS=(15,25,50)
DEPTH={'A':([2,2,4,8],[2,2,2,2]),'B':([2,2,3,5],[5,3,2,2])}
TASKS=('noise','rain','haze')

def image(path):
    with Image.open(path) as source: return np.asarray(source.convert('RGB'))

def pad(img):
    h,w=img.shape[:2]
    return np.pad(img,((0,max(0,PATCH-h)),(0,max(0,PATCH-w)),(0,0)),mode='reflect')

def gaussian(gt,sigma,seed):
    return np.clip(gt+np.random.default_rng(seed).standard_normal(gt.shape,dtype=np.float32)*np.float32(sigma/255),0,1)

def tensor(a):
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1)))

def plan(splits,limit):
    rng=np.random.default_rng(SEED)
    pools={'noise':splits['bsd']+splits['wed'],'rain':splits['rain'],'haze':splits['haze']}
    for task,rows in pools.items():
        pools[task] = sorted(rows, key=lambda row: (row['sample_id'], row.get('path', '')))
    seq={t:iter(()) for t in TASKS}
    count=0
    order=[]
    for i in range(limit):
        if i%3==0: order=[str(task) for task in rng.permutation(TASKS)]
        t=order[i%3]; batch=[]
        for _ in range(4):
            idx=next(seq[t],None)
            if idx is None:
                seq[t]=iter(rng.permutation(len(pools[t])))
                idx=next(seq[t])
            row=pools[t][idx]
            y=int(rng.integers(max(0,int(row['height'])-PATCH)+1))
            x=int(rng.integers(max(0,int(row['width'])-PATCH)+1))
            sigma=SIGMAS[count%3] if t=='noise' else 0
            if sigma: count+=1
            batch.append((t,row,x,y,sigma,int(rng.integers(2**63-1))))
        yield batch

class Batches(Dataset):
    def __init__(self, entries):self.entries=entries
    def __len__(self):return len(self.entries)
    def __getitem__(self,index):
        entries=self.entries[index]
        lq=[];gt=[]
        for task,row,x,y,sigma,noise_seed in entries:
            ref=pad(image(row['path'] if sigma else row['gt']))[y:y+PATCH,x:x+PATCH].astype(np.float32)/255
            inp=gaussian(ref,sigma,noise_seed) if sigma else pad(image(row['degraded']))[y:y+PATCH,x:x+PATCH].astype(np.float32)/255
            lq.append(tensor(inp));gt.append(tensor(ref))
        return entries[0][0],torch.stack(lq),torch.stack(gt)

@torch.inference_mode()
def evaluate(model,splits,smoke):
    started=time.monotonic()
    model.eval()
    scores=defaultdict(list)
    for subset in ('noise_test','rain_test','haze_test'):
        rows=splits[subset][:2] if smoke else splits[subset]
        for row in rows:
            ref=image(row['path'] if subset=='noise_test' else row['gt']).astype(np.float32)/255
            for sigma in SIGMAS if subset=='noise_test' else (0,):
                name=f'noise_{sigma}' if sigma else subset
                seed=int.from_bytes(hashlib.sha256(f'eval:{row["sample_id"]}:{sigma}'.encode()).digest()[:8],'little')
                inp=gaussian(ref,sigma,seed) if sigma else image(row['degraded']).astype(np.float32)/255
                out=model(tensor(inp)[None].cuda())[0].clamp(0,1).cpu()
                gt=tensor(ref)
                scores[name].append([float(calculate_psnr(out,gt,0)),float(calculate_ssim(out,gt,0))])
    model.train()
    result={t:dict(count=len(v),psnr=float(np.mean(v,axis=0)[0]),ssim=float(np.mean(v,axis=0)[1])) for t,v in scores.items()}
    expected = dict(noise_15=2,noise_25=2,noise_50=2,rain_test=2,haze_test=2) if smoke else dict(noise_15=68,noise_25=68,noise_50=68,rain_test=100,haze_test=500)
    assert {k:r['count'] for k,r in result.items()}==expected
    assert all(math.isfinite(r[k]) for r in result.values() for k in ('psnr','ssim'))
    print('Evaluation',result,'seconds',time.monotonic()-started,flush=True)
    return result

def fingerprint(task,lq,gt):
    return (task,*[hashlib.sha256(memoryview(x.contiguous().numpy())).hexdigest() for x in (lq,gt)])

def run(splits,kind='smoke',deadline=float('inf'),previous=None):
    smoke=kind=='smoke'
    cap=60 if smoke else 12000
    root=Path('/kaggle/working')/f'aio-{kind}'
    root.mkdir(exist_ok=False)
    if previous is not None:previous=Path(previous)
    order=list(plan(splits,cap))
    assert all(len(batch)==4 for batch in order)
    assert all(sum(batch[0][0]==t for batch in order)==cap//3 for t in TASKS)
    (root/'run.json').write_text(json.dumps(dict(kind=kind,hashes=SUMS,steps=cap,tmax=200000,gpu=os.environ.get('CUDA_VISIBLE_DEVICES','0'),seed=SEED,patch=PATCH,batch=4,adamw=dict(lr=.001,betas=[.9,.9],weight_decay=0),eta_min=1e-7,grad_clip=.01,loss='PSNRLoss',models=DEPTH,prep_seconds=time.time()-SESSION_START),indent=2))
    reference=None
    torch.set_num_threads(2)
    for label,(enc,dec) in DEPTH.items():
        if time.time()>=deadline:
            (root/'sealed.json').write_text(json.dumps(dict(reason='session deadline',pending=label)))
            return
        out=root/label;out.mkdir()
        random.seed(SEED); np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
        model=NAFNet(img_channel=3,width=32,enc_blk_nums=enc,dec_blk_nums=dec,middle_blk_num=12).cuda()
        assert sum(p.numel() for p in model.parameters() if p.requires_grad)==29159715
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.9),weight_decay=0)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,200000,eta_min=1e-7)
        loss_fn=PSNRLoss()
        elapsed_start=time.monotonic()
        start=0; trace=[]; metrics={}; seconds=[]
        latest=None
        if previous is not None and (previous/label/'summary.json').is_file():
            prior=json.loads((previous/'run.json').read_text())
            assert prior['kind']==kind and prior['hashes']==SUMS and prior['steps']==cap and prior['tmax']==200000
            summary=json.loads((previous/label/'summary.json').read_text())
            latest=previous/label/f'checkpoint-{summary["step"]}.pth'
            with latest.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==summary['checkpoint_sha256']
            state=torch.load(latest,weights_only=True,map_location='cpu')
            assert state['label']==label and state['hashes']==SUMS and state['kind']==kind
            start=state['step']; assert start==summary['step']
            trace=[tuple(x) for x in state['trace']];metrics=state['metrics']
            assert len(trace)==start and state['scheduler']['last_epoch']==start-1
            assert all(int(x['step'])==start for x in state['optimizer']['state'].values())
            if reference is not None:assert trace==reference[:start]
            if start==cap:
                reference=trace
                shutil.copytree(previous/label,out,dirs_exist_ok=True)
                continue
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            assert optimizer.param_groups[0]['lr']==scheduler.get_last_lr()[0]
        torch.cuda.reset_peak_memory_stats()
        loader=DataLoader(Batches(order[start:]),batch_size=None,num_workers=2,generator=torch.Generator().manual_seed(SEED))
        batch_started=time.monotonic()
        wall_seconds=[]
        eval_seconds=[]
        for step,(task,lq,gt) in enumerate(loader,start+1):
            keys = [(row['sample_id'], row.get('path',''), x, y, sigma, seed) for _,row,x,y,sigma,seed in order[step-1]]
            key_digest = hashlib.sha256(json.dumps(keys).encode()).hexdigest()
            signature=(*fingerprint(task,lq,gt),key_digest)
            if reference is not None: assert signature==reference[step-1], (label,step)
            trace.append(signature)
            torch.cuda.synchronize()
            t=time.monotonic()
            if step>1:scheduler.step()
            lr=optimizer.param_groups[0]['lr']
            expect=1e-7+(.001-1e-7)*(1+math.cos(math.pi*(step-1)/200000))/2
            assert math.isclose(lr,expect,rel_tol=1e-10)
            optimizer.zero_grad(set_to_none=True)
            gt=gt.cuda(); output=model(lq.cuda())
            assert output.shape==gt.shape and torch.isfinite(output).all()
            loss=loss_fn(output,gt);assert torch.isfinite(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.01,error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            seconds.append(time.monotonic()-t)
            wall_seconds.append(time.monotonic()-batch_started)
            if step%100==0 or step==cap: print(label,step,float(loss.detach()),lr,flush=True)
            validate=step==cap or (not smoke and step%4000==0)
            if validate:
                before_eval=time.monotonic()
                metrics[str(step)]=evaluate(model,splits,smoke)
                eval_seconds.append(time.monotonic()-before_eval)
                print('Validation cost',label,step,eval_seconds[-1],flush=True)
            if validate or time.time()>=deadline:
                save_started=time.monotonic()
                path=out/f'checkpoint-{step}.pth'
                state=dict(label=label,kind=kind,hashes=SUMS,step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),trace=trace,metrics=metrics)
                tmp=path.with_suffix('.tmp')
                torch.save(state,tmp)
                tmp.replace(path)
                check=torch.load(path,map_location='cpu',weights_only=True)
                assert check['step']==step and check['trace']==trace and check['scheduler']['last_epoch']==step-1 and check['scheduler']['T_max']==200000
                assert all(int(x['step'])==step for x in check['optimizer']['state'].values())
                assert all(torch.isfinite(x).all() for x in check['model'].values())
                if smoke:
                    cloned=NAFNet(img_channel=3,width=32,enc_blk_nums=enc,dec_blk_nums=dec,middle_blk_num=12)
                    cloned.load_state_dict(check['model'],strict=True)
                    restored_optimizer=torch.optim.AdamW(cloned.parameters(),lr=.001,betas=(.9,.9),weight_decay=0)
                    restored_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(restored_optimizer,200000,eta_min=1e-7)
                    restored_optimizer.load_state_dict(check['optimizer'])
                    restored_scheduler.load_state_dict(check['scheduler'])
                    assert restored_optimizer.param_groups[0]['lr']==restored_scheduler.get_last_lr()[0]==lr
                    del cloned,restored_optimizer,restored_scheduler
                del check
                with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
                record=dict(status='complete' if step==cap else 'safe_checkpoint',step=step,start_step=start,lr=lr,metrics=metrics,
                            checkpoint_sha256=digest,checkpoint_seconds=time.monotonic()-save_started,step_time=float(np.mean(seconds[min(10,len(seconds)-1):])),
                            wall_step_s=float(np.mean(wall_seconds[min(10,len(wall_seconds)-1):])),
                            validation_seconds=eval_seconds,elapsed_s=time.monotonic()-elapsed_start,peak_bytes=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name())
                (out/'summary.json').write_text(json.dumps(record,indent=2))
                print(label,record,flush=True)
            if time.time()>=deadline and step<cap:
                (root/'sealed.json').write_text(json.dumps(dict(reason='session deadline',model=label,step=step)))
                return
            batch_started=time.monotonic()
        reference=trace
        del model,optimizer,scheduler,loss_fn,loader,state,output,loss,gt
        torch.cuda.empty_cache()
    summaries = [json.loads((root/label/'summary.json').read_text()) for label in DEPTH]
    assert all(record['status']=='complete' and record['step']==cap for record in summaries)
    def task_scores(record, step):
        scores=record['metrics'][str(step)]
        noise={metric:sum(scores[f'noise_{sigma}'][metric] for sigma in SIGMAS)/len(SIGMAS) for metric in ('psnr','ssim')}
        result={'noise':noise,'rain':{k:scores['rain_test'][k] for k in noise},'haze':{k:scores['haze_test'][k] for k in noise}}
        result['macro']={metric:sum(task[metric] for task in result.values())/3 for metric in noise}
        return result
    comparisons={}
    for step in (cap,) if smoke else (4000,8000,12000):
        a,b=[task_scores(record,step) for record in summaries]
        comparisons[step]={task:dict(A=a[task],B=b[task],B_minus_A={k:b[task][k]-a[task][k] for k in a[task]}) for task in a}
    summary=dict(status='passed',kind=kind,steps=cap,comparison=comparisons,gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES','0'))
    (root/'complete.json').write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise RuntimeError("Training needs CUDA")
    splits, metadata = prepare(verify_pixels=True)
    run(splits, args.mode)
