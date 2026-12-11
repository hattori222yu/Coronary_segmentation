import argparse, csv, os, random, shutil, subprocess, time, threading, statistics
from pathlib import Path
import psutil

SOURCE = BASE = None

def gpu_memory():
    try:
        s = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True, stderr=subprocess.DEVNULL, timeout=5)
        return float(s.strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None

def benchmark(model, image, repeat, warmup, exe):
    tag = f'{model}_{image.name[:-7]}_{"warmup" if warmup else repeat}'
    work = BASE / tag
    work.mkdir(parents=True, exist_ok=False)
    inp, out = work/'input', work/'output'
    inp.mkdir(); out.mkdir()
    shutil.copy2(image, inp/image.name)
    cmd = [exe,'-i',str(inp),'-o',str(out),'-d','Dataset101_Corornary','-c','3d_fullres','-f','all','-chk','checkpoint_best.pth','--save_probabilities']
    if model == 'umamba':
        cmd += ['-tr','nnUNetTrainerUMambaBot','--disable_tta','-step_size','0.5','-npp','1','-nps','1']
    baseline = gpu_memory(); gpu=[]; ram=[]; stop=threading.Event()
    with (work/'run.log').open('w',encoding='utf-8') as log:
        start=time.perf_counter()
        p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        def sample():
            while not stop.is_set():
                try:
                    parent=psutil.Process(p.pid)
                    procs=[parent]+parent.children(recursive=True)
                    total=0
                    for proc in procs:
                        try: total += proc.memory_info().rss
                        except psutil.Error: pass
                    ram.append(total/1024**2)
                except psutil.Error: pass
                g=gpu_memory()
                if g is not None: gpu.append(g)
                stop.wait(.25)
        t=threading.Thread(target=sample,daemon=True); t.start()
        try: rc=p.wait(); elapsed=time.perf_counter()-start
        finally: stop.set(); t.join()
    case=image.name.removesuffix('_0000.nii.gz')
    success=rc==0 and (out/(case+'.nii.gz')).is_file() and (out/(case+'.npz')).is_file()
    row=dict(model=model,case=case,repeat=repeat,warmup=warmup,status='OK' if success else 'FAILED',returncode=rc,elapsed_sec=round(elapsed,3),gpu_baseline_MiB=baseline,gpu_peak_device_MiB=max(gpu) if gpu else None,peak_process_tree_RSS_MiB=round(max(ram),2) if ram else None,gpu_samples=len(gpu),ram_samples=len(ram),log=str(work/'run.log'))
    print(row,flush=True)
    return row

def main():
    global SOURCE, BASE
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True,choices=['nnunet','umamba']); ap.add_argument('--repeats',type=int,default=1); ap.add_argument('--exe',default='nnUNetv2_predict'); ap.add_argument('--source',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args()
    SOURCE, BASE = args.source.resolve(), args.out.resolve()
    if args.repeats<1: ap.error('repeats must be positive')
    if not shutil.which(args.exe) and not Path(args.exe).is_file(): ap.error('Activate the correct model environment first')
    BASE.mkdir(parents=True,exist_ok=True)
    manifest=BASE/'cases.txt'
    if not manifest.exists():
        candidates=sorted(SOURCE.glob('*_0000.nii.gz'))
        if len(candidates)<5: raise RuntimeError('Fewer than five input images')
        manifest.write_text('\n'.join(p.name for p in random.Random(2026).sample(candidates,5)),encoding='utf-8')
    images=[SOURCE/n for n in manifest.read_text(encoding='utf-8').splitlines() if n.strip()]
    if len(images)!=5 or len(set(images))!=5 or not all(p.is_file() for p in images): raise RuntimeError('Invalid cases.txt')
    result=BASE/f'{args.model}_results.csv'
    if result.exists(): raise FileExistsError(result)
    rows=[]
    with result.open('x',newline='',encoding='utf-8-sig') as f:
        for image,rep,warm in [(images[0],0,True)]+[(im,r,False) for r in range(1,args.repeats+1) for im in images]:
            row=benchmark(args.model,image,rep,warm,args.exe)
            if not rows:
                writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); f.flush(); rows.append(row)
            if warm and row['status']!='OK': raise RuntimeError('Warmup failed; inspect run.log')
    valid=[r for r in rows if not r['warmup'] and r['status']=='OK']
    summary={'model':args.model,'attempted':5*args.repeats,'successful':len(valid)}
    for k in ['elapsed_sec','gpu_peak_device_MiB','peak_process_tree_RSS_MiB']:
        vals=[r[k] for r in valid if r[k] is not None]
        for name,fn in [('mean',statistics.mean),('median',statistics.median),('max',max)]: summary[k+'_'+name]=fn(vals) if vals else None
        summary[k+'_sd']=statistics.stdev(vals) if len(vals)>1 else None
    with (BASE/f'{args.model}_summary.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(summary)); w.writeheader(); w.writerow(summary)
if __name__=='__main__': main()
