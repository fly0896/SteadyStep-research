"""Pin and cache public local-inference model; no study records are sent to a server."""
import os
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import HfApi, snapshot_download
from common import CFG, OUT, BASE, json_write, now, progress

def main():
    llm=CFG['llm']
    info=HfApi().model_info(llm['repo'],revision=llm['revision'],files_metadata=True)
    json_write(OUT/'models/model_download_plan.json',{'repo':llm['repo'],'commit':info.sha,'expected_safetensor_bytes':sum(s.size or 0 for s in info.siblings if s.rfilename.endswith('.safetensors')),'started_at':now()})
    pidfile=BASE/'model_download.pid'
    if pidfile.exists():
        import psutil
        try:
            pid=int(pidfile.read_text(encoding='utf-8-sig').strip())
            proc=psutil.Process(pid)
            if pid!=os.getpid() and any('download_model.py' in arg for arg in proc.cmdline()):
                progress('local_model_download',0,1,f'Waiting for existing download helper PID {pid}; no duplicate weight download')
                proc.wait()
                ready=OUT/'models/llm_provenance.json'
                if ready.exists():
                    import json
                    saved=json.loads(ready.read_text(encoding='utf-8'))
                    if saved['commit']==info.sha:return
        except (psutil.NoSuchProcess,psutil.AccessDenied,ValueError):
            pass
    path=snapshot_download(llm['repo'],revision=info.sha,local_dir=OUT/'models'/'local_llm',allow_patterns=['*.json','*.safetensors','*.txt','*.model','LICENSE','README.md'],max_workers=3)
    json_write(OUT/'models'/'llm_provenance.json',{'repo':llm['repo'],'commit':info.sha,'local_dir':str(path),'downloaded_at':now()})
    print('MODEL_READY',info.sha,flush=True)

if __name__=='__main__':
    main()
