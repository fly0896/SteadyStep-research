import os
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import HfApi,hf_hub_download
from deep_common import CFG,OUT,write_json,progress
from common import sha256

def main():
    spec=CFG['tabicl'];progress('download_TabICLv2')
    info=HfApi().model_info(spec['repo'],revision='4dcd344ece2c00be9e831fdd35bed57b5ad83e19',files_metadata=True)
    path=hf_hub_download(repo_id=spec['repo'],filename=spec['checkpoint'],revision=info.sha,local_dir=OUT/'models/foundation')
    sibling=next(s for s in info.siblings if s.rfilename==spec['checkpoint'])
    digest=sha256(path)
    lfs=sibling.lfs
    expected=lfs.sha256 if lfs is not None and hasattr(lfs,'sha256') else None
    if expected and expected!=digest:raise RuntimeError('Foundation checkpoint SHA256 mismatch')
    write_json(OUT/'models/foundation_provenance.json',{'repo':spec['repo'],'commit':info.sha,'file':spec['checkpoint'],'path':str(path),'bytes':sibling.size,'sha256':digest,'lfs_sha256':expected,'paper':'https://proceedings.mlr.press/v306/qu26a.html'})
    progress('download_TabICLv2',1,1,status='completed',bytes=sibling.size)

if __name__=='__main__':main()
