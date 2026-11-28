"""One local CUDA model, bounded batches and append-only checkpoints."""
import gc
import json
import os
os.environ['HF_HUB_DISABLE_XET']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from common import CFG,OUT,progress

def checkpoint_signature(path,signature):
    """Archive incompatible prior generations; never mix models/prompts/input versions."""
    import hashlib
    from common import json_write,now
    digest=hashlib.sha256(json.dumps(signature,sort_keys=True,default=str).encode()).hexdigest()
    meta=path.with_suffix('.meta.json')
    if meta.exists():
        old=json.loads(meta.read_text(encoding='utf-8'))
        if old.get('signature')!=digest and path.exists():
            stamp=now().replace(':','').replace('+','_')
            archived=path.with_name(path.stem+'.archived_'+stamp+path.suffix)
            path.rename(archived)
    elif path.exists():
        raise RuntimeError('Unversioned checkpoint requires explicit archive before reuse: '+str(path))
    json_write(meta,{'signature':digest,'inputs':signature})

class LocalLLM:
    def __init__(self):
        if not torch.cuda.is_available():raise RuntimeError('CUDA required for local LLM')
        p=OUT/'models/local_llm'
        if not (OUT/'models/llm_provenance.json').exists():
            from download_model import main
            main()
        self.tokenizer=AutoTokenizer.from_pretrained(p,local_files_only=True,padding_side='left',trust_remote_code=False)
        if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        self.model=AutoModelForCausalLM.from_pretrained(p,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',trust_remote_code=False).to(CFG['device']).eval()
        torch.manual_seed(CFG['seed'])
    def generate(self,messages,max_tokens=None):
        prompts=[self.tokenizer.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
        tokens=self.tokenizer(prompts,return_tensors='pt',padding=True,truncation=True,max_length=CFG['llm']['max_input_tokens']).to(CFG['device'])
        try:
            with torch.inference_mode():
                generated=self.model.generate(**tokens,max_new_tokens=max_tokens or CFG['llm']['response_tokens'],do_sample=False,pad_token_id=self.tokenizer.pad_token_id,use_cache=True)
            return self.tokenizer.batch_decode(generated[:,tokens.input_ids.shape[1]:],skip_special_tokens=True)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(messages)==1:raise
            mid=len(messages)//2
            return self.generate(messages[:mid],max_tokens)+self.generate(messages[mid:],max_tokens)
    def close(self):
        del self.model;gc.collect();torch.cuda.empty_cache()

def read_checkpoint(path,key='id'):
    rows={}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            try:r=json.loads(line);rows[r[key]]=r
            except (json.JSONDecodeError,KeyError):continue
    return rows

def append_checkpoint(path,rows):
    with path.open('a',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,default=str)+'\n')
        f.flush();os.fsync(f.fileno())
