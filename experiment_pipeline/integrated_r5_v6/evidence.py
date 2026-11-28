"""Source-anchored paragraph cards and a pinned local dense encoder."""
import json,re,os
from pathlib import Path
import requests,fitz
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from v6_common import ROOT,BASE,OUT,CFG,sha,write_json,jsonl,table,now,progress

def normalize(text):return re.sub(r'\s+',' ',text).strip()
def extract(path):
    if path.suffix=='.pdf':
        with fitz.open(path) as doc:
            title=doc.metadata.get('title') or path.name
            return title,[(i+1,normalize(page.get_text())) for i,page in enumerate(doc)]
    soup=BeautifulSoup(path.read_text(encoding='utf-8',errors='replace'),'html.parser')
    title=normalize(soup.title.get_text()) if soup.title else path.name
    for element in soup(['script','style','nav','header','footer']):element.decompose()
    main=soup.find('article') or soup.find('main') or soup
    text=normalize(main.get_text(' ',strip=True))
    if len(text)<500 or any(v in title.lower() for v in ['just a moment','access denied','404']):raise ValueError('Not substantive evidence: '+title)
    return title,[(None,text)]

def main():
    os.environ['HF_HUB_DISABLE_XET']='1'
    from huggingface_hub import HfApi,snapshot_download
    localdir=OUT/'models/e5_small_v2';provenance=OUT/'audit/encoder_provenance.json'
    if not provenance.exists():
        info=HfApi().model_info(CFG['retrieval']['repo'], revision='ffb93f3bd4047442299a41ebb6fa998a38507c52')
        snapshot_download(CFG['retrieval']['repo'],revision=info.sha,local_dir=localdir,allow_patterns=['config.json','model.safetensors','pytorch_model.bin','tokenizer*','vocab.txt','special_tokens_map.json','README.md'],max_workers=3)
        write_json(provenance,dict(repo=CFG['retrieval']['repo'],commit=info.sha,downloaded_at=now(),usage='Author-specified query:/passage: prefixes, masked mean pooling, L2 normalization'))
    registry = json.loads((BASE / "source_registry.json").read_text(encoding="utf-8"))
    sources = [(row["id"], row["url"], str(OUT / "sources" / row["filename"]), row["keywords"]) for row in registry]
    expected = {row["id"]: row["sha256"] for row in registry}
    cards=[];provenance_rows=[];seen=set()
    write_json(OUT/'audit/source_access_notes.json',dict(time=now(),blocked='Direct requests to CDC older-activity, STEADI-about, heart-attack, glucose and AHA warning pages returned HTTP403. Browser search confirmed the documents, but blocked payloads are not used as cards.',replacements='Previously validated HHS/WHO/STEADI PDFs; NIH NHLBI chest-warning page; NIDDK hypoglycemia page. Cached CDC heat page retained.'))
    for sid,url,local,keywords in sources:
        p=Path(local) if local else OUT/'sources'/f'{sid}.html'
        if local and not p.is_absolute():p=ROOT/p
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            response=requests.get(url,timeout=60,headers={'User-Agent':'Mozilla/5.0 (research evidence archive)'})
            response.raise_for_status();p.write_bytes(response.content)
        digest = sha(p)
        if digest != expected[sid]:
            raise ValueError(f"{sid}: evidence bytes differ from the study snapshot at {p}")
        title, pages = extract(p)
        candidates=[]
        for page,text in pages:
            sentences=re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])',text)
            for i,sentence in enumerate(sentences):
                if not 35<len(sentence)<1800:continue
                score=sum(keyword.lower() in sentence.lower() for keyword in keywords)
                if not score:continue
                # Consecutive original sentences retain context and are exact substrings.
                excerpt=' '.join(sentences[max(0,i-1):min(len(sentences),i+2)])
                if len(excerpt)>1500:excerpt=sentence
                if len(excerpt)>1500:continue
                candidates.append((score,page,excerpt))
        chosen=[]
        for score,page,excerpt in sorted(candidates,key=lambda value:-value[0]):
            if any(excerpt in c or c in excerpt for c in chosen):continue
            fingerprint=sha(p)+str(page)+excerpt
            if fingerprint in seen:continue
            chosen.append(excerpt);seen.add(fingerprint)
            cards.append(dict(card_id=f'G{len(cards)+1:03d}',source_id=sid,title=title,url=url,path=str(p),page=page,source_sha256=digest,excerpt=excerpt,keywords=keywords,professional_review=False))
            if len(chosen)==4:break
        assert chosen,sid
        provenance_rows.append(dict(source_id=sid,title=title,url=url,path=str(p),sha256=digest,cards=len(chosen),retrieved_at=now(),version_note='Fixed retrieved edition; not a claim that all guideline editions are current'))
        progress('evidence_sources',len(provenance_rows),len(sources),source=sid)
    assert len(cards)>=24
    jsonl(OUT/'processed/evidence_cards.jsonl',cards);table(pd.DataFrame(provenance_rows),'R5_evidence_source_registry')
    write_json(OUT/'audit/evidence_complete.json',dict(time=now(),sources=len(sources),cards=len(cards),professional_review=False))

class DenseRetriever:
    def __init__(self,cards):
        import torch
        from transformers import AutoTokenizer,AutoModel
        self.torch=torch;self.cards=cards
        self.tokenizer=AutoTokenizer.from_pretrained(OUT/'models/e5_small_v2',local_files_only=True)
        self.model=AutoModel.from_pretrained(OUT/'models/e5_small_v2',local_files_only=True,trust_remote_code=False).to(CFG['device']).eval()
        self.embeddings=self.encode(['passage: '+c['title']+' '+c['excerpt'] for c in cards])
    def encode(self,texts):
        all_embeddings=[]
        with self.torch.inference_mode():
            for start in range(0,len(texts),32):
                tokens=self.tokenizer(texts[start:start+32],padding=True,truncation=True,max_length=512,return_tensors='pt').to(CFG['device'])
                hidden=self.model(**tokens).last_hidden_state;mask=tokens.attention_mask[...,None]
                pooled=(hidden*mask).sum(1)/mask.sum(1);all_embeddings.append(self.torch.nn.functional.normalize(pooled,dim=1).cpu().numpy())
        return np.concatenate(all_embeddings)
    def retrieve(self,text):
        score=self.embeddings@self.encode(['query: '+text])[0];idx=np.argsort(-score)[:CFG['retrieval']['top_k']]
        return [self.cards[i] for i in idx]
    def close(self):del self.model;self.torch.cuda.empty_cache()
if __name__=='__main__':main()
