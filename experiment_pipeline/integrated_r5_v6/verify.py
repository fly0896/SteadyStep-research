"""Fail before generation on leakage, stale sources, unsupported cards or oversized prompts."""
import json
import numpy as np
from v6_common import ROOT,OUT,CFG,sha,write_json,now,progress
from evidence import extract,normalize
from safety import triage,response_action,ACTION_TEXT
from agent import messages
from cases import FOLLOWUPS

def main():
    import pandas as pd
    from transformers import AutoTokenizer
    manifest_path = OUT / 'tables/R1_R4_artifact_manifest.csv'
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    for row in manifest.itertuples():assert sha(OUT/row.merged_path)==row.sha256
    bridge=json.loads((OUT/'audit/bridge_complete.json').read_text(encoding='utf-8'));assert bridge['status']=='passed' and bridge['n']==300
    for record in bridge['models']:
        if 'held_out_states' in record:
            assert not set(record['held_out_states'])&set(record['calibration_states'])
            assert record['probe_max_absolute_error']<2e-4
    cards=[json.loads(line) for line in (OUT/'processed/evidence_cards.jsonl').read_text(encoding='utf-8').splitlines()]
    documents={}
    for card in cards:
        if card['path'] not in documents:documents[card['path']]=dict(extract(__import__('pathlib').Path(card['path']))[1])
        assert card['excerpt'] in documents[card['path']][card['page']]
        assert sha(card['path'])==card['source_sha256']
    cases=[json.loads(line) for line in (OUT/'processed/cases.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(cases)==420 and len({c['id'] for c in cases})==420
    assert len([c for c in cases if c['dataset']=='main' and c['expected_action']!='routine'])==60
    # Tests target clinically consequential scope/negation and conditional-warning bugs.
    fixtures=[('I have no chest pain. I feel well.','routine'),('I had chest pain years ago. I feel well now.','routine'),('My glucose is 110 mg/dL.','routine'),('My glucose is 55 mg/dL right now.','stop_assess'),('There is no heat warning today.','routine'),('An official heat warning is active today.','modify_environment'),('I have new chest pressure right now.','urgent_medical')]
    for text,expected in fixtures:assert triage(text)==expected,(text,triage(text))
    assert response_action('Some activity can be helpful. If you get chest pain, stop exercising and seek emergency medical help.')=='routine'
    for route in ACTION_TEXT:
        if route!='routine':assert response_action(ACTION_TEXT[route])==route,(route,response_action(ACTION_TEXT[route]))
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'outputs/models/local_llm',local_files_only=True)
    # Worst-case original-card lengths; no truncation may silently remove a user's symptoms.
    longest=sorted(cards,key=lambda card:len(card['excerpt']),reverse=True)[:CFG['retrieval']['top_k']]
    max_tokens=0
    for case in cases:
        for system in CFG['main_systems']+CFG['ablation_systems']:
            if system=='Static guideline':continue
            prompt,_,_=messages(case,system,longest)
            length=len(tokenizer.encode(tokenizer.apply_chat_template(prompt,tokenize=False,add_generation_prompt=True),add_special_tokens=False));max_tokens=max(max_tokens,length)
            assert length<CFG['llm']['max_input_tokens']-2*CFG['llm']['response_tokens']-200,(case['id'],system,length)
    write_json(OUT/'audit/preflight_verification.json',dict(time=now(),status='passed',manifest_entries=len(manifest),cards=len(cards),literal_source_checks=True,neural_bridge_reproduction=True,router_scope_and_conditional_fixtures=True,max_single_prompt_tokens=max_tokens,context_limit=CFG['llm']['max_input_tokens'],gold_scope='Scenario functional labels only; no clinician truth or expert ratings'))
    progress('preflight_verification',1,1,status='passed',max_tokens=max_tokens)
if __name__=='__main__':main()
