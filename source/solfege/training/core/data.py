"""Committed main-process sampling and checked indexed reads; no corpus scan per draw."""
from pathlib import Path
import torch
from solfege.training.core.schema import SegmentRef, TokenBatch

def validate_row(row,context):
    ids=row['token_ids'];mask=row['loss_mask']
    if not isinstance(ids,(list,tuple)) or not 2<=len(ids)<=context or len(mask)!=len(ids):raise ValueError('invalid length')
    if any(type(v) is not int or not 0<=v<295 for v in ids) or ids[0]!=1 or ids[-1]!=2:raise ValueError('invalid token/BOS/EOS')
    if any(type(v) is not int or v not in (0,1) for v in mask) or mask[0]!=0 or type(row['is_original_end']) is not bool or mask[-1]!=int(row['is_original_end']) or not sum(mask[1:]):raise ValueError('invalid/empty supervision mask')

def collate(rows:list[tuple[SegmentRef,dict]],*,context:int,device:str)->TokenBatch:
    if type(context) is not int or context<16 or context>1024 or context%16 or not rows:raise ValueError('invalid batch/context')
    for _,row in rows:validate_row(row,context)
    lengths=[len(r['token_ids'])-1 for _,r in rows];time=((max(lengths)+15)//16)*16
    x=torch.zeros(len(rows),time,dtype=torch.long,device=device);y=torch.zeros_like(x);mask=torch.zeros_like(x,dtype=torch.bool)
    for i,(_,r) in enumerate(rows):
        n=lengths[i];x[i,:n]=torch.tensor(r['token_ids'][:-1],device=device);y[i,:n]=torch.tensor(r['token_ids'][1:],device=device);mask[i,:n]=torch.tensor(r['loss_mask'][1:],dtype=torch.bool,device=device)
    return TokenBatch(x,y,mask,torch.tensor(lengths,dtype=torch.long,device=device),tuple(ref for ref,_ in rows))
