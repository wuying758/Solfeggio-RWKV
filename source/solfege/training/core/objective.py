"""FP32 masked sums; caller normalizes once over the whole accumulation window."""
import math
import torch
from torch.nn import functional as F
from solfege.training.core.schema import ObjectiveTerms, TokenBatch

def objective_terms(logits:torch.Tensor,batch:TokenBatch,*,penalty_weight:float)->ObjectiveTerms:
    if logits.shape[:-1]!=batch.targets.shape or logits.shape[-1]!=295 or batch.mask.dtype!=torch.bool or batch.mask.shape!=batch.targets.shape:raise ValueError('objective shape/vocabulary/mask mismatch')
    if not math.isfinite(penalty_weight) or penalty_weight<0:raise ValueError('invalid penalty')
    count=int(batch.mask.sum().item())
    if count==0:raise ValueError('empty supervision')
    selected=logits[batch.mask].float();target=batch.targets[batch.mask]
    if not torch.isfinite(selected).all():raise ValueError('nonfinite supervised logits')
    ce=F.cross_entropy(selected,target,reduction='sum')
    penalty=.5*penalty_weight*selected.max(dim=-1).values.square().sum()
    return ObjectiveTerms(ce,penalty,count)
