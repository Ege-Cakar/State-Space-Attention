"""Explicit, default-off controls for the separate k-hop learning diagnostic."""


def trim_padding(ids, labels, mask):
    import torch
    if (ids.ndim!=2 or ids.shape!=labels.shape or ids.shape!=mask.shape or mask.dtype!=torch.bool
            or (mask[:,1:] & ~mask[:,:-1]).any() or (~mask.any(1)).any()
            or (labels[~mask]!=-100).any()):
        raise ValueError('Only unsupervised right-padding columns may be removed')
    length=int(mask.sum(1).max())
    if length<2:raise ValueError('Causal training requires at least two valid tokens')
    return tuple(x[:,:length].contiguous() for x in (ids,labels,mask))


def options(cfg):
    p=cfg['protocol'];trim=p.get('diagnostic_trim_padding',False);optimizer=p.get('diagnostic_optimizer','preserve')
    if type(trim)!=bool or optimizer not in ('preserve','reset'):
        raise ValueError('Unknown diagnostic padding/optimizer policy')
    if any(k in p for k in ('diagnostic_trim_padding','diagnostic_optimizer')):
        if (cfg['stage']!='finetune' or cfg['family']!='khop' or cfg['model']['architecture']!='transformer'
                or p.get('initialization')!='completed_finetune_continuation_v1'):
            raise ValueError('Controls require a separate k-hop Transformer continuation')
    return trim,optimizer
