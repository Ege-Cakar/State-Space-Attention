"""Explicit nonlearned window transfer for the pretrained-2K/post-trained-576 control."""
PROFILE = 'pretrained_2048_posttrained_576'


def transfer_window(parent):
    model=parent['model'];window=model['reader'].get('attention_window',0)
    profile=parent.get('attention_window_policy',parent.get('protocol',{}).get('attention_window_policy'))
    valid=(parent['stage']=='pretrain' and parent['context']==2048 and window in (0,2048)
           or parent['stage']=='finetune' and window==576 and profile==PROFILE)
    if model['architecture']!='transformer' or type(window) is not int or not valid:
        raise ValueError('Window-transfer parent must be 2K-pretrained or already transferred to 576')
    return 576


def normalize_transfer(parent, child, parent_model, child_model):
    if (child['stage']!='finetune' or child['protocol'].get('attention_window_policy')!=PROFILE
            or child_model['architecture']!='transformer' or child_model['reader'].get('attention_window')!=576):
        raise ValueError('Explicit Transformer post-training window 576 required')
    parent_model['reader']['attention_window']=transfer_window(parent)
