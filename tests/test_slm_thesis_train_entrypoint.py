"""Custom objectives keep the historical data/evaluation/resume loop intact."""
import torch
import pytest

from needle_task import train
from needle_task.model import build_model


class Protocol:
    def bind(self, model, args, state):
        self.completed = [] if state is None else list(state['completed'])

    def begin_epoch(self, epoch, curriculum):
        assert epoch == len(self.completed)+1 and curriculum is None

    def train_epoch(self, model, loader, optimizer, device, step, run, args, epoch):
        return train.train_epoch(model,loader,optimizer,device,step,run,0,epoch,args.epochs,
                                 False,grad_checkpoint=args.grad_checkpoint,grad_clip=args.grad_clip)

    def evaluate_extra(self, model, loader, device, args, epoch):
        return {'val/protocol_epoch':epoch}

    def observe_epoch(self, metrics):
        self.completed.append(metrics['val/protocol_epoch'])

    def state_dict(self):
        return {'completed':self.completed.copy()}


def arguments(path, name, extra=()):
    return train.parse_args([
        '--task','copy','--context-length','16','--needle-length','2',
        '--max-seq-len','32','--train-examples','8','--val-examples','2',
        '--n-layers','1','--d-model','16','--n-heads','2','--d-ff','24',
        '--dropout','0.1','--chunk-size','2','--mem-chunks','2','--window-chunks','1',
        '--batch-size','4','--epochs','2','--device','cpu','--no-progress',
        '--no-curriculum-evict','--generation-examples','1','--noise-every','0',
        '--save-dir',str(path),'--wandb-name',name,'--ckpt-every','1',*extra])


@pytest.mark.parametrize('equal_length',[False,True])
def test_custom_protocol_resume_matches_uninterrupted_weights_and_schedule(tmp_path,equal_length):
    flags = ['--equal-length-batches','--context-length','16:24'] if equal_length else []
    train.main(args=arguments(tmp_path,'full',flags),factory=build_model,training=Protocol())
    with pytest.raises(SystemExit) as error:
        train.main(args=arguments(tmp_path,'split',flags+['--exit-after-epoch','1']),
                   factory=build_model,training=Protocol())
    assert error.value.code == 75
    interrupted = torch.load(tmp_path/'split.resume.pt',weights_only=False)
    assert interrupted['training_state'] == {'completed':[1]}
    with pytest.raises(ValueError,match='original training protocol'):
        train.main(args=arguments(tmp_path,'split',flags),factory=build_model)
    train.main(args=arguments(tmp_path,'split',flags),factory=build_model,training=Protocol())
    full,split = [torch.load(tmp_path/f'{name}.pt',weights_only=False) for name in ('full','split')]
    assert full['training_state'] == split['training_state'] == {'completed':[1,2]}
    assert full['model_state_dict'].keys() == split['model_state_dict'].keys()
    for name,value in full['model_state_dict'].items():
        torch.testing.assert_close(value,split['model_state_dict'][name],atol=0,rtol=0)


def test_curriculum_capacity_and_argument_vector_are_explicit():
    args = train.parse_args(['--mem-chunks','14','--curriculum-mem-chunks','4'])
    assert args.mem_chunks == 14 and args.curriculum_mem_chunks == 4
    with pytest.raises(ValueError,match='nonnegative'):
        train.parse_args(['--curriculum-mem-chunks','-1'])


def test_changed_curriculum_pin_is_rejected_on_resume(tmp_path):
    args = arguments(tmp_path,'pin',['--curriculum','--curriculum-mem-chunks','2'])
    saved = {'args':vars(args).copy()}
    train.validate_curriculum_memory(args,saved)
    args.curriculum_mem_chunks = 20
    with pytest.raises(ValueError,match='curriculum memory'):
        train.validate_curriculum_memory(args,saved)
    args.curriculum_mem_chunks = 0
    # An old checkpoint without the new field means its model capacity.
    del saved['args']['curriculum_mem_chunks']
    train.validate_curriculum_memory(args,saved)
    args.thesis_spec = '{"changed":true}'
    with pytest.raises(ValueError,match='experiment specification'):
        train.validate_curriculum_memory(args,saved)


def test_task_curriculum_waits_for_consecutive_hits_across_resume(tmp_path):
    flags = ['--curriculum-evict','--stage-gate','0','--stage-gate-patience','2',
             '--stage-max-epochs','10','--epochs','3','--exit-after-epoch','1']
    with pytest.raises(SystemExit) as error:
        train.main(args=arguments(tmp_path,'patience',flags),factory=build_model)
    assert error.value.code == 75
    stopped = torch.load(tmp_path/'patience.resume.pt',weights_only=False)
    assert stopped['loop']['cur'] == (0,1,1)
    changed = arguments(tmp_path,'patience',flags+['--stage-gate-patience','1'])
    with pytest.raises(ValueError,match='patience'):
        train.validate_curriculum_memory(changed,stopped)
    with pytest.raises(SystemExit) as error:
        train.main(args=arguments(tmp_path,'patience',flags+['--exit-after-epoch','2']),
                   factory=build_model)
    assert error.value.code == 75
    resumed = torch.load(tmp_path/'patience.resume.pt',weights_only=False)
    assert resumed['loop']['cur'] == (1,0,0)
    with pytest.raises(ValueError,match='positive'):
        train.parse_args(['--stage-gate-patience','0'])
