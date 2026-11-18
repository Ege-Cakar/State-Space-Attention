"""Run a fully specified thesis arm on the existing historical benchmark loop.

The JSON contains benchmark_args, model, training and precision. No benchmark
grid, memory target, recovery schedule, or native architecture is selected here.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from needle_task import train
from needle_task.slm.thesis_backbones import AttentionConfig, BackboneConfig
from needle_task.slm.thesis_benchmark_models import ExecutionConfig, ScorerConfig, build_grouped, LaLTEEvaluation, NativeEvaluation, HOLAEvaluation
from needle_task.slm.thesis_lalte import LaLTEBaseline, LaLTEScaling
from needle_task.slm.thesis_lalte_training import LaLTEBenchmarkTraining


def exact_fields(value, names, label):
    if type(value) is not dict or set(value) != set(names):
        raise ValueError(f'{label} requires exactly {sorted(names)}')


def backbone_config(values):
    values = dict(values)
    values['layer_types'] = tuple(values['layer_types'])
    values['attention'] = None if values['attention'] is None else AttentionConfig(**values['attention'])
    return BackboneConfig(**values)


def prepare(spec):
    fields = ('schema_version','benchmark_args','model','training','precision')
    exact_fields(spec,fields+(('execution',) if isinstance(spec,dict) and 'execution' in spec else ()),'Run spec')
    if spec['schema_version'] != 1 or spec['precision'] != 'fp32_native_bf16':
        raise ValueError('Require schema1 and the selected FP32/native-BF16 precision policy')
    if type(spec['benchmark_args']) is not list or not all(isinstance(s,str) for s in spec['benchmark_args']):
        raise ValueError('benchmark_args must be a list of CLI argument strings')
    args = train.parse_args(spec['benchmark_args'])
    if args.mkvt_auxiliary or args.attention_control != 'standard':
        raise ValueError('Thesis arms do not support these separate model interventions')
    if args.curriculum and args.stage_gate_source != 'validation':
        raise ValueError('This batch requires the selected --stage-gate-source validation')
    args.thesis_spec = json.dumps(spec,sort_keys=True,separators=(',',':'))
    model_spec,settings = spec['model'],spec['training']
    kind = model_spec['kind']
    if kind != 'grouped_ssa' and args.kv_dtype != 'float32':
        raise ValueError('--kv-dtype is the SSA K/V storage precision; other arms keep float32')
    execution = ExecutionConfig()
    if 'execution' in spec:
        if kind != 'grouped_ssa':
            raise ValueError('Explicit execution limits currently require grouped_ssa')
        exact_fields(spec['execution'],asdict(execution),'Execution limits')
        execution = ExecutionConfig(**spec['execution'])
    if args.equal_length_batches != (kind == 'lalte'):
        raise ValueError('This batch requires --equal-length-batches for laLTE only')
    native_config = None
    if kind == 'attention':
        exact_fields(model_spec,('kind','policy','capacity','window','sinks','tie_break'),'Attention model')
        exact_fields(settings,(),'Attention training')
        from needle_task.slm.thesis_attention_models import AttentionBaseline
        def factory(**kwargs):
            return AttentionBaseline(**{k:v for k,v in model_spec.items() if k != 'kind'},**kwargs)
        protocol = None
        args.model_factory = 'needle_task.slm.thesis_attention_models:AttentionBaseline'
    elif kind == 'hola':
        exact_fields(model_spec,('kind','source_root','config'),'HOLA model')
        exact_fields(settings,(),'HOLA training')
        from needle_task.slm.thesis_hola import HOLAConfig
        values = dict(model_spec['config'])
        values['backbone'] = backbone_config(values['backbone'])
        hola = HOLAConfig(**values)
        def factory(**kwargs):
            expected = (hola.backbone.vocab_size,hola.backbone.hidden_size,
                hola.backbone.intermediate_size,len(hola.backbone.layer_types),hola.pad_token_id)
            if expected != tuple(kwargs[k] for k in ('vocab_size','d_model','d_ff','n_layers','pad_id')):
                raise ValueError('HOLA configuration disagrees with benchmark vocabulary/reader dimensions')
            return HOLAEvaluation(hola,source_root=model_spec['source_root'])
        protocol = None
        args.model_factory = 'needle_task.slm.thesis_hola:CanonicalHOLA'
    elif kind == 'grouped_ssa':
        exact_fields(model_spec,('kind','membership','scorer','backbone'),'Grouped SSA model')
        exact_fields(settings,('ssa_options','group_schedule','distillation_reduction','preserve_soft_bias'),'SSA training')
        if settings['distillation_reduction'] != 'mean':
            raise ValueError('The selected grouped distillation reduction is mean')
        scorer = ScorerConfig(**model_spec['scorer'])
        native_config = None if model_spec['backbone'] is None else backbone_config(model_spec['backbone'])
        from experiments.token_train import parse_args as parse_ssa
        from needle_task.slm.thesis_grouped_training import GroupedTraining
        options = settings['ssa_options']
        if type(options) is not list or not all(isinstance(v,str) for v in options):
            raise ValueError('ssa_options must contain source SSA CLI arguments')
        # Common flags belong in one place; model fields belong in the model spec.
        forbidden = set(vars(args)) | {'scorer_dim','scorer_layers','scorer_age_gain',
                                     'scorer_pos_feats','score_norm','score_ema'}
        for token in options:
            if token.startswith('--'):
                key = token[2:].split('=')[0].replace('-','_')
                if key in forbidden or (key.startswith('no_') and key[3:] in forbidden):
                    raise ValueError(f'{token}: specify common/model options in their own spec fields')
        ssa = parse_ssa(options)
        for key,value in vars(args).items():
            if hasattr(ssa,key):
                setattr(ssa,key,value)
        ssa.curriculum_mem_chunks = ssa.curriculum_mem_chunks or None
        ssa.stage_gate_source = args.stage_gate_source
        ssa.equal_length_batches = args.equal_length_batches
        for key,value in dict(scorer_dim=scorer.dim,scorer_layers=scorer.layers,
            scorer_age_gain=scorer.age_gain,scorer_pos_feats=scorer.position_features,
            score_norm=scorer.score_norm,score_ema=scorer.score_ema).items():
            setattr(ssa,key,value)
        layers = args.n_layers if native_config is None else native_config.layer_types.count('full')
        groups = layers*(args.n_heads if model_spec['membership'] == 'head' else 1)
        if groups < 1:
            raise ValueError('No SSA membership groups')
        protocol = GroupedTraining(ssa,group_schedule=settings['group_schedule'],
            group_weights=torch.full((groups,),1/groups),preserve_soft_bias=settings['preserve_soft_bias'],
            **asdict(execution))
        def factory(**kwargs):
            return build_grouped(membership=model_spec['membership'],scorer=scorer,
                                 backbone=native_config,execution=execution,**kwargs)
        args.model_factory = 'needle_task.slm.thesis_benchmark_models:build_grouped'
    elif kind == 'lalte':
        exact_fields(model_spec,('kind','source_root','published_scale','scaling'),'laLTE model')
        if args.grad_checkpoint:
            raise ValueError('laLTE specs must not pass --grad-checkpoint; the published recipe trains without activation checkpointing')
        if 'initialization' in settings:
            exact_fields(settings,('initialization',),'laLTE training')
            if settings['initialization'] != 'first_batch':
                raise ValueError('Selected laLTE initialization requires first_batch')
        else:
            exact_fields(settings,('sequence_length',),'laLTE training')  # Fixed numerical fixtures.
        scaling = LaLTEScaling(**model_spec['scaling'])
        def factory(**kwargs):
            pairs = {'vocab_size':'vocab_size','pad_token_id':'pad_id','hidden_size':'d_model',
                     'intermediate_size':'d_ff','num_hidden_layers':'n_layers'}
            if any(getattr(scaling,key) != kwargs[other] for key,other in pairs.items()):
                raise ValueError('laLTE scaling disagrees with actual benchmark vocabulary/reader dimensions')
            return LaLTEEvaluation(LaLTEBaseline.from_scaled(model_spec['source_root'],
                scale=model_spec['published_scale'],scaling=scaling))
        protocol = LaLTEBenchmarkTraining(**settings)
        args.model_factory = 'needle_task.slm.thesis_lalte:LaLTEBaseline.from_scaled'
    elif kind == 'native':
        exact_fields(model_spec,('kind','backbone'),'Native model')
        exact_fields(settings,(),'Native benchmark training')
        native_config = backbone_config(model_spec['backbone'])
        def factory(**kwargs):
            expected = (native_config.vocab_size,native_config.hidden_size,native_config.intermediate_size,
                        len(native_config.layer_types))
            actual = tuple(kwargs[k] for k in ('vocab_size','d_model','d_ff','n_layers'))
            if expected != actual:
                raise ValueError('Native configuration disagrees with benchmark vocabulary/reader dimensions')
            return NativeEvaluation(native_config)
        protocol = None
        args.model_factory = 'needle_task.slm.thesis_backbones:ThesisBackboneLM'
    else:
        raise ValueError('Unsupported model kind; a paper primitive is not a complete benchmark arm')
    # The selective native policy is installed explicitly, never by casting weights.
    original_factory = factory
    if native_config is not None or kind == 'lalte':
        def factory(**kwargs):
            from needle_task.slm.thesis_native_precision import install_native_precision
            model = original_factory(**kwargs)
            reader = (model.baseline.reader if kind == 'lalte' else model.reader
                      if kind == 'native' else model.grouped.reader.backbone.reader)
            if kind == 'lalte':
                source_root = model_spec['source_root']
            else:
                import fla
                source_root = Path(fla.__file__).resolve().parent.parent
            policy = install_native_precision(reader,source_root=source_root,
                                              backend='lalte' if kind == 'lalte' else 'hola')
            model.precision_manifest = policy.manifest
            return model
    return args,factory,protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--print-resolved',action='store_true')
    # Sweep tooling reads the run identity from the command line; both must equal the spec's.
    parser.add_argument('--wandb-name',help='must equal the spec benchmark_args value')
    parser.add_argument('--wandb-project',help='must equal the spec benchmark_args value')
    cli = parser.parse_args()
    spec = json.loads(cli.spec.read_text())
    args,factory,protocol = prepare(spec)
    for key in ('wandb_name','wandb_project'):
        if getattr(cli,key) is not None and getattr(cli,key) != getattr(args,key):
            raise ValueError(f'--{key.replace("_","-")} on the command line differs from the spec')
    if cli.print_resolved:
        print(json.dumps(dict(arguments=vars(args),spec=spec),indent=2,sort_keys=True))
        return
    train.main(args=args,factory=factory,training=protocol)


if __name__ == '__main__':
    main()
