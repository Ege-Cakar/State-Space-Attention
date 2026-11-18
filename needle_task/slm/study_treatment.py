"""Strict, mutually exclusive SSA intervention registry; legacy defaults unchanged."""
TREATMENTS = {'control': (0., True), 'distill': (1., True)}


def policy(treatment):
    if treatment not in TREATMENTS:
        raise ValueError(f'Unknown SSA study treatment: {treatment!r}')
    return TREATMENTS[treatment]


def label(treatment):
    policy(treatment)
    return 'ssa-'+treatment


def validate_settings(settings):
    policy(settings['treatment'])
    if (type(settings.get('stop_after')) is not int or settings['stop_after'] != 1560
            or settings['arms'] != ['ssa_joint'] or settings['data_mode'] != 'all-fresh'
            or settings['resources']['ssa_joint']['gpus'] != 4):
        raise ValueError('Study requires an initial 1560-update pause, joint SSA, fresh data and four GPUs')


def apply(cfg, treatment):
    if treatment is None:
        return cfg
    weight, quota = policy(treatment)
    if (cfg['model']['architecture'] != 'ssa' or cfg['protocol']['refinement']['freeze_reader_steps']
            or cfg['max_steps'] != 6240 or cfg['soft_fraction'] != .1
            or cfg['protocol']['data_mode'] != 'all-fresh'):
        raise ValueError('Treatments require the unchanged joint full-refinement recipe')
    cfg['ssa_training']['distill_weight'] = weight
    cfg['protocol'].update(study_treatment=treatment, family_recovery_quota=quota, recipe=label(treatment))
    if cfg['wandb']:
        cfg['wandb']['name'] = label(treatment)
    return cfg


def expected_weight(cfg):
    protocol = cfg['protocol']
    treatment = protocol.get('study_treatment')
    weight, quota = policy(treatment) if treatment is not None else (0., False)
    actual = protocol.get('family_recovery_quota', False)
    if type(actual) is not bool or actual != quota:
        raise ValueError('Recovery quota differs from the registered treatment')
    if treatment is not None and (cfg['model']['architecture'] != 'ssa'
            or protocol['refinement']['freeze_reader_steps'] != 0):
        raise ValueError('Study treatments require joint SSA')
    return weight


def distillation_evidence(history, treatment):
    weight, _ = policy(treatment)
    soft = [row for row in history if row['phase'] == 'soft']
    hard = [row for row in history if row['phase'] == 'hard']
    if (not soft or not hard
            or any(row['distillation_microbatches'] != 0 for row in hard)
            or (weight and not any(row['distillation_microbatches'] > 0 for row in soft))
            or (not weight and any(row['distillation_microbatches'] != 0 for row in soft))):
        raise ValueError('Actual soft/hard distillation evidence does not match treatment')
