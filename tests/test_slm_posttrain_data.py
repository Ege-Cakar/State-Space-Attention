import json
import random

from needle_task.config import DataConfig
from needle_task.data import _generate_lm_vt


def test_mkvt_explicit_document_does_not_use_legacy_index_split():
    cfg=DataConfig(context_length=500,num_pairs=4,num_triggered=4,chain_length=1,
                   key_length=3,value_length=2,alias_query='name',query_predictability=1.)
    row=_generate_lm_vt(cfg,random.Random(3),documents=['a story about birds. '*40])
    assert row.source_offset==0 and row.sequence[row.answer_start:row.answer_end]==row.answer
    assert row.query.startswith('a') and len(row.answer)==2


def test_qa_split_uses_questions_not_distractor_rng():
    from needle_task.slm.posttrain_data import qa_pools
    train=[{'id':'a','query':'What  YEAR?','outputs':['1'],'context':['train']}]
    dev=[{'id':'b','query':'what year?','outputs':['1'],'context':['dev']},
         *[{'id':str(i),'query':f'question {i}','outputs':['x'],'context':['dev']} for i in range(10)]]
    pools=qa_pools(train,dev,seed=9,validation=3,test=4)
    assert [len(pools[k]) for k in ('train','validation','test')]==[1,3,4]
    assert all(row['id']!='b' for k in ('validation','test') for row in pools[k])
    assert not ({r['id'] for r in pools['validation']} & {r['id'] for r in pools['test']})


def test_qa_prompt_never_drops_required_documents_to_fit():
    import pytest
    from needle_task.slm.posttrain_data import qa_prompt
    class Tokenizer:
        def encode(self,text,add_special_tokens=False): return list(text.encode())
    row={'query':'why','outputs':['yes'],'context':['GOLD'],'more_context':[]}
    prompt=qa_prompt(row,['noise']*10,Tokenizer(),cap=100,reserve=5,
                     template='{context} Q:{query}',seed=1)
    assert 'GOLD' in prompt and len(prompt)+5<=100
    with pytest.raises(ValueError,match='gold'):
        qa_prompt(row,['noise'],Tokenizer(),cap=5,reserve=5,template='{context} Q:{query}',seed=1)


def test_language_holdout_skips_used_documents_and_exact_duplicates(tmp_path):
    from needle_task.slm.posttrain_language import language_holdout
    from needle_task.slm.data import TokenCorpus
    class Tokenizer:
        vocab_size,bos_token_id,eos_token_id=32,1,2
        def encode(self,text,add_special_tokens=False): return [3]*len(text)
    rows=[{'text':'past'},{'text':'truncated parent doc'},{'text':'PAST'},
          {'text':'fresh'},{'text':'next document'}]
    spec=dict(source_documents_consumed=2,tokenizer='fixture',tokenizer_revision='a'*40,
              dataset='fixture',dataset_revision='b'*40,split='train',seed=100,shuffle_buffer=0,text_field='text')
    result=language_holdout(tmp_path/'out',spec,Tokenizer(),rows=rows,minimum=10,blocked=set())
    corpus=TokenCorpus(tmp_path/'out',verify=True)
    assert corpus.manifest['examples']==2 and len(corpus.tokens)==22
    assert result['duplicates_skipped']==1 and result['last_document_complete']


def test_mkvt_gap_is_measured_before_query_not_answer():
    from needle_task.slm.posttrain_data import query_token_start
    class Tokenizer:
        def __call__(self,text,**kwargs):
            return {'offset_mapping':[(i,i+2) for i in range(0,len(text),2)]}
    assert query_token_start('abcdef?xyz=',Tokenizer())==3


def test_mkvt_semantic_identity_excludes_background():
    from needle_task.slm.posttrain_data import text_example
    cfg=DataConfig(context_length=500,num_pairs=4,num_triggered=4,chain_length=1,
                   key_length=3,value_length=2,alias_query='name',query_predictability=1.)
    rows=[_generate_lm_vt(cfg,random.Random(7),documents=[s*100])
          for s in ('A bright story. ','A gloomy story. ')]
    assert rows[0].sequence!=rows[1].sequence
    assert text_example(rows[0],'mkvt',0)['case_id']==text_example(rows[1],'mkvt',1)['case_id']


def test_ruler_semantic_identity_excludes_niah_background():
    from needle_task.slm.posttrain_data import ruler_case
    body='One of the special magic numbers for key is: 123. What are all the special magic numbers for key?'
    assert ruler_case({'input':'noise '+body},'niah_single_1')==ruler_case({'input':'essay '+body},'niah_single_1')


def test_ruler_semantic_identity_accepts_official_singular_query():
    from needle_task.slm.posttrain_data import ruler_case
    body=('One of the special magic numbers for apple is: 123.\n'
          'What is the special magic number for apple mentioned in the provided text?')
    assert ruler_case({'input':'noise '+body},'niah_single_1')==ruler_case({'input':'essay '+body},'niah_single_1')
