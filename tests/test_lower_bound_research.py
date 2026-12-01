from dataclasses import replace
from hybrid_qcs.cleanup.lower_bound_research import (
    t1, margins, impossible, completions, factor, phase, stream, STRUCTURED, study)
from hybrid_qcs.cleanup.bnn_amplitude_study import CASES

def test_t1_scope():
    assert t1(8,4,8)['domain_size']==163
    assert not t1(5,2,5)['radius_assumption']

def test_t2_and_t3():
    case=STRUCTURED
    domain=tuple(x for x in range(1<<case.n) if x.bit_count()<=case.radius)
    assert impossible(margins(case),7,case.n,case.radius)
    c=completions(case,domain)
    assert c['quadratic_by_margin']
    assert c['valid'][0][0]==2
    for b in (1,2):
        measured=stream(case,c['valid'][0],b,True)
        coherent=stream(case,c['valid'][0],b,False)
        assert measured['certified'] and coherent['certified']
        assert measured['phase_batches']==(2+b-1)//b
        assert measured['passes']==measured['phase_batches']+1
        assert coherent['passes']==2*coherent['phase_batches']
        assert measured['resources']['measurements']==4
        assert measured['resources']['t_count']<=coherent['resources']['t_count']

def test_existing_bnns():
    for case in CASES:
        assert study(case)['status'] in ('certified_minimum_rank_streaming_menu','no_quadratic_completion')

def test_restricted_activation_and_measured_erase():
    case=STRUCTURED
    domain=tuple(x for x in range(1<<case.n) if x.bit_count()<=case.radius)
    comp=completions(case,domain)['valid'][0]
    for b in (1,2):
        m=stream(case,comp,b,True,True,True)
        c=stream(case,comp,b,False,True,True)
        assert m['certified'] and c['certified']
        assert m['parity_measurements']==4
        assert m['resources']['measurements']>4
        assert m['tau']==16
        assert m['resources']['t_count']<=c['resources']['t_count']
