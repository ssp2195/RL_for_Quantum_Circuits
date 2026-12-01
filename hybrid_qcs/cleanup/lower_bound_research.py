"""T1--T3: exact finite activation-completion and parity-streaming frontier.

T1 is a worst-case diagnostic, never an instance-specific pruning bound.
T2 uses first-layer +/-1 threshold margins. T3 searches a bounded grammar,
not globally optimal Clifford+T circuits. Small-instance truth tables are
used for evaluator compilation and independent verification, not scalability claims.
"""
from dataclasses import dataclass, replace
from itertools import combinations
from math import comb, sqrt, log2, ceil
import argparse
import json
from pathlib import Path

from .bnn_amplitude_study import CASES, BNNCase, predict, bnn_result
from .general_boolean import BooleanPhaseProblem, compile_boolean_phase
from .phase_protocol import PhaseProtocol, verify_phase
from .ir import Instruction, ResourceState, append_event, instructions

def bits(mask):
    return tuple(i for i in range(mask.bit_length()) if mask >> i & 1)

def parity(x):
    return x.bit_count() & 1

def t1(n, r, q):
    if not 0 <= r <= n or q < n or n < 1:
        raise ValueError('invalid domain or width')
    size = sum(comb(n, i) for i in range(r+1))
    return dict(domain_size=size, total_qubits=q, radius_assumption=r >= 3,
                t_scaling=max(sqrt(size), size/q), gate_scaling=size/log2(max(q,2)),
                scope='asymptotic worst-case proxy; unknown constants; not instance bound',
                matching_upper='candidate BCH/dirty SelectSwap upper bound, not implemented')

def layer(case, x):
    z = tuple(2*(x >> i & 1)-1 for i in range(case.n))
    return sum((sum(w*v for w,v in zip(row,z))+b >= 0) << j
               for j,(row,b) in enumerate(zip(case.weights[0],case.biases[0])))

def margins(case):
    z = tuple(2*(case.reference >> i & 1)-1 for i in range(case.n))
    result = []
    for row,b in zip(case.weights[0],case.biases[0]):
        if any(abs(w) != 1 for w in row):
            # Zero weights are allowed for disjoint receptive fields.
            if any(w not in (-1,0,1) for w in row):
                raise ValueError('T2 requires unit or zero weights')
        score = sum(w*v for w,v in zip(row,z))+b
        direction = -1 if score >= 0 else 1
        d = score//2+1 if score >= 0 else (-score+1)//2
        favorable = sum(1 << i for i,(w,v) in enumerate(zip(row,z))
                        if -w*v == direction)
        result.append((d,favorable))
    return tuple(result)

def impossible(margin, subset, n, r):
    entries = [margin[j] for j in bits(subset)]
    counts = sorted((sum(p >> i & 1 for _,p in entries) for i in range(n)), reverse=True)
    return sum(d for d,_ in entries) > sum(counts[:r])

def downstream(case, deviation):
    nominal = layer(case,case.reference)
    z = tuple(2*((nominal ^ deviation) >> j & 1)-1
              for j in range(len(case.weights[0])))
    for weights,biases in zip(case.weights[1:],case.biases[1:]):
        z = tuple(1 if sum(w*v for w,v in zip(row,z))+b >= 0 else -1
                  for row,b in zip(weights,biases))
    return int(z[0] == 1) ^ predict(case,case.reference)

def phase(y, linear, edges):
    return parity(y & linear) ^ (sum((y & (1<<i | 1<<j)) == (1<<i | 1<<j)
                                    for i,j in edges) & 1)

def factor(m, edges):
    """Alternating GF(2) elimination. Return rank/2 symplectic pairs."""
    rows = [0]*m
    for i,j in edges:
        rows[i] ^= 1<<j
        rows[j] ^= 1<<i
    pairs = []
    while any(rows):
        i = next(i for i,row in enumerate(rows) if row)
        j = bits(rows[i])[0]
        left,right = rows[j],rows[i]
        pairs.append((left,right))
        for k in range(m):
            if left >> k & 1: rows[k] ^= right
            if right >> k & 1: rows[k] ^= left
    return tuple(pairs)

def completions(case, domain):
    """Exact exhaustive rank certificate for a deliberately bounded feature set."""
    m = len(case.weights[0])
    columns = tuple(combinations(range(m),2))
    if m+len(columns) > 20:
        raise ValueError('quadratic completion exceeds exact enumeration limit')
    margin = margins(case)
    eliminated = tuple(s for s in range(1,1<<m)
                       if impossible(margin,s,case.n,case.radius))
    # T2 truncated finite differences: if all triples impossible, all higher
    # products vanish. Only O(m^2) downstream evaluations are necessary.
    triples = tuple(sum(1<<j for j in s) for s in combinations(range(m),3))
    quadratic_certified = all(s in eliminated for s in triples)
    seed = None
    if quadratic_certified:
        linear = sum(downstream(case,1<<j)<<j for j in range(m))
        edges = tuple((i,j) for i,j in columns
                      if (1<<i | 1<<j) not in eliminated and
                      downstream(case,1<<i | 1<<j) ^ (linear>>i&1) ^ (linear>>j&1))
        seed = (linear,edges)
    nominal = layer(case,case.reference)
    reachable = {layer(case,x)^nominal:predict(case,x)^predict(case,case.reference)
                 for x in domain}
    if seed is not None and any(phase(y,*seed)!=g for y,g in reachable.items()):
        raise AssertionError('T2 finite difference witness failed')
    valid = []
    for word in range(1<<(m+len(columns))):
        linear = word & ((1<<m)-1)
        edges = tuple(e for k,e in enumerate(columns) if word>>(m+k)&1)
        if all(phase(y,linear,edges)==g for y,g in reachable.items()):
            pairs = factor(m,edges)
            corrected = linear
            for left,right in pairs: corrected ^= left & right
            # Verify decomposition including diagonal terms.
            assert all(phase(y,linear,edges)==(parity(y&corrected)^
                       (sum(parity(y&l)*parity(y&r) for l,r in pairs)&1))
                       for y in range(1<<m))
            valid.append((len(pairs),linear,edges,corrected,pairs))
    return dict(eliminated=eliminated, quadratic_by_margin=quadratic_certified,
                seed=seed, reachable_count=len(reachable), valid=tuple(sorted(valid)))

@dataclass(frozen=True)
class Frontier:
    """Existing persistent protocol DAG with resource ledger and correction state."""
    tail: object
    resource: ResourceState
    pending: tuple = ()  # (measurement outcome, linear feature mask)
    live: tuple = ()
    remaining: tuple = ()
    next_outcome: int = 0

    def add(self, problem, op):
        return replace(self,tail=append_event(self.tail,op,'and4'),
                       resource=self.resource.append(op,'and4',problem))

def restricted_table(case, value):
    """Unique degree<=r perturbation ANF, re-expressed in original x."""
    coeff=[0]*(1<<case.n)
    for e in range(1<<case.n):
        if e.bit_count()<=case.radius:
            coeff[e]=value(e^case.reference)
            sub=(e-1)&e
            if e:
                while True:
                    coeff[e]^=coeff[sub]
                    if not sub: break
                    sub=(sub-1)&e
    return tuple(sum(coeff[e] for e in range(1<<case.n)
                     if e&(x^case.reference)==e)&1 for x in range(1<<case.n))

def activation_tables(case, restricted=False):
    nominal=layer(case,case.reference)
    result=[]
    for j in range(len(case.weights[0])):
        def value(x): return (layer(case,x)^nominal)>>j&1
        table=restricted_table(case,value) if restricted else tuple(value(x) for x in range(1<<case.n))
        assert all(table[x]==value(x) for x in range(1<<case.n)
                   if (x^case.reference).bit_count()<=case.radius)
        result.append(table)
    return tuple(result)

def activation_anf(case, restricted=False):
    return tuple(BooleanPhaseProblem.from_truth_table('activation',table).target_polynomial
                 for table in activation_tables(case,restricted))

def evaluator(anf,n,target,scratch):
    """Exact coherent compute of y_j into a clean target, reusable AND scratch."""
    ops=[]
    for mask in sorted(anf):
        wires=bits(mask)
        if not wires:
            ops.append(Instruction('X',(target,),'prepare'))
        elif len(wires)==1:
            ops.append(Instruction('CX',(wires[0],target),'prepare'))
        else:
            chain=[]
            for k in range(len(wires)-1):
                controls=wires[:2] if k==0 else (scratch+k-1,wires[k+1])
                chain.append(Instruction('AND',(*controls,scratch+k),'prepare'))
            ops.extend(chain)
            ops.append(Instruction('CX',(scratch+len(chain)-1,target),'prepare'))
            ops.extend(Instruction('UNAND',op.wires,'prepare') for op in reversed(chain))
    return tuple(ops)

def inverse(ops):
    return tuple(Instruction({'AND':'UNAND','UNAND':'AND'}.get(op.kind,op.kind),
                             op.wires,'prepare') for op in reversed(ops))

def stream(case, completion, b, measured, restricted=False, activation_measured=False):
    s,linear,edges,corrected,pairs=completion
    if b < 1:
        raise ValueError('positive batch budget required')
    n=case.n
    tables=activation_tables(case,restricted)
    full=tuple(phase(sum(table[x]<<j for j,table in enumerate(tables)),linear,edges)
               for x in range(1<<n))
    assert all(full[x] == (predict(case,x)^predict(case,case.reference))
               for x in range(1<<n) if (x^case.reference).bit_count()<=case.radius)
    problem=BooleanPhaseProblem.from_truth_table(case.name+'-completion',full)
    anfs=tuple(BooleanPhaseProblem.from_truth_table('activation',table).target_polynomial for table in tables)
    count=min(b,s)*2
    scratch=n+count+1
    direct=tuple(len(a)==1 and next(iter(a)).bit_count()==2 for a in anfs)
    aux=max((max(0,k.bit_count()-1) for a,d in zip(anfs,direct) if not d for k in a),default=0)
    width=scratch+aux
    target=n+count
    evs=tuple((Instruction('AND',(*bits(next(iter(a))),target),'prepare'),)
              if d else evaluator(a,n,target,scratch) for a,d in zip(anfs,direct))
    # Compute and erase each activation, with all temporary AND costs included.
    tau=sum((1 if d and activation_measured else 2)*sum(4 for op in ev if op.kind in ('AND','UNAND'))
            for ev,d in zip(evs,direct))
    node=Frontier(None,ResourceState.zero(width),remaining=pairs)
    passes=0
    def emit(op):
        nonlocal node
        node=node.add(problem,op)
    def run_pass(registers, corrections, lin=0):
        nonlocal passes, node
        passes+=1
        for j,ev in enumerate(evs):
            if not (lin>>j&1 or any(mask>>j&1 for _,mask in registers+corrections)):
                continue
            if not direct[j]: emit(Instruction('ALLOC',(target,),'prepare'))
            for op in ev: emit(op)
            for q,mask in registers:
                if mask>>j&1: emit(Instruction('CX',(target,q),'prepare'))
            if lin>>j&1: emit(Instruction('Z',(target,),'consumer'))
            for outcome,mask in corrections:
                if mask>>j&1: emit(Instruction('Z',(target,),'consumer',guard=outcome))
            if direct[j] and activation_measured:
                outcome=node.next_outcome
                emit(Instruction('MX',(target,),f'activation_measure_{outcome}',outcome=outcome))
                emit(Instruction('CZ',ev[0].wires[:2],f'activation_correct_{outcome}',guard=outcome))
                node=replace(node,next_outcome=outcome+1)
            else:
                for op in inverse(ev): emit(op)
                if not direct[j]: emit(Instruction('FREE',(target,),'prepare'))
    while node.remaining:
        batch=node.remaining[:b]
        regs=tuple((n+k,mask) for k,mask in enumerate(mask for pair in batch for mask in pair))
        node=replace(node,live=regs)
        for q,_ in regs: emit(Instruction('ALLOC',(q,),'prepare'))
        run_pass(regs,node.pending,corrected if passes==0 else 0)
        node=replace(node,pending=())
        for k in range(len(batch)):
            emit(Instruction('CZ',(n+2*k,n+2*k+1),'consumer'))
        if measured:
            for q,mask in regs:
                outcome=node.next_outcome
                emit(Instruction('MX',(q,),f'parity_batch_{passes}',outcome=outcome))
                node=replace(node,pending=node.pending+((outcome,mask),),next_outcome=outcome+1)
        else:
            run_pass(regs,())
            for q,_ in regs: emit(Instruction('FREE',(q,),'prepare'))
        node=replace(node,remaining=node.remaining[len(batch):],live=())
    if node.pending or not passes:
        run_pass((),node.pending,corrected if not passes else 0)
        node=replace(node,pending=())
    protocol=PhaseProtocol(problem.digest,width,instructions(node.tail),'T3_stream_'+str(measured))
    checked=verify_phase(problem,protocol)
    if not checked['valid']: raise AssertionError(checked)
    resources=checked['resources']
    batches=ceil(s/b)
    assert resources['peak_aux'] <= 2*b+1+aux
    assert resources['t_count'] <= (batches+1 if measured else max(1,2*batches))*tau
    parity_measurements=sum(op.kind=='MX' and op.stage.startswith('parity_batch_') for op in protocol.ops)
    assert parity_measurements <= 2*s
    assert resources['measurements'] >= parity_measurements
    assert resources == node.resource.report()
    return dict(b=b,rank=2*s,phase_batches=batches,passes=passes,tau=tau,
                evaluator_aux=1+aux,measured=measured,restricted_evaluator=restricted,
                activation_measured=activation_measured,parity_measurements=parity_measurements,resources=resources,
                completion_linear=linear,completion_edges=edges,
                certified=True,protocol=protocol.payload())

KEYS=('peak_aux','t_count','cnot','native_gates','native_depth','t_depth','measurements','worst_case_ticks')
def pareto(rows):
    def dominates(a,b):
        x,y=a['resources'],b['resources']
        return all(x[k]<=y[k] for k in KEYS) and any(x[k]<y[k] for k in KEYS)
    return [a for a in rows if not any(dominates(b,a) for b in rows)]

def study(case, original=True):
    domain=tuple(x for x in range(1<<case.n) if (x^case.reference).bit_count()<=case.radius)
    result=completions(case,domain)
    # Independently verify all eliminated products over the small test domain.
    nominal=layer(case,case.reference)
    assert all((layer(case,x)^nominal)&mask != mask for x in domain for mask in result['eliminated'])
    valid=result.pop('valid')
    baseline=bnn_result(case)['ancilla_first_menu'] if original else None
    # Fair generic baseline: same partial-domain specification with the
    # canonical truncated perturbation ANF, transformed to original x.
    vals=[0]*(1<<case.n)
    for e in range(1<<case.n):
        if e.bit_count()<=case.radius:
            vals[e]=predict(case,e^case.reference)^predict(case,case.reference)
            for sub in range(e):
                if sub&e==sub: vals[e]^=vals[sub]
    truth=tuple(sum(vals[e] for e in range(1<<case.n) if e&(x^case.reference)==e)&1
                for x in range(1<<case.n))
    assert all(truth[x]==predict(case,x)^predict(case,case.reference) for x in domain)
    generic=BooleanPhaseProblem.from_truth_table(case.name+'-partial-anf',truth)
    nonlinear=sum(m.bit_count()>=3 for m in generic.target_polynomial)
    endpoints=[]
    for mode in ('measured','direct'):
        p=compile_boolean_phase(generic,(mode,)*nonlinear)
        v=verify_phase(generic,p)
        assert v['valid'],v
        endpoints.append(dict(mode=mode,resources=v['resources']))
    candidates=[]
    if valid:
        rank=2*valid[0][0]
        # All minimum-rank completions, all batch widths and both cleanup modes.
        for comp in valid:
            if 2*comp[0]!=rank: break
            for b in range(1,max(1,comp[0])+1):
                for measured in (True,False):
                    for restricted in (False,True):
                        candidates.append(stream(case,comp,b,measured,restricted))
                        if any(len(a)==1 and next(iter(a)).bit_count()==2 for a in activation_anf(case,restricted)):
                            candidates.append(stream(case,comp,b,measured,restricted,True))
        assert all(c['phase_batches']==ceil(rank/(2*c['b'])) for c in candidates)
    else: rank=None
    frontier=pareto(candidates)
    for c in frontier: c.pop('protocol')
    # T2 rank-zero completion: no need to materialize the activation outputs.
    # Compile the XOR of their ANFs directly using the unchanged native backend.
    direct_phase=[]
    if rank==0:
        for comp in valid:
            if comp[0]: break
            for restricted in (False,True):
                tables=activation_tables(case,restricted)
                truth2=tuple(sum(tables[j][x] for j in bits(comp[1]))&1
                             for x in range(1<<case.n))
                assert all(truth2[x]==predict(case,x)^predict(case,case.reference) for x in domain)
                p=BooleanPhaseProblem.from_truth_table(case.name+'-linear-completion',truth2)
                k=sum(m.bit_count()>=3 for m in p.target_polynomial)
                for mode in ('direct','measured'):
                    pr=compile_boolean_phase(p,(mode,)*k)
                    v=verify_phase(p,pr)
                    assert v['valid'],v
                    pr.persistent_tail()
                    direct_phase.append(dict(mode=mode,restricted_evaluator=restricted,resources=v['resources']))
        direct_phase=pareto(direct_phase)
    return dict(name=case.name,n=case.n,radius=case.radius,t1=t1(case.n,case.radius,case.n),
                t2=result,minimum_completion_rank=rank,completion_count=len(valid),
                candidates=len(candidates),streaming_pareto=frontier,t2_direct_linear_pareto=direct_phase,
                original_full_cube_baseline=baseline,restricted_anf_baselines=endpoints,
                status='certified_minimum_rank_streaming_menu' if valid else 'no_quadratic_completion')

STRUCTURED=BNNCase('S4','Four disjoint two-bit AND activations; output threshold two',4,
    (tuple(tuple(1 if i//2==j else 0 for i in range(8)) for j in range(4)),
     ((1,1,1,1),)), ((-2,)*4,(1,)))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[study(c) for c in CASES]+[study(STRUCTURED,False)]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rows,indent=2)+'\n')
    for row in rows:
        print(json.dumps(row,sort_keys=True))

if __name__=='__main__':
    main()
