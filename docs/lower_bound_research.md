# Lower-bound research (T1–T3)

Source: bnn-amplitude-oracle-study-20261103, 742530a. Implements an experimental finite small-instance grammar. T1 reports the asymptotic worst-case scaling proxies, not numerical lower bounds, and does not prune BNN instances. The candidate BCH/SelectSwap matching upper construction is not implemented or proved here.

T2 computes exact threshold margins, certifies impossible activation products, and builds a finite-difference quadratic seed if all triples are impossible. Exact small-domain enumeration then checks quadratic completions and certifies minimum rank. No quadratic completion is reported as inapplicable, not forced.

T3 uses the existing persistent protocol DAG, native HybridState blocks, resource ledger and symbolic all-branch certifier. ALLOC/FREE annotate clean lifetimes (zero gates); X is lowered through the existing native word. Streaming evaluates one activation at a time using a coherent ANF evaluator, retains at most 2b parity registers, measures them and defers linear byproducts to the next activation pass. Both coherent and measured variants are compared for all minimum-rank completions and batch widths. All costs of computing and erasing the activation are included. The finite grammar does not establish global optimality or include trained RL ranking. Minimum rank is not necessarily minimum gate count outside this menu.

The independent full-cube verifier certifies the selected completion on every measurement history; the benchmark separately checks its agreement with the original predicate on the Hamming ball. Outside the ball the new oracle may differ; compatible state preparation is required. Existing B1–B3 full-cube oracle results are retained; a same-domain generic ANF baseline is also reported. S4 is a synthetic separating instance exercising two batches. State preparation/reflection and classical preprocessing costs are not included. Truth-table enumeration is suitable only for small benchmarks, not a claim of scalable BNN verification.

Run: python -m hybrid_qcs.cleanup.lower_bound_research --output /tmp/lower-bound-results.json
