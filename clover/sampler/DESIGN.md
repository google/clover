# Clover Diverse Input Sampler Design

This document describes the architecture, algorithms, and design trade-offs of
the Clover diverse input sampler (`/clover/sampler`), an
op-agnostic test-input generator that produces constraint-valid, combinatorially
diverse fuzzer samples directly from compiled Clover IR.

## 1\. Motivation & Design Goals

Given an operation's Clover verifier specification, `Z3InputGenerator` in
`/clover/z3_emitter` translates the verifier's assertions
into SMT constraints and queries Z3 for satisfying models. Its built-in
`Z3InputGenerator.next()` iterator performs plain satisfiability checking plus
whole-model blocking (`Not(And(v_1 == m_1, ..., v_k == m_k))` via
`domain.value_differs_from_model`; the earlier prototype sampler inside
`z3_emitter` has been retired, leaving `/clover/sampler` as
Clover's sole diversity and negative-input sampler). While Z3 guarantees
validity, asking an SMT solver for multiple solutions via whole-model blocking
produces heavily clustered inputs:

*   **Path-of-least-resistance bias:** Z3's arithmetic and datatype heuristics
    gravitate toward the smallest valid rank, degenerate dimensions of `0` or
    `1`, and the first declared enum or element-type variant.

*   **Minimal-perturbation enumeration:** Blocking a single satisfying model
    only requires Z3 to change *one* leaf variable—typically incrementing a
    single dimension from `1` to `2` while leaving every enum mode, element
    type, optional presence flag, and rank identical across dozens of samples.

Prior approaches sit at two expensive extremes:

1.  **Handwritten per-op generators** (such as individual `*_op_fuzzer.py` files
    in legacy handwritten fuzzers), which require hundreds of lines of custom imperative
    constraint logic per operation and typically sample only a narrow slice of
    the valid input space.

2.  **Per-op ML generative models**, which achieve diversity but introduce
    substantial training, maintenance, and runtime overhead.

The `sampler` package (`DiverseSampler` and `NegativeSampler`) achieves wide
structural, categorical, and numerical coverage without ML training or per-op
custom code, guided by four core requirements:

*   **Zero per-op code:** Accept only a compiled Clover IR module (as emitted by
    `cloverc`) and a target operation name.

*   **100% Clover constraint validity:** Every emitted sample must satisfy all
    assertions in the operation's Clover IR verifier.

*   **Combinatorial and boundary diversity:** Systematically cover structural
    shapes (unranked, 0-D, multi-dimensional, optional attributes), categorical
    modes (enums, element types), numerical boundary regimes (`0`, `1`, `2^k`,
    `2^k ± 1`, negative offsets), and multi-variable interactions.

*   **Lightweight execution, deterministic within a process:** Generate diverse
    suites in milliseconds per sample using incremental Z3 assumption scopes,
    deterministic `rlimit` budgets, and seeded pseudo-random number generation.

-----

## 2\. High-Level Architecture

```mermaid
flowchart TD
  IR["Compiled Clover IR (.clover.mlir)"] --> Z3Gen["Z3InputGenerator (z3_emitter)"]
  Z3Gen --> Schema["Causal Schema & Domain Axioms (schema.py)"]
  Schema --> Prefix["Tiered Pairwise Prefix (buckets.py, sampler_engine.py)"]
  Prefix --> Solve["Two-Tier Unsat-Core Completion (sampler_engine.py)"]
  Solve -->|"Valid Model"| Record["Block Model & Update Coverage (sampler_engine.py)"]
  Record -->|"Next Sample"| Prefix
  Record --> CoreOut["Dialect-Neutral JSONL & MLIR Specs (sampler.py, testing/mlir_bridge.py, diverse_sampler_main.py)"]
```

At a high level, `DiverseSampler` in [sampler.py](sampler.py) and
`NegativeSampler` in [negative_sampler.py](negative_sampler.py) compose a
shared `SamplingEngine` in [sampler_engine.py](sampler_engine.py) that replaces
naive model enumeration with four lightweight mechanisms:

1.  **Causal priority tiers with within-tier shuffling ([schema.py](schema.py),
    [sampler_engine.py](sampler_engine.py)):** Decision variables are organized
    from high-level structural gates (`optional`, `is_ranked`, `rank`) down to
    categorical modes (`enum`, `element_type`) and leaf numbers (`dimensions`,
    `attributes`), so structural and mode choices govern leaf dimensions rather
    than leaf dimensions dictating high-level modes. Within each tier, peer
    variables are uniformly shuffled on every attempt to eliminate struct-field
    declaration-order bias.

2.  **Boundary-aware semantic buckets ([buckets.py](buckets.py)):** Unbounded
    integer and floating-point domains are partitioned into a compact set of
    compiler-meaningful equivalence classes (`ZERO`, `ONE`, `POW2`,
    `POW2_NEIGHBOR`, `SMALL`, `LARGE`, negative ranges, `DYNAMIC`), while enums
    and element types remain exact 1-to-1 buckets.

3.  **Lazy pairwise (t = 2) coverage guidance
    ([sampler_engine.py](sampler_engine.py), [metrics.py](metrics.py)):**
    Before each solver call, the sampler greedily selects target buckets that
    maximize *unseen pairs* of variable buckets across the emitted suite,
    steering exploration toward untested combinations of modes, ranks, dtypes,
    and shape regimes.

4.  **Two-tier unsat-core relaxation
    ([sampler_engine.py](sampler_engine.py)):** Each proposed variable carries
    *two* revocable Z3 assumption switches: a coarse bucket constraint
    (`Tier 1`) and a uniformly sampled concrete value inside that bucket
    (`Tier 2`). When random concrete numbers clash with exact shape equations
    (such as convolution or pooling output-size formulas), Z3's `unsat_core()`
    identifies the conflicting switches and the sampler drops specific numbers
    (`Tier 2`) *before* dropping bucket ranges (`Tier 1`).

-----

## 3\. Core Mechanisms

### 3.1 Causal Decision Schema & Priority Tiers

`build_schema` in [schema.py](schema.py) introspects `Z3InputGenerator.inputs`
and flattens nested Clover `value` (`!clover.value<T>`), `struct`, `tensor`,
`optional`, and bounded `list` values into an `OpSchema` of `Variable`
descriptors (unwrapping `ValueType` wrapping `tensor`/`shaped`/`runtime_type`
into the same canonical paths, adding an untagged scalar `<name>.is_scalar` /
`<name>.type` path for `ValueType(RuntimeType())` when
`allow_runtime_scalars=True`, default `False`), emitting `<name>.type`
(`TENSOR_ELEM_TYPE`) for scalar/element `ValueType`s with `allow_string=True`
for `!clover.value<!clover.string>` as well as `RuntimeType`/`AnyType` when
`str` is declared and `allow_parameterized_quantized=True` for both
parameterized and unparameterized `QuantizedType`, and recursing through bounded
list elements directly into their scalar or composite element `VariableKind`s
rather than introducing a separate `SEQUENCE_ELEM` kind). Each `Variable`
records its canonical path (e.g., `input.is_ranked`, `len(input.shape)`,
`input.element_type`, `input.shape[2]`, `padding_amount.is_some`), its semantic
`VariableKind`, its underlying Z3 expression, its tuple of symbolic Z3 boolean
`guards`, and its ordered `gate_conditions` (`(gate_path, required_state)` pairs
recording every enclosing `OPTIONAL_IS_SOME`, `TENSOR_IS_RANKED`, `TENSOR_RANK`,
or `SEQUENCE_LEN` parent gate so `is_structural_gate_inactive` evaluates
structural gating directly without path-string heuristics).

Before sampling begins, `add_domain_axioms` asserts evaluation-time domain
bounds on the solver:

*   **Closed-world sorts and `TENSOR_ELEM_TYPE` / `RuntimeType` axioms:**
    `z3_emitter` already models Clover enums (`domain.create_enum_sort`) and
    `TypeMetaSort` (`z3_emitter/types.py`) as closed Z3 algebraic `Datatype`
    sorts, and enforces declared integer bit-width and `ShapedType` invariants
    via `domain.domain_constraints` (even when `assert_verifier=False`).
    `add_domain_axioms` therefore leaves `ENUM` variables untouched, asserts
    `schema.runtime_tag_axioms` constraining `RuntimeType` sort tags and
    unwrapping, and restricts `TENSOR_ELEM_TYPE` variables according to
    `SamplerConfig.restrict_elem_types_to_declared` (default `True`): when
    `True`, element types are restricted to their concrete declared non-`String`
    `TypeMetaSort` constructors (or `String` when `allow_string=True`,
    excluding abstract `Any` and `NoneType`); when `False` (used by negative
    sampling and differential corpus generation so element-type assertions stay
    violable), undeclared renderable dtypes are permitted while still excluding
    `Any`, `Float(ANY)`, `NoneType`, `List`, `Nominal`, and (unless
    `allow_string=True`) `String`, and collapsing `Quantized` to
    `Quantized(Any, Any)` (unless `allow_parameterized_quantized=True`) for
    injective MLIR rendering.

*   **Evaluation-time rank, sequence, and shape caps:** Enforces `TENSOR_RANK`
    (`[0, max_rank]` or per-path bound) and `SEQUENCE_LEN` (`[0, max_seq_len]`
    or per-path bound), ties `z3.Contains(shape_seq, Unit(DYNAMIC_DIM))` to
    whether any active dimension equals `DYNAMIC_DIM` (`-(2**63)`), and lets
    callers enforce `static_shapes_only`, per-dimension bounds (`min_dim`,
    `max_dim`), and total static tensor element-count caps (`max_tensor_size`)
    without modifying the Clover specification. `max_dim` defaults to
    `DEFAULT_MAX_DIM = 1024` in `SamplerConfig` and `--max_dim=1024` in
    `diverse_sampler_main.py`, and can be disabled (`None` in `SamplerConfig` or
    `--max_dim <= 0` on the CLI) when unbounded static dimensions are desired.
    In addition, `add_domain_axioms` skips the nonlinear
    `prod(dims) <= max_tensor_size` clause for rank `r` whenever
    `max_dim is not None and max_dim**r <= max_tensor_size`.

*   **Magnitude bounds for integers (`gen.bounds`):** `gen.bounds` keys on
    signed or signless integer variables act as symmetric magnitude bounds
    `[-B, B]` (intersected with the declared bit-width range in
    `Variable.int_bounds` and enforced in `add_domain_axioms` across both struct
    attributes and `constant_int_N` / `constant_ints_N` variables), whereas
    unsigned integers stay `[0, B]`.

During prefix proposal, `causal_tier` in [sampler_engine.py](sampler_engine.py)
assigns every `VariableKind` to one of five causal priority tiers:

| Tier | `VariableKind`s | Role in Prefix Proposal |
| :--- | :--- | :--- |
| **0** | `OPTIONAL_IS_SOME` | Decides whether optional tensors or attributes are present. |
| **1** | `TENSOR_IS_RANKED` | Decides whether active tensors are ranked or unranked (`tensor<*xT>`). |
| **2** | `SEQUENCE_LEN`, `TENSOR_RANK` | Fixes tensor ranks and list lengths, gating per-axis dimensions and elements. |
| **3** | `BOOL`, `ENUM`, `TENSOR_ELEM_TYPE` | Fixes op modes, flags, and operand/result element types. |
| **4** | `FLOAT`, `INTEGER`, `STRING`, `TENSOR_DIM` | Leaf numerical and string values (proposed with probability `_LEAF_PREFIX_PROB`). |

**Why causal tiers—and why shuffle within each tier?**

*   *Intentional top-down priority:* If a proposal asks for `pad = VALID` (Tier
    3) alongside `input.shape[2] = 2` and `kernel_y_dim = 5` (Tier 4), those
    choices conflict because `VALID` padding requires `input >= kernel`.
    Ordering Tier 3 before Tier 4 ensures unsat-core relaxation drops the leaf
    dimension rather than flipping `pad` away from `VALID`, preserving control
    over high-level op modes.

*   *Eliminating declaration-order bias:* Within a single tier (for example,
    `lhs.element_type` vs. `rhs.element_type` vs. `output.element_type` in Tier
    3), walking struct fields in fixed declaration order would cause the first
    declared field to systematically win conflicts when two fields must match.
    `propose_prefix` therefore sorts variables by
    `(causal_tier(v.kind), rng.random())`, strictly preserving
    parent-before-child gate evaluation while uniformly randomizing peer order
    on every attempt.

### 3.2 Boundary-Aware Semantic Buckets

Rather than treating every integer in `[-2^63, 2^63 - 1]` as an
undifferentiated domain, [buckets.py](buckets.py) maps continuous and large
discrete domains into semantic equivalence classes tailored to compiler and
hardware edge cases:

*   **`IntBucket` (`INTEGER`, `TENSOR_DIM`):**

    *   `DYNAMIC`: Clover's dynamic dimension sentinel
        (`clover_utils.DYNAMIC_DIM == -(2**63)`, formatted as `'?'`, used on
        `TENSOR_DIM` *only* when dynamic shapes are enabled; `-1` is **not**
        dynamic and maps to `MINUS_ONE`, while `-(2**63)` on scalar `INTEGER`
        variables maps to `NEG_LARGE`).
    *   `ZERO` (`0`), `ONE` (`1`), `MINUS_ONE` (`-1` for non-dimension integers
        such as negative axis indices).
    *   `POW2`: Exact powers of two (`2, 4, 8, 16, ...`), targeting tile, SIMD
        lane, and alignment boundaries.
    *   `POW2_NEIGHBOR`: Off-by-one neighbors `2^k ± 1`
        (`3, 5, 7, 9, 15, 17, ...`), targeting remainder loops and padding
        rounding bugs.
    *   `SMALL` (`[2, 16]` excluding `POW2` / `POW2_NEIGHBOR`) and `LARGE`
        (`> 16` excluding `POW2` / `POW2_NEIGHBOR`; because
        `_SMALL_INT_MAX = 16` and `17 = 2^4 + 1` is `POW2_NEIGHBOR`, the
        smallest integer in `LARGE` is `18`).
    *   `NEG_SMALL` (`[-16, -2]`) and `NEG_LARGE` (`< -16`, including
        `INT64_MIN` on scalar `si64` `INTEGER` variables), exercising
        cropping/padding offsets and signed attributes.

*   **`FloatBucket` (`FLOAT`):** `ZERO` (`0.0`), `ONE` (`1.0`), `MINUS_ONE`
    (`-1.0`), `UNIT_FRAC` (`(0.0, 1.0)`), `LARGE_POS` (`> 1.0`), and `NEGATIVE`
    (`< 0.0` excluding `-1.0`).

*   **Exact categorical and structural buckets (`Bucket(kind, value)`):** `BOOL`
    (`bool`), `ENUM` (`str`), `TENSOR_ELEM_TYPE` (`str`), `STRING` (`str`), and
    `TENSOR_RANK` / `SEQUENCE_LEN` (`int`) wrap each valid value directly in a
    strongly-typed `Bucket(kind, value)` dataclass without string prefixes.

Each bucket supports two operations:

1.  `bucket_to_z3_constraint`: Emits a quantifier-free Z3 formula constraining
    the variable's symbolic expression to lie inside that bucket. Tier 1 bucket
    predicates (`IntBucket.to_z3` and `IntBucket.classify`) partition each
    variable's effective `[low, high]` range exactly with no artificial Tier 1
    magnitude caps.

2.  `sample_concrete_value_from_bucket`: Uses the sampler's seeded PRNG to draw
    a concrete value inside that bucket. `SMALL`, `NEG_SMALL`, and singletons
    draw uniformly from their feasible members, while `LARGE`, `NEG_LARGE`,
    `POW2`, and `POW2_NEIGHBOR` use the 85%/15% core (`|v| <= 2^16`) / wide
    (`|v| > 2^16`) magnitude mixture. For `IntBucket.LARGE` (`> 16`) and
    `IntBucket.NEG_LARGE` (`< -16`), concrete values are drawn using a
    log-uniform bit-width mixture across octaves up to the variable's magnitude
    bound or snapping to type edges.

### 3.3 Lazy Pairwise (t = 2) Coverage Guidance

In compiler verification and lowering passes, defects frequently stem from the
interaction of *two* choices—such as `pool = ARGMAX` paired with `pad = CUSTOM`,
or `rank = 5` paired with a sub-byte element type `i4`.

*   **Why t = 2 (pairs) by default:** For a typical operation with V ≈ 25 active
    variables and B ≈ 8 buckets per variable, there are
    `C(25, 2) × 8² ≈ 19,200` bucket pairs, and each emitted sample covers
    `C(25, 2) = 300` pairs simultaneously. Over a fuzzer budget of 10–50
    samples, pairwise coverage rapidly saturates common pairs and actively
    pushes every subsequent sample toward novel combinations. By contrast,
    full-schema triples (t = 3) span over 10⁶ combinations, leaving candidate
    scores nearly flat at small sample budgets.

*   **Lazy seen-pair tracking (no upfront universe enumeration):** Enumerating
    all `C(V, 2) × B²` pairs upfront and checking feasibility in Z3
    would be prohibitively slow. Instead, `SamplingEngine` maintains only a hash
    set of pairs observed in emitted models so far (`_seen_pairs`), realized
    marginal bucket counts (`_realized_counts`), and Tier 1 unsat-core
    relaxation penalty counts (`_relaxed_penalties`). When choosing a bucket
    `tok` for variable `v_i` given the `i - 1` buckets `chosen` already
    selected in the current prefix, `SamplingEngine._choose_bucket` computes:

    $$
    S(v_i, b) = U(v_i, b) + \frac{1}{1 + C(v_i, b)} + \varepsilon,
    \qquad C(v_i, b) = \text{realized}(v_i, b) + \text{relaxed}(v_i, b)
    $$

    where `b` is candidate bucket `tok`, `U(v_i, b)` is the number of unseen
    pairs formed with `chosen`, `C(v_i, b)` combines realized marginal
    occurrences with Tier 1 relaxation penalties, and `ε ∈ [0, 0.05)`
    (`_JITTER_SCALE = 0.05`) is uniform random jitter. This requires only
    `O(i · |B_i|)` hash-set lookups per variable—roughly 2,500 lookups
    (under 0.5 ms in Python) per sample—with memory proportional solely to the
    samples generated.

*   **Ranked-tensor preference (`_RANKED_BIAS_PROB = 0.75`):** For
    `VariableKind.TENSOR_IS_RANKED`, once an unranked (`False`) sample has been
    realized at least once
    (`_realized_counts[(var.path, Bucket(VariableKind.TENSOR_IS_RANKED, False))] >= 1`)
    and `True` remains feasible, `_choose_bucket` selects `True` with
    probability `_RANKED_BIAS_PROB` (`0.75`) before pairwise scoring so suites
    spend most of their budget exploring ranked shapes and dimensions rather
    than degenerate unranked tensors.

*   **Algebraic slack via `_LEAF_PREFIX_PROB`:** Every structural and
    categorical variable (Tiers 0–3) is proposed on 100% of attempts, whereas
    Tier 4 leaf variables are proposed independently with probability
    `_LEAF_PREFIX_PROB` (`0.7`). Leaving \~30% of leaf variables unconstrained
    in the initial proposal gives exact functional equations (e.g.,
    `output.shape` as a function of `input.shape`, `kernel`, and `stride`) room
    to solve directly without forcing Z3 to discard the randomly drawn values on
    the remaining 70% of leaf inputs.

### 3.4 Two-Tier Unsat-Core Assumption Relaxation

Even with 30% leaf slack, independently chosen buckets and concrete numbers can
contradict an operation's Clover assertions (for example, choosing `pad = L2`
alongside `alpha.is_some = True` when L2 normalization forbids `alpha`, or
picking concrete dimensions that violate divisibility).

`SamplingEngine.complete_prefix` resolves contradictions inside a temporary
`solver.push()` / `solver.pop()` frame using Z3 *assumption literals* and
returns a `CompletionOutcome(model, num_repairs, base_status)`:

1.  **Assumption encoding:** For each decision `(var, tok, c_val)` at index `i`
    in attempt `attempt_id`:

    *   Create a **Tier 1 (bucket) switch** `__t1_{attempt_id}_{i}` and assert
        `Implies(__t1_{attempt_id}_{i}, bucket_to_z3_constraint(gen, var, tok))`.
    *   If `tok` is a multi-value numerical bucket (such as `POW2`, `SMALL`, or
        `LARGE`), also create a **Tier 2 (concrete value) switch**
        `__t2_{attempt_id}_{i}` and assert
        `Implies(__t2_{attempt_id}_{i}, variable_value_to_z3(gen, var, c_val))`.

2.  **Two-tier relaxation loop:** Configure the deterministic solver budget via
    `z3_utils.set_rlimit` and call `solver.check(*base_assumptions, *active)`.

    *   If `sat`, return `CompletionOutcome(model, num_repairs, z3.sat)`
        immediately (`num_repairs == 0` when the proposal succeeded on the first
        try).
    *   If `unknown` (including rlimit exhaustion), return
        `CompletionOutcome(None, num_repairs, z3.unknown)`.
    *   If `unsat`, filter `solver.unsat_core()` to active prefix switches:
        *   **Empty filtered core (`base_status = z3.unsat`):** The base solver
            constraints (plus `base_assumptions` and prior blocking clauses) are
            unsatisfiable regardless of prefix hints, allowing `DiverseSampler`
            and `NegativeSampler` to terminate early once the space is
            exhausted.
        *   **Case A — Tier 2 switches appear in the core:** On the first two
            repairs (`num_repairs < _BATCH_T2_DROP_AFTER_REPAIRS`), drop the
            *latest-ordered* Tier 2 switch `__t2` in the conflict core; if
            concrete leaf equations still conflict
            (`num_repairs >= _BATCH_T2_DROP_AFTER_REPAIRS`), batch-drop all Tier
            2 switches in the core while **keeping their Tier 1 bucket switches
            `__t1` active**. On the next iteration, Z3 is free to adjust the
            conflicting exact values to satisfy divisibility or shape equations,
            *while still remaining inside their target semantic buckets* (e.g.,
            still a power of two or still `LARGE`).
        *   **Case B — Only Tier 1 switches appear in the core:** Drop the
            latest-ordered Tier 1 switch `__t1_j` (and any paired `__t2_j`),
            increment `_relaxed_penalties[(var_j.path, tok_j)]` so the scorer
            does not repeatedly hammer a conditionally incompatible bucket
            without conflating penalties with realized coverage, and continue.
        *   If `num_repairs == max_relax_steps` is reached with active switches
            remaining, return `CompletionOutcome(None, num_repairs, None)`.

3.  **Guarded singleton infeasible-bucket pruning:** If an unsat core consists
    *solely* of `__t1_j` and `var_j`'s own active parent guards (`own_guards`),
    then `bucket_j` is unconditionally infeasible under the operation's Clover
    verifier (for example, `Bucket(TENSOR_RANK, 0)` on an op requiring
    `rank >= 1`, or a disallowed enum constant). The engine permanently removes
    `bucket_j` from `_feasible_buckets[var_j.path]` so future samples never
    waste solver calls on it. When other variables appear in the core, the
    fallback `solver.check(last_t1, *var.guards)` verifies whether `bucket_j`
    alone violates `var_j.guards`. To prevent solver bottlenecks, this check is
    bounded by `guard_check_rlimit` (default 1,000,000 rlimit, calibrated to
    about the measured p95 of 973,780 to keep the optional pruning check cheap;
    an `unknown` result simply means the bucket is not pruned) with
    `guard_check_timeout_ms` (default 180,000 ms) serving as a wall-clock
    watchdog against hangs, and memoizes non-`unsat` (`sat` or `unknown`)
    `(var.path, bucket)` pairs for the engine's lifetime. Checking `own_guards`
    is critical: when two tensors are coupled
    (`lhs.is_ranked == rhs.is_ranked`), a core of
    `{lhs.is_ranked == False, rhs.is_ranked == True}` reflects a *coupled*
    mismatch rather than `rhs.is_ranked == True` being globally impossible.

Once a satisfying model is found, `record_model` adds a blocking clause over the
active flat assignment so exact duplicates cannot recur, updates `_seen_pairs`
and `_realized_counts` from the model's *actual* realized values, and returns a
`SampleResult` (wrapped as an `InvalidSampleResult` in `NegativeSampler`).

### 3.5 Configuration & CLI Tunables

The sampler exposes its solver and search parameters through `SamplerConfig` in
[sampler_engine.py](sampler_engine.py) (re-exported by
[sampler.py](sampler.py), with numeric invariant validation in `__post_init__`)
and dialect-neutral command-line flags in
[diverse_sampler_main.py](diverse_sampler_main.py). Running the binary with
`--helpfull` prints the live default values:

| Knob | `SamplerConfig` field | CLI flag | Default | Effect |
| :--- | :--- | :--- | :--- | :--- |
| Allowed element types | `allowed_elem_types` | *(API only)* | `None` | Optional tuple of concrete Clover `ElementType`s overriding the default `TENSOR_ELEM_TYPE` domain |
| Attempts cap | `max_attempts_multiplier` | `--max_attempts_multiplier` | `sampler.DEFAULT_MAX_ATTEMPTS_MULTIPLIER` | Multiplier on `num_samples` for attempt budget |
| Evaluation bounds | *(passed via `bounds=`)* | `--z3_bound` | `[]` | Repeatable `<key>=<non-negative int>` Z3 evaluation bounds |
| Guard rlimit | `guard_check_rlimit` | `--guard_check_rlimit` | `sampler.DEFAULT_GUARD_CHECK_RLIMIT` | Deterministic Z3 rlimit for bucket-pruning guard checks |
| Guard timeout | `guard_check_timeout_ms` | `--guard_check_timeout_ms` | `sampler.DEFAULT_GUARD_CHECK_TIMEOUT_MS` | Z3 wall-clock watchdog for bucket-pruning guard checks |
| Max dimension | `max_dim` | `--max_dim` | `schema.DEFAULT_MAX_DIM` | Static tensor dim cap (`<= 0` disables) |
| Max rank | `max_rank` | `--max_rank` | `schema.DEFAULT_MAX_RANK` | Maximum tensor rank |
| Max relax steps | `max_relax_steps` | `--max_relax_steps` | `sampler.DEFAULT_MAX_RELAX_STEPS` | Max unsat-core relaxation steps per attempt |
| Max sequence length | `max_seq_len` | `--max_seq_len` | `schema.DEFAULT_MAX_SEQ_LEN` | Maximum length for list/sequence attributes |
| Max tensor elements | `max_tensor_size` | `--max_tensor_size` | `None` | Optional cap on static tensor element count |
| Min dimension | `min_dim` | `--min_dim` | `None` | Optional lower bound on static tensor dims |
| MLIR JSONL output | *(uses `mlir_bridge`)* | `--output_mlir_jsonl` | `''` | Optional path for dialect-generic `MlirOpSpec` JSONL |
| Negative mode | *(uses `NegativeSampler`)* | `--negative` | `False` | Synthesize verifier-violating negative samples |
| Raw JSONL output | *(uses `results_to_jsonl`)* | `--output_jsonl` | `''` | Optional path for raw sample JSONL (`stdout` if empty) |
| Random seed | `seed` | `--seed` | `sampler.DEFAULT_SEED` | PRNG seed for reproducible sampling (within a process; see §3.6 for cross-process caveats) |
| Restrict elem types | `restrict_elem_types_to_declared` | *(API only)* | `True` | Restrict `TENSOR_ELEM_TYPE` to declared dtypes (`False` allows undeclared renderable dtypes so dtype asserts stay violable) |
| Sample count | *(arg to `sample_suite`)* | `--num_samples` | `_DEFAULT_NUM_SAMPLES` | Number of samples to generate |
| Solver rlimit | `solver_rlimit` | `--solver_rlimit` | `sampler.DEFAULT_SOLVER_RLIMIT` | Deterministic Z3 rlimit per solver check |
| Solver timeout | `solver_timeout_ms` | `--solver_timeout_ms` | `sampler.DEFAULT_SOLVER_TIMEOUT_MS` | Z3 wall-clock watchdog per check |
| Static shapes | `static_shapes_only` | `--require_static_shapes` | `False` | Require ranked static tensor shapes |

`solver_rlimit` and `guard_check_rlimit` are configured via
`z3_utils.set_rlimit`, which sets `rlimit` and disables Z3's `smt.arith.nl.nra`
(`nlsat`) subsolver so rlimit-bounded nonlinear checks do not suffer Z3 4.16
child-rlimit starvation or spurious `'canceled'` exceptions (while keeping
Groebner, tangent, monotonicity, and branch-and-bound NLA active). They serve as
the binding deterministic limits guaranteeing machine-load-independent solver
termination and in-process reproducibility, while `solver_timeout_ms` and
`guard_check_timeout_ms` act strictly as wall-clock watchdogs against hangs.

### 3.6 Determinism and reproducibility

*   **Within one process:** Given the same `SamplerConfig` (`seed`,
    `solver_rlimit`, and `guard_check_rlimit`), compiled Clover IR, bounds, and
    Z3 build, both valid and negative sampling produce byte-identical suites
    independent of host CPU load. This guarantee is tested by
    `test_same_seed_determinism_on_repair_heavy_op` in
    [sampler_test.py](sampler_test.py) and
    `test_negative_determinism_same_seed` in
    [negative_sampler_test.py](negative_sampler_test.py).
*   **Across processes:** Outputs for the same seed can differ across OS
    processes because Z3's C++ internals hash raw heap pointers (`get_ptr_hash`
    in z3/src/util/hash.h, plus clause and justification
    hashing), so Linux ASLR changes `model()` and `unsat_core()` tie-breaking
    and downstream relaxation choices. `PYTHONHASHSEED` has no effect: every
    ordering-sensitive iteration in `sampler/` and `z3_emitter/` is sorted.
*   **Cross-process reproduction caveats:** Disabling ASLR (for example via
    `setarch x86_64 -R`) can reduce pointer-hash drift on some builds, but does
    not guarantee byte-identical output across processes (in particular,
    disabling ASLR and setting `PYTHONHASHSEED=0` was not sufficient for
    byte-identical runs on the open-source build's binaries; see §7). Rely on
    in-process determinism or compare coverage/schema summaries rather than raw
    output digests across processes.

### 3.7 Single-Sample Pinned Synthesis (`sample_one`)

In addition to `sample_suite`, `DiverseSampler` exposes
`sample_one(*, pinned=None, block_in_solver=True, allow_duplicate=False, dedup_scope=None) -> SampleResult | None`
for callers that build multi-op graphs around existing SSA values (such as
[testing/graph_fuzzer](../testing/graph_fuzzer/DESIGN.md)):

*   **`OpSchema` pinning (`pinned`)**: Accepts a mapping from flattened
    `OpSchema` variable paths (the same keys as `self.schema.by_path` and
    `SampleResult.flat_assignment`, e.g. `'input.is_ranked'`,
    `'len(input.shape)'`, `'input.shape[0]'`, `'input.element_type'`) to
    concrete Python values. Pins are asserted inside a temporary Z3
    `push()`/`pop()` scope with permanent bucket pruning disabled so a
    pin-specific `unsat` never corrupts solver state or prunes globally valid
    buckets.
*   **Caching across draws (`block_in_solver`, `allow_duplicate`, `dedup_scope`)**:
    Passing `block_in_solver=False` and `allow_duplicate=True` allows a cached
    sampler to revisit ops with small valid domains across many graphs while
    still steering pairwise coverage toward unseen buckets; `dedup_scope`
    partitions duplicate tracking per caller scope.

-----

## 4\. Downstream MLIR & Fuzzer Conversion (`testing/mlir_bridge.py`)

Downstream MLIR and fuzzer conversion is powered by dialect-neutral core utilities
([testing/mlir_bridge.py](../testing/mlir_bridge.py) + [diverse_sampler_main.py](diverse_sampler_main.py)):
converts sampled Clover inputs into standalone generic MLIR modules
(`MlirOpSpec.to_mlir_func` / `to_mlir_module`, `%0:N` multi-result syntax,
and `--output_mlir_jsonl`), accepting an optional declarative `DialectBridgeConfig`
(`constant_operand_max_ranks`, `elem_type_overrides`, `enum_attr_prefixes`,
`list_attr_max_lens`, `packed_output_rank_deltas`, and `pair_matrix_attrs`)
with zero hardcoded dialect names.

*   **Derived Z3 bounds (`mlir_bridge.derive_sampler_bounds`)**: Inspects
    `StructMeta` and `z3_emitter_lib.analyze_verifier_inputs` for an operation
    and computes evaluation-time bounds for ranks, dimension extents, constant
    operands, variadic arities, integer attributes, list attributes (honoring
    `list_attr_max_lens`), and required loops. Both positive and negative
    samplers use these bounds when synthesizing dialect ops automatically.

Downstream bridges inspect `clover.declare_struct` metadata emitted by `cloverc` from
TableGen JSON:

*   **Operand, result, optional, and segment metadata:** Extracted directly from
    `mlir_op_name`, `cpp_type`, `ods_operand_index`, `ods_result_index`,
    `is_optional`, `is_variadic`, `has_operand_segments`, and
    `has_result_segments` annotations on `clover.declare_struct`. Standard ODS
    `Optional<...>` groups (`is_optional = true`) emit `0` SSA values when
    absent (`None`), whereas non-optional operand groups emit a `'none'`
    placeholder SSA argument if sampled as `None`. Operations with
    `has_operand_segments` or `has_result_segments` automatically emit
    `operandSegmentSizes = array<i32: ...>` and
    `resultSegmentSizes = array<i32: ...>` attributes matching realized group
    counts. Variadic input operands (`has_variadic_in`) cap default sampled
    input ranks at `_VARIADIC_MAX_RANK` (`4`) while allowing extra output rank
    headroom via `DialectBridgeConfig.packed_output_rank_deltas`.

*   **`ConstantOperand` materialization:** Fields exposing `constant_int_N` or
    `constant_ints_N` accessors in Clover IR materialize `arith.constant` dense
    tensor operations in the emitted `func.func` body rather than block
    arguments, with default rank caps (`0` for scalar `constant_int`, `1` for
    vector `constant_ints`, or overrides in
    `DialectBridgeConfig.constant_operand_max_ranks`).

*   **Type and attribute formatting (`testing/mlir_bridge.py`):** Maps
    `!clover.typeref<Enum>`, `!clover.list<...>`, `!clover.attribute`,
    quantized, complex, integer, string, and float types to MLIR syntax:

    *   **Floats:** Supports all 15 Clover `FloatFormat`s via
        `floating_point.FLOAT_FORMAT_PROPERTIES` (including `f8E8M0FNU` over
        `[2^-127, 2^127]` with default `1.0`), clamping finite values to
        each format's exact representable range and handling `NaN`, `±Inf`, and
        `-0.0` according to format capabilities (`FN` / `FNUZ`).
    *   **Integers and lists:** Preserves exact declared integer attribute
        widths and signedness (`i<w>`, `si<w>`, `ui<w>`) with bit-width
        clamping, formats `DenseI32ArrayAttr` / `DenseI64ArrayAttr` via
        `member.cpp_type`, and reshapes flat integer lists listed in
        `DialectBridgeConfig.pair_matrix_attrs` (`len == 2 * N`) as 2-D
        `tensor<Nx2xi32>` `DenseIntElementsAttr` literals.
    *   **Quantized types and `!clover.attribute`:** Maps all Clover quantized
        element types (`qi2`, `qi4`, `qi8`, `qi16`, `qi32`, `quantized` ->
        `i8:f32`, `qui2`, `qui4`, `qui8`, `qui16`, `qui32`) to
        `!quant.uniform<{i|u}<bits>:f32, 0.1>` (subject to
        `DialectBridgeConfig.elem_type_overrides`), and formats
        `!clover.attribute` integer storage literals or falls back to
        `'"invalid"'` for negative samples violating attribute invariants.

*   **Output formats and negative sampling:** Sampled values serialize to
    standalone MLIR modules (`func.func @main`) for direct verification or
    differential testing. In `fuzz_cli.py`,
    `DEFAULT_NEGATIVE_SHAPE_BOUNDS.to_sampler_config(...)` pairs
    `negative_sampler.load_and_sample_invalid_op(...)` with
    `mlir_bridge.suite_to_mlir_specs(...)` and records the violated assertion
    index on `MlirOpSpec.target_assertion_index`.

-----

## 5\. Design Trade-Offs & Planned Extensions

Several deliberate design trade-offs and planned follow-up extensions shape how
the sampler scales to more complex specs:

### 5.1 Multi-Scale Integer Sampling Without Bucket Bloat

How should the sampler reach large values (e.g., `4096`, `65536`, `INT32_MAX`)
when relevant, without wasting samples on colossal values when they are
irrelevant or failing verifiers on excessive concrete hints?

*   **Why not add an `EXTREME` bucket or weighted bucket sampling?** Adding an
    `EXTREME` bucket to the Tier 1 pairwise matrix forces *every* other variable
    in the schema to seek pairs with `EXTREME`, burning sample budget on huge
    numbers even when an operation's constraints have no large thresholds.
    Conversely, down-weighting `EXTREME` at Tier 1 works directly against the
    scorer's rarity bonus (`1 / (1 + count)`).

*   **Why not mine numeric literal constants op-wide?** In Clover IR verifiers,
    almost all integer literals are structural constants—fixed rank checks
    (`len(shape) <= 12`), sequence lengths (`len(crop_amount) == 4`), or
    constant array/slice indices (`shape[-3]`, `crop_amount[0..3]`)—rather than
    domain thresholds on tensor dimensions or scalar attributes. Pooling those
    literals across an operation cross-contaminates unrelated variables and
    biases `SMALL` and `POW2_NEIGHBOR` toward array indices. Meanwhile, if a
    verifier actually asserts an exact equality or tight bound (`x == 4096`),
    Z3's Tier 2 unsat-core relaxation already solves it algebraically as soon as
    the concrete value switch `__t2` is dropped while `__t1` (`LARGE`) stays
    active, provided `LARGE` has no artificial Tier 1 cap.

*   **Exact Tier 1 partition vs. Tier 2-only "core + wide" mixture:**

    1.  **Tier 1 exact range partition (`IntBucket.to_z3`):** `LARGE`,
        `NEG_LARGE`, `POW2`, and `POW2_NEIGHBOR` are bounded only by the
        variable's effective `[low, high]` bounds. For
        `VariableKind.TENSOR_DIM`, bounds intersect `[min_dim, max_dim]`, which
        defaults to `DEFAULT_MAX_DIM = 1024` unless overridden or disabled with
        `max_dim=None` (or `--max_dim <= 0`), alongside optional total volume
        bounds (`prod(shape) <= max_tensor_size`). Scalar integer attributes
        have no tensor buffer allocations and span their full bit-width ranges.
    2.  **Tier 2 "core + wide" mixture (`sample_concrete_value_from_bucket`):**
        Realistic verifiers typically reject concrete hints above `2^16`,
        causing Tier 2 relaxation to fall back to the bucket's lower edge (`18`
        for `LARGE`, since `_SMALL_INT_MAX = 16` and `17 = 2^4 + 1` belongs to
        `POW2_NEIGHBOR`) and lose diversity. We therefore draw concrete hints
        via rejection sampling against `IntBucket.classify`: with probability
        `1-_WIDE_MAGNITUDE_PROB` (`0.85`), the sampler draws log-uniformly
        across core octaves up to `2^16` (`_CORE_MAGNITUDE_BITS = 16`, i.e.
        bit-width `b` in `[5, min(16, bit_length(M))]`). When
        `bit_length(M) > 16`, with probability `0.15` it either draws
        log-uniformly over wide octaves `(16, bit_length(M)]` or snaps directly
        to the type edge (`M` or `M - 1`, or range low edge / low edge + 1 for
        `NEG_LARGE`). This ensures the sampler spans multiple octaves and can
        hit edge cases without flooding Z3 with invalid colossal hints. `POW2`
        and `POW2_NEIGHBOR` also partition their feasible candidates into `core`
        (`|v| <= 2^16`) and `wide` (`|v| > 2^16`), selecting from `wide` with
        probability `_WIDE_MAGNITUDE_PROB` (`0.15`) when both are non-empty and
        uniformly within the chosen group.

### 5.2 Hybrid t = 3 Categorical Coverage

Some operations impose 3-way conditional constraints across categorical
variables—for example, a pooling operation couples
`(pool, input.element_type, output.element_type)` when `pool` is `MAX` or `MIN`
and `input` is floating-point. While full-schema t = 3 is too sparse at small
sample counts, tracking t = 3 triples purely among the 4–8 Tier 0–3
structural/categorical variables alongside t = 2 pairs across all variables
keeps the combinatorial space small (~10³ triples) while directly
targeting multi-mode corner cases.

### 5.3 Interior Perturbation When Tier 2 Relaxes

When a concrete value switch (`__t2`) conflicts with an equation and is dropped
while its coarse bucket switch (`__t1`, e.g., `LARGE`, whose minimum integer is
`18` since `_SMALL_INT_MAX = 16` and `17 = 2^4 + 1` is `POW2_NEIGHBOR`) stays
active, Z3's arithmetic solver naturally selects the smallest valid integer near
the lower edge of that bucket (e.g., `18`). Adding a revocable random interior
lower bound (`x >= rand_interior`) during relaxation encourages repaired
variables to spread across the interior of their bucket rather than clustering
at its lower boundary.

-----

## 6\. Negative Sampling (Strict-Prefix Coverage-Guided Synthesis)

In addition to constraint-valid input generation, fuzzing and verifier testing
require synthesizing *invalid* (negative) inputs to ensure compilers and runtime
verifiers reject malformed operations.

Naive negative input synthesis (e.g. picking random unconstrained inputs or
flipping an arbitrary variable) typically violates basic typing, rank, or
preconditions before ever exercising the deep operation-specific constraints in
the verifier.

`NegativeSampler` in [negative_sampler.py](negative_sampler.py) (via
`sample_invalid_suite`, `sample_invalid_for_assertion`, and
`load_and_sample_invalid_op`) implements strict-prefix negative sampling,
targeting specific verifier assertions `A_k` using assumption literals and
incremental preconditions while sharing prefix proposal, unsat-core completion,
and pairwise diversity tracking with `DiverseSampler` through `SamplingEngine`.
Callers such as [testing/graph_fuzzer](../testing/graph_fuzzer/DESIGN.md) invoke
`sample_invalid_for_assertion(assertion_index, block_in_solver=False, allow_duplicate=True)`
directly to synthesize single-fault leaves without permanently exhausting small
assertion domains across long runs.

### 6.1 Assumption Literals & Incremental Preconditions

Rather than using expensive push/pop solver frames per target assertion,
assumption literals are declared once on `gen.solver` during initialization:

*   **Positive assertion literals:** For each verifier assertion `A_i`, a
    Boolean literal `__neg_pos_i` is declared with constraint
    `Implies(__neg_pos_i, A_i)`.
*   **Incremental precondition literals:** For each assertion index `i`, any
    preconditions required to safely evaluate `A_i` (such as sequence bounds
    `0 <= idx < len(seq)`) are guarded by `__neg_pre_i` with
    `Implies(__neg_pre_i, And(*preconditions_i))`. Because preconditions in
    Clover verifiers accumulate incrementally, targeting assertion `k`
    requires assuming all preceding preconditions:
    `__neg_pre_0, ..., __neg_pre_k`.
*   **Violation literals:** For each target assertion `A_k`, a literal
    `__neg_viol_k` is declared with constraint
    `Implies(__neg_viol_k, Not(A_k))`.

A query targeting assertion `k` passes the base assumption set:

$$
\text{Assumptions}(k) = \{\text{\_\_neg\_pre}_0, \ldots, \text{\_\_neg\_pre}_k\}
\cup \{\text{\_\_neg\_pos}_0, \ldots, \text{\_\_neg\_pos}_{k-1}\}
\cup \{\text{\_\_neg\_viol}_k\}
$$

alongside the active Tier 1 bucket and Tier 2 concrete value prefix switches.
This ensures all preceding assertions `A_0, ..., A_{k-1}` hold, all
preconditions through `k` are satisfied, and assertion `A_k` is violated.

### 6.2 Per-Assertion Scoped Blocking Clauses

In positive sampling, each recorded model is blocked globally across all future
samples via `Or(Not(v_1 == c_1), ..., Not(v_n == c_n))`. In negative sampling,
an input assignment that violates assertion `k` might also be a valid negative
sample for a different assertion `k'`, or might share dimensions with a valid
negative sample for another target.

To prevent cross-target interference, blocking clauses and deduplication keys
(`dedup_scope=k`) in negative mode are conditionally scoped by `__neg_viol_k`:

$$
\text{Implies}(\text{\_\_neg\_viol}_k, \bigvee_j \neg(v_j == c_j))
$$

When sampling target `k'`, literal `__neg_viol_k` is inactive, ensuring
blocking clauses for assertion `k` never block candidates for other assertions
or globally.

### 6.3 Separate Positive/Negative Samplers & Disabled Pruning

Positive and negative sampling use separate sampler classes and separate
`Z3InputGenerator` instances (though both generators can share the same parsed
`ir.Module`). `DiverseSampler.__init__` requires `assert_verifier=True` and
constructs `SamplingEngine(..., allow_pruning=True)`, whereas
`NegativeSampler.__init__` requires `assert_verifier=False` and constructs
`SamplingEngine(..., allow_pruning=False)` so verifier clauses (and sequence
bound propagations derived from verifier assertions) are omitted from the base
solver and attached solely to guarded `__neg_*` assumption literals.

When `allow_pruning=True` (positive sampling), `_feasible_buckets` prunes
buckets that are proven unsat with all verifier assertions. When
`allow_pruning=False` (negative sampling), assumption literals vary across
target assertions `k`, so a bucket that is unsat when violating `A_k` may be
feasible when violating `A_{k'}`. Bucket pruning and the guard check cache
(`_non_unsat_guard_checks`) are therefore completely disabled in
`NegativeSampler`.

### 6.4 Feasibility Caching, Upfront Witness Fallback, Exhaustion, and Unknown Caps

For each target assertion `k`, `NegativeSampler` runs an upfront
base-assumption feasibility check `Assumptions(k)` (without Tier 1 or
Tier 2 hints) at most once until the first `sat`:

*   **`sat` (cached in `_feasible_assertions` with witness fallback):** When the
    upfront check returns `sat`, `NegativeSampler` saves
    `upfront_model = solver.model()`, records `k` in `_feasible_assertions`
    (skipping the upfront probe on subsequent round-robin visits), and proceeds
    to `propose_prefix` + `complete_prefix` for coverage diversity. If prefix
    completion fails to produce a new sample (for example, exhausting
    `max_relax_steps` or hitting `solver_rlimit`) while `k` is still
    uncovered, `NegativeSampler` falls back to recording `upfront_model`
    (`num_repairs=0`) so a proven-feasible assertion is never left uncovered. If
    scoped blocking clauses later exhaust all violating models for `k`,
    `complete_prefix` detects exhaustion whenever `base_status == z3.unsat`
    (empty filtered unsat core), recording `k` in `_exhausted_assertions`.
*   **`unsat`:** Assertion `A_k` cannot be violated once preceding assertions
    `A_0, ..., A_{k-1}` hold (i.e. `A_k` is logically implied by earlier
    assertions). Index `k` is recorded in `infeasible_assertions` (or
    `_exhausted_assertions` if previously covered) and skipped thereafter.
*   **`unknown` (capped by `_MAX_UNKNOWN_PROBES`):** If the base-assumption
    check hits `solver_rlimit` or times out `_MAX_UNKNOWN_PROBES` times, target
    `k` is treated as done and not retried in later round-robin cycles.
    `unknown_assertions` records only assertions that were never covered, so
    covered, `infeasible_assertions`, and `unknown_assertions` remain pairwise
    disjoint.

### 6.5 Known Limitations

Standalone `NegativeSampler` and `fuzz_cli` do not compile or execute C++
verifiers: while negative sampling guarantees that synthesized inputs satisfy
`A_0 ∧ ... ∧ A_{k-1} ∧ ¬A_k` in Z3, checking C++ rejection is left to
downstream harnesses. End-to-end differential tests
(`testing/differential/diff_harness.cc`) verify that Clover's diagnostic
substring matches site `k`'s expected message (only distinct assertions sharing
identical diagnostic text cannot be separated by substring alone), and
`mutation_runner --mode=cpp` (`CLOVER_SKIP_ASSERT`) isolates per-site rejections
in compiled C++.

-----

## 7\. Generic Fuzz CLI (`fuzz_cli.py`)

[fuzz_cli.py](fuzz_cli.py) wraps the positive sampler, the negative sampler
(§6), and `mlir_bridge` (§4) into a dialect-generic command that prints valid
and constraint-labeled invalid MLIR modules for one op:

```shell
bazel run //clover/sampler:fuzz -- \
  --clover_ir=path/to/my_verifiers.clover.mlir \
  --config=path/to/my_fuzz_config.json \
  --op=mydialect.my_op --num_valid=5 --num_invalid=5 --seed=42
```

*   `--clover_ir` is the compiled verifier module produced by
    `clover_verifier_library` (`<name>.clover.mlir`). Paths may be filesystem
    paths or runfiles paths.
*   `--op` accepts the MLIR op name (`tfl.pad`), the Clover struct name
    (`tfl.PadOp`), or the bare struct name (`PadOp`).
*   `--config` is an optional fuzz config JSON. Every key is optional:

    ```json
    {
      "default_max_rank": 6,
      "ops": {
        "tfl.PadOp": {"constant_operand_max_ranks": {"padding": 2}},
        "tfl.PackOp": {"packed_output_rank_delta": 1},
        "tfl.ReshapeOp": {"max_rank": 4}
      }
    }
    ```

    `max_rank` caps the sampled tensor rank for one op (useful when a verifier
    relates element-count products across ranks, which is nonlinear for Z3).
    `constant_operand_max_ranks` and `packed_output_rank_delta` populate
    `mlir_bridge.DialectBridgeConfig` (§4). Unknown keys are rejected.
*   Invalid samples are labeled with the violated assertion's index and
    diagnostic hint (`-- violates constraint #N: <message>`).
*   `--seed` fixes the sampler's choices within one process. Output can still
    differ between processes because of Z3's internal tie-breaking (§3.6); for
    the open-source build's binaries, disabling ASLR and setting
    `PYTHONHASHSEED=0` was not sufficient to make runs byte-identical.

The examples bind their own defaults through thin wrappers around
`fuzz_cli.run_fuzz_cli` / `fuzz_cli.run_fuzz_main`: `examples/tfl:fuzz`
(`tfl_fuzz_config.json`) and `examples/mlir_tensor:fuzz`
(`tensor_fuzz_config.json`).
