# siftline

Cloud-side LLM routing as a Go library. Given a request and a pool of
models, it picks one model and tells you why.

Sift, then line. Hard constraints **sift** the pool down to the models
that can serve the request, rejecting on a single veto and never
producing a score. Soft scoring then **lines** the survivors up by
quality, cost, latency and load. Every factor that produced the ordering
is kept in the result, so a decision can be explained, audited and
replayed.

```
request ──► hard constraints ──► soft scoring ──► ranked candidates
              modality             quality          score = G × A
              context window       cost             A = weighted sum of normalised factors
              tools                latency          G = session affinity
              privacy              load
              availability
```

- **No dependencies** beyond the Go standard library.
- **Explainable**: every candidate carries its raw and normalised factor
  values plus the source of each.
- **Safe by default**: missing data never silently rewards or punishes a
  model; invalid input returns an error instead of being coerced.
- **Cloud-only**: the on-device "should this go to the cloud at all"
  decision belongs to a separate edge router.

It is a library, not a gateway. Authentication, rate limiting, protocol
translation and provider fail-over stay in the caller; `siftline`
answers one question: given this request and these models, which one
should handle it, and why.

## Install

```
go get github.com/azdbaaaaaa/siftline
```

Requires Go 1.25 or later.

## Quick start

```go
package main

import (
	"context"
	"fmt"

	router "github.com/azdbaaaaaa/siftline"
)

func main() {
	pool := []*router.Model{
		{
			ID:            "strong",
			ContextWindow: 128000,
			Modalities:    router.ModalityText | router.ModalityImage,
			SupportsTools: true,
			Pricing:       router.Pricing{InputPerMTok: 15, OutputPerMTok: 60},
			Capabilities:  map[string]float64{"code": 0.95, "chat": 0.92},
			MaxInflight:   64,
		},
		{
			ID:            "cheap",
			ContextWindow: 32000,
			Modalities:    router.ModalityText,
			Pricing:       router.Pricing{InputPerMTok: 0.5, OutputPerMTok: 2},
			Capabilities:  map[string]float64{"code": 0.55, "chat": 0.80},
			MaxInflight:   128,
		},
	}

	r, err := router.New(
		router.WithPredictor(router.NewStaticPredictor()),
		router.WithObjective(router.ObjectiveBalanced),
	)
	if err != nil {
		panic(err)
	}

	dec, err := r.Route(context.Background(), &router.Request{
		TaskType:      "code",
		ContextTokens: 1200,
		Messages:      []router.Message{{Role: "user", Content: "write a quicksort"}},
	}, pool)
	if err != nil {
		panic(err)
	}

	fmt.Println("selected:", dec.Selected.Model.ID)
	for _, c := range dec.Candidates {
		fmt.Printf("%-8s score=%.3f  quality=%.2f(%s) cost=%.2f latency=%.2f(%s) load=%.2f(%s)\n",
			c.Model.ID, c.Score,
			c.Factors.Quality.Normalized, c.Factors.Quality.Source,
			c.Factors.Cost.Normalized,
			c.Factors.Latency.Normalized, c.Factors.Latency.Source,
			c.Factors.Load.Normalized, c.Factors.Load.Source)
	}
}
```

A fuller example with runtime state, sessions and privacy filtering is
in [`examples/gateway`](examples/gateway/main.go):

```
go run ./examples/gateway
```

## How scoring works

Routing runs in three layers. Hard constraints remove models that cannot
serve the request at all; they never produce a score. Soft scoring
normalises the remaining candidates' quality, cost, latency and load into
one value each. Multiplicative penalties then adjust that value for
things that should not be traded off against price, such as losing the
conversation's KV cache by switching models.

Each candidate that passes the hard constraints gets

```
score = G(m) × A(m)
```

- `A(m)` is a weighted sum of four normalised factors: quality, cost,
  latency and load. Weights are chosen by `Objective` and sum to one.
- `G(m)` is the product of multiplicative factors. v0.1 has one: session
  affinity. Switching models inside a session costs 15% unless the task
  type changed.

Additive and multiplicative parts are kept separate on purpose. A model
that is more expensive but better can legitimately win, so cost and
quality belong in the same weighted sum. Switching models mid-session
drops cached context and changes conversational style; that is not
something a lower price should be able to compensate for, so it
multiplies instead of adding. The same reasoning puts privacy in the
hard-constraint layer: "contains an ID number" is a veto, not a weight.

### Factor normalisation

| Factor | Raw input | Normalised form | Notes |
|---|---|---|---|
| Quality | predictor output in [0, 1] | unchanged | `StaticPredictor` looks up `Model.Capabilities[taskType]` |
| Cost | `inTokens·inPrice + outTokens·outPrice` per million | `(minNonZeroCost / cost) ^ 0.5` | cheapest scores 1; twice as expensive scores 0.71; sixty-fold scores 0.12 |
| Latency | P95 (fallback P50) in ms | `1 / (1 + (lat / median)^k)`, k=2 | median candidate scores 0.5 |
| Load | `inflight / maxInflight + errorRate` | min-max inverted within the candidate set | idlest scores 1, busiest scores 0 |

A degraded egress network (`NetworkState = NetworkDegraded`) multiplies
public-cloud latencies by 1.5 before normalisation.

### Missing factors

When a factor's data is missing for a candidate, that factor drops out
of the weighted sum and the remaining weights are rescaled to sum to
one. The candidate is neither rewarded nor punished for having no data.
The exposed `FactorValue.Normalized` for a missing factor is the neutral
0.5, and `Source` says why:

| Source | Meaning |
|---|---|
| `predictor` | quality came from the `QualityPredictor` |
| `runtime` | latency or load came from the `RuntimeSource` |
| `static` | all candidates lacked this factor; the neutral or table value was used |
| `fallback` | the predictor returned an error; `QualityOnMissing` was used |
| `missing` | this candidate has no data for the factor |
| `derived` | cost (always computable) or affinity |

### Objectives

| Objective   | Quality | Cost | Latency | Load |
|-------------|--------:|-----:|--------:|-----:|
| `balanced`  |    0.40 | 0.20 |    0.25 | 0.15 |
| `quality`   |    0.75 | 0.05 |    0.10 | 0.10 |
| `cost`      |    0.20 | 0.60 |    0.10 | 0.10 |
| `speed`     |    0.25 | 0.10 |    0.55 | 0.10 |

Use `WithObjective` for a preset or `WithWeights` for custom weights.
Custom weights are normalised to sum to one; negative values count as
zero.

### Worked example

Three candidates, `balanced` weights, previous turn used model B.

| Model | Quality | Cost | Latency | Load | Affinity | Additive A | Final score |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 0.90 | 0.37 | 0.31 | 0.74 | 0.85 | 0.621 | **0.528** |
| B | 0.82 | 0.63 | 0.50 | 0.00 | 1.00 | 0.579 | **0.579** |
| C | 0.70 | 1.00 | 0.72 | 1.00 | 0.85 | 0.810 | **0.688** |

Model C wins despite having the lowest quality prediction: it is the
cheapest, fastest and least loaded, and under `balanced` weights those
three together outweigh the quality gap. Model B is saturated (load 0)
but its session affinity lifts it above A. The test suite reproduces
every number in this table.

### Hard constraints

| Constraint       | Rejects when | `Reason` |
|------------------|---|---|
| `modality`       | the model lacks a modality the request uses (a zero `Modality` on either side means text) | `modality_unsupported` |
| `context_window` | `inputTokens + MaxOutputTokens > ContextWindow` (zero window means unlimited) | `context_exceeded` |
| `tools`          | the request has tools and the model supports none | `tools_unsupported` |
| `privacy`        | `PrivacyLevel ≥ 1` and the model is `DeploymentCloud` | `privacy_blocked` |
| `availability`   | the runtime reports the model down or with error rate > 50% | `unavailable` |

Rejected candidates stay in `Decision.Candidates` at the end with
`Eligible = false` and the first failing constraint in `Reason`. Every
constraint verdict for every model is also in `Trace.HardConstraints`.

If the runtime snapshot itself is unavailable, `availability` is skipped
rather than rejecting everything.

## Configuration

```go
r, err := router.New(
	router.WithPredictor(p),           // QualityPredictor; without one every model gets QualityOnMissing
	router.WithRuntime(src),           // RuntimeSource for latency and load
	router.WithSessionStore(store),    // SessionStore for affinity
	router.WithRecorder(rec),          // Recorder for decisions and outcomes
	router.WithTokenEstimator(est),    // used when Request.ContextTokens is 0
	router.WithObjective(router.ObjectiveCost),
	router.WithAffinityPenalty(0.85),  // multiplicative cost of switching models in a session
	router.WithExpectedOutputTokens(512),
	router.WithQualityOnMissing(0.5),
	router.WithWeights(router.Weights{Quality: 0.5, Cost: 0.2, Latency: 0.2, Load: 0.1}),
	router.WithConstraints(c1, c2),    // replace the built-in constraints entirely
	router.WithExtraConstraints(c),    // appended after the built-in constraints
)
```

`New` rejects non-finite or out-of-range floats in the configuration.
`Route` rejects a pool with `nil` entries, duplicate model IDs or
negative pricing, and returns `ctx.Err()` if the context is already
cancelled. Options can also be passed per call to override the router's
defaults for that one request.

## Quality predictors

`QualityPredictor` is the only part that needs data.

```go
type QualityPredictor interface {
	Name() string
	Predict(ctx context.Context, req *Request, candidates []*Model) (map[string]float64, error)
}
```

| Predictor | Needs | Behaviour |
|---|---|---|
| `StaticPredictor` | `Model.Capabilities` keyed by task type | Looks up the task's score. With an `Embedder` and `History`, blends in the observed quality of similar past requests: `α·table + (1−α)·history`, where `α = max(0.3, 1 − n/500)` and `n` is the model's total history count |
| `EloPredictor` | `[]Battle` pairwise outcomes, an `Anchor` table (same shape as `Capabilities`), optionally an `Embedder` | Fits a Bradley-Terry rating per task on the battles that resemble the request (similarity is the sample weight), then places it on an absolute scale: `Anchor[m][task] + 0.25·(R_local − R_global)`. Without an `Embedder` it is exactly the anchor table, so it never does worse than `StaticPredictor` |

A predictor error does not fail the request: every candidate falls back
to `QualityOnMissing` with `Source = fallback`.

Battles come from recorded outcomes. Pass the request to `RecordWith`
if you want to derive battles later; `Record` never retains it:

```go
rec.RecordWith(ctx, dec, outcome, req) // or rec.Record(ctx, dec, outcome)
battles := router.BattlesFromRecords(rec.Snapshot(), 0.1)
elo := router.NewEloPredictor(battles)
elo.Anchor = map[string]map[string]float64{ /* model → task → accuracy */ }
elo.Embedder = myEmbedder
r, _ := router.New(router.WithPredictor(elo))
```

A dual-tower predictor is planned; see the design document.

## Recording outcomes

```go
rec := router.NewMemoryRecorder(10_000)
r, _ := router.New(router.WithRecorder(rec))

dec, _ := r.Route(ctx, req, pool)
// ... call dec.Selected.Model ...
rec.Record(ctx, dec, &router.Outcome{
	RequestID: req.ID, ModelID: dec.Selected.Model.ID,
	ActualQuality: 0.9, Success: true,
})
```

`MemoryRecorder` keeps the last N records in process and returns them in
insertion order. `Record` does not retain the request; `RecordWith`
stores a copy so `BattlesFromRecords` can recover the task type and
text. Implement `Recorder` to persist elsewhere.

## Project layout

```
router.go        core types: Request, Model, Decision, interfaces
route.go         New, Option functions, Route (the three layers)
constraint.go    built-in hard constraints
normalize.go     cost, latency, load and weight normalisation
score.go         additive and multiplicative scoring, sorting
predictor.go     StaticPredictor
elo.go           EloPredictor: Bradley-Terry fit on similarity-weighted battles
calibrate.go     Platt scaling (not yet wired into Router)
memory.go        in-memory Recorder, SessionStore, RuntimeSource, TokenEstimator
eval/            RouterBench harness: dataset loader, baselines, report
eval/cmd/eval    go run ./eval/cmd/eval to reproduce the numbers below
eval/data/       converted dataset (5 MB JSON) and the conversion script
examples/        runnable examples
docs/design.md   the complete design document, kept in sync with code
```

## Status

v0.3 implements the three-layer router, the four objectives, the static
and Elo quality predictors and Platt calibration. 70 test functions,
`-race` clean.

### RouterBench results

RouterBench 0-shot, 11 models, 36,497 prompts, 70/30 train/test split.
Capability tables are computed from the train split only; the numbers
below are on the held-out 10,816 prompts. Run `go run ./eval/cmd/eval`
to reproduce.

| Strategy | Accuracy | Mean cost ($/req) | Cost vs strongest |
|---|---:|---:|---:|
| oracle (cheapest correct) | **0.7703** | 0.000144 | 4.5% |
| strongest single (gpt-4) | 0.6420 | 0.003233 | 100.0% |
| static table lookup | 0.6403 | 0.002630 | 81.3% |
| siftline `quality` / static | 0.6403 | 0.002608 | **80.7%** |
| siftline `quality` / elo | 0.6403 | 0.002608 | **80.7%** |
| siftline `speed` / static | 0.5667 | 0.000359 | 11.1% |
| siftline `balanced` / static | 0.5435 | 0.000196 | **6.1%** |
| siftline `balanced` / elo | 0.5435 | 0.000196 | **6.1%** |
| siftline `cost` / static | 0.2181 | 0.000044 | 1.4% |
| siftline `cost` / elo | 0.2181 | 0.000044 | 1.4% |
| cheapest single (mistral-7b) | 0.2175 | 0.000045 | 1.4% |

What this shows:

- `quality` matches the strongest single model's accuracy at 81% of its
  cost, and edges out the static table lookup on both axes.
- `balanced` reaches 85% of the strongest model's accuracy at 6% of its
  cost.
- The oracle line is the ceiling: picking the cheapest correct model per
  prompt would beat gpt-4 on accuracy at 4.5% of its cost. The gap
  between `balanced` and the oracle is what a better quality predictor
  (Elo, dual-tower) is for.
- `cost` collapses to the cheapest model. With a 60-fold price spread
  and 3x accuracy spread, a 0.20 quality weight cannot rescue it; this
  preset is meant for pools where cheap models are genuinely adequate.

The Elo rows equal the static rows on this dataset by design: the
RouterBench conversion carries task names but no prompt embeddings, so
every battle in a task has the same weight and the request-specific
rating collapses to the global one. Elo's gain comes from
request-level similarity and needs embedded history to show; see the
design document for the anchoring argument.

### What comes next

1. Wire `Calibration` into `Router` so predictor outputs mean what
   they say.
2. Re-run the comparison with prompt embeddings so Elo's request-level
   similarity can actually act; this decides whether more predictor
   work pays off.
3. A persistent `Recorder` so real deployments produce training data.
4. A Pareto chart of the table above.

The roadmap with acceptance criteria, and the decision log behind
these priorities, live in the design document.

## Design document

[`docs/design.md`](docs/design.md) is the single complete design: goals
and scope, the full interface, the three decision layers with every
fallback, the scoring formulas with a worked example (reproduced exactly
by the tests), the predictor design, evaluation methodology, the factor
rationale, the roadmap with acceptance criteria and a decision log. It
is updated in the same commit as any change it describes; this README
is only an introduction.

## Contributing

Run `go vet ./...` and `go test -race ./...` before opening a pull
request. Changes to the scoring formula are considered breaking and
should be discussed first.

## License

Apache-2.0
