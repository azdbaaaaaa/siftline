package siftline

import (
	"context"
	"fmt"
	"math"
)

type router struct {
	cfg Config
}

// New builds a Router. Options are applied in order; later ones override
// earlier ones.
func New(opts ...Option) (Router, error) {
	cfg := Config{
		AffinityPenalty:      defaultAffinityPenalty,
		ExpectedOutputTokens: defaultOutputTokens,
		QualityOnMissing:     defaultQualityOnMissing,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if err := validateConfig(&cfg); err != nil {
		return nil, err
	}
	if cfg.ExpectedOutputTokens <= 0 {
		cfg.ExpectedOutputTokens = defaultOutputTokens
	}
	if cfg.Weights == (Weights{}) {
		cfg.Weights = weightsForObjective(ObjectiveBalanced)
	}
	cfg.Weights = normalizeWeights(cfg.Weights)
	return &router{cfg: cfg}, nil
}

// validateConfig rejects non-finite numbers and out-of-range penalties.
func validateConfig(cfg *Config) error {
	if math.IsNaN(cfg.AffinityPenalty) || math.IsInf(cfg.AffinityPenalty, 0) || cfg.AffinityPenalty <= 0 || cfg.AffinityPenalty > 1 {
		return fmt.Errorf("siftline: AffinityPenalty must be in (0, 1], got %v", cfg.AffinityPenalty)
	}
	if math.IsNaN(cfg.QualityOnMissing) || cfg.QualityOnMissing < 0 || cfg.QualityOnMissing > 1 {
		return fmt.Errorf("siftline: QualityOnMissing must be in [0, 1], got %v", cfg.QualityOnMissing)
	}
	for name, v := range map[string]float64{
		"Weights.Quality": cfg.Weights.Quality,
		"Weights.Cost":    cfg.Weights.Cost,
		"Weights.Latency": cfg.Weights.Latency,
		"Weights.Load":    cfg.Weights.Load,
	} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("siftline: %s must be finite, got %v", name, v)
		}
	}
	return nil
}

// WithPredictor sets the quality predictor. Without one every candidate
// falls back to QualityOnMissing.
func WithPredictor(p QualityPredictor) Option {
	return func(c *Config) { c.Predictor = p }
}

// WithRuntime sets the live-state source.
func WithRuntime(s RuntimeSource) Option {
	return func(c *Config) { c.Runtime = s }
}

// WithSessionStore sets the store used for session affinity.
func WithSessionStore(s SessionStore) Option {
	return func(c *Config) { c.SessionStore = s }
}

// WithRecorder sets where decisions and outcomes are persisted.
func WithRecorder(r Recorder) Option {
	return func(c *Config) { c.Recorder = r }
}

// WithTokenEstimator sets the estimator used when a request has no
// ContextTokens.
func WithTokenEstimator(e TokenEstimator) Option {
	return func(c *Config) { c.TokenEstimator = e }
}

// WithConstraints replaces the built-in constraints.
func WithConstraints(cs ...Constraint) Option {
	return func(c *Config) { c.Constraints = cs }
}

// WithExtraConstraints appends constraints after the built-in ones. The
// context-window constraint is rebuilt per request with the request's
// token count.
func WithExtraConstraints(cs ...Constraint) Option {
	return func(c *Config) {
		c.Constraints = append(builtinConstraints(0), cs...)
		c.extraConstraints = append([]Constraint(nil), cs...)
	}
}

// WithAffinityPenalty sets the multiplicative penalty for switching
// models inside a session. It must lie in (0, 1].
func WithAffinityPenalty(p float64) Option {
	return func(c *Config) { c.AffinityPenalty = p }
}

// WithExpectedOutputTokens sets the output size used for cost estimates.
func WithExpectedOutputTokens(n int) Option {
	return func(c *Config) { c.ExpectedOutputTokens = n }
}

// WithQualityOnMissing sets the quality used when no candidate has a
// quality prediction.
func WithQualityOnMissing(q float64) Option {
	return func(c *Config) { c.QualityOnMissing = q }
}

// WithWeights sets explicit additive weights.
func WithWeights(w Weights) Option {
	return func(c *Config) { c.Weights = w }
}

// WithObjective selects a preset of additive weights.
func WithObjective(o Objective) Option {
	return func(c *Config) { c.Weights = weightsForObjective(o) }
}

// Route runs the three routing layers for one request.
func (r *router) Route(ctx context.Context, req *Request, pool []*Model, opts ...Option) (*Decision, error) {
	if req == nil {
		return nil, fmt.Errorf("siftline: request is nil")
	}
	if len(pool) == 0 {
		return nil, ErrNoCandidate
	}
	seen := make(map[string]struct{}, len(pool))
	for i, m := range pool {
		if m == nil {
			return nil, fmt.Errorf("siftline: pool[%d] is nil", i)
		}
		if m.Pricing.InputPerMTok < 0 || m.Pricing.OutputPerMTok < 0 {
			return nil, fmt.Errorf("siftline: pool[%d] (%s) has negative pricing", i, m.ID)
		}
		if _, dup := seen[m.ID]; dup {
			return nil, fmt.Errorf("siftline: pool has duplicate model id %q", m.ID)
		}
		seen[m.ID] = struct{}{}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	cfg := r.cfg
	for _, opt := range opts {
		if opt != nil {
			opt(&cfg)
		}
	}
	if err := validateConfig(&cfg); err != nil {
		return nil, err
	}
	if cfg.Weights != r.cfg.Weights {
		cfg.Weights = normalizeWeights(cfg.Weights)
	}
	objective := objectiveFor(cfg.Weights)

	inputTokens := req.ContextTokens
	if inputTokens <= 0 && cfg.TokenEstimator != nil {
		estimated, err := cfg.TokenEstimator.Estimate(req)
		if err == nil && estimated > 0 {
			inputTokens = estimated
		}
	}

	constraints := cfg.Constraints
	if len(constraints) == 0 {
		constraints = builtinConstraints(inputTokens)
	} else if cfg.extraConstraints != nil {
		constraints = append(builtinConstraints(inputTokens), cfg.extraConstraints...)
	}

	snapshot, snapshotErr := (*RuntimeSnapshot)(nil), error(nil)
	if cfg.Runtime != nil {
		ids := make([]string, 0, len(pool))
		for _, m := range pool {
			ids = append(ids, m.ID)
		}
		snapshot, snapshotErr = cfg.Runtime.Snapshot(ctx, ids)
		if snapshotErr != nil {
			snapshot = nil
		}
	}

	candidates, trace := applyConstraints(req, pool, constraints, snapshot)
	eligible := make([]*Model, 0, len(candidates))
	for i := range candidates {
		if candidates[i].Eligible {
			eligible = append(eligible, candidates[i].Model)
		}
	}
	if len(eligible) == 0 {
		trace.Predictor = predictorName(cfg.Predictor)
		trace.Weights = cfg.Weights
		trace.Objective = objective
		return &Decision{Candidates: candidates, Trace: trace}, ErrNoCandidate
	}

	if len(eligible) == 1 {
		candidates[indexOfModel(candidates, eligible[0].ID)].Score = 1
		candidates[indexOfModel(candidates, eligible[0].ID)].Reason = "single_candidate"
		sortCandidates(candidates)
		trace.Predictor = predictorName(cfg.Predictor)
		trace.Weights = cfg.Weights
		trace.Objective = objective
		return &Decision{Selected: &candidates[0], Candidates: candidates, Trace: trace}, nil
	}

	quality, qualityErr := r.quality(ctx, cfg, req, eligible)
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	runtimeOK := snapshotErr == nil && snapshot != nil
	scored := scoreCandidates(ctx, cfg, inputTokens, req, eligible, quality, qualityErr, snapshot, runtimeOK)

	for i := range candidates {
		if !candidates[i].Eligible {
			continue
		}
		if s, ok := scored[candidates[i].Model.ID]; ok {
			candidates[i].Score = s.Score
			candidates[i].Factors = s.Factors
			candidates[i].Reason = "scored"
		}
	}
	sortCandidates(candidates)
	if candidates[0].Score == candidates[1].Score {
		candidates[0].Reason = "tie_break_cost"
	}

	trace.Predictor = predictorName(cfg.Predictor)
	trace.Weights = cfg.Weights
	trace.Objective = objective
	return &Decision{Selected: &candidates[0], Candidates: candidates, Trace: trace}, nil
}

func predictorName(p QualityPredictor) string {
	if p == nil {
		return "none"
	}
	return p.Name()
}

// objectiveFor names the preset that matches the weights, or "custom".
func objectiveFor(w Weights) Objective {
	for _, o := range []Objective{ObjectiveBalanced, ObjectiveQuality, ObjectiveCost, ObjectiveSpeed} {
		p := normalizeWeights(weightsForObjective(o))
		if math.Abs(p.Quality-w.Quality) < 1e-9 &&
			math.Abs(p.Cost-w.Cost) < 1e-9 &&
			math.Abs(p.Latency-w.Latency) < 1e-9 &&
			math.Abs(p.Load-w.Load) < 1e-9 {
			return o
		}
	}
	return "custom"
}

// applyConstraints runs every constraint on every model and records the
// first failure as the candidate's reason.
func applyConstraints(req *Request, pool []*Model, constraints []Constraint, snapshot *RuntimeSnapshot) ([]Candidate, Trace) {
	candidates := make([]Candidate, 0, len(pool))
	trace := Trace{}
	for _, m := range pool {
		c := Candidate{Model: m, Eligible: true}
		for _, constraint := range constraints {
			passed, reason := constraint.Check(req, m, snapshot)
			trace.HardConstraints = append(trace.HardConstraints, ConstraintResult{
				Model:      m.ID,
				Constraint: constraint.Name(),
				Passed:     passed,
				Reason:     reason,
			})
			if !passed {
				c.Eligible = false
				c.Reason = reason
				break
			}
		}
		candidates = append(candidates, c)
	}
	return candidates, trace
}

// quality runs the predictor over the eligible models. A predictor error
// leaves every model without a quality value.
func (r *router) quality(ctx context.Context, cfg Config, req *Request, eligible []*Model) (map[string]float64, error) {
	if cfg.Predictor == nil {
		return nil, nil
	}
	scores, err := cfg.Predictor.Predict(ctx, req, eligible)
	if err != nil {
		return nil, err
	}
	return scores, nil
}

// scoredCandidate carries the per-model result of scoring.
type scoredCandidate struct {
	Score   float64
	Factors FactorScores
}

// scoreCandidates computes every factor, then additive and final scores.
func scoreCandidates(ctx context.Context, cfg Config, inputTokens int, req *Request, eligible []*Model, quality map[string]float64, qualityErr error, snapshot *RuntimeSnapshot, runtimeOK bool) map[string]scoredCandidate {
	states := make([]factorState, len(eligible))
	costs := make([]float64, len(eligible))
	latencies := make([]float64, len(eligible))
	loads := make([]float64, len(eligible))

	prevTurn, hasTurn := SessionTurn{}, false
	if cfg.SessionStore != nil && req.SessionID != "" {
		if turn, ok, err := cfg.SessionStore.LastTurn(ctx, req.SessionID); err == nil && ok {
			prevTurn, hasTurn = turn, true
		}
	}

	anyQuality := false
	// Models without MaxInflight are scaled by the busiest observed
	// inflight count in the candidate set, per design section 4.3.4.
	observedMaxInflight := 0
	if runtimeOK {
		for _, m := range eligible {
			if st, ok := snapshot.ModelStates[m.ID]; ok && st.Inflight > observedMaxInflight {
				observedMaxInflight = st.Inflight
			}
		}
	}
	for i, m := range eligible {
		s := factorState{}
		if q, ok := quality[m.ID]; ok && !math.IsNaN(q) {
			s.quality = clampUnit(q)
			s.qualityRaw = q
			s.qualityOK = true
			s.qualitySource = SourcePredictor
			anyQuality = true
		}
		s.costRaw = estimateCost(m, inputTokens, cfg.ExpectedOutputTokens)
		s.costOK = true
		costs[i] = s.costRaw

		if runtimeOK {
			if st, ok := snapshot.ModelStates[m.ID]; ok {
				if lat, okL := effectiveLatency(m, st, snapshot.NetworkState); okL {
					s.latencyRaw = lat
					s.latencyOK = true
					s.latencySource = SourceRuntime
					latencies[i] = lat
				}
				denominator := m.MaxInflight
				if denominator <= 0 {
					denominator = observedMaxInflight
				}
				loads[i] = rawLoad(st, denominator)
				s.loadRaw = loads[i]
				s.loadOK = true
				s.loadSource = SourceRuntime
			}
		}
		states[i] = s
	}

	costRef := minNonZeroCost(costs)
	latRef := medianLatency(latencies)
	loadMin, loadMax := math.Inf(1), math.Inf(-1)
	for _, l := range loads {
		if l < loadMin {
			loadMin = l
		}
		if l > loadMax {
			loadMax = l
		}
	}

	result := make(map[string]scoredCandidate, len(eligible))
	for i, m := range eligible {
		s := states[i]
		s.cost = normalizeCost(s.costRaw, costRef, cfg.CostExponent)
		if s.latencyOK {
			s.latency = normalizeLatency(s.latencyRaw, latRef, defaultLatencyK)
		}
		if s.loadOK {
			s.load = normalizeLoad(s.loadRaw, loadMin, loadMax)
		}
		if !anyQuality {
			s.quality = cfg.QualityOnMissing
			s.qualityRaw = cfg.QualityOnMissing
			s.qualityOK = true
			if qualityErr != nil {
				s.qualitySource = SourceFallback
			} else {
				s.qualitySource = SourceStatic
			}
		}
		if !s.latencyOK && latRef <= 0 {
			s.latency = neutralNormalized
			s.latencyOK = true
			s.latencySource = SourceMissing
		}
		if !s.loadOK && loadMax <= loadMin {
			s.load = neutralNormalized
			s.loadOK = true
			s.loadSource = SourceMissing
		}
		additive, values := additiveScore(s, cfg.Weights)
		aff := affinityFactor(m, modelByID(eligible, prevTurn.ModelID), prevTurn, hasTurn, req.TaskType, cfg.AffinityPenalty)
		final := additive * aff
		result[m.ID] = scoredCandidate{
			Score: clampUnit(final),
			Factors: FactorScores{
				Quality:  values[factorQuality],
				Cost:     values[factorCost],
				Latency:  values[factorLatency],
				Load:     values[factorLoad],
				Affinity: FactorValue{Raw: aff, Normalized: aff, Source: SourceDerived},
			},
		}
	}
	return result
}

func modelByID(models []*Model, id string) *Model {
	for _, m := range models {
		if m.ID == id {
			return m
		}
	}
	return nil
}
