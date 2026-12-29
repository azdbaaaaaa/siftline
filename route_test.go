package llmrouter

import (
	"context"
	"errors"
	"math"
	"testing"
)

// errPredictor always fails, for exercising the fallback path.
type errPredictor struct{}

func (errPredictor) Name() string { return "err" }

func (errPredictor) Predict(context.Context, *Request, []*Model) (map[string]float64, error) {
	return nil, errors.New("predictor down")
}

// partialPredictor scores only the models it knows.
type partialPredictor map[string]float64

func (partialPredictor) Name() string { return "partial" }

func (p partialPredictor) Predict(_ context.Context, _ *Request, candidates []*Model) (map[string]float64, error) {
	out := make(map[string]float64)
	for _, m := range candidates {
		if v, ok := p[m.ID]; ok {
			out[m.ID] = v
		}
	}
	return out, nil
}

// docExamplePool reproduces the worked example in section 4.5 of the
// design document.
func docExamplePool() []*Model {
	return []*Model{
		{ID: "A", Pricing: Pricing{InputPerMTok: 30}, MaxInflight: 10, Capabilities: map[string]float64{"default": 0.90}},
		{ID: "B", Pricing: Pricing{InputPerMTok: 10}, MaxInflight: 10, Capabilities: map[string]float64{"default": 0.82}},
		{ID: "C", Pricing: Pricing{InputPerMTok: 4}, MaxInflight: 10, Capabilities: map[string]float64{"default": 0.70}},
	}
}

func docExampleRuntime() *RuntimeSnapshot {
	return &RuntimeSnapshot{ModelStates: map[string]ModelState{
		"A": {Inflight: 3, P95LatencyMs: 1200, ErrorRate: 0.01, Available: true},
		"B": {Inflight: 6, P95LatencyMs: 800, ErrorRate: 0.02, Available: true},
		"C": {Inflight: 2, P95LatencyMs: 500, ErrorRate: 0.00, Available: true},
	}}
}

func TestRouteMatchesDesignExample(t *testing.T) {
	t.Parallel()
	store := NewMemorySessionStore()
	store.SetTurn("s1", SessionTurn{ModelID: "B", TaskType: "default"})
	r, err := New(
		WithPredictor(NewStaticPredictor()),
		WithRuntime(StaticRuntime{State: docExampleRuntime()}),
		WithSessionStore(store),
		WithExpectedOutputTokens(1000),
	)
	if err != nil {
		t.Fatal(err)
	}
	req := &Request{ID: "r1", SessionID: "s1", TaskType: "default", ContextTokens: 1000}
	dec, err := r.Route(context.Background(), req, docExamplePool())
	if err != nil {
		t.Fatal(err)
	}
	if dec.Selected.Model.ID != "C" {
		t.Fatalf("selected %s, want C", dec.Selected.Model.ID)
	}
	want := map[string]float64{"A": 0.489, "B": 0.533, "C": 0.689}
	for _, c := range dec.Candidates {
		if math.Abs(c.Score-want[c.Model.ID]) > 0.002 {
			t.Errorf("%s score = %.4f, want %.3f", c.Model.ID, c.Score, want[c.Model.ID])
		}
	}
	wantFactors := map[string][4]float64{
		"A": {0.900, 0.133, 0.308, 0.738},
		"B": {0.820, 0.400, 0.500, 0.000},
		"C": {0.700, 1.000, 0.719, 1.000},
	}
	for _, c := range dec.Candidates {
		w := wantFactors[c.Model.ID]
		got := [4]float64{c.Factors.Quality.Normalized, c.Factors.Cost.Normalized, c.Factors.Latency.Normalized, c.Factors.Load.Normalized}
		for i, name := range []string{"quality", "cost", "latency", "load"} {
			if math.Abs(got[i]-w[i]) > 0.005 {
				t.Errorf("%s %s normalized = %.3f, want %.3f", c.Model.ID, name, got[i], w[i])
			}
		}
	}
}

func TestRouteRejectsNilModel(t *testing.T) {
	t.Parallel()
	r, _ := New()
	_, err := r.Route(context.Background(), &Request{}, []*Model{nil, {ID: "b"}})
	if err == nil {
		t.Fatal("nil model in pool should return an error")
	}
}

func TestRouteRejectsDuplicateIDs(t *testing.T) {
	t.Parallel()
	r, _ := New()
	_, err := r.Route(context.Background(), &Request{}, []*Model{{ID: "x"}, {ID: "x"}})
	if err == nil {
		t.Fatal("duplicate model ids should return an error")
	}
}

func TestRouteRejectsNegativePricing(t *testing.T) {
	t.Parallel()
	r, _ := New()
	_, err := r.Route(context.Background(), &Request{}, []*Model{{ID: "x", Pricing: Pricing{InputPerMTok: -1}}})
	if err == nil {
		t.Fatal("negative pricing should return an error")
	}
}

func TestNewRejectsNaNConfig(t *testing.T) {
	t.Parallel()
	if _, err := New(WithAffinityPenalty(math.NaN())); err == nil {
		t.Fatal("NaN AffinityPenalty should be rejected")
	}
	if _, err := New(WithQualityOnMissing(math.NaN())); err == nil {
		t.Fatal("NaN QualityOnMissing should be rejected")
	}
	if _, err := New(WithWeights(Weights{Quality: math.Inf(1)})); err == nil {
		t.Fatal("Inf weight should be rejected")
	}
}

func TestRouteRespectsContextCancel(t *testing.T) {
	t.Parallel()
	r, _ := New()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := r.Route(ctx, &Request{}, []*Model{{ID: "a"}}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled context should surface, got %v", err)
	}
}

func TestRoutePredictorErrorMarksFallback(t *testing.T) {
	t.Parallel()
	r, err := New(WithPredictor(errPredictor{}))
	if err != nil {
		t.Fatal(err)
	}
	dec, err := r.Route(context.Background(), &Request{}, []*Model{{ID: "a"}, {ID: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range dec.Candidates {
		if c.Factors.Quality.Source != SourceFallback {
			t.Errorf("%s quality source = %q, want fallback", c.Model.ID, c.Factors.Quality.Source)
		}
		if c.Factors.Quality.Normalized != defaultQualityOnMissing {
			t.Errorf("%s fallback quality = %v, want %v", c.Model.ID, c.Factors.Quality.Normalized, defaultQualityOnMissing)
		}
	}
}

func TestRoutePartialQualityDropsFactorForMissing(t *testing.T) {
	t.Parallel()
	// Model "b" has no prediction; its quality factor must drop out and
	// the exposed Normalized must not read as "quality zero".
	r, _ := New(WithPredictor(partialPredictor{"a": 0.9}))
	dec, err := r.Route(context.Background(), &Request{ContextTokens: 1000}, []*Model{
		{ID: "a", Pricing: Pricing{InputPerMTok: 10}},
		{ID: "b", Pricing: Pricing{InputPerMTok: 10}},
	})
	if err != nil {
		t.Fatal(err)
	}
	var b *Candidate
	for i := range dec.Candidates {
		if dec.Candidates[i].Model.ID == "b" {
			b = &dec.Candidates[i]
		}
	}
	if b == nil {
		t.Fatal("model b missing from decision")
	}
	if b.Factors.Quality.Source != SourceMissing {
		t.Errorf("b quality source = %q, want missing", b.Factors.Quality.Source)
	}
	if b.Factors.Quality.Normalized != neutralNormalized {
		t.Errorf("b quality normalized = %v, want neutral %v", b.Factors.Quality.Normalized, neutralNormalized)
	}
}

func TestRouteRejectsIneligible(t *testing.T) {
	t.Parallel()
	r, err := New(WithRuntime(StaticRuntime{State: &RuntimeSnapshot{}}))
	if err != nil {
		t.Fatal(err)
	}
	pool := []*Model{
		{ID: "cloud", Deployment: DeploymentCloud},
		{ID: "onprem", Deployment: DeploymentOnPrem},
	}
	dec, err := r.Route(context.Background(), &Request{PrivacyLevel: 1}, pool)
	if err != nil {
		t.Fatal(err)
	}
	if dec.Selected.Model.ID != "onprem" {
		t.Fatalf("selected %s, want onprem", dec.Selected.Model.ID)
	}
	if dec.Candidates[1].Eligible || dec.Candidates[1].Reason != "privacy_blocked" {
		t.Fatalf("cloud should be rejected for privacy, got %+v", dec.Candidates[1])
	}
}

func TestRouteNoCandidate(t *testing.T) {
	t.Parallel()
	r, _ := New()
	_, err := r.Route(context.Background(), &Request{PrivacyLevel: 1}, []*Model{{ID: "cloud", Deployment: DeploymentCloud}})
	if !errors.Is(err, ErrNoCandidate) {
		t.Fatalf("want ErrNoCandidate, got %v", err)
	}
}

func TestRouteSingleCandidate(t *testing.T) {
	t.Parallel()
	r, _ := New()
	dec, err := r.Route(context.Background(), &Request{}, []*Model{{ID: "only"}})
	if err != nil {
		t.Fatal(err)
	}
	if dec.Selected.Score != 1 || dec.Selected.Reason != "single_candidate" {
		t.Fatalf("single candidate should score 1, got %+v", dec.Selected)
	}
}

func TestRouteQualityMissingDropsFactor(t *testing.T) {
	t.Parallel()
	// No predictor: every candidate lacks quality, so all fall back to
	// QualityOnMissing and the ranking is driven by cost, latency, load.
	r, err := New(WithRuntime(StaticRuntime{State: docExampleRuntime()}))
	if err != nil {
		t.Fatal(err)
	}
	dec, err := r.Route(context.Background(), &Request{ContextTokens: 1000}, docExamplePool())
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range dec.Candidates {
		if c.Factors.Quality.Source != SourceStatic {
			t.Errorf("%s quality source = %q, want %q", c.Model.ID, c.Factors.Quality.Source, SourceStatic)
		}
	}
}

func TestRouteSnapshotErrorKeepsRouting(t *testing.T) {
	t.Parallel()
	r, err := New(WithRuntime(errRuntime{}))
	if err != nil {
		t.Fatal(err)
	}
	dec, err := r.Route(context.Background(), &Request{}, []*Model{{ID: "a"}, {ID: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	if dec.Selected == nil {
		t.Fatal("routing should still pick a model when runtime fails")
	}
	for _, c := range dec.Candidates {
		if c.Factors.Latency.Source != SourceMissing || c.Factors.Load.Source != SourceMissing {
			t.Errorf("%s latency/load source = %q/%q, want missing when runtime is down",
				c.Model.ID, c.Factors.Latency.Source, c.Factors.Load.Source)
		}
		if c.Factors.Latency.Normalized != neutralNormalized || c.Factors.Load.Normalized != neutralNormalized {
			t.Errorf("%s latency/load normalized = %v/%v, want neutral",
				c.Model.ID, c.Factors.Latency.Normalized, c.Factors.Load.Normalized)
		}
	}
}

type errRuntime struct{}

func (errRuntime) Snapshot(context.Context, []string) (*RuntimeSnapshot, error) {
	return nil, errors.New("runtime unavailable")
}

func TestRouteTieBreaksByIDWhenCostEqual(t *testing.T) {
	t.Parallel()
	// Same cost and same (missing) everything: scores tie, so the
	// tie-break falls through to model ID.
	r, _ := New()
	pool := []*Model{
		{ID: "y", Pricing: Pricing{InputPerMTok: 1}},
		{ID: "x", Pricing: Pricing{InputPerMTok: 1}},
	}
	dec, err := r.Route(context.Background(), &Request{ContextTokens: 100}, pool)
	if err != nil {
		t.Fatal(err)
	}
	if dec.Selected.Model.ID != "x" {
		t.Fatalf("selected %s, want x (lowest id on tie)", dec.Selected.Model.ID)
	}
	if dec.Selected.Reason != "tie_break_cost" {
		t.Fatalf("reason = %q, want tie_break_cost", dec.Selected.Reason)
	}
}

func TestRouteNoCandidateKeepsReasons(t *testing.T) {
	t.Parallel()
	r, _ := New()
	dec, err := r.Route(context.Background(), &Request{PrivacyLevel: 1}, []*Model{
		{ID: "cloud", Deployment: DeploymentCloud},
		{ID: "cloud2", Deployment: DeploymentCloud},
	})
	if !errors.Is(err, ErrNoCandidate) {
		t.Fatalf("want ErrNoCandidate, got %v", err)
	}
	if dec == nil || len(dec.Candidates) != 2 {
		t.Fatalf("decision should carry both rejected candidates, got %+v", dec)
	}
	for _, c := range dec.Candidates {
		if c.Eligible || c.Reason != "privacy_blocked" {
			t.Errorf("%s = %+v, want rejected privacy_blocked", c.Model.ID, c)
		}
	}
}

func TestRouteWithExtraConstraintsKeepsContextWindow(t *testing.T) {
	t.Parallel()
	r, err := New(WithExtraConstraints(passConstraint{}))
	if err != nil {
		t.Fatal(err)
	}
	pool := []*Model{{ID: "small", ContextWindow: 1000, MaxOutputTokens: 500}, {ID: "big", ContextWindow: 100000}}
	dec, err := r.Route(context.Background(), &Request{ContextTokens: 800}, pool)
	if err != nil {
		t.Fatal(err)
	}
	if dec.Selected.Model.ID != "big" {
		t.Fatalf("selected %s, want big (small should fail context_window)", dec.Selected.Model.ID)
	}
}

type passConstraint struct{}

func (passConstraint) Name() string { return "pass" }

func (passConstraint) Check(*Request, *Model, *RuntimeSnapshot) (bool, string) { return true, "" }

func TestRouteNetworkDegradedShiftsAwayFromCloud(t *testing.T) {
	t.Parallel()
	pool := []*Model{
		{ID: "cloud", Deployment: DeploymentCloud, Capabilities: map[string]float64{"default": 0.8}},
		{ID: "onprem", Deployment: DeploymentOnPrem, Capabilities: map[string]float64{"default": 0.8}},
	}
	snapshot := func(state NetworkState) *RuntimeSnapshot {
		return &RuntimeSnapshot{NetworkState: state, ModelStates: map[string]ModelState{
			"cloud":  {P95LatencyMs: 1000, Available: true},
			"onprem": {P95LatencyMs: 1000, Available: true},
		}}
	}
	newRouter := func(state NetworkState) Router {
		r, err := New(WithPredictor(NewStaticPredictor()), WithRuntime(StaticRuntime{State: snapshot(state)}), WithObjective(ObjectiveSpeed))
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	req := &Request{TaskType: "default", ContextTokens: 100}

	onlineDec, err := newRouter(NetworkOnline).Route(context.Background(), req, pool)
	if err != nil {
		t.Fatal(err)
	}
	degradedDec, err := newRouter(NetworkDegraded).Route(context.Background(), req, pool)
	if err != nil {
		t.Fatal(err)
	}
	if onlineDec.Selected.Model.ID != "cloud" {
		t.Fatalf("online selected %s, want cloud so the degraded shift is observable", onlineDec.Selected.Model.ID)
	}
	if degradedDec.Selected.Model.ID != "onprem" {
		t.Fatalf("degraded selected %s, want onprem (cloud latency is inflated)", degradedDec.Selected.Model.ID)
	}
}
