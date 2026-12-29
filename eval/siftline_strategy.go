package eval

import (
	"context"

	"github.com/azdbaaaaaa/siftline"
)

// SiftlineStrategy adapts the siftline router to the Strategy
// interface. Capabilities come from the train split; cost comes from
// the dataset's per-sample cost for each model. No runtime source is
// provided, so latency and load factors drop out and the score is
// driven by quality and cost only.
type SiftlineStrategy struct {
	name   string
	d      *Dataset
	router siftline.Router
	pool   []*siftline.Model
}

// NewSiftlineStrategy builds a router over the dataset's models with
// the given objective.
func NewSiftlineStrategy(d *Dataset, obj siftline.Objective) (*SiftlineStrategy, error) {
	pool := make([]*siftline.Model, len(d.Models))
	for i, m := range d.Models {
		caps := make(map[string]float64, len(d.CapabilitiesTrain[m]))
		for k, v := range d.CapabilitiesTrain[m] {
			caps[k] = v
		}
		pool[i] = &siftline.Model{
			ID:            m,
			Capabilities:  caps,
			ContextWindow: 1 << 30,
		}
	}
	r, err := siftline.New(
		siftline.WithPredictor(siftline.NewStaticPredictor()),
		siftline.WithObjective(obj),
	)
	if err != nil {
		return nil, err
	}
	return &SiftlineStrategy{
		name:   "siftline_" + string(obj),
		d:      d,
		router: r,
		pool:   pool,
	}, nil
}

// Name implements Strategy.
func (s *SiftlineStrategy) Name() string { return s.name }

// Select implements Strategy.
//
// The dataset has a per-sample cost per model but no token counts, so
// the cost is injected through Pricing with ContextTokens fixed at one
// million: price × 1M / 1e6 equals the sample cost exactly. Because
// cost normalisation is a ratio against the cheapest candidate, only
// relative cost matters and this injection preserves it.
func (s *SiftlineStrategy) Select(i int) int {
	reqPool := make([]*siftline.Model, len(s.pool))
	for k, m := range s.pool {
		cp := *m
		cp.Pricing = siftline.Pricing{InputPerMTok: s.d.Cost[m.ID][i]}
		reqPool[k] = &cp
	}
	req := &siftline.Request{
		TaskType:      s.d.EvalNames[i],
		ContextTokens: 1_000_000,
	}
	dec, err := s.router.Route(context.Background(), req, reqPool)
	if err != nil {
		return -1
	}
	for k, m := range s.d.Models {
		if m == dec.Selected.Model.ID {
			return k
		}
	}
	return -1
}

// RunAll evaluates every baseline and every siftline objective.
func RunAll(d *Dataset) []Result {
	var results []Result
	results = append(results, Evaluate(d, NewOracle(d)))
	results = append(results, Evaluate(d, StrongestSingle(d)))
	results = append(results, Evaluate(d, CheapestSingle(d)))
	results = append(results, Evaluate(d, NewTableLookup(d)))
	for _, obj := range []siftline.Objective{
		siftline.ObjectiveQuality, siftline.ObjectiveBalanced, siftline.ObjectiveCost, siftline.ObjectiveSpeed,
	} {
		s, err := NewSiftlineStrategy(d, obj)
		if err != nil {
			continue
		}
		results = append(results, Evaluate(d, s))
	}
	return results
}
