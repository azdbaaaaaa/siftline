package siftline

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
)

// Battle is one observed pairwise outcome: on the request identified by
// Text/Vector/TaskType, Winner answered better than Loser. Battles are
// the training data of EloPredictor.
type Battle struct {
	Text     string
	Vector   []float32
	TaskType string
	Winner   string
	Loser    string
}

// BattlesFromRecords derives pairwise battles from recorded outcomes.
// Records are grouped by Outcome.RequestID and, within a group, by
// model: when a model was recorded more than once for the same request
// (retries) only its best outcome counts. A model with Success set beats
// one without it; among models with the same success flag, a quality gap
// of at least minGap counts as a win. The task type and text come from
// the first record of the group that carries a Request; groups with
// none are skipped.
func BattlesFromRecords(records []Record, minGap float64) []Battle {
	type group struct {
		req   *Request
		best  map[string]*Outcome
		order []string
	}
	var order []string
	byRequest := make(map[string]*group)
	for _, rec := range records {
		if rec.Decision == nil || rec.Outcome == nil {
			continue
		}
		key := rec.Outcome.RequestID
		if key == "" {
			continue
		}
		g, ok := byRequest[key]
		if !ok {
			g = &group{best: make(map[string]*Outcome)}
			byRequest[key] = g
			order = append(order, key)
		}
		if g.req == nil {
			g.req = rec.Request
		}
		prev, seen := g.best[rec.Outcome.ModelID]
		if !seen || betterOutcome(rec.Outcome, prev) {
			cp := *rec.Outcome
			g.best[rec.Outcome.ModelID] = &cp
		}
		if !seen {
			g.order = append(g.order, rec.Outcome.ModelID)
		}
	}
	var battles []Battle
	for _, key := range order {
		g := byRequest[key]
		if g.req == nil {
			continue
		}
		taskType := taskTypeOf(g.req)
		text := requestText(g.req)
		for _, w := range g.order {
			for _, l := range g.order {
				if w == l || !beats(g.best[w], g.best[l], minGap) {
					continue
				}
				battles = append(battles, Battle{Text: text, TaskType: taskType, Winner: w, Loser: l})
			}
		}
	}
	return battles
}

// betterOutcome reports whether a outranks b for the same request and
// model: success first, then quality.
func betterOutcome(a, b *Outcome) bool {
	if a.Success != b.Success {
		return a.Success
	}
	return a.ActualQuality > b.ActualQuality
}

func taskTypeOf(req *Request) string {
	if req.TaskType == "" {
		return "default"
	}
	return req.TaskType
}

// beats reports whether o1's model did better than o2's.
func beats(o1, o2 *Outcome, minGap float64) bool {
	if o1.Success != o2.Success {
		return o1.Success
	}
	return o1.ActualQuality-o2.ActualQuality >= minGap
}

// EloPredictor is a similarity-weighted Bradley-Terry quality predictor.
// Every candidate's score for a request is derived from an Elo-like
// rating fitted on the battles that resemble that request.
type EloPredictor struct {
	Classifier TaskClassifier
	Embedder   Embedder
	Battles    []Battle
	// MinBattles is the minimum number of battles with positive weight
	// needed to fit request-specific ratings; below it the global fit
	// is used.
	MinBattles int
	// Iterations controls how many gradient steps the fit performs.
	Iterations int
	// L2 is the ridge penalty that keeps ratings finite when the battle
	// graph is weakly connected.
	L2 float64
	// Anchor is each model's observed accuracy per task type, used to
	// place the relative Elo rating on an absolute [0, 1] scale. It has
	// the same shape as Model.Capabilities and falls back the same way
	// (task value, then the model's mean, then one half). Only when
	// Anchor is empty altogether does the score become sigma(rating),
	// which ranks correctly but centres every model near one half.
	Anchor map[string]map[string]float64
	// Gain converts a rating difference into a probability difference.
	// The default matches the slope of sigma at zero.
	Gain float64

	mu           sync.Mutex
	global       map[string]map[string]float64
	vecMu        sync.Mutex
	vectorsReady bool
	validated    bool
}

// validateOnce runs Validate the first time Predict is called.
func (p *EloPredictor) validateOnce() error {
	p.vecMu.Lock()
	defer p.vecMu.Unlock()
	if !p.validated {
		if err := p.Validate(); err != nil {
			return err
		}
		p.validated = true
	}
	return nil
}

// ErrEloConfig is returned when an EloPredictor has invalid settings.
var ErrEloConfig = errors.New("siftline: invalid elo predictor config")

const (
	eloDefaultMinBattles = 10
	eloDefaultIterations = 300
	eloDefaultL2         = 1e-3
	eloDefaultGain       = 0.25
)

// NewEloPredictor builds a predictor with default fit settings.
func NewEloPredictor(battles []Battle) *EloPredictor {
	return &EloPredictor{
		Battles:    battles,
		MinBattles: eloDefaultMinBattles,
		Iterations: eloDefaultIterations,
		L2:         eloDefaultL2,
		Gain:       eloDefaultGain,
	}
}

// Name implements QualityPredictor.
func (*EloPredictor) Name() string { return "elo" }

// Validate rejects settings that would make the fit meaningless or
// invert the anchored score.
func (p *EloPredictor) Validate() error {
	switch {
	case p.Gain <= 0 || math.IsNaN(p.Gain) || math.IsInf(p.Gain, 0):
		return fmt.Errorf("%w: Gain must be finite and > 0, got %v", ErrEloConfig, p.Gain)
	case p.Iterations <= 0:
		return fmt.Errorf("%w: Iterations must be > 0, got %d", ErrEloConfig, p.Iterations)
	case p.MinBattles < 0:
		return fmt.Errorf("%w: MinBattles must be >= 0, got %d", ErrEloConfig, p.MinBattles)
	case p.L2 < 0 || math.IsNaN(p.L2):
		return fmt.Errorf("%w: L2 must be >= 0, got %v", ErrEloConfig, p.L2)
	}
	return nil
}

// Predict implements QualityPredictor.
//
// The fit is done over the battles that share the request's task type;
// the similarity between the request and each battle's request is used
// as that battle's sample weight. Models without any battle fall back
// to the global rating.
func (p *EloPredictor) Predict(ctx context.Context, req *Request, candidates []*Model) (map[string]float64, error) {
	if err := p.validateOnce(); err != nil {
		return nil, err
	}
	taskType := taskTypeOf(req)
	if req.TaskType == "" && p.Classifier != nil {
		if classified, _, err := p.Classifier.Classify(req); err == nil && classified != "" {
			taskType = classified
		}
	}
	var reqVec []float32
	if p.Embedder != nil {
		if text := requestText(req); text != "" {
			vec, err := p.Embedder.Embed(ctx, text)
			if err != nil {
				return nil, fmt.Errorf("siftline: elo embed request: %w", err)
			}
			reqVec = vec
		}
	}
	if err := p.ensureVectors(ctx); err != nil {
		return nil, err
	}
	scores := make(map[string]float64, len(candidates))
	for _, m := range candidates {
		scores[m.ID] = p.score(taskType, reqVec, m)
	}
	return scores, nil
}

// ensureVectors embeds every battle that has text but no vector, once.
// Battles built by BattlesFromRecords carry text only; without this
// step a request vector would have nothing to compare against.
func (p *EloPredictor) ensureVectors(ctx context.Context) error {
	if p.Embedder == nil || p.vectorsReady {
		return nil
	}
	p.vecMu.Lock()
	defer p.vecMu.Unlock()
	if p.vectorsReady {
		return nil
	}
	filled := make([]Battle, len(p.Battles))
	copy(filled, p.Battles)
	for i := range filled {
		if len(filled[i].Vector) > 0 || filled[i].Text == "" {
			continue
		}
		vec, err := p.Embedder.Embed(ctx, filled[i].Text)
		if err != nil {
			return fmt.Errorf("siftline: elo embed battle: %w", err)
		}
		filled[i].Vector = vec
	}
	p.Battles = filled
	p.vectorsReady = true
	return nil
}

// score places the request-specific rating on an absolute scale. With an
// anchor for the model, the score is the anchored accuracy shifted by
// the request's rating relative to the global rating; otherwise it is
// sigma(rating).
func (p *EloPredictor) score(taskType string, reqVec []float32, m *Model) float64 {
	rating := p.rating(taskType, reqVec, m.ID)
	anchor, ok := p.anchor(m.ID, taskType)
	if !ok {
		return clampUnit(1 / (1 + math.Exp(-rating)))
	}
	shift := rating - p.globalRating(taskType, m.ID)
	return clampUnit(anchor + p.Gain*shift)
}

// anchor is the model's observed accuracy for the task. It falls back
// the same way StaticPredictor's capability lookup does: the mean over
// the model's anchored tasks, then one half. This keeps a predictor
// without an Embedder identical to StaticPredictor even when the
// anchor table has gaps.
func (p *EloPredictor) anchor(modelID, taskType string) (float64, bool) {
	if len(p.Anchor) == 0 {
		return 0, false
	}
	if tasks, ok := p.Anchor[modelID]; ok {
		if v, ok := tasks[taskType]; ok {
			return v, true
		}
		if len(tasks) > 0 {
			sum := 0.0
			for _, v := range tasks {
				sum += v
			}
			return sum / float64(len(tasks)), true
		}
	}
	return defaultQualityOnMissing, true
}

// rating returns one model's request-specific rating, or the global
// rating when too few similar battles exist.
func (p *EloPredictor) rating(taskType string, reqVec []float32, modelID string) float64 {
	if reqVec == nil {
		return p.globalRating(taskType, modelID)
	}
	weighted, total := p.selectBattles(taskType, reqVec)
	if len(weighted) < p.MinBattles || total <= 0 {
		return p.globalRating(taskType, modelID)
	}
	ratings := fitBradleyTerry(weighted, p.Iterations, p.L2)
	if r, ok := ratings[modelID]; ok {
		return r
	}
	return p.globalRating(taskType, modelID)
}

// selectBattles returns the battles of the task type together with the
// request's similarity to each. Without a request vector every battle
// of the task type gets weight one.
func (p *EloPredictor) selectBattles(taskType string, reqVec []float32) ([]weightedBattle, float64) {
	var out []weightedBattle
	total := 0.0
	for _, b := range p.Battles {
		if b.TaskType != taskType {
			continue
		}
		weight := 1.0
		if reqVec != nil {
			weight = cosine(reqVec, b.Vector)
			if weight <= 0 {
				continue
			}
		}
		out = append(out, weightedBattle{winner: b.Winner, loser: b.Loser, weight: weight})
		total += weight
	}
	return out, total
}

type weightedBattle struct {
	winner string
	loser  string
	weight float64
}

// fitBradleyTerry fits Elo-like ratings by gradient ascent on the
// weighted log-likelihood with L2 regularisation. The mean rating is
// held at zero so the solution is identifiable.
func fitBradleyTerry(battles []weightedBattle, iterations int, l2 float64) map[string]float64 {
	if len(battles) == 0 || iterations <= 0 {
		return nil
	}
	idx := make(map[string]int)
	for _, b := range battles {
		if _, ok := idx[b.winner]; !ok {
			idx[b.winner] = len(idx)
		}
		if _, ok := idx[b.loser]; !ok {
			idx[b.loser] = len(idx)
		}
	}
	n := len(idx)
	rating := make([]float64, n)
	totalWeight := 0.0
	for _, b := range battles {
		totalWeight += b.weight
	}
	if totalWeight <= 0 {
		return nil
	}
	const lr = 0.5
	for range iterations {
		grad := make([]float64, n)
		for _, b := range battles {
			wi, li := idx[b.winner], idx[b.loser]
			pWin := 1 / (1 + math.Exp(-(rating[wi] - rating[li])))
			err := b.weight * (1 - pWin)
			grad[wi] += err
			grad[li] -= err
		}
		mean := 0.0
		for i := range grad {
			grad[i] = grad[i]/totalWeight - l2*rating[i]
			rating[i] += lr * grad[i]
			mean += rating[i]
		}
		mean /= float64(n)
		for i := range rating {
			rating[i] -= mean
		}
	}
	out := make(map[string]float64, n)
	for id, i := range idx {
		out[id] = rating[i]
	}
	return out
}

// globalRating fits ratings on all battles of the task type with equal
// weight and caches the result per task type.
func (p *EloPredictor) globalRating(taskType, modelID string) float64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.global == nil {
		p.global = make(map[string]map[string]float64)
	}
	if _, ok := p.global[taskType]; !ok {
		battles := make([]weightedBattle, 0, len(p.Battles))
		for _, b := range p.Battles {
			if b.TaskType == taskType {
				battles = append(battles, weightedBattle{winner: b.Winner, loser: b.Loser, weight: 1})
			}
		}
		p.global[taskType] = fitBradleyTerry(battles, p.Iterations, p.L2)
	}
	if r, ok := p.global[taskType][modelID]; ok {
		return r
	}
	return 0
}
