package siftline

import (
	"math"
	"sort"
)

const (
	defaultOutputTokens       = 512
	defaultAffinityPenalty    = 0.85
	defaultQualityOnMissing   = 0.5
	defaultLatencyK           = 2.0
	defaultCostExponent       = 0.5
	maxErrorRate              = 0.5
	degradedLatencyMultiplier = 1.5
	neutralNormalized         = 0.5
)

// estimateCost returns the per-request cost of a model in its pricing
// currency. Negative prices are treated as zero.
func estimateCost(model *Model, inputTokens, outputTokens int) float64 {
	in := math.Max(0, model.Pricing.InputPerMTok)
	out := math.Max(0, model.Pricing.OutputPerMTok)
	return float64(inputTokens)*in/1e6 + float64(outputTokens)*out/1e6
}

// normalizeCost maps cost onto [0, 1] as (minNonZero / cost) ^ exponent.
// The cheapest non-zero candidate scores one. With exponent 1 anything
// twice as expensive scores one half; with exponent 0.5 it scores about
// 0.71, which keeps a sixty-fold price spread from collapsing every
// other candidate to near zero. When every candidate is free all of
// them score one.
func normalizeCost(cost float64, minNonZero float64, exponent float64) float64 {
	if cost <= 0 {
		return 1
	}
	if minNonZero <= 0 {
		return 1
	}
	if exponent <= 0 {
		exponent = defaultCostExponent
	}
	score := math.Pow(minNonZero/cost, exponent)
	if score > 1 {
		return 1
	}
	return score
}

// minNonZeroCost returns the smallest positive cost in the candidate set.
func minNonZeroCost(costs []float64) float64 {
	min := 0.0
	for _, c := range costs {
		if c > 0 && (min == 0 || c < min) {
			min = c
		}
	}
	return min
}

// effectiveLatency picks the latency to use for a model: P95 first, then
// P50. A degraded egress network inflates cloud latencies.
func effectiveLatency(model *Model, state ModelState, network NetworkState) (float64, bool) {
	lat := state.P95LatencyMs
	if lat <= 0 {
		lat = state.P50LatencyMs
	}
	if lat <= 0 {
		return 0, false
	}
	if network == NetworkDegraded && model.Deployment == DeploymentCloud {
		lat *= degradedLatencyMultiplier
	}
	return lat, true
}

// normalizeLatency compresses latency onto (0, 1] with the median
// candidate anchored at one half. k controls how steeply slower models
// are punished; k must be positive.
func normalizeLatency(latency, reference, k float64) float64 {
	if reference <= 0 || k <= 0 {
		return 1
	}
	ratio := latency / reference
	return 1 / (1 + math.Pow(ratio, k))
}

// medianLatency returns the median of the observed latencies. It returns
// zero when no candidate reports a latency.
func medianLatency(latencies []float64) float64 {
	observed := make([]float64, 0, len(latencies))
	for _, l := range latencies {
		if l > 0 {
			observed = append(observed, l)
		}
	}
	if len(observed) == 0 {
		return 0
	}
	sort.Float64s(observed)
	mid := len(observed) / 2
	if len(observed)%2 == 1 {
		return observed[mid]
	}
	return (observed[mid-1] + observed[mid]) / 2
}

// rawLoad combines concurrency and error rate into an unbounded load
// value. A model configured with MaxInflight uses it as the denominator;
// otherwise the busiest candidate sets the scale.
func rawLoad(state ModelState, fallbackMaxInflight int) float64 {
	maxInflight := fallbackMaxInflight
	if maxInflight <= 0 {
		maxInflight = 1
	}
	return float64(state.Inflight)/float64(maxInflight) + math.Max(0, state.ErrorRate)
}

// normalizeLoad inverts min-max so the idlest candidate scores one and
// the busiest scores zero. When every candidate is equally loaded they all
// score one half.
func normalizeLoad(load float64, min, max float64) float64 {
	if max <= min {
		return neutralNormalized
	}
	score := 1 - (load-min)/(max-min)
	return math.Max(0, math.Min(1, score))
}

// normalizeWeights clamps negative weights to zero and scales the rest to
// sum to one. An all-zero configuration falls back to equal weights.
func normalizeWeights(w Weights) Weights {
	w.Quality = math.Max(0, w.Quality)
	w.Cost = math.Max(0, w.Cost)
	w.Latency = math.Max(0, w.Latency)
	w.Load = math.Max(0, w.Load)
	sum := w.Quality + w.Cost + w.Latency + w.Load
	if sum <= 0 {
		return Weights{Quality: 0.25, Cost: 0.25, Latency: 0.25, Load: 0.25}
	}
	return Weights{
		Quality: w.Quality / sum,
		Cost:    w.Cost / sum,
		Latency: w.Latency / sum,
		Load:    w.Load / sum,
	}
}

// weightsForObjective returns the preset weights of an objective.
func weightsForObjective(obj Objective) Weights {
	switch obj {
	case ObjectiveQuality:
		return Weights{Quality: 0.75, Cost: 0.05, Latency: 0.10, Load: 0.10}
	case ObjectiveCost:
		return Weights{Quality: 0.20, Cost: 0.60, Latency: 0.10, Load: 0.10}
	case ObjectiveSpeed:
		return Weights{Quality: 0.25, Cost: 0.10, Latency: 0.55, Load: 0.10}
	default:
		return Weights{Quality: 0.40, Cost: 0.20, Latency: 0.25, Load: 0.15}
	}
}

// clampUnit keeps a value inside [0, 1].
func clampUnit(v float64) float64 {
	if v < 0 || math.IsNaN(v) {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}
