package llmrouter

import "sort"

// factorKey identifies one additive factor.
type factorKey int

const (
	factorQuality factorKey = iota
	factorCost
	factorLatency
	factorLoad
	numFactors
)

// factorState is the per-candidate input to scoring.
type factorState struct {
	quality       float64
	qualityRaw    float64
	qualityOK     bool
	qualitySource string
	cost          float64
	costRaw       float64
	costOK        bool
	latency       float64
	latencyRaw    float64
	latencyOK     bool
	latencySource string
	load          float64
	loadRaw       float64
	loadOK        bool
	loadSource    string
}

// additiveScore combines the available factors of one candidate. Missing
// factors drop out and the remaining weights are rescaled to sum to one,
// so a candidate without data is neither rewarded nor punished for it.
func additiveScore(s factorState, w Weights) (float64, [numFactors]FactorValue) {
	weights := [numFactors]float64{w.Quality, w.Cost, w.Latency, w.Load}
	values := [numFactors]float64{s.quality, s.cost, s.latency, s.load}
	present := [numFactors]bool{s.qualityOK, s.costOK, s.latencyOK, s.loadOK}

	active := 0.0
	sum := 0.0
	for i := 0; i < int(numFactors); i++ {
		if !present[i] {
			continue
		}
		active += weights[i]
		sum += weights[i] * values[i]
	}
	if active > 0 {
		return clampUnit(sum / active), factorValues(s)
	}
	return neutralNormalized, factorValues(s)
}

func factorValues(s factorState) [numFactors]FactorValue {
	qualitySource := s.qualitySource
	if qualitySource == "" {
		qualitySource = sourceFor(s.qualityOK)
	}
	latencySource := s.latencySource
	if latencySource == "" {
		latencySource = sourceFor(s.latencyOK)
	}
	loadSource := s.loadSource
	if loadSource == "" {
		loadSource = sourceFor(s.loadOK)
	}
	// A missing factor reports the neutral value rather than zero, so
	// consumers reading Normalized do not mistake "no data" for "worst".
	quality := s.quality
	if !s.qualityOK {
		quality = neutralNormalized
	}
	latency := s.latency
	if !s.latencyOK {
		latency = neutralNormalized
	}
	load := s.load
	if !s.loadOK {
		load = neutralNormalized
	}
	return [numFactors]FactorValue{
		{Raw: s.qualityRaw, Normalized: quality, Source: qualitySource},
		{Raw: s.costRaw, Normalized: s.cost, Source: SourceDerived},
		{Raw: s.latencyRaw, Normalized: latency, Source: latencySource},
		{Raw: s.loadRaw, Normalized: load, Source: loadSource},
	}
}

func sourceFor(ok bool) string {
	if ok {
		return SourceRuntime
	}
	return SourceMissing
}

// affinityFactor returns the multiplicative session-affinity factor.
// Staying on the previous model, a new session, or a change of task type
// all score one; switching models within the same task scores
// AffinityPenalty. An empty previous task type counts as the same task.
func affinityFactor(current, previous *Model, prevTurn SessionTurn, hasTurn bool, currentTask string, penalty float64) float64 {
	if !hasTurn || previous == nil {
		return 1
	}
	if prevTurn.TaskType != "" && currentTask != "" && prevTurn.TaskType != currentTask {
		return 1
	}
	if current.ID == prevTurn.ModelID {
		return 1
	}
	return penalty
}

// indexOfModel returns the position of a model in the candidate slice.
func indexOfModel(cands []Candidate, id string) int {
	for i := range cands {
		if cands[i].Model.ID == id {
			return i
		}
	}
	return 0
}

// sortCandidates orders eligible candidates by score descending, then by
// cost ascending, then by model ID for determinism. Rejected candidates
// keep their input order at the end.
func sortCandidates(cands []Candidate) {
	sort.SliceStable(cands, func(i, j int) bool {
		a, b := cands[i], cands[j]
		if a.Eligible != b.Eligible {
			return a.Eligible
		}
		if !a.Eligible {
			return false
		}
		if a.Score != b.Score {
			return a.Score > b.Score
		}
		if a.Factors.Cost.Raw != b.Factors.Cost.Raw {
			return a.Factors.Cost.Raw < b.Factors.Cost.Raw
		}
		return a.Model.ID < b.Model.ID
	})
}
