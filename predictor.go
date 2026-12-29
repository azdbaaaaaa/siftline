package llmrouter

import (
	"context"
	"math"
	"sort"
	"strings"
)

// HistoryEntry is one observed (request, model, quality) record used by
// the static predictor to refine its capability-table lookup.
type HistoryEntry struct {
	Text     string
	TaskType string
	ModelID  string
	Quality  float64
	Vector   []float32
}

// StaticPredictor is the cold-start quality predictor. It looks up each
// model's capability score for the request's task type and, when history
// is available, blends in the observed quality of similar past requests.
type StaticPredictor struct {
	Classifier TaskClassifier
	Embedder   Embedder
	History    []HistoryEntry
	Neighbors  int
	// HistoryFloor is the minimum weight of the capability table once
	// history is present.
	HistoryFloor float64
	// HistoryRamp is the number of records per model at which the table
	// weight reaches HistoryFloor.
	HistoryRamp int
}

// NewStaticPredictor builds a predictor with default neighbour and blend
// settings.
func NewStaticPredictor() *StaticPredictor {
	return &StaticPredictor{
		Neighbors:    32,
		HistoryFloor: 0.3,
		HistoryRamp:  500,
	}
}

// Name implements QualityPredictor.
func (*StaticPredictor) Name() string { return "static" }

// Predict implements QualityPredictor.
func (p *StaticPredictor) Predict(ctx context.Context, req *Request, candidates []*Model) (map[string]float64, error) {
	taskType := req.TaskType
	if taskType == "" && p.Classifier != nil {
		if classified, _, err := p.Classifier.Classify(req); err == nil {
			taskType = classified
		}
	}
	if taskType == "" {
		taskType = "default"
	}

	var neighbors []neighbor
	if p.Embedder != nil && len(p.History) > 0 {
		if text := requestText(req); text != "" {
			if vec, err := p.Embedder.Embed(ctx, text); err == nil {
				neighbors = p.knn(vec, taskType)
			}
		}
	}

	scores := make(map[string]float64, len(candidates))
	historyCount := p.historyCountByModel()
	for _, m := range candidates {
		base := capabilityBase(m, taskType)
		observed, weight := neighborQuality(neighbors, m.ID)
		if weight <= 0 {
			scores[m.ID] = clampUnit(base)
			continue
		}
		alpha := math.Max(p.HistoryFloor, 1-float64(historyCount[m.ID])/float64(p.HistoryRamp))
		scores[m.ID] = clampUnit(alpha*base + (1-alpha)*observed)
	}
	return scores, nil
}

// historyCountByModel counts history records per model across all tasks.
func (p *StaticPredictor) historyCountByModel() map[string]int {
	counts := make(map[string]int)
	for _, h := range p.History {
		counts[h.ModelID]++
	}
	return counts
}

// neighbor is one history entry with its similarity to the request.
type neighbor struct {
	Similarity float64
	Entry      HistoryEntry
}

// knn returns the top-k positive-similarity history entries for the task.
func (p *StaticPredictor) knn(vec []float32, taskType string) []neighbor {
	if len(vec) == 0 {
		return nil
	}
	var found []neighbor
	for _, h := range p.History {
		if h.TaskType != taskType || len(h.Vector) == 0 {
			continue
		}
		sim := cosine(vec, h.Vector)
		if sim <= 0 {
			continue
		}
		found = append(found, neighbor{Similarity: sim, Entry: h})
	}
	sort.Slice(found, func(i, j int) bool { return found[i].Similarity > found[j].Similarity })
	if len(found) > p.Neighbors {
		found = found[:p.Neighbors]
	}
	return found
}

// neighborQuality is the similarity-weighted mean quality of the
// neighbours that ran on one model.
func neighborQuality(neighbors []neighbor, modelID string) (mean float64, weight float64) {
	sum := 0.0
	for _, n := range neighbors {
		if n.Entry.ModelID != modelID {
			continue
		}
		sum += n.Similarity * n.Entry.Quality
		weight += n.Similarity
	}
	if weight <= 0 {
		return 0, 0
	}
	return sum / weight, weight
}

// capabilityBase is the model's capability score for a task type, falling
// back to the mean over all task types and then to one half.
func capabilityBase(m *Model, taskType string) float64 {
	if v, ok := m.Capabilities[taskType]; ok {
		return v
	}
	if len(m.Capabilities) == 0 {
		return defaultQualityOnMissing
	}
	sum := 0.0
	for _, v := range m.Capabilities {
		sum += v
	}
	return sum / float64(len(m.Capabilities))
}

// cosine is the cosine similarity between two equal-length vectors. A
// length mismatch or a zero vector yields zero.
func cosine(a, b []float32) float64 {
	if len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// requestText concatenates the request's messages into one string.
func requestText(req *Request) string {
	var sb strings.Builder
	for _, m := range req.Messages {
		sb.WriteString(m.Role)
		sb.WriteString(": ")
		sb.WriteString(m.Content)
		sb.WriteString("\n")
	}
	return sb.String()
}
