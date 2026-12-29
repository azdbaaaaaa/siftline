package llmrouter

import (
	"context"
	"math"
	"testing"
)

type hashEmbedder struct{}

func (hashEmbedder) Embed(_ context.Context, text string) ([]float32, error) {
	v := make([]float32, 4)
	for _, r := range text {
		v[int(r)%4] += 1
	}
	return v, nil
}

func TestStaticPredictorUsesCapabilityTable(t *testing.T) {
	t.Parallel()
	p := NewStaticPredictor()
	models := []*Model{
		{ID: "a", Capabilities: map[string]float64{"code": 0.9, "chat": 0.5}},
		{ID: "b", Capabilities: map[string]float64{"code": 0.6}},
	}
	got, err := p.Predict(context.Background(), &Request{TaskType: "code"}, models)
	if err != nil {
		t.Fatal(err)
	}
	if got["a"] != 0.9 || got["b"] != 0.6 {
		t.Fatalf("scores = %v", got)
	}
}

func TestStaticPredictorFallsBackToMean(t *testing.T) {
	t.Parallel()
	p := NewStaticPredictor()
	models := []*Model{{ID: "a", Capabilities: map[string]float64{"code": 0.8, "chat": 0.4}}}
	got, _ := p.Predict(context.Background(), &Request{TaskType: "math"}, models)
	if math.Abs(got["a"]-0.6) > 1e-9 {
		t.Fatalf("unknown task should use mean 0.6, got %v", got["a"])
	}
	none, _ := p.Predict(context.Background(), &Request{TaskType: "math"}, []*Model{{ID: "b"}})
	if none["b"] != 0.5 {
		t.Fatalf("no capabilities should use 0.5, got %v", none["b"])
	}
}

func TestStaticPredictorBlendsHistory(t *testing.T) {
	t.Parallel()
	// Model "a" has a high table score but history says it does poorly on
	// requests like this one; with enough records history should win.
	p := NewStaticPredictor()
	p.Embedder = hashEmbedder{}
	p.HistoryRamp = 10
	for range 20 {
		p.History = append(p.History, HistoryEntry{
			TaskType: "code", ModelID: "a", Quality: 0.2,
			Vector: []float32{1, 1, 1, 1},
		})
	}
	models := []*Model{{ID: "a", Capabilities: map[string]float64{"code": 0.95}}}
	got, _ := p.Predict(context.Background(), &Request{TaskType: "code", Messages: []Message{{Role: "user", Content: "abcd"}}}, models)
	if got["a"] >= 0.95 {
		t.Fatalf("history should pull the score down, got %v", got["a"])
	}
	if got["a"] < 0.3 {
		t.Fatalf("table should keep a floor weight, got %v", got["a"])
	}
}

func TestCosine(t *testing.T) {
	t.Parallel()
	if got := cosine([]float32{1, 0}, []float32{1, 0}); got != 1 {
		t.Fatalf("identical vectors = %v", got)
	}
	if got := cosine([]float32{1, 0}, []float32{0, 1}); math.Abs(got) > 1e-9 {
		t.Fatalf("orthogonal vectors = %v", got)
	}
	if got := cosine([]float32{1, 0}, []float32{0}); got != 0 {
		t.Fatalf("length mismatch = %v", got)
	}
}

func TestStaticPredictorFallsBackWhenNoSimilarHistory(t *testing.T) {
	t.Parallel()
	// History vectors are orthogonal to the request, so no neighbour
	// survives and the table score is used unchanged.
	p := NewStaticPredictor()
	p.Embedder = hashEmbedder{}
	p.History = []HistoryEntry{{TaskType: "code", ModelID: "a", Quality: 0.1, Vector: []float32{0, 0, 0, 1}}}
	models := []*Model{{ID: "a", Capabilities: map[string]float64{"code": 0.9}}}
	got, _ := p.Predict(context.Background(), &Request{TaskType: "code", Messages: []Message{{Content: "a"}}}, models)
	if math.Abs(got["a"]-0.9) > 1e-9 {
		t.Fatalf("no similar history should keep table score, got %v", got["a"])
	}
}

func TestStaticPredictorAlphaUsesTotalHistoryCount(t *testing.T) {
	t.Parallel()
	p := NewStaticPredictor()
	p.Embedder = hashEmbedder{}
	// The table weight decays with the model's total history count,
	// not with the number of neighbours selected, so even a small K
	// reaches the floor once there are enough records.
	p.HistoryRamp = 10
	for range 50 {
		p.History = append(p.History, HistoryEntry{
			TaskType: "code", ModelID: "a", Quality: 0.0,
			Vector: []float32{1, 1, 1, 1},
		})
	}
	models := []*Model{{ID: "a", Capabilities: map[string]float64{"code": 1.0}}}
	got, _ := p.Predict(context.Background(), &Request{TaskType: "code", Messages: []Message{{Content: "abcd"}}}, models)
	// n is the total history for the model (50), not the K neighbours,
	// so alpha reaches the floor of 0.3 and the blend is 0.3.
	if math.Abs(got["a"]-0.3) > 1e-9 {
		t.Fatalf("alpha should hit floor with 50 records, got %v", got["a"])
	}
}
