package siftline

import (
	"context"
	"errors"
	"math"
	"sync"
	"testing"
)

func battlesFromPairs(pairs [][2]string) []Battle {
	out := make([]Battle, 0, len(pairs))
	for _, p := range pairs {
		out = append(out, Battle{TaskType: "code", Winner: p[0], Loser: p[1]})
	}
	return out
}

func weighted(battles []Battle) []weightedBattle {
	out := make([]weightedBattle, 0, len(battles))
	for _, b := range battles {
		out = append(out, weightedBattle{winner: b.Winner, loser: b.Loser, weight: 1})
	}
	return out
}

type fixedEmbedder struct{ vec []float32 }

func (f fixedEmbedder) Embed(context.Context, string) ([]float32, error) { return f.vec, nil }

func TestFitBradleyTerryRanksWinnersHigher(t *testing.T) {
	t.Parallel()
	battles := battlesFromPairs([][2]string{{"a", "b"}, {"a", "b"}, {"b", "c"}, {"b", "c"}})
	r := fitBradleyTerry(weighted(battles), 500, 1e-6)
	if !(r["a"] > r["b"] && r["b"] > r["c"]) {
		t.Fatalf("ratings not ordered: %v", r)
	}
}

func TestFitBradleyTerryIsTransitive(t *testing.T) {
	t.Parallel()
	battles := battlesFromPairs([][2]string{{"a", "b"}, {"b", "c"}, {"a", "c"}})
	r := fitBradleyTerry(weighted(battles), 500, 1e-6)
	if !(r["a"] > r["b"] && r["b"] > r["c"]) {
		t.Fatalf("ratings not ordered: %v", r)
	}
}

func TestEloPredictorScoresAreMonotonicInRatings(t *testing.T) {
	t.Parallel()
	pairs := make([][2]string, 0, 12)
	for range 10 {
		pairs = append(pairs, [2]string{"a", "b"})
	}
	for range 2 {
		pairs = append(pairs, [2]string{"b", "a"})
	}
	p := NewEloPredictor(battlesFromPairs(pairs))
	got, err := p.Predict(context.Background(), &Request{TaskType: "code"}, []*Model{{ID: "a"}, {ID: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	if got["a"] <= got["b"] {
		t.Fatalf("a should beat b: %v", got)
	}
	if got["a"] > 1 || got["a"] < 0 {
		t.Fatalf("score out of range: %v", got)
	}
}

func TestEloPredictorUsesSimilarityWeights(t *testing.T) {
	t.Parallel()
	// Globally a wins 6 and b wins 4, so the global fit ranks a above
	// b. The request is similar only to the cluster where b wins, so a
	// similarity-weighted fit must rank b above a.
	var battles []Battle
	for range 6 {
		battles = append(battles, Battle{TaskType: "code", Winner: "a", Loser: "b", Vector: []float32{1, 0}})
	}
	for range 4 {
		battles = append(battles, Battle{TaskType: "code", Winner: "b", Loser: "a", Vector: []float32{0, 1}})
	}
	models := []*Model{{ID: "a"}, {ID: "b"}}
	global := NewEloPredictor(battles)
	global.MinBattles = 2
	got, err := global.Predict(context.Background(), &Request{TaskType: "code"}, models)
	if err != nil {
		t.Fatal(err)
	}
	if got["a"] <= got["b"] {
		t.Fatalf("global fit should rank a above b: %v", got)
	}

	local := NewEloPredictor(battles)
	local.MinBattles = 2
	local.Embedder = fixedEmbedder{[]float32{0, 1}}
	got, err = local.Predict(context.Background(), &Request{TaskType: "code", Messages: []Message{{Role: "user", Content: "x"}}}, models)
	if err != nil {
		t.Fatal(err)
	}
	if got["b"] <= got["a"] {
		t.Fatalf("similarity-weighted fit should rank b above a: %v", got)
	}
}

func TestEloPredictorFallsBackToGlobalWhenTooFewBattles(t *testing.T) {
	t.Parallel()
	p := NewEloPredictor(battlesFromPairs([][2]string{{"a", "b"}}))
	p.MinBattles = 10
	got, err := p.Predict(context.Background(), &Request{TaskType: "code"}, []*Model{{ID: "a"}, {ID: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	if got["a"] <= got["b"] {
		t.Fatalf("global fit should rank a above b: %v", got)
	}
}

func TestEloPredictorUnknownModelGetsHalf(t *testing.T) {
	t.Parallel()
	p := NewEloPredictor(battlesFromPairs([][2]string{{"a", "b"}}))
	got, _ := p.Predict(context.Background(), &Request{TaskType: "code"}, []*Model{{ID: "a"}, {ID: "c"}})
	if math.Abs(got["c"]-0.5) > 1e-9 {
		t.Fatalf("unknown model should get 0.5, got %v", got["c"])
	}
}

func TestEloPredictorEmptyBattlesGiveHalf(t *testing.T) {
	t.Parallel()
	p := NewEloPredictor(nil)
	got, err := p.Predict(context.Background(), &Request{TaskType: "code"}, []*Model{{ID: "a"}, {ID: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	if got["a"] != 0.5 || got["b"] != 0.5 {
		t.Fatalf("no battles should give 0.5, got %v", got)
	}
}

func TestBattlesFromRecordsDerivesPairs(t *testing.T) {
	t.Parallel()
	mk := func(reqID, modelID string, ok bool) Record {
		req := &Request{ID: reqID, TaskType: "code"}
		return Record{
			Decision: &Decision{},
			Outcome:  &Outcome{RequestID: reqID, ModelID: modelID, Success: ok},
			Request:  req,
		}
	}
	records := []Record{
		mk("r1", "a", true),
		mk("r1", "b", false),
		mk("r2", "a", false),
		mk("r2", "b", true),
	}
	battles := BattlesFromRecords(records, 0.1)
	if len(battles) != 2 {
		t.Fatalf("want 2 battles, got %d: %+v", len(battles), battles)
	}
	for _, b := range battles {
		if b.TaskType != "code" {
			t.Fatalf("battle task = %q", b.TaskType)
		}
	}
	if !((battles[0].Winner == "a" && battles[0].Loser == "b") || (battles[1].Winner == "a" && battles[1].Loser == "b")) {
		t.Fatalf("a should beat b on r1: %+v", battles)
	}
}

func TestBattlesFromRecordsUsesQualityGap(t *testing.T) {
	t.Parallel()
	mk := func(modelID string, q float64) Record {
		req := &Request{ID: "r1", TaskType: "chat"}
		return Record{
			Decision: &Decision{},
			Outcome:  &Outcome{RequestID: "r1", ModelID: modelID, ActualQuality: q, Success: true},
			Request:  req,
		}
	}
	battles := BattlesFromRecords([]Record{mk("a", 0.9), mk("b", 0.5)}, 0.2)
	if len(battles) != 1 || battles[0].Winner != "a" || battles[0].Loser != "b" {
		t.Fatalf("quality gap should yield one battle a>b: %+v", battles)
	}
	if got := BattlesFromRecords([]Record{mk("a", 0.9), mk("b", 0.8)}, 0.2); len(got) != 0 {
		t.Fatalf("gap below minGap should yield no battle: %+v", got)
	}
}

func TestBattlesFromRecordsIgnoresIncompleteRecords(t *testing.T) {
	t.Parallel()
	req := &Request{ID: "r1"}
	records := []Record{
		{Outcome: &Outcome{RequestID: "r1", ModelID: "a", Success: true}},
		{Decision: &Decision{}},
		{Decision: &Decision{}, Outcome: &Outcome{ModelID: "a", Success: true}, Request: req},
		{Decision: &Decision{}, Outcome: &Outcome{RequestID: "r1", ModelID: "a", Success: true}},
	}
	if got := BattlesFromRecords(records, 0.1); len(got) != 0 {
		t.Fatalf("incomplete records should yield no battles: %+v", got)
	}
}

func TestEloPredictorWithRouter(t *testing.T) {
	t.Parallel()
	pairs := make([][2]string, 0, 10)
	for range 10 {
		pairs = append(pairs, [2]string{"good", "cheap"})
	}
	elo := NewEloPredictor(battlesFromPairs(pairs))
	elo.Anchor = map[string]map[string]float64{"good": {"code": 0.9}, "cheap": {"code": 0.3}}
	r, err := New(WithPredictor(elo), WithObjective(ObjectiveQuality))
	if err != nil {
		t.Fatal(err)
	}
	pool := []*Model{
		{ID: "good", Pricing: Pricing{InputPerMTok: 30, OutputPerMTok: 60}, ContextWindow: 1000},
		{ID: "cheap", Pricing: Pricing{InputPerMTok: 0.2, OutputPerMTok: 0.2}, ContextWindow: 1000},
	}
	dec, err := r.Route(context.Background(), &Request{TaskType: "code", ContextTokens: 100}, pool)
	if err != nil {
		t.Fatal(err)
	}
	if dec.Selected.Model.ID != "good" {
		t.Fatalf("quality objective should pick good, got %s", dec.Selected.Model.ID)
	}
	if dec.Trace.Predictor != "elo" {
		t.Fatalf("trace predictor = %q", dec.Trace.Predictor)
	}
}

func TestEloPredictorAnchorEqualsTableWithoutSimilarity(t *testing.T) {
	t.Parallel()
	// Without a request vector the request-specific rating equals the
	// global one, so the anchored score is exactly the anchor.
	battles := battlesFromPairs([][2]string{{"a", "b"}, {"b", "c"}, {"a", "c"}})
	p := NewEloPredictor(battles)
	p.Anchor = map[string]map[string]float64{"a": {"code": 0.8}, "b": {"code": 0.6}, "c": {"code": 0.4}}
	got, err := p.Predict(context.Background(), &Request{TaskType: "code"}, []*Model{{ID: "a"}, {ID: "b"}, {ID: "c"}})
	if err != nil {
		t.Fatal(err)
	}
	for id, tasks := range p.Anchor {
		want := tasks["code"]
		if math.Abs(got[id]-want) > 1e-9 {
			t.Fatalf("%s = %v, want anchor %v", id, got[id], want)
		}
	}
}

func TestEloPredictorAnchorShiftsByLocalRating(t *testing.T) {
	t.Parallel()
	// Globally a wins 6 and b wins 4. The request resembles the cluster
	// where b wins, so b's local rating rises above its global one and
	// its anchored score must rise; a's must fall.
	var battles []Battle
	for range 6 {
		battles = append(battles, Battle{TaskType: "code", Winner: "a", Loser: "b", Vector: []float32{1, 0}})
	}
	for range 4 {
		battles = append(battles, Battle{TaskType: "code", Winner: "b", Loser: "a", Vector: []float32{0, 1}})
	}
	p := NewEloPredictor(battles)
	p.MinBattles = 2
	p.Anchor = map[string]map[string]float64{"a": {"code": 0.7}, "b": {"code": 0.6}}
	p.Embedder = fixedEmbedder{[]float32{0, 1}}
	got, err := p.Predict(context.Background(), &Request{TaskType: "code", Messages: []Message{{Role: "user", Content: "x"}}}, []*Model{{ID: "a"}, {ID: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	if got["b"] <= 0.6 || got["a"] >= 0.7 {
		t.Fatalf("local rating should lift b above and pull a below their anchors: %v", got)
	}
}

func TestEloPredictorAnchorPassesThroughWithoutSimilarity(t *testing.T) {
	t.Parallel()
	pairs := make([][2]string, 0, 20)
	for range 20 {
		pairs = append(pairs, [2]string{"a", "b"})
	}
	p := NewEloPredictor(battlesFromPairs(pairs))
	p.Anchor = map[string]map[string]float64{"a": {"code": 0.95}, "b": {"code": 0.05}}
	p.Embedder = fixedEmbedder{[]float32{1}}
	for _, b := range p.Battles {
		b.Vector = []float32{1}
	}
	// Every battle has a zero vector, so similarity is zero for all and
	// the global fit is used: anchors come back unchanged.
	got, _ := p.Predict(context.Background(), &Request{TaskType: "code"}, []*Model{{ID: "a"}, {ID: "b"}})
	if got["a"] != 0.95 || got["b"] != 0.05 {
		t.Fatalf("anchors should pass through: %v", got)
	}
}

func TestBattlesFromRecordsDedupesRetries(t *testing.T) {
	t.Parallel()
	// a was retried on r1: one success and one failure. Only the better
	// outcome counts, so r1 yields exactly one battle a > b.
	req := &Request{ID: "r1", TaskType: "code"}
	records := []Record{
		{Decision: &Decision{}, Outcome: &Outcome{RequestID: "r1", ModelID: "a", Success: true}, Request: req},
		{Decision: &Decision{}, Outcome: &Outcome{RequestID: "r1", ModelID: "a", Success: false}, Request: req},
		{Decision: &Decision{}, Outcome: &Outcome{RequestID: "r1", ModelID: "a", Success: true}, Request: req},
		{Decision: &Decision{}, Outcome: &Outcome{RequestID: "r1", ModelID: "b", Success: false}, Request: req},
	}
	battles := BattlesFromRecords(records, 0.1)
	if len(battles) != 1 || battles[0].Winner != "a" || battles[0].Loser != "b" {
		t.Fatalf("retries should collapse to one battle a>b: %+v", battles)
	}
}

func TestEloPredictorAnchorGapFallsBackLikeStatic(t *testing.T) {
	t.Parallel()
	// a has an anchor for chat but not code; b has neither. The static
	// predictor would give a the mean of its anchors and b 0.5. Elo
	// without an Embedder must do the same.
	battles := battlesFromPairs([][2]string{{"a", "b"}})
	elo := NewEloPredictor(battles)
	elo.Anchor = map[string]map[string]float64{"a": {"chat": 0.8}}
	got, err := elo.Predict(context.Background(), &Request{TaskType: "code"}, []*Model{{ID: "a"}, {ID: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	static := NewStaticPredictor()
	staticGot, _ := static.Predict(context.Background(), &Request{TaskType: "code"}, []*Model{
		{ID: "a", Capabilities: map[string]float64{"chat": 0.8}},
		{ID: "b"},
	})
	if math.Abs(got["a"]-staticGot["a"]) > 1e-9 || math.Abs(got["b"]-staticGot["b"]) > 1e-9 {
		t.Fatalf("elo %v should match static %v on anchor gaps", got, staticGot)
	}
}

func TestEloPredictorValidateRejectsBadSettings(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name   string
		mutate func(*EloPredictor)
	}{
		{"zero gain", func(p *EloPredictor) { p.Gain = 0 }},
		{"negative gain", func(p *EloPredictor) { p.Gain = -0.25 }},
		{"nan gain", func(p *EloPredictor) { p.Gain = math.NaN() }},
		{"zero iterations", func(p *EloPredictor) { p.Iterations = 0 }},
		{"negative min battles", func(p *EloPredictor) { p.MinBattles = -1 }},
		{"negative l2", func(p *EloPredictor) { p.L2 = -1 }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			p := NewEloPredictor(nil)
			tc.mutate(p)
			if err := p.Validate(); !errors.Is(err, ErrEloConfig) {
				t.Fatalf("want ErrEloConfig, got %v", err)
			}
		})
	}
	if err := NewEloPredictor(nil).Validate(); err != nil {
		t.Fatalf("defaults should validate: %v", err)
	}
}

func TestEloPredictorEmbedsTextBattlesOnFirstPredict(t *testing.T) {
	t.Parallel()
	// Battles carry text only. With an Embedder the first Predict must
	// fill the vectors, so a request resembling the b-cluster flips the
	// anchored score.
	var battles []Battle
	for range 6 {
		battles = append(battles, Battle{TaskType: "code", Winner: "a", Loser: "b", Text: "aaaa"})
	}
	for range 4 {
		battles = append(battles, Battle{TaskType: "code", Winner: "b", Loser: "a", Text: "bbbb"})
	}
	p := NewEloPredictor(battles)
	p.MinBattles = 2
	p.Anchor = map[string]map[string]float64{"a": {"code": 0.7}, "b": {"code": 0.6}}
	p.Embedder = fixedEmbedder{[]float32{1}}
	got, err := p.Predict(context.Background(), &Request{TaskType: "code", Messages: []Message{{Role: "user", Content: "x"}}}, []*Model{{ID: "a"}, {ID: "b"}})
	if err != nil {
		t.Fatal(err)
	}
	if got["a"] != 0.7 || got["b"] != 0.6 {
		t.Fatalf("all battles share the request vector, anchors should pass through: %v", got)
	}
	for i := range p.Battles {
		if len(p.Battles[i].Vector) == 0 {
			t.Fatal("battle vectors should be filled after first Predict")
		}
	}
}

func TestMemoryRecorderRecordWithCopiesRequest(t *testing.T) {
	t.Parallel()
	rec := NewMemoryRecorder(10)
	req := &Request{ID: "r1", TaskType: "code",
		Messages: []Message{{Role: "user", Content: "original"}},
		Metadata: map[string]string{"k": "v"},
	}
	if err := rec.RecordWith(context.Background(), &Decision{}, &Outcome{RequestID: "r1", ModelID: "a", Success: true}, req); err != nil {
		t.Fatal(err)
	}
	req.TaskType = "chat"
	req.Messages[0].Content = "mutated"
	req.Metadata["k"] = "mutated"
	got := rec.Snapshot()
	if len(got) != 1 || got[0].Request == nil || got[0].Request.TaskType != "code" {
		t.Fatalf("record should hold a copy of the request: %+v", got)
	}
	if got[0].Request.Messages[0].Content != "original" || got[0].Request.Metadata["k"] != "v" {
		t.Fatal("record must not alias the caller's slices or maps")
	}
	if err := rec.Record(context.Background(), &Decision{}, &Outcome{RequestID: "r2", ModelID: "a"}); err != nil {
		t.Fatal(err)
	}
	if snap := rec.Snapshot(); snap[1].Request != nil {
		t.Fatal("Record must not retain the request")
	}
}

func TestBattlesFromRecordsUsesFirstRequestInGroup(t *testing.T) {
	t.Parallel()
	req := &Request{ID: "r1", TaskType: "code"}
	records := []Record{
		{Decision: &Decision{}, Outcome: &Outcome{RequestID: "r1", ModelID: "a", Success: true}},
		{Decision: &Decision{}, Outcome: &Outcome{RequestID: "r1", ModelID: "b", Success: false}, Request: req},
	}
	battles := BattlesFromRecords(records, 0.1)
	if len(battles) != 1 || battles[0].Winner != "a" || battles[0].TaskType != "code" {
		t.Fatalf("one record with a request should anchor the group: %+v", battles)
	}
}

func TestEloPredictorConcurrent(t *testing.T) {
	t.Parallel()
	p := NewEloPredictor(battlesFromPairs([][2]string{{"a", "b"}, {"b", "c"}, {"a", "c"}}))
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 20 {
				_, _ = p.Predict(context.Background(), &Request{TaskType: "code"}, []*Model{{ID: "a"}, {ID: "b"}, {ID: "c"}})
			}
		}()
	}
	wg.Wait()
}
