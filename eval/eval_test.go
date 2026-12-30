package eval

import (
	"math"
	"testing"
)

// A tiny synthetic dataset: two models, four samples, two tasks.
// Model "good" is accurate everywhere but expensive; model "cheap" is
// inaccurate but nearly free.
func synthetic() *Dataset {
	return &Dataset{
		Models:    []string{"cheap", "good"},
		EvalNames: []string{"math", "math", "chat", "chat"},
		Train:     []int{1, 1, 1, 1},
		Correct: map[string][]int{
			"cheap": {0, 0, 1, 1},
			"good":  {1, 1, 1, 1},
		},
		Cost: map[string][]float64{
			"cheap": {0.00001, 0.00001, 0.00001, 0.00001},
			"good":  {0.001, 0.001, 0.001, 0.001},
		},
		CapabilitiesTrain: map[string]map[string]float64{
			"cheap": {"math": 0, "chat": 1},
			"good":  {"math": 1, "chat": 1},
		},
		GlobalAccuracyTrain: map[string]float64{"cheap": 0.5, "good": 1},
	}
}

func TestEvaluateSingleModel(t *testing.T) {
	t.Parallel()
	d := synthetic()
	d.Train = []int{0, 0, 0, 0}
	r := Evaluate(d, NewSingleModel("good", 1))
	if r.Accuracy != 1 || math.Abs(r.MeanCost-0.001) > 1e-12 {
		t.Fatalf("good single = acc %v cost %v", r.Accuracy, r.MeanCost)
	}
	r = Evaluate(d, NewSingleModel("cheap", 0))
	if r.Accuracy != 0.5 {
		t.Fatalf("cheap single acc = %v, want 0.5", r.Accuracy)
	}
}

func TestStrongestAndCheapestSingle(t *testing.T) {
	t.Parallel()
	d := synthetic()
	if got := StrongestSingle(d).Name(); got != "strongest_single(good)" {
		t.Fatalf("strongest = %s", got)
	}
	if got := CheapestSingle(d).Name(); got != "cheapest_single(cheap)" {
		t.Fatalf("cheapest = %s", got)
	}
}

func TestTableLookupUsesTaskAccuracy(t *testing.T) {
	t.Parallel()
	d := synthetic()
	d.Train = []int{0, 0, 0, 0}
	tl := NewTableLookup(d)
	if got := tl.Select(0); got != 1 {
		t.Fatalf("math should go to good, got %d", got)
	}
	// chat: both models tie at accuracy 1, cheaper wins.
	if got := tl.Select(2); got != 0 {
		t.Fatalf("chat tie should go to cheap, got %d", got)
	}
}

func TestOraclePicksCheapestCorrect(t *testing.T) {
	t.Parallel()
	d := synthetic()
	d.Train = []int{0, 0, 0, 0}
	o := NewOracle(d)
	if got := o.Select(0); got != 1 {
		t.Fatalf("only good is correct on sample 0, got %d", got)
	}
	if got := o.Select(2); got != 0 {
		t.Fatalf("both correct on sample 2, cheapest should win, got %d", got)
	}
	r := Evaluate(d, o)
	if r.Accuracy != 1 || math.Abs(r.MeanCost-(0.001+0.001+0.00001+0.00001)/4) > 1e-12 {
		t.Fatalf("oracle = acc %v cost %v", r.Accuracy, r.MeanCost)
	}
}

func TestSiftlineQualityMatchesStrongestOnClearTasks(t *testing.T) {
	t.Parallel()
	d := synthetic()
	d.Train = []int{0, 0, 0, 0}
	s, err := NewSiftlineStrategy(d, "quality")
	if err != nil {
		t.Fatal(err)
	}
	// On math, good has accuracy 1 and cheap 0; quality objective must
	// pick good despite the 100x price.
	if got := s.Select(0); got != 1 {
		t.Fatalf("quality objective should pick good on math, got %d", got)
	}
}

func TestBattlesFromDatasetPairsCorrectWithWrong(t *testing.T) {
	t.Parallel()
	d := synthetic()
	d.Train = []int{1, 1, 1, 1}
	// Sample 0 (math): cheap wrong, good correct -> good beats cheap.
	// Sample 2 (chat): both correct -> no battle.
	battles := BattlesFromDataset(d)
	if len(battles) != 2 {
		t.Fatalf("want 2 battles (samples 0 and 1), got %d", len(battles))
	}
	for _, b := range battles {
		if b.TaskType != "math" || b.Winner != "good" || b.Loser != "cheap" {
			t.Fatalf("unexpected battle %+v", b)
		}
	}
}

func TestEloStrategyMatchesStaticWithoutEmbeddings(t *testing.T) {
	t.Parallel()
	d := synthetic()
	d.Train = []int{1, 1, 1, 1}
	static, err := NewSiftlineStrategy(d, "quality")
	if err != nil {
		t.Fatal(err)
	}
	elo, err := NewEloStrategy(d, "quality")
	if err != nil {
		t.Fatal(err)
	}
	for i := range d.EvalNames {
		if a, b := static.Select(i), elo.Select(i); a != b {
			t.Fatalf("sample %d: static=%d elo=%d", i, a, b)
		}
	}
	if got := elo.Name(); got != "siftline_elo_quality" {
		t.Fatalf("name = %s", got)
	}
}
