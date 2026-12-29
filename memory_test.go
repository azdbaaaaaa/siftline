package llmrouter

import (
	"context"
	"testing"
)

func TestMemoryRecorderKeepsInsertionOrderAfterWrap(t *testing.T) {
	t.Parallel()
	rec := NewMemoryRecorder(3)
	ctx := context.Background()
	for _, id := range []string{"a", "b", "c", "d", "e"} {
		if err := rec.Record(ctx, &Decision{Selected: &Candidate{Model: &Model{ID: id}}}, nil); err != nil {
			t.Fatal(err)
		}
	}
	got := rec.Snapshot()
	if len(got) != 3 {
		t.Fatalf("kept %d records, want 3", len(got))
	}
	want := []string{"c", "d", "e"}
	for i, w := range want {
		if got[i].Decision.Selected.Model.ID != w {
			t.Errorf("record[%d] = %s, want %s", i, got[i].Decision.Selected.Model.ID, w)
		}
	}
}

func TestRuneTokenEstimator(t *testing.T) {
	t.Parallel()
	e := RuneTokenEstimator{RunesPerToken: 4}
	req := &Request{Messages: []Message{{Content: "abcd"}, {Content: "efgh"}}}
	got, err := e.Estimate(req)
	if err != nil || got != 2 {
		t.Fatalf("Estimate = %d, %v; want 2, nil", got, err)
	}
}

func TestMemorySessionStore(t *testing.T) {
	t.Parallel()
	s := NewMemorySessionStore()
	if _, ok, _ := s.LastTurn(context.Background(), "s"); ok {
		t.Fatal("empty store should report no turn")
	}
	s.SetTurn("s", SessionTurn{ModelID: "m", TaskType: "code"})
	turn, ok, err := s.LastTurn(context.Background(), "s")
	if err != nil || !ok || turn.ModelID != "m" {
		t.Fatalf("LastTurn = %+v, %v, %v", turn, ok, err)
	}
}
