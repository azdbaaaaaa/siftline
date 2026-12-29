package main

import (
	"context"
	"fmt"
	"log"
	"time"

	router "github.com/azdbaaaaaa/llm-router"
)

// A minimal gateway-side router. It wires a predictor, a runtime source
// and a session store, then routes a multi-turn session and one request
// that privacy rules keep on premises.
func main() {
	pool := []*router.Model{
		{
			ID:              "premium",
			ContextWindow:   128000,
			Modalities:      router.ModalityText | router.ModalityImage,
			SupportsTools:   true,
			Pricing:         router.Pricing{InputPerMTok: 15, OutputPerMTok: 60},
			Capabilities:    map[string]float64{"code": 0.95, "summary": 0.85, "chat": 0.93},
			Deployment:      router.DeploymentCloud,
			MaxOutputTokens: 4096,
			MaxInflight:     64,
		},
		{
			ID:              "standard",
			ContextWindow:   32000,
			Modalities:      router.ModalityText,
			SupportsTools:   true,
			Pricing:         router.Pricing{InputPerMTok: 3, OutputPerMTok: 12},
			Capabilities:    map[string]float64{"code": 0.72, "summary": 0.80, "chat": 0.85},
			Deployment:      router.DeploymentCloud,
			MaxOutputTokens: 2048,
			MaxInflight:     128,
		},
		{
			ID:              "local",
			ContextWindow:   16000,
			Modalities:      router.ModalityText,
			Pricing:         router.Pricing{},
			Capabilities:    map[string]float64{"code": 0.45, "summary": 0.70, "chat": 0.60},
			Deployment:      router.DeploymentOnPrem,
			MaxOutputTokens: 1024,
			MaxInflight:     16,
		},
	}

	collected := time.Now()
	runtime := router.StaticRuntime{State: &router.RuntimeSnapshot{
		NetworkState: router.NetworkOnline,
		ModelStates: map[string]router.ModelState{
			"premium":  {Inflight: 20, P95LatencyMs: 1800, ErrorRate: 0.01, Available: true, CollectedAt: collected},
			"standard": {Inflight: 30, P95LatencyMs: 900, ErrorRate: 0.01, Available: true, CollectedAt: collected},
			"local":    {Inflight: 2, P95LatencyMs: 2500, ErrorRate: 0.00, Available: true, CollectedAt: collected},
		},
	}}

	sessions := router.NewMemorySessionStore()
	recorder := router.NewMemoryRecorder(1000)

	r, err := router.New(
		router.WithPredictor(router.NewStaticPredictor()),
		router.WithRuntime(runtime),
		router.WithSessionStore(sessions),
		router.WithRecorder(recorder),
		router.WithObjective(router.ObjectiveBalanced),
	)
	if err != nil {
		log.Fatal(err)
	}

	ctx := context.Background()
	turns := []struct {
		session string
		task    string
		text    string
		privacy int
	}{
		{"s1", "code", "Write a Go function that reverses a string.", 0},
		{"s1", "code", "Now add tests for it.", 0},
		{"s1", "summary", "Summarise what we built.", 0},
		{"s2", "chat", "My name is Zhang San and my ID number is 12345.", 1},
	}

	for i, turn := range turns {
		req := &router.Request{
			ID:            fmt.Sprintf("req-%d", i+1),
			SessionID:     turn.session,
			TaskType:      turn.task,
			ContextTokens: 800,
			PrivacyLevel:  turn.privacy,
			Messages:      []router.Message{{Role: "user", Content: turn.text}},
		}
		dec, err := r.Route(ctx, req, pool)
		if err != nil {
			log.Fatal(err)
		}
		sessions.SetTurn(turn.session, router.SessionTurn{ModelID: dec.Selected.Model.ID, TaskType: turn.task})

		fmt.Printf("turn %d  task=%-8s privacy=%d -> %-8s score=%.3f\n", i+1, turn.task, turn.privacy, dec.Selected.Model.ID, dec.Selected.Score)
		for _, c := range dec.Candidates {
			if !c.Eligible {
				fmt.Printf("         %-9s rejected: %s\n", c.Model.ID, c.Reason)
			}
		}
	}
}
