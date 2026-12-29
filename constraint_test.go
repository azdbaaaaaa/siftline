package llmrouter

import (
	"testing"
	"time"
)

func TestModalityConstraint(t *testing.T) {
	t.Parallel()
	c := modalityConstraint{}
	text := &Model{Modalities: ModalityText}
	vision := &Model{Modalities: ModalityText | ModalityImage}

	if ok, reason := c.Check(&Request{}, text, nil); !ok || reason != "" {
		t.Fatalf("zero modality should pass text model, got %v %q", ok, reason)
	}
	if ok, reason := c.Check(&Request{Modality: ModalityImage}, text, nil); ok || reason != "modality_unsupported" {
		t.Fatalf("image request on text model should fail, got %v %q", ok, reason)
	}
	if ok, _ := c.Check(&Request{Modality: ModalityText | ModalityImage}, vision, nil); !ok {
		t.Fatal("image request on vision model should pass")
	}
}

func TestContextWindowConstraint(t *testing.T) {
	t.Parallel()
	c := contextWindowConstraint{inputTokens: 7000}
	small := &Model{ContextWindow: 8192, MaxOutputTokens: 2000}
	if ok, reason := c.Check(&Request{}, small, nil); ok || reason != "context_exceeded" {
		t.Fatalf("7000+2000 > 8192 should fail, got %v %q", ok, reason)
	}
	big := &Model{ContextWindow: 32768, MaxOutputTokens: 2000}
	if ok, _ := c.Check(&Request{}, big, nil); !ok {
		t.Fatal("large window should pass")
	}
	if ok, _ := c.Check(&Request{}, &Model{}, nil); !ok {
		t.Fatal("zero window means unlimited and should pass")
	}
	// MaxOutputTokens unset falls back to defaultOutputTokens.
	fallback := &Model{ContextWindow: 1000}
	if ok, _ := (contextWindowConstraint{inputTokens: 600}).Check(&Request{}, fallback, nil); ok {
		t.Fatalf("600 + default %d > 1000 should fail", defaultOutputTokens)
	}
}

func TestToolsConstraint(t *testing.T) {
	t.Parallel()
	c := toolsConstraint{}
	noTools := &Model{}
	withTools := &Model{SupportsTools: true}
	req := &Request{Tools: []Tool{{Name: "f"}}}
	if ok, reason := c.Check(req, noTools, nil); ok || reason != "tools_unsupported" {
		t.Fatalf("tools on non-tool model should fail, got %v %q", ok, reason)
	}
	if ok, _ := c.Check(req, withTools, nil); !ok {
		t.Fatal("tools on tool model should pass")
	}
	if ok, _ := c.Check(&Request{}, noTools, nil); !ok {
		t.Fatal("no tools on non-tool model should pass")
	}
}

func TestPrivacyConstraint(t *testing.T) {
	t.Parallel()
	c := privacyConstraint{}
	cloud := &Model{Deployment: DeploymentCloud}
	onprem := &Model{Deployment: DeploymentOnPrem}
	if ok, _ := c.Check(&Request{PrivacyLevel: 0}, cloud, nil); !ok {
		t.Fatal("level 0 should allow cloud")
	}
	if ok, reason := c.Check(&Request{PrivacyLevel: 1}, cloud, nil); ok || reason != "privacy_blocked" {
		t.Fatalf("level 1 should block cloud, got %v %q", ok, reason)
	}
	if ok, _ := c.Check(&Request{PrivacyLevel: 2}, onprem, nil); !ok {
		t.Fatal("level 2 should allow on-prem")
	}
}

func TestAvailabilityConstraint(t *testing.T) {
	t.Parallel()
	c := availabilityConstraint{}
	m := &Model{ID: "a"}
	if ok, _ := c.Check(&Request{}, m, nil); !ok {
		t.Fatal("nil snapshot should skip the check")
	}
	collected := time.Now()
	down := &RuntimeSnapshot{ModelStates: map[string]ModelState{"a": {Available: false, CollectedAt: collected}}}
	if ok, reason := c.Check(&Request{}, m, down); ok || reason != "unavailable" {
		t.Fatalf("unavailable model should fail, got %v %q", ok, reason)
	}
	erring := &RuntimeSnapshot{ModelStates: map[string]ModelState{"a": {Available: true, ErrorRate: 0.7, CollectedAt: collected}}}
	if ok, _ := c.Check(&Request{}, m, erring); ok {
		t.Fatal("error rate above threshold should fail")
	}
	healthy := &RuntimeSnapshot{ModelStates: map[string]ModelState{"a": {Available: true, ErrorRate: 0.1, CollectedAt: collected}}}
	if ok, _ := c.Check(&Request{}, m, healthy); !ok {
		t.Fatal("healthy model should pass")
	}
}
