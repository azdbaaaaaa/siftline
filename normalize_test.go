package siftline

import (
	"math"
	"testing"
)

func TestNormalizeCost(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name       string
		cost       float64
		minNonZero float64
		want       float64
	}{
		{"free model", 0, 0.004, 1},
		{"cheapest", 0.004, 0.004, 1},
		{"double with exponent 1", 0.008, 0.004, 0.5},
		{"all free", 0, 0, 1},
		{"clamped above one", 0.001, 0.004, 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := normalizeCost(tc.cost, tc.minNonZero, 1); math.Abs(got-tc.want) > 1e-9 {
				t.Fatalf("normalizeCost(%v, %v, 1) = %v, want %v", tc.cost, tc.minNonZero, got, tc.want)
			}
		})
	}
}

func TestNormalizeCostDefaultExponent(t *testing.T) {
	t.Parallel()
	// With the default exponent 0.5 a sixty-fold price spread keeps the
	// expensive model above 0.1 instead of collapsing it to 0.017.
	if got := normalizeCost(0.0033, 0.00005, defaultCostExponent); got < 0.1 || got > 0.15 {
		t.Fatalf("sixty-fold spread with exponent 0.5 = %v, want about 0.12", got)
	}
	// Exponent 0 falls back to the default rather than dividing by zero.
	if got := normalizeCost(0.0033, 0.00005, 0); got < 0.1 || got > 0.15 {
		t.Fatalf("zero exponent should use default, got %v", got)
	}
}

func TestNormalizeLatency(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name      string
		latency   float64
		reference float64
		want      float64
	}{
		{"median anchors at half", 800, 800, 0.5},
		{"twice as fast", 400, 800, 0.8},
		{"twice as slow", 1600, 800, 0.2},
		{"zero reference", 100, 0, 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := normalizeLatency(tc.latency, tc.reference, 2); math.Abs(got-tc.want) > 1e-9 {
				t.Fatalf("normalizeLatency(%v, %v) = %v, want %v", tc.latency, tc.reference, got, tc.want)
			}
		})
	}
}

func TestNormalizeLoad(t *testing.T) {
	t.Parallel()
	if got := normalizeLoad(0.2, 0.2, 0.62); got != 1 {
		t.Fatalf("idlest should score 1, got %v", got)
	}
	if got := normalizeLoad(0.62, 0.2, 0.62); got != 0 {
		t.Fatalf("busiest should score 0, got %v", got)
	}
	if got := normalizeLoad(0.3, 0.3, 0.3); got != 0.5 {
		t.Fatalf("equal load should score 0.5, got %v", got)
	}
}

func TestMedianLatency(t *testing.T) {
	t.Parallel()
	if got := medianLatency([]float64{1200, 800, 500}); got != 800 {
		t.Fatalf("odd count median = %v, want 800", got)
	}
	if got := medianLatency([]float64{1200, 800}); got != 1000 {
		t.Fatalf("even count median = %v, want 1000", got)
	}
	if got := medianLatency([]float64{0, 0}); got != 0 {
		t.Fatalf("no observed latency = %v, want 0", got)
	}
}

func TestNormalizeWeights(t *testing.T) {
	t.Parallel()
	got := normalizeWeights(Weights{Quality: 2, Cost: 1, Latency: 1, Load: -5})
	want := Weights{Quality: 0.5, Cost: 0.25, Latency: 0.25, Load: 0}
	if got != want {
		t.Fatalf("normalizeWeights = %+v, want %+v", got, want)
	}
	got = normalizeWeights(Weights{})
	want = Weights{Quality: 0.25, Cost: 0.25, Latency: 0.25, Load: 0.25}
	if got != want {
		t.Fatalf("all-zero weights = %+v, want equal %+v", got, want)
	}
}

func TestEffectiveLatency(t *testing.T) {
	t.Parallel()
	cloud := &Model{ID: "c", Deployment: DeploymentCloud}
	onprem := &Model{ID: "o", Deployment: DeploymentOnPrem}
	state := ModelState{P95LatencyMs: 1000}
	if got, _ := effectiveLatency(cloud, state, NetworkDegraded); got != 1500 {
		t.Fatalf("degraded cloud latency = %v, want 1500", got)
	}
	if got, _ := effectiveLatency(onprem, state, NetworkDegraded); got != 1000 {
		t.Fatalf("degraded on-prem latency = %v, want 1000", got)
	}
	if _, ok := effectiveLatency(cloud, ModelState{}, NetworkOnline); ok {
		t.Fatal("no latency data should report not ok")
	}
	if got, ok := effectiveLatency(cloud, ModelState{P50LatencyMs: 300}, NetworkOnline); !ok || got != 300 {
		t.Fatalf("P50 fallback = %v, %v", got, ok)
	}
}
