package llmrouter

import (
	"math"
	"testing"
)

func TestCalibrationApplyStaysInUnit(t *testing.T) {
	t.Parallel()
	for _, c := range []Calibration{{A: 2, B: -0.5}, {A: 10, B: 0}, {A: 0.1, B: 3}} {
		for _, q := range []float64{0, 0.3, 0.9, 1} {
			if got := c.Apply(q); got < 0 || got > 1 {
				t.Fatalf("Apply(%v) with %+v = %v, outside [0,1]", q, c, got)
			}
		}
	}
}

func TestFitCalibrationIdentityOnFewSamples(t *testing.T) {
	t.Parallel()
	got := FitCalibration([]CalibrationSample{{0.5, 1}}, 0.5, 10)
	if got != (Calibration{A: 1, B: 0}) {
		t.Fatalf("few samples should give identity, got %+v", got)
	}
}

func TestFitCalibrationRecoversOverconfidence(t *testing.T) {
	t.Parallel()
	// Predictions of 0.9 that are right half the time: a well-calibrated
	// model should map 0.9 to about 0.5.
	var samples []CalibrationSample
	for i := 0; i < 100; i++ {
		outcome := 0.0
		if i%2 == 0 {
			outcome = 1
		}
		samples = append(samples, CalibrationSample{Prediction: 0.9, Outcome: outcome})
	}
	cal := FitCalibration(samples, 0.5, 10)
	got := cal.Apply(0.9)
	if math.Abs(got-0.5) > 0.05 {
		t.Fatalf("calibrated 0.9 = %v, want about 0.5 (a=%v b=%v)", got, cal.A, cal.B)
	}
}

// Brier score is the mean squared error between a probability and a
// binary outcome; lower is better.
func brierScore(samples []CalibrationSample, cal Calibration, threshold float64) float64 {
	sum := 0.0
	for _, s := range samples {
		y := 0.0
		if s.Outcome >= threshold {
			y = 1
		}
		p := cal.Apply(s.Prediction)
		sum += (p - y) * (p - y)
	}
	return sum / float64(len(samples))
}

// The design document's step-5 acceptance: calibration must lower the
// Brier score on held-out data.
func TestFitCalibrationLowersBrierScore(t *testing.T) {
	t.Parallel()
	// A predictor that is systematically over-confident: raw 0.8 is
	// right 40% of the time, raw 0.6 is right 20%.
	var train, heldOut []CalibrationSample
	for i := 0; i < 200; i++ {
		pred := 0.8
		if i%2 == 1 {
			pred = 0.6
		}
		var outcome float64
		if pred == 0.8 && i%5 < 2 {
			outcome = 1
		}
		if pred == 0.6 && i%5 == 0 {
			outcome = 1
		}
		sample := CalibrationSample{Prediction: pred, Outcome: outcome}
		if i%4 < 2 {
			train = append(train, sample)
		} else {
			heldOut = append(heldOut, sample)
		}
	}
	cal := FitCalibration(train, 0.5, 10)
	raw := brierScore(heldOut, Calibration{A: 1, B: 0}, 0.5)
	calibrated := brierScore(heldOut, cal, 0.5)
	if calibrated >= raw {
		t.Fatalf("calibration should lower Brier score: raw=%v calibrated=%v (a=%v b=%v)", raw, calibrated, cal.A, cal.B)
	}
}
