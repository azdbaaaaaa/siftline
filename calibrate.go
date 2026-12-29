package llmrouter

import "math"

// Calibration maps a raw quality prediction onto a calibrated
// probability with Platt scaling: sigma(a*q + b). Parameters are fit
// offline per model.
type Calibration struct {
	A float64
	B float64
}

// Apply returns the calibrated quality. Values outside [0, 1] are
// clamped before and after the transform.
func (c Calibration) Apply(q float64) float64 {
	q = clampUnit(q)
	return clampUnit(1 / (1 + math.Exp(-(c.A*q + c.B))))
}

// FitCalibration fits Platt scaling parameters on (prediction, outcome)
// pairs by two-parameter logistic regression with gradient descent. The
// outcome is binarised at threshold; fewer than minSamples points
// returns the identity calibration.
func FitCalibration(samples []CalibrationSample, threshold float64, minSamples int) Calibration {
	if len(samples) < minSamples || minSamples <= 0 {
		return Calibration{A: 1, B: 0}
	}
	const (
		learningRate = 0.1
		iterations   = 2000
	)
	a, b := 1.0, 0.0
	n := float64(len(samples))
	for range iterations {
		gradA, gradB := 0.0, 0.0
		for _, s := range samples {
			y := 0.0
			if s.Outcome >= threshold {
				y = 1
			}
			p := 1 / (1 + math.Exp(-(a*s.Prediction + b)))
			err := p - y
			gradA += err * s.Prediction
			gradB += err
		}
		a -= learningRate * gradA / n
		b -= learningRate * gradB / n
	}
	return Calibration{A: a, B: b}
}

// CalibrationSample is one (prediction, outcome) pair used for fitting.
type CalibrationSample struct {
	Prediction float64
	Outcome    float64
}
