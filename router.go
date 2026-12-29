package siftline

import (
	"context"
	"encoding/json"
	"errors"
	"time"
)

// ErrNoCandidate is returned when no model in the pool satisfies the hard
// constraints. The Decision returned alongside it still lists every model
// with the reason it was rejected.
var ErrNoCandidate = errors.New("siftline: no eligible candidate")

// Modality is a bitmask of input modalities a request or model supports.
type Modality uint8

const (
	ModalityText Modality = 1 << iota
	ModalityImage
	ModalityAudio
	ModalityVideo
)

// Deployment is where a model is hosted. Edge models are handled by the
// on-device router and never enter a cloud router's pool.
type Deployment int

const (
	DeploymentOnPrem Deployment = iota
	DeploymentCloud
)

// Message is one turn in the conversation history.
type Message struct {
	Role    string
	Content string
}

// Tool is a function definition the request carries.
type Tool struct {
	Name        string
	Description string
	Parameters  json.RawMessage
}

// Request is one call to route. Callers fill in what they know and leave
// the rest at its zero value.
//
// A zero Modality is treated as ModalityText. A zero PrivacyLevel allows
// public cloud models; one or above restricts the choice to on-premises.
type Request struct {
	ID              string
	SessionID       string
	Messages        []Message
	Tools           []Tool
	TaskType        string
	Modality        Modality
	ContextTokens   int
	PrivacyLevel    int
	ReasoningEffort string
	Metadata        map[string]string
}

// Pricing is per-million-token cost in a single currency.
type Pricing struct {
	InputPerMTok  float64
	OutputPerMTok float64
	Currency      string
}

// Model is one candidate in the pool. A zero Modalities is treated as
// ModalityText.
type Model struct {
	ID              string
	Provider        string
	ContextWindow   int
	Modalities      Modality
	SupportsTools   bool
	Pricing         Pricing
	Capabilities    map[string]float64
	Deployment      Deployment
	MaxOutputTokens int
	MaxInflight     int
}

// Router picks a model for a request. Implementations must be safe for
// concurrent use.
type Router interface {
	Route(ctx context.Context, req *Request, pool []*Model, opts ...Option) (*Decision, error)
}

// Decision is the outcome of one routing call. Candidates is sorted by
// score descending; rejected models come last with Eligible set to false.
type Decision struct {
	Selected   *Candidate
	Candidates []Candidate
	Trace      Trace
}

// Candidate is one model's result.
type Candidate struct {
	Model    *Model
	Score    float64
	Factors  FactorScores
	Eligible bool
	Reason   string
}

// FactorScores holds raw and normalised values for every factor that
// contributed to a candidate's score.
type FactorScores struct {
	Quality  FactorValue
	Cost     FactorValue
	Latency  FactorValue
	Load     FactorValue
	Affinity FactorValue
}

// FactorValue is one factor's raw input and its normalised form.
type FactorValue struct {
	Raw        float64
	Normalized float64
	Source     string
}

// Source labels explaining where a factor's value came from.
const (
	SourcePredictor = "predictor"
	SourceRuntime   = "runtime"
	SourceMissing   = "missing"
	SourceStatic    = "static"
	SourceDerived   = "derived"
	SourceFallback  = "fallback"
)

// Trace records intermediate state for audit and replay.
type Trace struct {
	HardConstraints []ConstraintResult
	Predictor       string
	Weights         Weights
	Objective       Objective
}

// ConstraintResult is one constraint's verdict on one model.
type ConstraintResult struct {
	Model      string
	Constraint string
	Passed     bool
	Reason     string
}

// Outcome is what happened after the caller executed the chosen model.
type Outcome struct {
	RequestID       string
	ModelID         string
	ActualQuality   float64
	ActualCost      float64
	ActualLatencyMs float64
	Success         bool
}

// Recorder stores decisions together with their outcomes.
type Recorder interface {
	Record(ctx context.Context, decision *Decision, outcome *Outcome) error
}

// Evaluator scores one model output in [0, 1].
type Evaluator interface {
	Evaluate(ctx context.Context, req *Request, output string) (quality float64, err error)
}

// SessionTurn is the routing record of the previous turn in a session.
type SessionTurn struct {
	ModelID  string
	TaskType string
}

// SessionStore returns the previous turn of a session.
type SessionStore interface {
	LastTurn(ctx context.Context, sessionID string) (turn SessionTurn, ok bool, err error)
}

// TokenEstimator estimates input tokens when Request.ContextTokens is zero.
type TokenEstimator interface {
	Estimate(req *Request) (inputTokens int, err error)
}

// Embedder produces a vector for a piece of text.
type Embedder interface {
	Embed(ctx context.Context, text string) ([]float32, error)
}

// TaskClassifier infers a task type when Request.TaskType is empty.
type TaskClassifier interface {
	Classify(req *Request) (taskType string, confidence float64, err error)
}

// QualityPredictor predicts, for every candidate, how well that model
// answers the request. Output values must lie in [0, 1].
type QualityPredictor interface {
	Name() string
	Predict(ctx context.Context, req *Request, candidates []*Model) (map[string]float64, error)
}

// Constraint decides whether one model may serve one request. A false
// return removes the model before scoring.
type Constraint interface {
	Name() string
	Check(req *Request, model *Model, runtime *RuntimeSnapshot) (bool, string)
}

// RuntimeSource supplies live state for the models in the pool.
type RuntimeSource interface {
	Snapshot(ctx context.Context, modelIDs []string) (*RuntimeSnapshot, error)
}

// NetworkState describes the enterprise egress network.
type NetworkState int

const (
	NetworkOnline NetworkState = iota
	NetworkDegraded
)

// ModelState is live state for one model.
type ModelState struct {
	Inflight      int
	P50LatencyMs  float64
	P95LatencyMs  float64
	ErrorRate     float64
	Available     bool
	CacheHitRatio float64
	CollectedAt   time.Time
}

// RuntimeSnapshot is the runtime state of a set of models at one moment.
type RuntimeSnapshot struct {
	ModelStates  map[string]ModelState
	NetworkState NetworkState
}

// Weights are the additive factor weights. They are normalised to sum to
// one when the router is built; negative values are treated as zero.
type Weights struct {
	Quality float64
	Cost    float64
	Latency float64
	Load    float64
}

// Objective selects a preset of weights.
type Objective string

const (
	ObjectiveBalanced Objective = "balanced"
	ObjectiveQuality  Objective = "quality"
	ObjectiveCost     Objective = "cost"
	ObjectiveSpeed    Objective = "speed"
)

// Config is the full router configuration. Build it with New and Option
// values rather than constructing it directly.
type Config struct {
	Predictor            QualityPredictor
	Constraints          []Constraint
	Runtime              RuntimeSource
	SessionStore         SessionStore
	Recorder             Recorder
	AffinityPenalty      float64
	ExpectedOutputTokens int
	TokenEstimator       TokenEstimator
	QualityOnMissing     float64
	Weights              Weights
	CostExponent         float64
	extraConstraints     []Constraint
}

// Option mutates a Config.
type Option func(*Config)
