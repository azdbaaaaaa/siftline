package llmrouter

// Constraint names, used in ConstraintResult and Candidate.Reason.
const (
	ConstraintModality     = "modality"
	ConstraintContextWin   = "context_window"
	ConstraintTools        = "tools"
	ConstraintPrivacy      = "privacy"
	ConstraintAvailability = "availability"
)

// modalityConstraint rejects models that cannot handle every modality the
// request uses. A request with no modality set is treated as text only.
type modalityConstraint struct{}

func (modalityConstraint) Name() string { return ConstraintModality }

func (modalityConstraint) Check(req *Request, model *Model, _ *RuntimeSnapshot) (bool, string) {
	needed := req.Modality
	if needed == 0 {
		needed = ModalityText
	}
	supported := model.Modalities
	if supported == 0 {
		supported = ModalityText
	}
	if needed&^supported != 0 {
		return false, "modality_unsupported"
	}
	return true, ""
}

// contextWindowConstraint rejects models whose window cannot hold the
// input together with the model's maximum output.
type contextWindowConstraint struct {
	inputTokens int
}

func (contextWindowConstraint) Name() string { return ConstraintContextWin }

func (c contextWindowConstraint) Check(_ *Request, model *Model, _ *RuntimeSnapshot) (bool, string) {
	if model.ContextWindow <= 0 {
		return true, ""
	}
	output := model.MaxOutputTokens
	if output <= 0 {
		output = defaultOutputTokens
	}
	if c.inputTokens+output > model.ContextWindow {
		return false, "context_exceeded"
	}
	return true, ""
}

// toolsConstraint rejects models without tool support when the request
// carries tool definitions.
type toolsConstraint struct{}

func (toolsConstraint) Name() string { return ConstraintTools }

func (toolsConstraint) Check(req *Request, model *Model, _ *RuntimeSnapshot) (bool, string) {
	if len(req.Tools) > 0 && !model.SupportsTools {
		return false, "tools_unsupported"
	}
	return true, ""
}

// privacyConstraint keeps requests at PrivacyLevel one or above on
// premises.
type privacyConstraint struct{}

func (privacyConstraint) Name() string { return ConstraintPrivacy }

func (privacyConstraint) Check(req *Request, model *Model, _ *RuntimeSnapshot) (bool, string) {
	if req.PrivacyLevel >= 1 && model.Deployment == DeploymentCloud {
		return false, "privacy_blocked"
	}
	return true, ""
}

// availabilityConstraint rejects models the runtime reports as down or
// erroring heavily. It is skipped when the runtime snapshot is missing.
type availabilityConstraint struct{}

func (availabilityConstraint) Name() string { return ConstraintAvailability }

func (availabilityConstraint) Check(_ *Request, model *Model, runtime *RuntimeSnapshot) (bool, string) {
	if runtime == nil {
		return true, ""
	}
	state, ok := runtime.ModelStates[model.ID]
	if !ok {
		return true, ""
	}
	// A zero-value state (no metrics ever reported) is treated as
	// healthy; only an explicit false after data has arrived counts.
	if state.CollectedAt.IsZero() {
		return true, ""
	}
	if state.ErrorRate > maxErrorRate {
		return false, "unavailable"
	}
	if !state.Available {
		return false, "unavailable"
	}
	return true, ""
}

func builtinConstraints(inputTokens int) []Constraint {
	return []Constraint{
		modalityConstraint{},
		contextWindowConstraint{inputTokens: inputTokens},
		toolsConstraint{},
		privacyConstraint{},
		availabilityConstraint{},
	}
}
