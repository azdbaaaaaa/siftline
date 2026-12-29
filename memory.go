package llmrouter

import (
	"context"
	"sync"
)

// MemoryRecorder keeps the most recent decisions in a ring buffer.
type MemoryRecorder struct {
	mu       sync.Mutex
	capacity int
	records  []Record
	next     int
}

// Record is one decision together with its outcome.
type Record struct {
	Decision *Decision
	Outcome  *Outcome
}

// NewMemoryRecorder builds a recorder holding up to capacity records.
func NewMemoryRecorder(capacity int) *MemoryRecorder {
	if capacity <= 0 {
		capacity = 1024
	}
	return &MemoryRecorder{capacity: capacity}
}

// Record implements Recorder.
func (r *MemoryRecorder) Record(_ context.Context, d *Decision, o *Outcome) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	rec := Record{Decision: d, Outcome: o}
	if len(r.records) < r.capacity {
		r.records = append(r.records, rec)
		return nil
	}
	r.records[r.next] = rec
	r.next = (r.next + 1) % r.capacity
	return nil
}

// Snapshot returns a copy of the stored records in insertion order,
// starting from the oldest once the buffer has wrapped.
func (r *MemoryRecorder) Snapshot() []Record {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]Record, 0, len(r.records))
	if len(r.records) < r.capacity {
		out = append(out, r.records...)
		return out
	}
	out = append(out, r.records[r.next:]...)
	out = append(out, r.records[:r.next]...)
	return out
}

// MemorySessionStore is an in-process SessionStore.
type MemorySessionStore struct {
	mu    sync.Mutex
	turns map[string]SessionTurn
}

// NewMemorySessionStore builds an empty store.
func NewMemorySessionStore() *MemorySessionStore {
	return &MemorySessionStore{turns: make(map[string]SessionTurn)}
}

// LastTurn implements SessionStore.
func (s *MemorySessionStore) LastTurn(_ context.Context, sessionID string) (SessionTurn, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	t, ok := s.turns[sessionID]
	return t, ok, nil
}

// SetTurn records the routing result of one session turn.
func (s *MemorySessionStore) SetTurn(sessionID string, turn SessionTurn) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.turns[sessionID] = turn
}

// StaticRuntime is a RuntimeSource that returns the same snapshot for
// every call. Useful for tests and for pools whose state changes slowly.
type StaticRuntime struct {
	State *RuntimeSnapshot
}

// Snapshot implements RuntimeSource.
func (s StaticRuntime) Snapshot(_ context.Context, _ []string) (*RuntimeSnapshot, error) {
	if s.State == nil {
		return &RuntimeSnapshot{}, nil
	}
	return s.State, nil
}

// RuneTokenEstimator estimates tokens as rune count divided by a divisor.
type RuneTokenEstimator struct {
	// RunesPerToken is the average number of runes per token. CJK text
	// is closer to one, Latin text closer to four.
	RunesPerToken float64
}

// Estimate implements TokenEstimator.
func (e RuneTokenEstimator) Estimate(req *Request) (int, error) {
	div := e.RunesPerToken
	if div <= 0 {
		div = 4
	}
	count := 0
	for _, m := range req.Messages {
		count += len([]rune(m.Content))
	}
	return int(float64(count) / div), nil
}
