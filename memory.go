package siftline

import (
	"bytes"
	"context"
	"maps"
	"slices"
	"sync"
)

// MemoryRecorder keeps the most recent decisions in a ring buffer.
type MemoryRecorder struct {
	mu       sync.Mutex
	capacity int
	records  []Record
	next     int
}

// Record is one decision together with its outcome. Request is the
// routed request, kept only when the caller passes it to RecordWith;
// it is what lets BattlesFromRecords recover the task type and text.
type Record struct {
	Decision *Decision
	Outcome  *Outcome
	Request  *Request
}

// NewMemoryRecorder builds a recorder holding up to capacity records.
func NewMemoryRecorder(capacity int) *MemoryRecorder {
	if capacity <= 0 {
		capacity = 1024
	}
	return &MemoryRecorder{capacity: capacity}
}

// Record implements Recorder. The request is not retained.
func (r *MemoryRecorder) Record(ctx context.Context, d *Decision, o *Outcome) error {
	return r.RecordWith(ctx, d, o, nil)
}

// RecordWith stores a decision, its outcome and the request that was
// routed. Callers that want to derive battles later pass the request
// here; the request is deep-copied so later mutation by the caller
// does not change the record.
func (r *MemoryRecorder) RecordWith(_ context.Context, d *Decision, o *Outcome, req *Request) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	rec := Record{Decision: d, Outcome: o}
	if req != nil {
		rec.Request = cloneRequest(req)
	}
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

// cloneRequest copies req including its slices and map so the copy
// shares nothing with the original.
func cloneRequest(req *Request) *Request {
	cp := *req
	cp.Messages = slices.Clone(req.Messages)
	cp.Tools = slices.Clone(req.Tools)
	for i := range cp.Tools {
		cp.Tools[i].Parameters = bytes.Clone(cp.Tools[i].Parameters)
	}
	cp.Metadata = maps.Clone(req.Metadata)
	return &cp
}
