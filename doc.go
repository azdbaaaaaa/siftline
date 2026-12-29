// Package siftline selects a language model for each request from a pool
// of candidates.
//
// The name describes the shape of the algorithm: sift, then line. Hard
// constraints sift the pool down to the models that can serve the
// request at all, never producing a score. Soft scoring then lines the
// survivors up by quality, cost, latency and load, and the result keeps
// every factor that produced the ordering so a decision can be audited
// and replayed.
//
// Routing runs in three layers. Hard constraints remove candidates that
// cannot serve the request at all. Soft scoring normalises quality, cost,
// latency and load into one score per candidate. The result carries the
// full ranking together with every factor that contributed to it.
//
// A Router is safe for concurrent use. Dependencies such as the quality
// predictor, runtime source and session store are injected through
// options; the package itself has no external dependencies.
package siftline
