package eval

import "sort"

// Result is one strategy's aggregate over the test split.
type Result struct {
	Name       string
	Accuracy   float64
	MeanCost   float64
	Selections map[string]int
}

// Strategy chooses a model index for sample i, or -1 for none.
type Strategy interface {
	Name() string
	Select(i int) int
}

// Evaluate runs a strategy over the test split.
func Evaluate(d *Dataset, s Strategy) Result {
	idx := d.TestIndices()
	r := Result{Name: s.Name(), Selections: make(map[string]int)}
	correct := 0
	for _, i := range idx {
		m := s.Select(i)
		if m < 0 {
			continue
		}
		id := d.Models[m]
		r.Selections[id]++
		if d.Correct[id][i] == 1 {
			correct++
		}
		r.MeanCost += d.Cost[id][i]
	}
	n := float64(len(idx))
	if n > 0 {
		r.Accuracy = float64(correct) / n
		r.MeanCost /= n
	}
	return r
}

// SingleModel always picks one model.
type SingleModel struct {
	name string
	idx  int
}

// NewSingleModel builds a strategy that always picks model idx.
func NewSingleModel(name string, idx int) SingleModel { return SingleModel{name: name, idx: idx} }

// Name implements Strategy.
func (s SingleModel) Name() string { return s.name }

// Select implements Strategy.
func (s SingleModel) Select(int) int { return s.idx }

// StrongestSingle picks the model with the highest train-split accuracy.
func StrongestSingle(d *Dataset) SingleModel {
	best, bestAcc := 0, -1.0
	for i, m := range d.Models {
		if a := d.GlobalAccuracyTrain[m]; a > bestAcc {
			best, bestAcc = i, a
		}
	}
	return NewSingleModel("strongest_single("+d.Models[best]+")", best)
}

// CheapestSingle picks the model with the lowest mean train-split cost.
func CheapestSingle(d *Dataset) SingleModel {
	best, bestCost := 0, 1e9
	for i, m := range d.Models {
		sum, n := 0.0, 0
		for _, t := range d.TrainIndices() {
			sum += d.Cost[m][t]
			n++
		}
		if mean := sum / float64(n); mean < bestCost {
			best, bestCost = i, mean
		}
	}
	return NewSingleModel("cheapest_single("+d.Models[best]+")", best)
}

// TableLookup picks the model with the highest train accuracy for the
// sample's task, breaking ties by cost. This is the vLLM multi_factor
// "static quality table" baseline.
type TableLookup struct {
	d *Dataset
}

// NewTableLookup builds the static-table baseline.
func NewTableLookup(d *Dataset) TableLookup { return TableLookup{d: d} }

// Name implements Strategy.
func (TableLookup) Name() string { return "table_lookup" }

// Select implements Strategy.
func (t TableLookup) Select(i int) int {
	task := t.d.EvalNames[i]
	type cand struct {
		idx  int
		acc  float64
		cost float64
	}
	var cands []cand
	for mi, m := range t.d.Models {
		acc := t.d.CapabilitiesTrain[m][task]
		cands = append(cands, cand{mi, acc, t.d.Cost[m][i]})
	}
	sort.Slice(cands, func(a, b int) bool {
		if cands[a].acc != cands[b].acc {
			return cands[a].acc > cands[b].acc
		}
		return cands[a].cost < cands[b].cost
	})
	return cands[0].idx
}

// Oracle picks, for each sample, the cheapest model that answered it
// correctly. It peeks at the labels and is not a deployable strategy;
// it marks the upper bound any router could reach on this pool.
type Oracle struct {
	d *Dataset
}

// NewOracle builds the upper-bound baseline.
func NewOracle(d *Dataset) Oracle { return Oracle{d: d} }

// Name implements Strategy.
func (Oracle) Name() string { return "oracle (cheapest correct)" }

// Select implements Strategy.
func (o Oracle) Select(i int) int {
	best, bestCost := -1, 1e9
	for k, m := range o.d.Models {
		if o.d.Correct[m][i] != 1 {
			continue
		}
		if c := o.d.Cost[m][i]; c < bestCost {
			best, bestCost = k, c
		}
	}
	// No model got it right: fall back to the cheapest so the sample
	// still counts as wrong at minimum cost.
	if best < 0 {
		for k, m := range o.d.Models {
			if c := o.d.Cost[m][i]; c < bestCost {
				best, bestCost = k, c
			}
		}
	}
	return best
}
