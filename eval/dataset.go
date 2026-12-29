// Package eval runs siftline against the RouterBench dataset and
// compares it with single-model and table-lookup baselines.
//
// The dataset ships as eval/data/routerbench_0shot.json, a compact
// conversion of the public RouterBench 0-shot pickle. Each sample
// records whether each of eleven models answered correctly and what
// that answer cost. Samples are split 70/30 into train and test by a
// hash of their id; capability tables used by siftline and by the
// table baseline are computed from the train split only, so the test
// split measures generalisation to unseen prompts.
package eval

import (
	"encoding/json"
	"fmt"
	"os"
)

// Dataset is the loaded RouterBench conversion.
type Dataset struct {
	Models              []string                      `json:"models"`
	EvalNames           []string                      `json:"eval_names"`
	Train               []int                         `json:"train"`
	Correct             map[string][]int              `json:"correct"`
	Cost                map[string][]float64          `json:"cost"`
	CapabilitiesTrain   map[string]map[string]float64 `json:"capabilities_train"`
	GlobalAccuracyTrain map[string]float64            `json:"global_accuracy_train"`
}

// LoadDataset reads the JSON conversion from path.
func LoadDataset(path string) (*Dataset, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("eval: read dataset: %w", err)
	}
	var d Dataset
	if err := json.Unmarshal(raw, &d); err != nil {
		return nil, fmt.Errorf("eval: parse dataset: %w", err)
	}
	if len(d.Models) == 0 || len(d.EvalNames) == 0 {
		return nil, fmt.Errorf("eval: dataset is empty")
	}
	return &d, nil
}

// TestIndices returns the positions of samples in the test split.
func (d *Dataset) TestIndices() []int {
	var out []int
	for i, t := range d.Train {
		if t == 0 {
			out = append(out, i)
		}
	}
	return out
}

// TrainIndices returns the positions of samples in the train split.
func (d *Dataset) TrainIndices() []int {
	var out []int
	for i, t := range d.Train {
		if t == 1 {
			out = append(out, i)
		}
	}
	return out
}
