package eval

import (
	"fmt"
	"io"
	"sort"
	"strings"
)

// WriteMarkdown renders results as a Markdown table sorted by accuracy
// descending.
func WriteMarkdown(w io.Writer, results []Result) {
	sorted := make([]Result, len(results))
	copy(sorted, results)
	sort.SliceStable(sorted, func(a, b int) bool { return sorted[a].Accuracy > sorted[b].Accuracy })

	fmt.Fprintln(w, "| Strategy | Accuracy | Mean cost ($/req) | Cost vs strongest |")
	fmt.Fprintln(w, "|---|---:|---:|---:|")
	var strongest float64
	for _, r := range sorted {
		if strings.HasPrefix(r.Name, "strongest_single") {
			strongest = r.MeanCost
		}
	}
	for _, r := range sorted {
		ratio := 0.0
		if strongest > 0 {
			ratio = r.MeanCost / strongest
		}
		fmt.Fprintf(w, "| %s | %.4f | %.6f | %.1f%% |\n", r.Name, r.Accuracy, r.MeanCost, ratio*100)
	}
}

// WriteSelections renders each strategy's per-model selection share as
// a Markdown table.
func WriteSelections(w io.Writer, d *Dataset, results []Result) {
	fmt.Fprintln(w, "| Strategy | "+strings.Join(d.Models, " | ")+" |")
	fmt.Fprintln(w, "|---|"+strings.Repeat("---:|", len(d.Models)))
	for _, r := range results {
		total := 0
		for _, n := range r.Selections {
			total += n
		}
		cells := make([]string, 0, len(d.Models))
		for _, m := range d.Models {
			if total == 0 {
				cells = append(cells, "0%")
				continue
			}
			cells = append(cells, fmt.Sprintf("%.0f%%", 100*float64(r.Selections[m])/float64(total)))
		}
		fmt.Fprintf(w, "| %s | %s |\n", r.Name, strings.Join(cells, " | "))
	}
}
