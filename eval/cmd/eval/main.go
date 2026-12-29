// Command eval runs siftline against RouterBench and prints a report.
//
// Usage:
//
//	go run ./eval/cmd/eval [-data eval/data/routerbench_0shot.json]
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/azdbaaaaaa/siftline/eval"
)

func main() {
	path := flag.String("data", "eval/data/routerbench_0shot.json", "path to the converted RouterBench JSON")
	flag.Parse()

	d, err := eval.LoadDataset(*path)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	fmt.Printf("RouterBench 0-shot: %d samples, %d models, %d test samples\n\n",
		len(d.EvalNames), len(d.Models), len(d.TestIndices()))

	results := eval.RunAll(d)
	fmt.Println("## Results")
	eval.WriteMarkdown(os.Stdout, results)
	fmt.Println("\n## Model selection share")
	eval.WriteSelections(os.Stdout, d, results)
}
