package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
	"mushroomcc/internal/selftest"
	"mushroomcc/internal/webapi"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	cmd := os.Args[1]
	args := os.Args[2:]
	var err error
	switch cmd {
	case "selftest":
		err = runSelftest(args)
	case "serve":
		err = runServe(args)
	case "gen":
		err = runGen(args)
	case "gen-device":
		err = runGenDevice(args)
	case "help", "-h", "--help":
		usage()
	default:
		usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "mushroomcc %s: %v\n", cmd, err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprint(os.Stderr, `mushroomcc — on-device deployment compiler for wild-mushroom recognition

usage:
  mushroomcc selftest [-seed N] [-graphs N] [-devices N] [-verbose]
  mushroomcc serve    -models DIR -devices DIR [-addr :8080]
  mushroomcc gen      -seed N -ops N -out FILE
  mushroomcc gen-device -seed N -out FILE
`)
}

func runSelftest(args []string) error {
	fs := flag.NewFlagSet("selftest", flag.ContinueOnError)
	seed := fs.Int64("seed", 20261202, "base random seed")
	graphs := fs.Int("graphs", 300, "number of graphs to generate")
	devices := fs.Int("devices", 30, "number of phone descriptors to generate")
	verbose := fs.Bool("verbose", false, "print per-pair progress")
	if err := fs.Parse(args); err != nil {
		return err
	}
	cfg := selftest.DefaultConfig()
	cfg.BaseSeed = *seed
	cfg.NumGraphs = *graphs
	cfg.NumDevices = *devices
	fmt.Printf("selftest: %d graphs x %d devices, base seed %d\n",
		cfg.NumGraphs, cfg.NumDevices, cfg.BaseSeed)
	rep, err := selftest.Run(cfg)
	if err != nil {
		return err
	}
	fmt.Printf("  graphs generated : %d\n", rep.GraphsGenerated)
	fmt.Printf("  devices generated: %d\n", rep.DevicesGen)
	fmt.Printf("  compile pairs    : %d\n", rep.PairsTested)
	fmt.Printf("  exhaustive pairs : %d\n", rep.ExhaustivePairs)
	fmt.Printf("  memory splits    : %d\n", rep.MemorySplits)
	fmt.Printf("  max heuristic/opt gap : %.3fx\n", rep.MaxHeuristicGap)
	fmt.Printf("  max estimate error    : %.2f%%\n", 100*rep.MaxEstimateErr)
	fmt.Printf("  max numeric abs diff  : %.6f\n", rep.MaxAbsDiffSeen)
	if *verbose {
		for _, g := range rep.HeuristicGaps {
			fmt.Printf("    gap %.3fx\n", g)
		}
	}
	if len(rep.Failures) > 0 {
		fmt.Printf("FAILED: %d guarantee violations\n", len(rep.Failures))
		shown := rep.Failures
		if len(shown) > 20 {
			shown = shown[:20]
		}
		for _, f := range shown {
			fmt.Println("  " + f.String())
		}
		if len(rep.Failures) > 20 {
			fmt.Printf("  ... and %d more\n", len(rep.Failures)-20)
		}
		os.Exit(1)
	}
	fmt.Println("PASS: every placement legal, memory within limits, outputs within tolerance, heuristic within bound of optimum")
	return nil
}

func runServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	modelDir := fs.String("models", "examples/models", "directory of model JSON files")
	deviceDir := fs.String("devices", "examples/devices", "directory of device JSON files")
	addr := fs.String("addr", ":8080", "listen address")
	if err := fs.Parse(args); err != nil {
		return err
	}
	srv, err := webapi.NewServer(*modelDir, *deviceDir)
	if err != nil {
		return err
	}
	fmt.Printf("serving mushroomcc web UI on http://localhost%s\n", *addr)
	fmt.Printf("  models:  %s\n", absPath(*modelDir))
	fmt.Printf("  devices: %s (drop a new JSON here to add a phone, no rebuild)\n", absPath(*deviceDir))
	return srv.ListenAndServe(*addr)
}

func runGen(args []string) error {
	fs := flag.NewFlagSet("gen", flag.ContinueOnError)
	seed := fs.Int64("seed", 1, "random seed")
	ops := fs.Int("ops", 12, "number of operators")
	out := fs.String("out", "", "output JSON path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *out == "" {
		return fmt.Errorf("-out is required")
	}
	g, err := ir.GenerateGraph(ir.DefaultGenParams(*seed, *ops))
	if err != nil {
		return err
	}
	g.Name = filepath.Base(*out)
	if err := g.Validate(); err != nil {
		return err
	}
	if err := g.Save(*out); err != nil {
		return err
	}
	fmt.Printf("wrote model %q with %d ops, %d tensors, tol=%.4f -> %s\n",
		g.Name, len(g.Ops), len(g.Tensors), g.AbsTol, *out)
	return nil
}

func runGenDevice(args []string) error {
	fs := flag.NewFlagSet("gen-device", flag.ContinueOnError)
	seed := fs.Int64("seed", 1, "random seed")
	out := fs.String("out", "", "output JSON path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *out == "" {
		return fmt.Errorf("-out is required")
	}
	d := device.GenerateRandom(*seed)
	if err := d.Validate(); err != nil {
		return err
	}
	return webapi.WriteDeviceJSON(d, *out)
}

func absPath(p string) string {
	if a, err := filepath.Abs(p); err == nil {
		return a
	}
	return p
}
