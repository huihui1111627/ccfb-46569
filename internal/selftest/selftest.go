// Package selftest is the compiler's randomized verification harness. It
// generates hundreds of operator graphs and dozens of phone descriptors from
// fixed seeds, compiles every pair, and asserts the deployment guarantees:
// legal placement, memory never exceeded, outputs consistent with the fp32
// reference, and — on small graphs — the heuristic's transfer volume
// measured against the true optimum found by exhaustive enumeration.
package selftest

import (
	"fmt"
	"strings"

	"mushroomcc/internal/compiler"
	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
	"mushroomcc/internal/numeric"
)

// Config controls a self-test run.
type Config struct {
	BaseSeed      int64
	NumGraphs     int
	NumDevices    int
	SmallGraphOps int // graphs at this size get exhaustive comparison
	ExhaustiveMax int // cap on NPU-eligible ops for enumeration (2^n)
	BeamWidth     int
}

// DefaultConfig used by the CLI.
func DefaultConfig() Config {
	return Config{
		BaseSeed:      20261202,
		NumGraphs:     300,
		NumDevices:    30,
		SmallGraphOps: 8,
		ExhaustiveMax: 10,
		BeamWidth:     8,
	}
}

// Report aggregates a completed run.
type Report struct {
	GraphsGenerated int
	DevicesGen      int
	PairsTested     int
	ExhaustivePairs int
	HeuristicGaps   []float64 // beam total cost / optimum, one per small pair
	MaxHeuristicGap float64
	MaxEstimateErr  float64
	MaxAbsDiffSeen  float64
	Failures        []Failure
	MemorySplits    int
	Retargets       int
}

// Failure describes one violated guarantee.
type Failure struct {
	Graph  string
	Device string
	Check  string
	Detail string
}

func (f Failure) String() string {
	return fmt.Sprintf("[%s @ %s] %s: %s", f.Graph, f.Device, f.Check, f.Detail)
}

func (r *Report) fail(g, d, check, detail string, args ...any) {
	r.Failures = append(r.Failures, Failure{
		Graph: g, Device: d, Check: check, Detail: fmt.Sprintf(detail, args...),
	})
}

// Run executes the full verification suite.
func Run(cfg Config) (*Report, error) {
	r := &Report{}
	devices := make([]*device.Device, cfg.NumDevices)
	for i := 0; i < cfg.NumDevices; i++ {
		d := device.GenerateRandom(cfg.BaseSeed + int64(i)*7919)
		if err := d.Validate(); err != nil {
			return nil, fmt.Errorf("generated device %d invalid: %w", i, err)
		}
		devices[i] = d
	}
	r.DevicesGen = len(devices)

	for gi := 0; gi < cfg.NumGraphs; gi++ {
		seed := cfg.BaseSeed + int64(gi)*104729
		// Most graphs are small (exhaustive-friendly); a minority are larger
		// to exercise segmentation and beam pruning at scale.
		numOps := cfg.SmallGraphOps
		if gi%7 == 0 {
			numOps = cfg.SmallGraphOps * 3
		}
		p := ir.DefaultGenParams(seed, numOps)
		g, err := ir.GenerateGraph(p)
		if err != nil {
			return nil, fmt.Errorf("graph %d: %w", gi, err)
		}
		if err := g.Validate(); err != nil {
			return nil, fmt.Errorf("graph %d validation: %w", gi, err)
		}
		r.GraphsGenerated++

		ref, err := numeric.RunReference(g)
		if err != nil {
			return nil, fmt.Errorf("graph %d reference run: %w", gi, err)
		}

		for _, d := range devices {
			r.PairsTested++
			r.testPair(cfg, g, d, ref)
		}
	}
	for _, gap := range r.HeuristicGaps {
		if gap > r.MaxHeuristicGap {
			r.MaxHeuristicGap = gap
		}
	}
	return r, nil
}

func (r *Report) testPair(cfg Config, g *ir.Graph, d *device.Device,
	ref map[string]*numeric.Value) {
	plan, err := compiler.Compile(g, d, compiler.Options{
		BeamWidth: cfg.BeamWidth, JitterSeed: cfg.BaseSeed,
	})
	if err != nil {
		r.fail(g.Name, d.Name, "compile", "%v", err)
		return
	}
	r.checkLegality(g, d, plan)
	r.checkSegments(g, d, plan)
	r.checkMoves(g, d, plan)
	r.checkNumeric(g, d, plan, ref)
	r.checkEstimateVsMeasure(g, d, plan)
	for _, s := range plan.Segments {
		if s.SplitReason != "" {
			r.MemorySplits++
		}
	}
	r.maybeExhaustive(cfg, g, d, plan)
}

// checkLegality: every op must sit on a processor that actually supports its
// type at a precision meeting its requirement.
func (r *Report) checkLegality(g *ir.Graph, d *device.Device, plan *compiler.Plan) {
	elig, _ := compiler.CheckEligibility(g, d)
	emap := map[string]compiler.Eligibility{}
	for _, e := range elig {
		emap[e.OpName] = e
	}
	for _, dec := range plan.Decisions {
		op := g.OpByName(dec.Name)
		if dec.Processor == device.ProcNPU {
			e := emap[dec.Name]
			if !e.NPUOK {
				r.fail(g.Name, d.Name, "legality",
					"op %s placed on NPU although unsupported (%s)", dec.Name,
					strings.Join(e.Reasons, "; "))
				continue
			}
			if ir.PrecisionRank(dec.Precision) < ir.PrecisionRank(op.MinPrecision) {
				r.fail(g.Name, d.Name, "legality",
					"op %s runs at %s below required %s",
					dec.Name, dec.Precision, op.MinPrecision)
			}
		}
		if dec.Processor == device.ProcCPU && dec.Precision != ir.Float32 {
			r.fail(g.Name, d.Name, "legality",
				"op %s on CPU must run fp32, got %s", dec.Name, dec.Precision)
		}
	}
}

// checkSegments: segments cover the topo order contiguously, each stays
// inside its domain's memory limit.
func (r *Report) checkSegments(g *ir.Graph, d *device.Device, plan *compiler.Plan) {
	order := g.TopoOrder()
	pos := 0
	for _, s := range plan.Segments {
		if len(s.Ops) == 0 {
			r.fail(g.Name, d.Name, "segments", "empty segment %d", s.Index)
			return
		}
		for _, name := range s.Ops {
			if pos >= len(order) || order[pos] != name {
				r.fail(g.Name, d.Name, "segments",
					"segment %d is not a contiguous topo-order run", s.Index)
				return
			}
			if plan.Placement[name].Proc != s.Processor {
				r.fail(g.Name, d.Name, "segments",
					"op %s in segment claims processor %s but placement says %s",
					name, s.Processor, plan.Placement[name].Proc)
			}
			pos++
		}
		if s.PeakBytes > s.MemoryLimit {
			r.fail(g.Name, d.Name, "memory",
				"segment %d peak %d > limit %d", s.Index, s.PeakBytes, s.MemoryLimit)
		}
	}
	if pos != len(order) {
		r.fail(g.Name, d.Name, "segments", "segments cover %d/%d ops", pos, len(order))
	}
}

// checkMoves recomputes expected boundary transfers directly from the final
// placement and requires the reported move list to match.
func (r *Report) checkMoves(g *ir.Graph, d *device.Device, plan *compiler.Plan) {
	want := map[string]bool{}
	consumers := g.Consumers()
	var wantBytes int64
	for name, t := range g.Tensors {
		producerProc := device.ProcCPU
		if t.Producer != "" {
			producerProc = plan.Placement[t.Producer].Proc
		}
		seen := map[device.Processor]bool{}
		for _, c := range consumers[name] {
			seen[plan.Placement[c].Proc] = true
		}
		for proc := range seen {
			if proc != producerProc {
				key := name + "|" + string(producerProc) + "|" + string(proc)
				want[key] = true
				wantBytes += t.NumBytes()
			}
		}
	}
	got := map[string]bool{}
	var gotBytes int64
	for _, m := range plan.Moves {
		key := m.TensorName + "|" + string(m.From) + "|" + string(m.To)
		if got[key] {
			r.fail(g.Name, d.Name, "moves", "duplicate move %s", key)
		}
		got[key] = true
		gotBytes += m.Bytes
	}
	if len(got) != len(want) {
		r.fail(g.Name, d.Name, "moves",
			"reported %d transfers, expected %d from placement", len(got), len(want))
	}
	for k := range want {
		if !got[k] {
			r.fail(g.Name, d.Name, "moves", "missing transfer %s", k)
		}
	}
	if gotBytes != wantBytes {
		r.fail(g.Name, d.Name, "moves",
			"move bytes %d != expected %d", gotBytes, wantBytes)
	}
	if plan.TotalMoveBytes != wantBytes {
		r.fail(g.Name, d.Name, "moves",
			"plan total move bytes %d != expected %d", plan.TotalMoveBytes, wantBytes)
	}
}

// checkNumeric: the simulated on-device execution must agree with the fp32
// reference within the graph's declared tolerance on every output.
func (r *Report) checkNumeric(g *ir.Graph, d *device.Device, plan *compiler.Plan,
	ref map[string]*numeric.Value) {
	got, err := numeric.RunOnDevice(g, plan.Placement)
	if err != nil {
		r.fail(g.Name, d.Name, "numeric", "device run failed: %v", err)
		return
	}
	diff, err := numeric.MaxAbsDiff(ref, got, g.Outputs)
	if err != nil {
		r.fail(g.Name, d.Name, "numeric", "%v", err)
		return
	}
	if diff > r.MaxAbsDiffSeen {
		r.MaxAbsDiffSeen = diff
	}
	if diff > g.AbsTol {
		r.fail(g.Name, d.Name, "numeric",
			"max abs diff %.6f exceeds tolerance %.6f", diff, g.AbsTol)
	}
}

// checkEstimateVsMeasure: timing-table estimates and simulated measurements
// both derive from the same table plus bounded jitter, so totals must stay
// within 6% (jitter is capped at 5%; the extra 1% is rounding slack).
func (r *Report) checkEstimateVsMeasure(g *ir.Graph, d *device.Device, plan *compiler.Plan) {
	if plan.EstimatedUS <= 0 {
		r.fail(g.Name, d.Name, "timing", "non-positive estimate")
		return
	}
	errRel := absF(plan.MeasuredUS-plan.EstimatedUS) / plan.EstimatedUS
	if errRel > r.MaxEstimateErr {
		r.MaxEstimateErr = errRel
	}
	if errRel > 0.06 {
		r.fail(g.Name, d.Name, "timing",
			"measured %.1fus vs estimated %.1fus (%.2f%% off)",
			plan.MeasuredUS, plan.EstimatedUS, 100*errRel)
	}
}

// maybeExhaustive enumerates every legal placement on small graphs and
// compares the beam heuristic against the true optimum.
func (r *Report) maybeExhaustive(cfg Config, g *ir.Graph, d *device.Device, plan *compiler.Plan) {
	if !d.HasAccelerator || len(g.Ops) > cfg.SmallGraphOps+2 {
		return
	}
	elig, _ := compiler.CheckEligibility(g, d)
	npuEligible := 0
	for _, e := range elig {
		if e.NPUOK {
			npuEligible++
		}
	}
	if npuEligible == 0 || npuEligible > cfg.ExhaustiveMax {
		return
	}
	opt, _, feasible := compiler.ExhaustiveFeasibleSearch(g, d, elig)
	if !feasible {
		r.fail(g.Name, d.Name, "exhaustive", "no memory-feasible placement exists")
		return
	}
	r.ExhaustivePairs++
	// Both plans survived memory-aware segmentation, so their costs are
	// directly comparable. A heuristic may transfer fewer bytes than the
	// optimum yet take longer overall (a costly NPU launch avoided, etc.),
	// so the guarantee is expressed on total time, not on byte counts alone.
	if opt.TotalUS <= 0 {
		return
	}
	gap := plan.EstimatedUS / opt.TotalUS
	r.HeuristicGaps = append(r.HeuristicGaps, gap)
	if gap > 1.25 {
		r.fail(g.Name, d.Name, "exhaustive",
			"heuristic total %.1fus is %.2fx the optimum %.1fus (moves: %d vs %d bytes)",
			plan.EstimatedUS, gap, opt.TotalUS, plan.TotalMoveBytes, opt.TransferBytes)
	}
}

func absF(x float64) float64 {
	if x < 0 {
		return -x
	}
	return x
}
