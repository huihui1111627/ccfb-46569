// Package webapi serves the visualization page and the JSON endpoints the
// page consumes. Model and device directories are read per request, so
// dropping a new descriptor file into the devices folder exposes a new phone
// without restarting or rebuilding anything.
package webapi

import (
	"encoding/json"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"sort"

	"mushroomcc/internal/compiler"
	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
	"mushroomcc/internal/numeric"
)

// Server holds the configured directories.
type Server struct {
	modelDir  string
	deviceDir string
	mux       *http.ServeMux
}

// NewServer validates the directories and registers routes.
func NewServer(modelDir, deviceDir string) (*Server, error) {
	if _, err := os.Stat(modelDir); err != nil {
		return nil, fmt.Errorf("model dir: %w", err)
	}
	if _, err := os.Stat(deviceDir); err != nil {
		return nil, fmt.Errorf("device dir: %w", err)
	}
	s := &Server{modelDir: modelDir, deviceDir: deviceDir, mux: http.NewServeMux()}
	s.routes()
	return s, nil
}

func (s *Server) routes() {
	s.mux.HandleFunc("GET /api/models", s.handleModels)
	s.mux.HandleFunc("GET /api/devices", s.handleDevices)
	s.mux.HandleFunc("GET /api/compile", s.handleCompile)
	sub, err := fs.Sub(webFS, "web")
	if err != nil {
		panic(err)
	}
	s.mux.Handle("GET /", http.FileServer(http.FS(sub)))
}

// ListenAndServe starts the HTTP server.
func (s *Server) ListenAndServe(addr string) error {
	return http.ListenAndServe(addr, s.mux)
}

type modelSummary struct {
	File       string  `json:"file"`
	Name       string  `json:"name"`
	NumOps     int     `json:"num_ops"`
	NumTensors int     `json:"num_tensors"`
	AbsTol     float64 `json:"abs_tol"`
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	entries, err := os.ReadDir(s.modelDir)
	if err != nil {
		writeErr(w, err)
		return
	}
	var out []modelSummary
	for _, e := range entries {
		if e.IsDir() || filepath.Ext(e.Name()) != ".json" {
			continue
		}
		g, err := ir.LoadGraph(filepath.Join(s.modelDir, e.Name()))
		if err != nil {
			writeErr(w, fmt.Errorf("%s: %w", e.Name(), err))
			return
		}
		out = append(out, modelSummary{
			File: e.Name(), Name: g.Name, NumOps: len(g.Ops),
			NumTensors: len(g.Tensors), AbsTol: g.AbsTol,
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	writeJSON(w, out)
}

type deviceSummary struct {
	File            string `json:"file"`
	Name            string `json:"name"`
	Vendor          string `json:"vendor"`
	HasAccelerator  bool   `json:"has_accelerator"`
	NPUName         string `json:"npu_name,omitempty"`
	MemoryBytes     int64  `json:"memory_bytes"`
	HostMemoryBytes int64  `json:"host_memory_bytes"`
	SupportedOps    int    `json:"supported_ops"`
}

func (s *Server) handleDevices(w http.ResponseWriter, r *http.Request) {
	entries, err := os.ReadDir(s.deviceDir)
	if err != nil {
		writeErr(w, err)
		return
	}
	var out []deviceSummary
	for _, e := range entries {
		if e.IsDir() || filepath.Ext(e.Name()) != ".json" {
			continue
		}
		d, err := device.Load(filepath.Join(s.deviceDir, e.Name()))
		if err != nil {
			writeErr(w, err)
			return
		}
		sum := deviceSummary{
			File: e.Name(), Name: d.Name, Vendor: d.Vendor,
			HasAccelerator: d.HasAccelerator,
			MemoryBytes:    d.MemoryBytes, HostMemoryBytes: d.HostMemoryBytes,
		}
		if d.NPU != nil {
			sum.NPUName = d.NPU.Name
			sum.SupportedOps = len(d.NPU.SupportedOps)
		}
		out = append(out, sum)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	writeJSON(w, out)
}

// compileResponse is the full payload the web page renders.
type compileResponse struct {
	Model       string                 `json:"model"`
	Device      string                 `json:"device"`
	Plan        *compiler.Plan         `json:"plan"`
	Eligibility []compiler.Eligibility `json:"eligibility"`
	Graph       *ir.Graph              `json:"graph"`
	DeviceInfo  *device.Device         `json:"device_info"`
	RefDiff     float64                `json:"reference_max_abs_diff"`
	AbsTol      float64                `json:"abs_tol"`
	WithinTol   bool                   `json:"within_tolerance"`
	TopoOrder   []string               `json:"topo_order"`
}

func (s *Server) handleCompile(w http.ResponseWriter, r *http.Request) {
	modelFile := r.URL.Query().Get("model")
	deviceFile := r.URL.Query().Get("device")
	if modelFile == "" || deviceFile == "" {
		http.Error(w, "model and device query params required", http.StatusBadRequest)
		return
	}
	g, err := ir.LoadGraph(safePath(s.modelDir, modelFile))
	if err != nil {
		writeErr(w, err)
		return
	}
	d, err := device.Load(safePath(s.deviceDir, deviceFile))
	if err != nil {
		writeErr(w, err)
		return
	}
	plan, err := compiler.Compile(g, d, compiler.DefaultOptions())
	if err != nil {
		writeErr(w, err)
		return
	}
	elig, err := compiler.CheckEligibility(g, d)
	if err != nil {
		writeErr(w, err)
		return
	}
	ref, err := numeric.RunReference(g)
	if err != nil {
		writeErr(w, err)
		return
	}
	got, err := numeric.RunOnDevice(g, plan.Placement)
	if err != nil {
		writeErr(w, err)
		return
	}
	diff, err := numeric.MaxAbsDiff(ref, got, g.Outputs)
	if err != nil {
		writeErr(w, err)
		return
	}
	writeJSON(w, compileResponse{
		Model: modelFile, Device: deviceFile, Plan: plan,
		Eligibility: elig, Graph: g, DeviceInfo: d,
		RefDiff:   diff,
		AbsTol:    g.AbsTol,
		WithinTol: diff <= g.AbsTol,
		TopoOrder: g.TopoOrder(),
	})
}

// safePath prevents path traversal beyond the configured directory.
func safePath(dir, name string) string {
	clean := filepath.Clean(name)
	return filepath.Join(dir, filepath.Base(clean))
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

func writeErr(w http.ResponseWriter, err error) {
	http.Error(w, err.Error(), http.StatusBadRequest)
}

// WriteDeviceJSON is shared by the CLI's gen-device command.
func WriteDeviceJSON(d *device.Device, path string) error {
	data, err := json.MarshalIndent(d, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}
