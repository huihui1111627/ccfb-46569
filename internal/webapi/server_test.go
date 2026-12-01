package webapi

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"mushroomcc/internal/device"
	"mushroomcc/internal/ir"
)

func setupTestServer(t *testing.T) *Server {
	t.Helper()
	root := t.TempDir()
	modelDir := filepath.Join(root, "models")
	deviceDir := filepath.Join(root, "devices")
	if err := os.MkdirAll(modelDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(deviceDir, 0o755); err != nil {
		t.Fatal(err)
	}
	g, err := ir.GenerateGraph(ir.DefaultGenParams(123, 12))
	if err != nil {
		t.Fatal(err)
	}
	if err := g.Save(filepath.Join(modelDir, "m.json")); err != nil {
		t.Fatal(err)
	}
	d := device.GenerateRandom(456)
	if err := WriteDeviceJSON(d, filepath.Join(deviceDir, "p.json")); err != nil {
		t.Fatal(err)
	}
	srv, err := NewServer(modelDir, deviceDir)
	if err != nil {
		t.Fatal(err)
	}
	return srv
}

func getJSON(t *testing.T, srv *Server, target string, v any) {
	t.Helper()
	req := httptest.NewRequest("GET", target, nil)
	rec := httptest.NewRecorder()
	srv.mux.ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("GET %s -> %d: %s", target, rec.Code, rec.Body.String())
	}
	if err := json.Unmarshal(rec.Body.Bytes(), v); err != nil {
		t.Fatalf("GET %s bad json: %v", target, err)
	}
}

func TestEndpoints(t *testing.T) {
	srv := setupTestServer(t)

	var models []modelSummary
	getJSON(t, srv, "/api/models", &models)
	if len(models) != 1 || models[0].NumOps != 12 {
		t.Fatalf("models endpoint = %+v", models)
	}

	var devs []deviceSummary
	getJSON(t, srv, "/api/devices", &devs)
	if len(devs) != 1 {
		t.Fatalf("devices endpoint = %+v", devs)
	}

	var resp compileResponse
	getJSON(t, srv, "/api/compile?model=m.json&device=p.json", &resp)
	if len(resp.Plan.Decisions) != 12 {
		t.Fatalf("expected 12 decisions, got %d", len(resp.Plan.Decisions))
	}
	if !resp.WithinTol {
		t.Fatalf("device output outside tolerance, diff %v tol %v", resp.RefDiff, resp.AbsTol)
	}
	if len(resp.Plan.Segments) == 0 {
		t.Fatal("no segments produced")
	}
	for _, s := range resp.Plan.Segments {
		if s.PeakBytes > s.MemoryLimit {
			t.Fatalf("segment %d over memory limit", s.Index)
		}
	}
	if len(resp.Eligibility) != 12 {
		t.Fatal("eligibility not returned for every op")
	}
}

func TestCompileRejectsMissingParams(t *testing.T) {
	srv := setupTestServer(t)
	req := httptest.NewRequest("GET", "/api/compile", nil)
	rec := httptest.NewRecorder()
	srv.mux.ServeHTTP(rec, req)
	if rec.Code != 400 {
		t.Fatalf("want 400, got %d", rec.Code)
	}
}

func TestStaticIndexServed(t *testing.T) {
	srv := setupTestServer(t)
	req := httptest.NewRequest("GET", "/", nil)
	rec := httptest.NewRecorder()
	srv.mux.ServeHTTP(rec, req)
	if rec.Code != 200 {
		t.Fatalf("index not served: %d", rec.Code)
	}
}
