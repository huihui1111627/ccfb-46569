package webapi

import "embed"

// webFS contains the static visualization page. It is compiled into the
// binary, so deployment is a single executable plus the data directories.
//
//go:embed web/*
var webFS embed.FS
