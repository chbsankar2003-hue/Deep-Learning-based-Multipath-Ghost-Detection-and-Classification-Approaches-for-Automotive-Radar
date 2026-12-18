#!/usr/bin/env python3
"""Preflight checks for paper Stage 2 graph preparation.

This intentionally stops if the expected Stage-1 checkpoint/API is absent.
It does not silently substitute the older PAGNN-inspired model.
"""
from pathlib import Path
import inspect
from src.models.pagnn_paper import PAGNNStage1, PAGNNStage2
from src.graph.pagnn_paper_graph import build_frame_paper_graph

print("PAGNN PAPER MODULE PREFLIGHT")
print("Stage1:", inspect.signature(PAGNNStage1))
print("Stage2:", inspect.signature(PAGNNStage2))
print("Graph builder:", inspect.signature(build_frame_paper_graph))
ckpt = Path("outputs/pagnn_paper_final/stage1/best_model.pth")
if not ckpt.exists():
    raise SystemExit(f"Missing {ckpt}. Train Stage 1 first.")
print("Stage-1 checkpoint found:", ckpt, f"({ckpt.stat().st_size/1024:.1f} KiB)")
print("Next: connect graph caching/training using these exact public signatures.")
