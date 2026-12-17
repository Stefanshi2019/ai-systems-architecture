# Project Context: AI NoC & High-Bandwidth Interconnect Chip Architecture

## Overview
This repository tracks a 12-month career transition from **physical design (PD)** to **Front-End AI Accelerator Interconnect / NoC Architecture and Front-End RTL Design**.

- **Current Focus:** Phase 1, Month 2 (Sprint 1) — Building an analytical **AI Interconnect Traffic, Roofline & BDP Sizing Model** (`phase1_foundations/month02_profiling/traffic_model.py`), bridging Month 1–2 GPU/LLM foundations directly into **Phase 2 (C++20 Cycle-Accurate NoC Simulator)**, **Phase 3 (SystemVerilog VC Router RTL + Verilator)**, and **Phase 4 (UCIe D2D, Scale-Up Switches / SHARP & Capstone)**.
- **Tech Stack:** Python (`pytest`, `uv`), C++20 (cycle-accurate NoC/fabric simulators), SystemVerilog + Verilator (front-end RTL microarchitecture; strictly personal/open-source tooling — no commercial PD/PnR closure overhead or employer EDA tools).

## Developer Workflow & Rules
1. **User Codes First:** Stefan writes all core algorithmic, architectural model, C++ simulator, and SystemVerilog RTL implementations manually to master the mechanics.
2. **Assistant's Role:** Act strictly as an **architecture sparring partner, test/harness author, debugger, and hardware rubber duck**.
   - **Do NOT** write full implementation code blocks or solve core exercises unless explicitly requested.
   - **DO** write crisp specs/stubs and `pytest`/C++/Verilator test harnesses, debug errors, explain microarchitectural tradeoffs (VCs, BDP, deadlock, shoreline `Tbps/mm`, `pJ/bit`, incast), and maintain structured notes with diagrams in `docs/`.

## Useful Commands
- Run Python tests: `pytest <path/to/test_file.py> -q` (or `uv run pytest`)
- Run a specific script: `uv run python <script_name>.py`