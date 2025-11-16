# Planner 1: Simulation Feedback — LLM-Based Path Planning

This repository contains the implementation of Planner 1, an LLM-driven path planner that combines ontology-based reasoning with simulation feedback. The system generates whole task plans with an LLM and relies on an execution environment to detect errors, automatically re-planning as needed for robust robotic task completion.

## Features

- End-to-end plan generation from natural language instructions.
- Ontology-based world state tracking (`ontology.json`).
- Automated feedback loop: detects and corrects errors at runtime.
- Modular interface for LLM (e.g., Azure OpenAI).
- Simulation environment for testing robotic actions.

