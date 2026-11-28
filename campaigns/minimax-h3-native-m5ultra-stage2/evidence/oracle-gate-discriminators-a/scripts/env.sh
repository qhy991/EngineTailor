#!/bin/sh
# oracle-gate-discriminators-a: the pinned environment for this lane's runs.
# Sourced by every worker command; never prints credentials.
unset ENGINETAILOR_MODEL_DIR ENGINETAILOR_MODEL_REPO ENGINETAILOR_CONDA_ENV
export ENGINETAILOR_MODEL_DIR=/Users/infini-studio/ApxInf-Model
export TMPDIR=/var/folders/vv/mnkw09dj65z52xrfb03b7j0m0000gn/T/
. '/Users/infini-studio/Research/EngineTailor-internal/.venv/bin/activate'
