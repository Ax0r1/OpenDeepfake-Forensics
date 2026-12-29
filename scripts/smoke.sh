#!/bin/sh
set -e
PYTHONPATH=src python3 -m unittest discover -s tests
PYTHONPATH=src python3 -m opendeepfake.cli models list >/dev/null
echo smoke-ok
