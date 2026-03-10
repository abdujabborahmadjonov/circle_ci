#!/bin/bash
# =============================================================================
# Environment Setup Script
# =============================================================================
# Sets up a Python virtual environment and installs all required dependencies
# for the ML pipeline.
#
# Usage:
#   source tools/install_env.sh
#
# Note: Use 'source' (not 'bash') so the virtual environment stays active
# in your current shell session.
# =============================================================================

set -e

echo "============================================="
echo "  ML Pipeline — Environment Setup"
echo "============================================="

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1)
echo "Python version: $PYTHON_VERSION"

REQUIRED_MAJOR=3
REQUIRED_MINOR=9
ACTUAL_MAJOR=$(python3 -c "import sys; print(sys.version_info.major)")
ACTUAL_MINOR=$(python3 -c "import sys; print(sys.version_info.minor)")

if [ "$ACTUAL_MAJOR" -lt "$REQUIRED_MAJOR" ] || \
   ([ "$ACTUAL_MAJOR" -eq "$REQUIRED_MAJOR" ] && [ "$ACTUAL_MINOR" -lt "$REQUIRED_MINOR" ]); then
    echo "ERROR: Python ${REQUIRED_MAJOR}.${REQUIRED_MINOR}+ is required."
    echo "       Found: Python ${ACTUAL_MAJOR}.${ACTUAL_MINOR}"
    return 1 2>/dev/null || exit 1
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
else
    echo "Virtual environment already exists."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip --quiet

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt --quiet

echo ""
echo "============================================="
echo "  Setup complete!"
echo "============================================="
echo ""
echo "  Virtual environment is active: (venv)"
echo "  To deactivate: run 'deactivate'"
echo "  To run pipeline: bash tools/run_local.sh"
echo ""
