#!/bin/bash

# AI Driver Safety System - Quick Start Script for Linux/macOS

echo ""
echo "===================================================="
echo "AI Driver Safety Monitoring System"
echo "===================================================="
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python3 not found. Please install Python 3.8+"
    exit 1
fi

echo "[1/4] Checking Python installation..."
python3 --version

echo ""
echo "[2/4] Installing requirements..."
echo "This may take a few minutes..."
python3 -m pip install -q -r requirements.txt

if [ $? -ne 0 ]; then
    echo "Error: Failed to install requirements"
    echo "Try running: pip3 install -r requirements.txt"
    exit 1
fi

echo ""
echo "[3/4] Running setup..."
python3 setup.py

echo ""
echo "[4/4] Starting AI Driver Safety System..."
echo ""
echo "Dashboard will be available at: http://localhost:5000"
echo ""
echo "Controls:"
echo "  Q - Quit"
echo "  S - Screenshot"
echo "  P - Pause"
echo ""

python3 main.py
