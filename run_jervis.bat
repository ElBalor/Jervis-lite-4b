@echo off
title Jervis-lite 4B - STARLAB xAI
cd /d "%~dp0"
echo Starting Jervis-lite 4B...
start "" http://127.0.0.1:7860
python -m jervis.server %*
pause
