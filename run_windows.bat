@echo off
if not exist .venv (
  py -3.11 -m venv .venv
)
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
if not exist config.yaml copy config.example.yaml config.yaml
python -m a_share_lab run
pause
