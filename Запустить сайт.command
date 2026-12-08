#!/bin/zsh
set -eu
cd -- "${0:A:h}"
if [[ ! -x .venv/bin/python ]]; then
  print -u2 "Не найдено окружение .venv. Инструкция по запуску находится в README.md."
  exit 1
fi
exec .venv/bin/python web_app.py "$@"
