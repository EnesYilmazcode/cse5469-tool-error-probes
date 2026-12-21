$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
& 'C:\Python313\python.exe' -u run_bedrock_judge.py --workers 5 --max-tokens 1024 *> results\judge_retry_1024.log
& 'C:\Python313\python.exe' -u run_bedrock_judge.py --workers 5 --max-tokens 2048 *> results\judge_retry_2048.log
& '.\.venv\Scripts\python.exe' -u fast_judge_comparison.py *> results\judge_comparison.log
