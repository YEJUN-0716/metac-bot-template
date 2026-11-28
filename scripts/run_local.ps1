# MiniBench 봇을 이 PC에서 한 번 돌린다 (GitHub Actions 대신, 2026-11-28).
# 예약 작업이 20분마다 부른다. 키는 저장소 루트 .env 에서 main.py 가 읽는다.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$local = Join-Path $repo ".local"
$runs = Join-Path $local "runs"
New-Item -ItemType Directory -Force $runs | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$runLog = Join-Path $runs "$stamp.log"

function Write-RunLog([string]$msg) {
    "$(Get-Date -Format s) $msg" | Out-File -FilePath $runLog -Append -Encoding utf8
}

# 앞 실행이 아직 돌고 있으면 건너뛴다 (Actions 의 concurrency 와 같은 역할).
$mutex = New-Object System.Threading.Mutex($false, "Global\metac-bot-minibench")
if (-not $mutex.WaitOne(0)) { Write-RunLog "skip: previous run still active"; exit 0 }

try {
    if (-not (Test-Path (Join-Path $repo ".env"))) { Write-RunLog "stop: .env 없음"; exit 1 }

    git pull --ff-only origin main *>> $runLog
    if ($LASTEXITCODE -ne 0) { Write-RunLog "warn: git pull 실패, 현재 코드로 실행" }

    $fcLog = Join-Path $local "forecast_log.jsonl"
    Remove-Item $fcLog -ErrorAction SilentlyContinue
    $env:SHADOW_RESEARCH = "prompt_v2"
    $env:FORECAST_LOG_PATH = $fcLog
    $env:PYTHONIOENCODING = "utf-8"

    Write-RunLog "start main.py --mode minibench"
    & (Join-Path $repo ".venv\Scripts\python.exe") main.py --mode minibench *>> $runLog
    $botExit = $LASTEXITCODE
    Write-RunLog "bot exit $botExit"

    # 예측 기록을 forecast-log 브랜치에 붙인다 (Actions 마지막 단계와 같은 일).
    if ((Test-Path $fcLog) -and ((Get-Item $fcLog).Length -gt 0)) {
        $wt = Join-Path (Split-Path -Parent $repo) "metac-bot-log"
        git fetch origin forecast-log *>> $runLog
        if (-not (Test-Path $wt)) { git worktree add -B forecast-log $wt origin/forecast-log *>> $runLog }
        Push-Location $wt
        try {
            git checkout -B forecast-log origin/forecast-log *>> $runLog
            New-Item -ItemType Directory -Force "logs" | Out-Null
            Get-Content $fcLog -Raw -Encoding utf8 | Add-Content "logs\forecasts.jsonl" -NoNewline -Encoding utf8
            git add logs/forecasts.jsonl
            git commit -m "Forecast log: local run $stamp" *>> $runLog
            git push origin forecast-log *>> $runLog
            if ($LASTEXITCODE -ne 0) { Write-RunLog "warn: forecast-log push 실패, $fcLog 보존"; Copy-Item $fcLog (Join-Path $local "unpushed-$stamp.jsonl") }
        } finally { Pop-Location }
    } else { Write-RunLog "no new forecast rows" }

    # 실행 기록은 최근 300개만 남긴다.
    Get-ChildItem $runs -Filter *.log | Sort-Object Name -Descending | Select-Object -Skip 300 | Remove-Item
    exit $botExit
} finally {
    $mutex.ReleaseMutex()
}
