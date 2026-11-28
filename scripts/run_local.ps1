# MiniBench 봇을 이 PC에서 한 번 돌린다 (GitHub Actions 대신, 2026-11-28).
# 예약 작업이 20분마다 부른다. 키는 저장소 루트 .env 에서 main.py 가 읽는다.
# METAC_BOT_COMMAND: optional path to a test .ps1. Runs it instead of Python and skips the .env check.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$local = Join-Path $repo ".local"
$runs = Join-Path $local "runs"
New-Item -ItemType Directory -Force $runs | Out-Null
$stamp = Get-Date -Format "yyyyMMdd-HHmmss-fffffff"
$runLog = Join-Path $runs "$stamp.log"

function Write-RunLog([string]$msg) {
    "$(Get-Date -Format s) $msg" | Out-File -FilePath $runLog -Append -Encoding utf8
}

function Invoke-LoggedNative([string]$executable, [string[]]$arguments) {
    # Windows PowerShell 5.1 reports redirected native stderr as error records.
    $ErrorActionPreference = "Continue"
    $global:LASTEXITCODE = 1
    & $executable @arguments *>&1 | Out-File -LiteralPath $runLog -Append -Encoding utf8 -ErrorAction Stop
    return $LASTEXITCODE
}

function Invoke-LoggedGit {
    $code = Invoke-LoggedNative $gitExecutable $args
    if ($code -ne 0) { throw "git $($args -join ' ') failed (exit $code)" }
}

# 앞 실행이 아직 돌고 있으면 건너뛴다 (Actions 의 concurrency 와 같은 역할).
$mutex = New-Object System.Threading.Mutex($false, "Global\metac-bot-minibench")
$acquired = $false
try {
    try {
        $acquired = $mutex.WaitOne(0)
    } catch [System.Threading.AbandonedMutexException] {
        $acquired = $true
        Write-RunLog "previous run abandoned the mutex; lock acquired"
    }
    if (-not $acquired) { Write-RunLog "skip: previous run still active"; exit 0 }
    if (-not $env:METAC_BOT_COMMAND -and -not (Test-Path (Join-Path $repo ".env"))) {
        Write-RunLog "stop: .env missing"
        exit 1
    }

    $fcLog = Join-Path $local "forecast_log.jsonl"
    if ((Test-Path -LiteralPath $fcLog) -and (Get-Item -LiteralPath $fcLog).Length -gt 0) {
        $previousLog = Join-Path $local "unpushed-$stamp-previous.jsonl"
        Move-Item -LiteralPath $fcLog -Destination $previousLog
        Write-RunLog "retained previous forecast rows at $previousLog"
    }

    $gitExecutable = (Get-Command git.exe -CommandType Application | Select-Object -First 1).Source
    try { Invoke-LoggedGit pull --ff-only origin main }
    catch { Write-RunLog "warn: $_; running current code" }

    $env:SHADOW_RESEARCH = "prompt_v2"
    $env:FORECAST_LOG_PATH = $fcLog
    $env:PYTHONIOENCODING = "utf-8"

    if ($env:METAC_BOT_COMMAND) {
        Write-RunLog "start METAC_BOT_COMMAND"
        $botExit = Invoke-LoggedNative powershell.exe @("-NoProfile", "-File", $env:METAC_BOT_COMMAND)
    } else {
        Write-RunLog "start main.py --mode minibench"
        $botExit = Invoke-LoggedNative (Join-Path $repo ".venv\Scripts\python.exe") @("main.py", "--mode", "minibench")
    }
    Write-RunLog "bot exit $botExit"

    # 예측 기록을 forecast-log 브랜치에 붙인다 (Actions 마지막 단계와 같은 일).
    if ((Test-Path -LiteralPath $fcLog) -and (Get-Item -LiteralPath $fcLog).Length -gt 0) {
        # Keep a durable copy before touching Git, even if the process is interrupted.
        $pendingLog = Join-Path $local "unpushed-$stamp.jsonl"
        Move-Item -LiteralPath $fcLog -Destination $pendingLog
        try {
            $wt = Join-Path (Split-Path -Parent $repo) "metac-bot-log"
            Invoke-LoggedGit fetch origin refs/heads/forecast-log:refs/remotes/origin/forecast-log
            if (-not (Test-Path -LiteralPath $wt)) {
                Invoke-LoggedGit worktree add -B forecast-log $wt origin/forecast-log
            }
            Invoke-LoggedGit -C $wt checkout -B forecast-log origin/forecast-log

            # Refuse to append over staged or unstaged rows from a previous failure.
            $archive = "logs/forecasts.jsonl"
            $archivePath = Join-Path $wt $archive
            Invoke-LoggedGit -C $wt diff --quiet HEAD -- $archive
            if (Test-Path -LiteralPath $archivePath) {
                Invoke-LoggedGit -C $wt ls-files --error-unmatch -- $archive
            }
            New-Item -ItemType Directory -Force (Split-Path -Parent $archivePath) | Out-Null
            $rows = Get-Content -LiteralPath $pendingLog -Raw -Encoding utf8
            [IO.File]::AppendAllText($archivePath, $rows, [Text.UTF8Encoding]::new($false))
            Invoke-LoggedGit -C $wt add -- $archive
            Invoke-LoggedGit -C $wt -c 'user.name=github-actions[bot]' -c 'user.email=41898282+github-actions[bot]@users.noreply.github.com' commit -m "Forecast log: local run $stamp" --only -- $archive
            Invoke-LoggedGit -C $wt push origin forecast-log
        } catch {
            Write-RunLog "forecast-log failed: $_. Rows retained at $pendingLog"
            exit 1
        }
        Remove-Item -LiteralPath $pendingLog
    } else { Write-RunLog "no new forecast rows" }

    # 실행 기록은 최근 300개만 남긴다.
    Get-ChildItem $runs -Filter *.log | Sort-Object Name -Descending | Select-Object -Skip 300 | Remove-Item
    exit $botExit
} catch {
    Write-RunLog "run failed: $_"
    exit 1
} finally {
    if ($acquired) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
}
