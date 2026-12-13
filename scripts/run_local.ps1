# 봇을 이 PC에서 한 번 돌린다 (GitHub Actions 대신, 2026-11-28). 2026-12-13부터 Fall 2026 + MiniBench(tournament 모드).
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

function Get-GitOutput {
    $ErrorActionPreference = "Continue"
    $encoding = [Console]::OutputEncoding
    try {
        [Console]::OutputEncoding = $utf8
        $global:LASTEXITCODE = 1
        $output = & $gitExecutable @args 2>&1 | ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) {
                $_ | Out-File -LiteralPath $runLog -Append -Encoding utf8 -ErrorAction Stop
            } else { $_ }
        }
        if ($LASTEXITCODE -ne 0) { throw "git $($args -join ' ') failed (exit $LASTEXITCODE)" }
        return $output
    } finally {
        [Console]::OutputEncoding = $encoding
    }
}

# 앞 실행이 아직 돌고 있으면 건너뛴다 (Actions 의 concurrency 와 같은 역할).
$mutex = New-Object System.Threading.Mutex($false, "Global\metac-bot-minibench")
$acquired = $false
try {
    if ($env:METAC_BOT_COMMAND) {
        Write-RunLog "===== TEST HOOK ACTIVE: METAC_BOT_COMMAND=$env:METAC_BOT_COMMAND - NOT A REAL BOT RUN ====="
    }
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

    try {
        if ($env:METAC_BOT_COMMAND) {
            $botExit = Invoke-LoggedNative powershell.exe @("-NoProfile", "-File", $env:METAC_BOT_COMMAND)
        } else {
            Write-RunLog "start main.py --mode tournament"
            $botExit = Invoke-LoggedNative (Join-Path $repo ".venv\Scripts\python.exe") @("main.py", "--mode", "tournament")
        }
    } finally {
        if ((Test-Path -LiteralPath $fcLog) -and (Get-Item -LiteralPath $fcLog).Length -gt 0) {
            Move-Item -LiteralPath $fcLog -Destination (Join-Path $local "unpushed-$stamp.jsonl")
        }
    }
    Write-RunLog "bot exit $botExit"

    # 예측 기록을 forecast-log 브랜치에 붙인다 (Actions 마지막 단계와 같은 일).
    [string[]]$pendingLogs = @(Get-ChildItem -LiteralPath $local -Filter "unpushed-*.jsonl" -File -Force |
        ForEach-Object FullName)
    if ($pendingLogs.Count -gt 0) {
        [Array]::Sort($pendingLogs, [StringComparer]::Ordinal)
        try {
            $utf8 = [Text.UTF8Encoding]::new($false, $true)
            $wt = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $repo) "metac-bot-log"))
            $exists = Test-Path -LiteralPath $wt
            if ($exists) {
                $item = Get-Item -LiteralPath $wt -Force
                if (-not $item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    throw "unsafe forecast-log worktree path: $wt"
                }
                $top = Get-GitOutput -C $wt rev-parse --show-toplevel
                $common = Get-GitOutput rev-parse --path-format=absolute --git-common-dir
                $wtCommon = Get-GitOutput -C $wt rev-parse --path-format=absolute --git-common-dir
                $branch = Get-GitOutput -C $wt symbolic-ref HEAD
                $registered = Get-GitOutput worktree list --porcelain
                if ([IO.Path]::GetFullPath($top) -ne $wt -or
                    [IO.Path]::GetFullPath($wtCommon) -ne [IO.Path]::GetFullPath($common) -or
                    $branch -cne "refs/heads/forecast-log" -or
                    $registered -notcontains ("worktree " + $wt.Replace('\', '/'))) {
                    throw "not this repo's dedicated forecast-log worktree: $wt"
                }
            }

            Invoke-LoggedGit fetch origin +refs/heads/forecast-log:refs/remotes/origin/forecast-log
            if ($exists) {
                Invoke-LoggedGit -C $wt reset --hard
                Invoke-LoggedGit -C $wt clean -fd
                Invoke-LoggedGit -C $wt checkout -B forecast-log origin/forecast-log
            } else {
                Invoke-LoggedGit worktree prune --expire now
                Invoke-LoggedGit worktree add -B forecast-log $wt origin/forecast-log
            }

            $archive = "logs/forecasts.jsonl"
            $archivePath = Join-Path $wt $archive
            $archiveDir = Split-Path -Parent $archivePath
            $entry = Get-GitOutput -C $wt ls-tree origin/forecast-log -- $archive
            foreach ($path in @($archiveDir, $archivePath)) {
                if ((Test-Path -LiteralPath $path) -and
                    ((Get-Item -LiteralPath $path -Force).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
                    throw "unsafe forecast-log archive path: $path"
                }
            }

            $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
            if ($entry) {
                if ($entry -notmatch '^100(644|755) blob ') { throw "not a regular forecast-log archive: $archive" }
                foreach ($row in (Get-GitOutput -C $wt cat-file blob "origin/forecast-log:$archive")) {
                    [void]$seen.Add($row)
                }
            } elseif (Test-Path -LiteralPath $archivePath) {
                throw "forecast-log archive is present only in the worktree: $archivePath"
            }

            $newRows = [Collections.Generic.List[string]]::new()
            $pendingContents = @{}
            # Windows PowerShell 5.1's ConvertFrom-Json accepts some malformed JSON.
            $jsonValue = [Windows.Data.Json.JsonValue,Windows.Data.Json,ContentType=WindowsRuntime]
            $quarantinePath = Join-Path $local "quarantine-$stamp.jsonl"
            $quarantine = $null
            $quarantined = 0
            try {
                foreach ($path in $pendingLogs) {
                    $bytes = $pendingContents[$path] = [IO.File]::ReadAllBytes($path)
                    for ($start = 0; $start -lt $bytes.Length; $start = $end + 1) {
                        $end = [Array]::IndexOf($bytes, [byte]10, $start)
                        if ($end -lt 0) { $end = $bytes.Length }
                        $length = $end - $start
                        try { $row = $utf8.GetString($bytes, $start, $length) }
                        catch [Text.DecoderFallbackException] { $row = $null }

                        if ($start -eq 0 -and $row -and $row[0] -eq [char]0xFEFF) {
                            $row = $row.Substring(1)
                        }
                        $parsed = $null
                        if ($row -and $jsonValue::TryParse($row, [ref]$parsed)) {
                            if ($row.EndsWith("`r")) { $row = $row.Substring(0, $row.Length - 1) }
                            if ($seen.Add($row)) { $newRows.Add($row) }
                        } else {
                            if ($null -eq $quarantine) {
                                $quarantine = [IO.File]::Open($quarantinePath, [IO.FileMode]::CreateNew)
                            }
                            $quarantine.Write($bytes, $start, $length)
                            $quarantine.WriteByte(10)
                            $quarantined++
                        }
                    }
                }
                if ($quarantine) { $quarantine.Flush($true) }
            } finally {
                if ($quarantine) { $quarantine.Dispose() }
            }
            if ($quarantined -gt 0) {
                Write-RunLog "quarantined $quarantined invalid pending JSONL line(s) at $quarantinePath"
            }

            if ($newRows.Count -gt 0) {
                New-Item -ItemType Directory -Force $archiveDir | Out-Null
                $prefix = ""
                if ($entry) {
                    $existing = [IO.File]::OpenRead($archivePath)
                    try {
                        if ($existing.Length -gt 0) {
                            [void]$existing.Seek(-1, [IO.SeekOrigin]::End)
                            if ($existing.ReadByte() -ne 10) { $prefix = "`n" }
                        }
                    } finally { $existing.Dispose() }
                }
                [IO.File]::AppendAllText($archivePath, $prefix + ($newRows -join "`n") + "`n", $utf8)
                Invoke-LoggedGit -C $wt add -- $archive
                Invoke-LoggedGit -C $wt -c 'user.name=github-actions[bot]' -c 'user.email=41898282+github-actions[bot]@users.noreply.github.com' commit -m "Forecast log: local run $stamp" --only -- $archive
                Invoke-LoggedGit -C $wt push origin forecast-log
            } else { Write-RunLog "no new forecast rows after deduplication" }

            # Restore earlier deletions if cleanup fails after the rows are confirmed.
            $removed = [Collections.Generic.List[string]]::new()
            try {
                foreach ($path in $pendingLogs) {
                    Remove-Item -LiteralPath $path -Force
                    $removed.Add($path)
                }
            } catch {
                foreach ($path in $removed) { [IO.File]::WriteAllBytes($path, $pendingContents[$path]) }
                throw
            }
        } catch {
            Write-RunLog "forecast-log failed: $_. Pending directory: $local"
            exit 1
        }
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
