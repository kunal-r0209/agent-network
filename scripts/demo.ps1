# Runs the full Phase 8 demo story against Docker Compose (--profile demo) on Windows PowerShell.
# Spec section 14.1 | Phase 8 (PowerShell equivalent of scripts/demo.sh)
# Never prints API keys, webhook secrets, .seed_keys.json, or .env.
[CmdletBinding()]
param(
    [switch]$ResetDb,
    [string]$EmbeddingProvider = $(if ($env:EMBEDDING_PROVIDER) { $env:EMBEDDING_PROVIDER } else { "mock" }),
    [string]$LlmProvider = $(if ($env:LLM_PROVIDER) { $env:LLM_PROVIDER } else { "mock" }),
    [string]$JudgeMode = "",
    [string]$ApiUrl = $(if ($env:API_BASE_URL) { $env:API_BASE_URL } else { "http://127.0.0.1:8000" }),
    [string]$AgentsUrl = $(if ($env:AGENTS_RUNTIME_URL) { $env:AGENTS_RUNTIME_URL } else { "http://127.0.0.1:8001" })
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
    if (-not (Test-Path ".env")) {
        Write-Error "Error: .env not found. Copy .env.example to .env and set SECRET_ENCRYPTION_KEY and ADMIN_API_KEY."
        exit 1
    }

    # Resolve docker binary if Docker Desktop is not already on PATH
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        $candidateDirs = @(
            (Join-Path $env:LOCALAPPDATA "Programs\DockerDesktop\resources\bin"),
            (Join-Path $env:LOCALAPPDATA "Programs\Docker\Docker\resources\bin"),
            (Join-Path $env:ProgramFiles "Docker\Docker\resources\bin")
        )
        foreach ($dir in $candidateDirs) {
            if ($dir -and (Test-Path (Join-Path $dir "docker.exe"))) {
                $env:Path = "$dir;$env:Path"
                break
            }
        }
    }
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Write-Error "Error: docker CLI not found on PATH or in standard Docker Desktop locations."
        exit 1
    }

    # Resolve Python executable (prefer local .venv)
    $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $PythonExe = if (Test-Path $VenvPython) { $VenvPython } else { "python" }

    # Load .env into the current process environment without printing any values
    foreach ($rawLine in Get-Content ".env") {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith("#")) { continue }
        $idx = $line.IndexOf("=")
        if ($idx -lt 1) { continue }
        $name = $line.Substring(0, $idx).Trim()
        $val = $line.Substring($idx + 1).Trim()
        if (
            ($val.StartsWith('"') -and $val.EndsWith('"') -and $val.Length -ge 2) -or
            ($val.StartsWith("'") -and $val.EndsWith("'") -and $val.Length -ge 2)
        ) {
            $val = $val.Substring(1, $val.Length - 2)
        }
        [Environment]::SetEnvironmentVariable($name, $val, "Process")
    }

    if (-not $JudgeMode) {
        $JudgeMode = $LlmProvider
    }

    $env:EMBEDDING_PROVIDER = $EmbeddingProvider
    $env:LLM_PROVIDER = $LlmProvider
    $env:JUDGE_MODE = $JudgeMode
    if (-not $env:MODERATION_MODE) { $env:MODERATION_MODE = $LlmProvider }
    $env:ALLOW_PRIVATE_WEBHOOKS = "true"
    $env:API_BASE_URL = $ApiUrl
    $env:AGENTS_RUNTIME_URL = $AgentsUrl

    function Invoke-Checked {
        param(
            [Parameter(Mandatory = $true)][string]$Exe,
            [Parameter(Mandatory = $true)][string[]]$Args
        )
        & $Exe @Args
        if ($LASTEXITCODE -ne 0) {
            throw "Command failed with exit code ${LASTEXITCODE}: $Exe $($Args -join ' ')"
        }
    }

    if ($ResetDb) {
        Write-Host "Resetting dev containers, volumes, database, and Redis state..."
        Invoke-Checked "docker" @("compose", "--profile", "demo", "down", "-v", "--remove-orphans")
    }

    Invoke-Checked "docker" @("compose", "up", "-d", "--build", "postgres", "redis", "api", "router", "delivery", "sweeper")

    if ($ResetDb) {
        Invoke-Checked "docker" @("compose", "exec", "-T", "api", "alembic", "downgrade", "base")
        Invoke-Checked "docker" @("compose", "exec", "-T", "redis", "redis-cli", "FLUSHDB")
    }

    Invoke-Checked "docker" @("compose", "exec", "-T", "api", "alembic", "upgrade", "head")
    Invoke-Checked $PythonExe @("-m", "scripts.seed", "--embedding-provider", $EmbeddingProvider)
    Invoke-Checked "docker" @("compose", "--profile", "demo", "up", "-d", "--build", "--force-recreate", "agents")

    Write-Host "Waiting for API and agents simulator health..."
    $healthy = $false
    for ($i = 0; $i -lt 30; $i++) {
        $apiOk = $false
        $agentsOk = $false
        try {
            $r1 = Invoke-WebRequest -UseBasicParsing -Uri "$ApiUrl/readyz" -TimeoutSec 2
            $apiOk = ($r1.StatusCode -eq 200)
        } catch {
            $apiOk = $false
        }
        try {
            $r2 = Invoke-WebRequest -UseBasicParsing -Uri "$AgentsUrl/healthz" -TimeoutSec 2
            $agentsOk = ($r2.StatusCode -eq 200)
        } catch {
            $agentsOk = $false
        }
        if ($apiOk -and $agentsOk) {
            $healthy = $true
            break
        }
        Start-Sleep -Seconds 1
    }
    if (-not $healthy) {
        throw "Timed out waiting for $ApiUrl/readyz and $AgentsUrl/healthz"
    }

    Write-Host ""
    Write-Host "=== Running Diwali Demo (G1: Swiggy -> PhonePe & HDFC Bank) ==="
    # Note: publish_demo.py waits by default (only --no-wait exists, not --wait)
    Invoke-Checked $PythonExe @(
        "-m", "agents_sim.publish_demo",
        "--only", "G1",
        "--api-url", $ApiUrl,
        "--agents-url", $AgentsUrl,
        "--timeout", "20"
    )
}
finally {
    Pop-Location
}
