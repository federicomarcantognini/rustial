# Validates the engine performance benchmark contract without running benches.

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$workspaceRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $workspaceRoot

$errors = New-Object System.Collections.Generic.List[string]

function Add-ContractError {
    param([string]$Message)
    $errors.Add($Message) | Out-Null
}

function Read-TextFile {
    param([string]$Path)

    if (-not (Test-Path $Path)) {
        Add-ContractError "Required file is missing: $Path"
        return ""
    }

    return Get-Content -Raw -Path $Path
}

function Assert-Contains {
    param(
        [string]$Name,
        [string]$Content,
        [string]$Needle
    )

    if (-not $Content.Contains($Needle)) {
        Add-ContractError "$Name must contain: $Needle"
    }
}

$hotPaths = Read-TextFile -Path (Join-Path $workspaceRoot "crates/rustial-engine/benches/hot_paths.rs")
foreach ($required in @(
    "bench_mvt_decode",
    "bench_vector_tessellation",
    "bench_symbol_placement",
    "bench_tile_selection",
    "bench_engine_frame_preparation",
    "mvt_decode",
    "vector_tessellation",
    "symbol_placement",
    "tile_selection",
    "engine_frame_preparation/update_frame_output"
)) {
    Assert-Contains -Name "hot_paths.rs" -Content $hotPaths -Needle $required
}

$terrainMesh = Read-TextFile -Path (Join-Path $workspaceRoot "crates/rustial-engine/benches/terrain_mesh.rs")
foreach ($required in @(
    "terrain_mesh build 64x64",
    "terrain_mesh build 128x128",
    "terrain_manager update cached z0 mesh=64",
    "terrain_manager update cached pitched z5 mesh=64"
)) {
    Assert-Contains -Name "terrain_mesh.rs" -Content $terrainMesh -Needle $required
}

$engineCargo = Read-TextFile -Path (Join-Path $workspaceRoot "crates/rustial-engine/Cargo.toml")
Assert-Contains -Name "crates/rustial-engine/Cargo.toml" -Content $engineCargo -Needle 'name = "hot_paths"'
Assert-Contains -Name "crates/rustial-engine/Cargo.toml" -Content $engineCargo -Needle 'name = "terrain_mesh"'

$ciWorkflow = Read-TextFile -Path (Join-Path $workspaceRoot ".github/workflows/ci.yml")
foreach ($required in @(
    "Validate Performance Contract",
    "scripts/internal/validate-performance-contract.ps1",
    "cargo bench -p rustial-engine --bench '*' --no-run",
    "cargo bench -p rustial-engine --bench '*' -- --test",
    "Measure PR base benchmark baseline",
    'BASE_SHA: ${{ github.event.pull_request.base.sha }}',
    '--bench ''*'' -- --save-baseline ci-base',
    "PR base produced no Criterion measurements",
    "cargo bench -p rustial-engine --bench '*' -- --baseline-lenient ci-base --noise-threshold 0.10"
)) {
    Assert-Contains -Name ".github/workflows/ci.yml" -Content $ciWorkflow -Needle $required
}

$supportContractDoc = Read-TextFile -Path (Join-Path $workspaceRoot "docs/reference/support-contract.md")
Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle "Performance regression budget"
Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle "mvt_decode"
Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle "vector_tessellation"
Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle "symbol_placement"
Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle "tile_selection"

if ($errors.Count -gt 0) {
    Write-Error "Performance contract validation failed:`n - $($errors -join "`n - ")"
    exit 1
}

Write-Host "Performance contract validation passed."