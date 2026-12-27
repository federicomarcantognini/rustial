# Validates the MapLibre/Mapbox style-compatibility contract surfaces.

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

$styleJsonDir = Join-Path $workspaceRoot "crates/rustial-engine/src/style/style_json"
$styleJson = ""
if (Test-Path $styleJsonDir) {
    $styleJson = (Get-ChildItem -Path $styleJsonDir -Filter "*.rs" -Recurse |
        Sort-Object FullName |
        ForEach-Object { Get-Content -Raw -Path $_.FullName }) -join "`n"
} else {
    Add-ContractError "Required directory is missing: $styleJsonDir"
}
foreach ($required in @(
    "StyleCompatibilityStatus",
    "StyleCompatibilityEntry",
    "StyleCompatibilityReport",
    "style_spec_compatibility_matrix",
    "style_spec_compatibility_matrix_markdown",
    "audit_style_json_compatibility",
    "style_compatibility_matrix_doc_is_current",
    "audits_real_mapbox_style_fixture_without_rejections",
    "audits_maplibre_mapbox_degradation_contract",
    "ignored-with-warning",
    "planned",
    "rejected"
)) {
    Assert-Contains -Name "crates/rustial-engine/src/style/style_json/" -Content $styleJson -Needle $required
}

$lib = Read-TextFile -Path (Join-Path $workspaceRoot "crates/rustial-engine/src/lib.rs")
foreach ($required in @(
    "audit_style_json_compatibility",
    "style_spec_compatibility_matrix",
    "StyleCompatibilityReport",
    "StyleCompatibilityStatus"
)) {
    Assert-Contains -Name "crates/rustial-engine/src/lib.rs" -Content $lib -Needle $required
}

$docs = Read-TextFile -Path (Join-Path $workspaceRoot "docs/reference/style-spec-compatibility.md")
foreach ($required in @(
    'Generated from `rustial_engine::style_json::style_spec_compatibility_matrix()`.',
    "| Area | Item | Status | Notes |",
    "ignored-with-warning",
    "unsupported expression operators in parsed properties",
    "The CI style-compatibility contract checks this document"
)) {
    Assert-Contains -Name "docs/reference/style-spec-compatibility.md" -Content $docs -Needle $required
}

$ciWorkflow = Read-TextFile -Path (Join-Path $workspaceRoot ".github/workflows/ci.yml")
foreach ($required in @(
    "Validate Style Compatibility Contract",
    "scripts/internal/validate-style-compatibility-contract.ps1",
    "cargo test -p rustial-engine -p rustial-renderer-wgpu --all-features"
)) {
    Assert-Contains -Name ".github/workflows/ci.yml" -Content $ciWorkflow -Needle $required
}

$releaseScript = Read-TextFile -Path (Join-Path $workspaceRoot "scripts/release.ps1")
foreach ($required in @(
    "Invoke-StyleCompatibilityContractValidation",
    "scripts/internal/validate-style-compatibility-contract.ps1"
)) {
    Assert-Contains -Name "scripts/release.ps1" -Content $releaseScript -Needle $required
}

$supportContractDoc = Read-TextFile -Path (Join-Path $workspaceRoot "docs/reference/support-contract.md")
foreach ($required in @(
    "Style-spec compatibility contract",
    "style-spec-compatibility.md",
    "validate-style-compatibility-contract.ps1"
)) {
    Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle $required
}

if ($errors.Count -gt 0) {
    Write-Error "Style compatibility contract validation failed:`n - $($errors -join "`n - ")"
    exit 1
}

Write-Host "Style compatibility contract validation passed."
