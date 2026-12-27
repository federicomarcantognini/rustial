# Validates release-contract invariants that are easy to drift by accident.

param(
    [string]$Version
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$workspaceRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $workspaceRoot

$releaseCrates = @(
    "rustial-engine",
    "rustial-renderer-wgpu",
    "rustial-renderer-bevy",
    "rustial-renderer-scena",
    "rustial"
)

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

function Get-NormalizedVersion {
    param([string]$Value)

    if ([string]::IsNullOrWhiteSpace($Value)) {
        return $null
    }

    return $Value.Trim().TrimStart('v')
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

function Assert-Matches {
    param(
        [string]$Name,
        [string]$Content,
        [string]$Pattern,
        [string]$Description
    )

    if ($Content -notmatch $Pattern) {
        Add-ContractError "$Name must match $Description"
    }
}

$metadataJson = cargo metadata --format-version 1 --no-deps 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "Unable to read cargo metadata."
}

$metadata = $metadataJson | ConvertFrom-Json
$releasePackages = @($metadata.packages | Where-Object { $releaseCrates -contains $_.name })
if ($releasePackages.Count -ne $releaseCrates.Count) {
    $found = @($releasePackages | ForEach-Object { $_.name }) -join ", "
    Add-ContractError "Cargo metadata must contain all release crates. Found: $found"
}

$workspaceVersion = $null
if ($releasePackages.Count -gt 0) {
    $workspaceVersion = ($releasePackages | Select-Object -First 1).version
}

foreach ($crateName in $releaseCrates) {
    $package = $releasePackages | Where-Object { $_.name -eq $crateName } | Select-Object -First 1
    if (-not $package) {
        continue
    }

    if ($package.version -ne $workspaceVersion) {
        Add-ContractError "$crateName version $($package.version) must match release version $workspaceVersion"
    }
}

$normalizedRequestedVersion = Get-NormalizedVersion -Value $Version
if ($normalizedRequestedVersion -and $workspaceVersion -and $normalizedRequestedVersion -ne $workspaceVersion) {
    Add-ContractError "Requested version $normalizedRequestedVersion must match Cargo workspace release version $workspaceVersion"
}

if (-not $workspaceVersion) {
    Add-ContractError "Unable to determine workspace release version from Cargo metadata."
}

$rootCargo = Read-TextFile -Path (Join-Path $workspaceRoot "Cargo.toml")
foreach ($crateName in $releaseCrates) {
    $escapedName = [regex]::Escape($crateName)
    $versionPattern = "(?m)^$escapedName\s*=\s*\{[^\r\n}]*version\s*=\s*\`"$([regex]::Escape($workspaceVersion))\`""
    Assert-Matches -Name "Cargo.toml" -Content $rootCargo -Pattern $versionPattern -Description "workspace dependency $crateName pinned to $workspaceVersion"
}

$changelog = Read-TextFile -Path (Join-Path $workspaceRoot "CHANGELOG.md")
$releaseHeading = "(?m)^## \[$([regex]::Escape($workspaceVersion))\] - \d{4}-\d{2}-\d{2}\s*$"
Assert-Matches -Name "CHANGELOG.md" -Content $changelog -Pattern $releaseHeading -Description "a dated release heading for $workspaceVersion"

$releasing = Read-TextFile -Path (Join-Path $workspaceRoot "RELEASING.md")
Assert-Contains -Name "RELEASING.md" -Content $releasing -Needle "scripts/release.ps1 -ContractOnly"
Assert-Contains -Name "RELEASING.md" -Content $releasing -Needle "cargo audit"
Assert-Contains -Name "RELEASING.md" -Content $releasing -Needle "cargo +1.97.1 check -p rustial-engine -p rustial-renderer-wgpu --all-features"
Assert-Contains -Name "RELEASING.md" -Content $releasing -Needle "target/release-evidence/"

$releaseScript = Read-TextFile -Path (Join-Path $workspaceRoot "scripts/release.ps1")
Assert-Contains -Name "scripts/release.ps1" -Content $releaseScript -Needle "ContractOnly"
Assert-Contains -Name "scripts/release.ps1" -Content $releaseScript -Needle "Invoke-ReleaseContractValidation"
Assert-Contains -Name "scripts/release.ps1" -Content $releaseScript -Needle "Invoke-StyleCompatibilityContractValidation"
Assert-Contains -Name "scripts/release.ps1" -Content $releaseScript -Needle "scripts/internal/validate-release-contract.ps1"
Assert-Contains -Name "scripts/release.ps1" -Content $releaseScript -Needle "scripts/internal/validate-style-compatibility-contract.ps1"
Assert-Contains -Name "scripts/release.ps1" -Content $releaseScript -Needle "audit"
Assert-Contains -Name "scripts/release.ps1" -Content $releaseScript -Needle "+1.97.1"
Assert-Contains -Name "scripts/release.ps1" -Content $releaseScript -Needle "release-evidence"

$ciWorkflow = Read-TextFile -Path (Join-Path $workspaceRoot ".github/workflows/ci.yml")
Assert-Contains -Name ".github/workflows/ci.yml" -Content $ciWorkflow -Needle "Validate Release Contract"
Assert-Contains -Name ".github/workflows/ci.yml" -Content $ciWorkflow -Needle "Validate Style Compatibility Contract"
Assert-Contains -Name ".github/workflows/ci.yml" -Content $ciWorkflow -Needle "scripts/release.ps1 -ContractOnly"
Assert-Contains -Name ".github/workflows/ci.yml" -Content $ciWorkflow -Needle "scripts/internal/validate-style-compatibility-contract.ps1"
Assert-Contains -Name ".github/workflows/ci.yml" -Content $ciWorkflow -Needle "cargo audit"
Assert-Contains -Name ".github/workflows/ci.yml" -Content $ciWorkflow -Needle "MSRV (1.97.1)"
Assert-Contains -Name ".github/workflows/ci.yml" -Content $ciWorkflow -Needle "wasm32-unknown-unknown"

$releaseWorkflow = Read-TextFile -Path (Join-Path $workspaceRoot ".github/workflows/release.yml")
Assert-Contains -Name ".github/workflows/release.yml" -Content $releaseWorkflow -Needle "cargo install cargo-audit --locked"
Assert-Contains -Name ".github/workflows/release.yml" -Content $releaseWorkflow -Needle "rustup toolchain install 1.97.1"

$supportContractDoc = Read-TextFile -Path (Join-Path $workspaceRoot "docs/reference/support-contract.md")
Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle "Release contract enforcement"
Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle "Style-spec compatibility contract"
Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle "scripts/release.ps1 -ContractOnly"
Assert-Contains -Name "docs/reference/support-contract.md" -Content $supportContractDoc -Needle "target/release-evidence/"

# The status page and roadmap state the release they describe; keep both on
# the workspace version so they cannot silently describe an older release.
if ($workspaceVersion) {
    $docVersionPattern = "Rustial $([regex]::Escape($workspaceVersion))(?!\.?\d)"
    $staleVersionPattern = "Rustial (?!$([regex]::Escape($workspaceVersion))(?!\.?\d))\d+\.\d+\.\d+"
    foreach ($statusDoc in @("docs/status.md", "docs/roadmap.md")) {
        $content = Read-TextFile -Path (Join-Path $workspaceRoot $statusDoc)
        Assert-Matches -Name $statusDoc -Content $content -Pattern $docVersionPattern -Description "'Rustial $workspaceVersion'"
        if ($content -match $staleVersionPattern) {
            Add-ContractError "$statusDoc mentions '$($Matches[0])'; it must describe Rustial $workspaceVersion only"
        }
    }
}

$styleCompatibility = Read-TextFile -Path (Join-Path $workspaceRoot "docs/reference/style-spec-compatibility.md")
Assert-Contains -Name "docs/reference/style-spec-compatibility.md" -Content $styleCompatibility -Needle "Style Spec Compatibility Matrix"
Assert-Contains -Name "docs/reference/style-spec-compatibility.md" -Content $styleCompatibility -Needle "ignored-with-warning"
Assert-Contains -Name "docs/reference/style-spec-compatibility.md" -Content $styleCompatibility -Needle "unsupported expression operators in parsed properties"

# README quick starts are compiled as doctests of the facade crate.
$facadeLib = Read-TextFile -Path (Join-Path $workspaceRoot "crates/rustial/src/lib.rs")
Assert-Contains -Name "crates/rustial/src/lib.rs" -Content $facadeLib -Needle 'include_str!("../../../README.md")'
Assert-Contains -Name "crates/rustial/src/lib.rs" -Content $facadeLib -Needle 'include_str!("../README.md")'

$contractsMod = Read-TextFile -Path (Join-Path $workspaceRoot "crates/rustial-engine/src/contracts/mod.rs")
Assert-Contains -Name "crates/rustial-engine/src/contracts/mod.rs" -Content $contractsMod -Needle "mod support_contract;"

$supportContract = Read-TextFile -Path (Join-Path $workspaceRoot "crates/rustial-engine/src/contracts/support_contract.rs")
Assert-Contains -Name "contracts/support_contract.rs" -Content $supportContract -Needle "Support-contract validation tests"

$mapBuilder = Read-TextFile -Path (Join-Path $workspaceRoot "crates/rustial/src/builder.rs")
Assert-Contains -Name "MapBuilder panic policy" -Content $mapBuilder -Needle "# Panics"
Assert-Contains -Name "MapBuilder panic policy" -Content $mapBuilder -Needle "try_build"
Assert-Contains -Name "MapBuilder panic policy" -Content $mapBuilder -Needle "build_panics_on_invalid_configuration"

if ($errors.Count -gt 0) {
    Write-Error "Release contract validation failed:`n - $($errors -join "`n - ")"
    exit 1
}

Write-Host "Release contract validation passed for version $workspaceVersion."