# ─────────────────────────────────────────────────────────────────────
# release.ps1 — Publish rustial workspace crates to crates.io
# ─────────────────────────────────────────────────────────────────────
#
# Prerequisites:
#   - Rust 1.97.1+ installed
#   - wasm32-unknown-unknown target: rustup target add wasm32-unknown-unknown
#   - MSRV toolchain: rustup toolchain install 1.97.1
#   - cargo-audit installed: cargo install cargo-audit --locked
#   - crates.io API token configured: cargo login
#   - Owner access on crates.io for all published crates
#
# Usage:
#   # 1. Fast release/style-contract drift check only (no build/test/publish):
#   pwsh ./scripts/release.ps1 -ContractOnly
#   pwsh ./scripts/release.ps1 -ContractOnly -Version 0.0.1
#
#   # 2. Full validation (release/style contracts, build, test, clippy, fmt, doc, MSRV,
#   #    audit, cross-parity compile, WASM compile — no upload):
#   pwsh ./scripts/release.ps1 -Stage Validate
#
#   # 3. Dry run (validate, then package each crate without uploading):
#   pwsh ./scripts/release.ps1 -Stage DryRun -Version 0.0.1
#
#   # 4. Publish (validate, then upload to crates.io in dependency order):
#   pwsh ./scripts/release.ps1 -Stage Publish -Version v0.0.1
#
#   # Publish skipping validation (if already verified):
#   pwsh ./scripts/release.ps1 -Stage Publish -Version v0.0.1 -SkipValidation
#
#   # -Stage is required unless -ContractOnly is specified.
#
# Publish order (handled automatically):
#   rustial-engine → rustial-renderer-wgpu → rustial-renderer-bevy
#     → rustial-renderer-scena → rustial
#
# After each publish the script polls the crates.io API to confirm the
# version is available before proceeding to the next dependent crate.
# ─────────────────────────────────────────────────────────────────────

param(
    [Parameter(Mandatory = $false)]
    [ValidateSet("Validate", "DryRun", "Publish")]
    [string]$Stage,

    [string]$Version,

    [switch]$ContractOnly,

    [switch]$SkipValidation,

    [int]$PropagationTimeoutSeconds = 900,

    [int]$PropagationPollSeconds = 15
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$workspaceRoot = Split-Path -Parent $PSScriptRoot
Set-Location $workspaceRoot

$releaseCrates = @(
    @{ Name = "rustial-engine"; Dependencies = @() },
    @{ Name = "rustial-renderer-wgpu"; Dependencies = @("rustial-engine") },
    @{ Name = "rustial-renderer-bevy"; Dependencies = @("rustial-engine") },
    @{ Name = "rustial-renderer-scena"; Dependencies = @("rustial-engine") },
    @{ Name = "rustial"; Dependencies = @("rustial-engine", "rustial-renderer-wgpu", "rustial-renderer-bevy", "rustial-renderer-scena") }
)

function Invoke-ReleaseCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Command
    )

    Write-Host ("> " + ($Command -join " "))
    # Temporarily lower ErrorActionPreference so that cargo's stderr
    # progress output does not trigger a terminating error in PS 5.1.
    $savedEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $executable = $Command[0]
        $arguments = @()
        if ($Command.Length -gt 1) {
            $arguments = @($Command[1..($Command.Length - 1)])
        }
        & $executable @arguments
    }
    finally {
        $ErrorActionPreference = $savedEAP
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $($Command -join ' ')"
    }
}

function Get-WorkspaceVersion {
    $metadataJson = cargo metadata --format-version 1 --no-deps 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to read cargo metadata."
    }

    $metadata = $metadataJson | ConvertFrom-Json
    $rootManifest = Join-Path $workspaceRoot "Cargo.toml"
    $rootPackage = $metadata.packages | Where-Object { $_.manifest_path -eq $rootManifest }
    if (-not $rootPackage) {
        return ($metadata.packages | Select-Object -First 1).version
    }

    return $rootPackage.version
}

function Normalize-Version {
    param([string]$Value)

    if ([string]::IsNullOrWhiteSpace($Value)) {
        return Get-WorkspaceVersion
    }

    return $Value.TrimStart('v')
}

function Test-CrateVersionPublished {
    param(
        [Parameter(Mandatory = $true)]
        [string]$CrateName,

        [Parameter(Mandatory = $true)]
        [string]$CrateVersion
    )

    $url = "https://crates.io/api/v1/crates/$CrateName/$CrateVersion"
    try {
        $null = Invoke-RestMethod -Uri $url -Method Get -TimeoutSec 30
        return $true
    }
    catch {
        return $false
    }
}

function Wait-ForPublishedVersion {
    param(
        [Parameter(Mandatory = $true)]
        [string]$CrateName,

        [Parameter(Mandatory = $true)]
        [string]$CrateVersion
    )

    $deadline = (Get-Date).AddSeconds($PropagationTimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if (Test-CrateVersionPublished -CrateName $CrateName -CrateVersion $CrateVersion) {
            Write-Host "$CrateName $CrateVersion is available on crates.io."
            return
        }

        Write-Host "Waiting for $CrateName $CrateVersion to appear on crates.io..."
        Start-Sleep -Seconds $PropagationPollSeconds
    }

    throw "Timed out waiting for $CrateName $CrateVersion to appear on crates.io."
}

function Assert-DependenciesPublished {
    param(
        [Parameter(Mandatory = $true)]
        [hashtable]$Crate,

        [Parameter(Mandatory = $true)]
        [string]$CrateVersion
    )

    foreach ($dependency in $Crate.Dependencies) {
        if (-not (Test-CrateVersionPublished -CrateName $dependency -CrateVersion $CrateVersion)) {
            throw "Cannot process $($Crate.Name) yet because dependency $dependency $CrateVersion is not available on crates.io."
        }
    }
}

function Invoke-ReleaseContractValidation {
    param(
        [Parameter(Mandatory = $true)]
        [string]$CrateVersion
    )

    Invoke-ReleaseCommand -Command @("./scripts/internal/validate-release-contract.ps1", $CrateVersion)
}

function Invoke-StyleCompatibilityContractValidation {
    Invoke-ReleaseCommand -Command @("./scripts/internal/validate-style-compatibility-contract.ps1")
}

function Get-ReleaseToolLine {
    param([string[]]$Command)

    try {
        $output = & $Command[0] $Command[1..($Command.Length - 1)] 2>$null | Select-Object -First 1
        if ([string]::IsNullOrWhiteSpace($output)) {
            return "unavailable"
        }
        return $output
    }
    catch {
        return "unavailable"
    }
}

function Write-ValidationEvidence {
    param(
        [Parameter(Mandatory = $true)]
        [string]$CrateVersion,

        [Parameter(Mandatory = $true)]
        [object[]]$Commands,

        [Parameter(Mandatory = $true)]
        [string]$Status,

        [string]$FailureMessage
    )

    $evidenceDir = Join-Path $workspaceRoot "target/release-evidence"
    New-Item -ItemType Directory -Force -Path $evidenceDir | Out-Null

    $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $path = Join-Path $evidenceDir "validation-$CrateVersion-$timestamp.md"
    $commandLines = $Commands | ForEach-Object { "- ``$($_ -join ' ')``" }
    $failureSection = if ([string]::IsNullOrWhiteSpace($FailureMessage)) { "" } else { "`n## Failure`n`n$FailureMessage`n" }

    $content = @"
# Rustial Release Validation Evidence

- Version: $CrateVersion
- Status: $Status
- Timestamp UTC: $((Get-Date).ToUniversalTime().ToString("o"))
- OS: $([System.Runtime.InteropServices.RuntimeInformation]::OSDescription)
- Architecture: $([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture)
- PowerShell: $($PSVersionTable.PSVersion)
- Cargo: $(Get-ReleaseToolLine -Command @("cargo", "--version"))
- Rustc stable: $(Get-ReleaseToolLine -Command @("rustc", "--version"))
- Rustc MSRV: $(Get-ReleaseToolLine -Command @("rustup", "run", "1.97.1", "rustc", "--version"))

## Commands

$($commandLines -join "`n")
$failureSection
"@

    Set-Content -Path $path -Value $content -Encoding UTF8
    Write-Host "Release validation evidence written to $path"
}

function Invoke-Validation {
    # Without this, GPU tests pass by skipping when no adapter is available.
    # Hosted runners have none; CI runs them in its own software-GPU jobs.
    if (-not $env:RUSTIAL_REQUIRE_GPU -and -not $env:GITHUB_ACTIONS) {
        $env:RUSTIAL_REQUIRE_GPU = "1"
    }

    $commands = @(
        @("./scripts/internal/validate-release-contract.ps1", $normalizedVersion),
        @("./scripts/internal/validate-style-compatibility-contract.ps1"),
        # `scena` forces glam `scalar-math`, which is incompatible with Bevy's
        # reflect types whenever both share a glam release (today scena uses
        # glam 0.32, Bevy glam 0.33). The gate covers every feature across three
        # renderer-disjoint invocations: renderer-independent core, the
        # Bevy + wgpu column, and the scena + wgpu column.
        @("cargo", "build", "-p", "rustial-engine", "-p", "rustial-renderer-wgpu", "--all-features", "-j", "1"),
        @("cargo", "test", "-p", "rustial-engine", "-p", "rustial-renderer-wgpu", "--all-features", "-j", "1", "--", "--test-threads=1"),
        @("cargo", "clippy", "-j", "2", "-p", "rustial-engine", "-p", "rustial-renderer-wgpu", "--all-features", "--all-targets", "--", "-D", "warnings"),
        @("cargo", "test", "-p", "rustial-renderer-bevy", "--lib", "--test", "host_api", "--test", "plugin_startup", "--test", "shader_sources", "--test", "parity_test", "-j", "1", "--", "--test-threads=1"),
        @("cargo", "test", "-p", "rustial", "--no-default-features", "--features", "bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj", "-j", "1", "--", "--test-threads=1"),
        @("cargo", "clippy", "-j", "2", "-p", "rustial", "--no-default-features", "--features", "bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj", "--all-targets", "--", "-D", "warnings"),
        @("cargo", "test", "-p", "rustial-examples", "--no-default-features", "--features", "bevy-examples,wgpu-examples", "-j", "1", "--", "--test-threads=1"),
        @("cargo", "clippy", "-j", "2", "-p", "rustial-examples", "--no-default-features", "--features", "bevy-examples,wgpu-examples", "--all-targets", "--", "-D", "warnings"),
        @("cargo", "test", "-p", "rustial", "--no-default-features", "--features", "scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj", "-j", "1", "--", "--test-threads=1"),
        @("cargo", "clippy", "-j", "2", "-p", "rustial", "--no-default-features", "--features", "scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj", "--all-targets", "--", "-D", "warnings"),
        @("cargo", "test", "-p", "rustial-examples", "--no-default-features", "--features", "scena-examples,wgpu-examples", "-j", "1", "--", "--test-threads=1"),
        @("cargo", "clippy", "-j", "2", "-p", "rustial-examples", "--no-default-features", "--features", "scena-examples,wgpu-examples", "--all-targets", "--", "-D", "warnings"),
        @("cargo", "fmt", "--all", "--", "--check"),
        @("cargo", "doc", "-p", "rustial-engine", "-p", "rustial-renderer-wgpu", "--no-deps", "--all-features"),
        @("cargo", "doc", "-p", "rustial", "--no-default-features", "--features", "bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj", "--no-deps"),
        @("cargo", "doc", "-p", "rustial", "--no-default-features", "--features", "scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj", "--no-deps"),
        @("cargo", "+1.97.1", "check", "-p", "rustial-engine", "-p", "rustial-renderer-wgpu", "--all-features"),
        @("cargo", "+1.97.1", "check", "-p", "rustial", "--no-default-features", "--features", "bevy-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj"),
        @("cargo", "+1.97.1", "check", "-p", "rustial", "--no-default-features", "--features", "scena-renderer,wgpu-renderer,geojson,geopackage,shapefile,style-json,disk-cache,terrain-rgb,gltf,obj"),
        @("cargo", "audit"),
        @("cargo", "test", "--package", "rustial", "--features", "cross-parity", "--no-run"),
        @("cargo", "build", "--target", "wasm32-unknown-unknown", "-p", "rustial", "--features", "wgpu-renderer", "--no-default-features"),
        @("cargo", "build", "--target", "wasm32-unknown-unknown", "-p", "rustial", "--no-default-features", "--features", "bevy-renderer,terrain-rgb,geojson"),
        @("cargo", "build", "--target", "wasm32-unknown-unknown", "-p", "rustial-renderer-bevy", "--no-default-features", "--features", "http-tiles,bevy/webgpu")
    )

    $status = "PASS"
    $failure = ""
    try {
        foreach ($command in $commands) {
            Invoke-ReleaseCommand -Command $command
        }
    }
    catch {
        $status = "FAIL"
        $failure = $_.Exception.Message
        throw
    }
    finally {
        Write-ValidationEvidence -CrateVersion $normalizedVersion -Commands $commands -Status $status -FailureMessage $failure
    }
}

$normalizedVersion = Normalize-Version -Value $Version

if ($ContractOnly) {
    Invoke-ReleaseContractValidation -CrateVersion $normalizedVersion
    Invoke-StyleCompatibilityContractValidation
    return
}

if ([string]::IsNullOrWhiteSpace($Stage)) {
    throw "Stage is required unless -ContractOnly is specified. Use -Stage Validate, -Stage DryRun, or -Stage Publish."
}

if ($Stage -eq "Validate") {
    Invoke-Validation
    return
}

if (-not $SkipValidation) {
    Invoke-Validation
}

foreach ($crate in $releaseCrates) {
    if ($Stage -eq "Publish" -and $crate.Dependencies.Count -gt 0) {
        Assert-DependenciesPublished -Crate $crate -CrateVersion $normalizedVersion
    }

    if ($Stage -eq "DryRun") {
        if ($crate.Dependencies.Count -eq 0) {
            # Leaf crates: full dry-run (package + verify against crates.io)
            Invoke-ReleaseCommand -Command @("cargo", "publish", "--dry-run", "-p", $crate.Name)
        } else {
            # Dependent crates: verify package contents only.
            # Full `cargo publish --dry-run` would fail because the new version
            # of the dependency hasn't been published to crates.io yet.
            # Code correctness was already verified during the Validate stage.
            Write-Host "  Verifying package contents for $($crate.Name) (dependency on unpublished crate, skipping full dry-run)..."
            Invoke-ReleaseCommand -Command @("cargo", "package", "--list", "-p", $crate.Name)
        }
        continue
    }

    Invoke-ReleaseCommand -Command @("cargo", "publish", "-p", $crate.Name)
    Wait-ForPublishedVersion -CrateName $crate.Name -CrateVersion $normalizedVersion
}