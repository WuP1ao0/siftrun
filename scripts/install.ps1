<#
.SYNOPSIS
Installs siftrun-mcp on Windows and registers supported MCP clients.

.DESCRIPTION
Downloads the release binary, verifies its SHA-256 digest, installs it to
%LOCALAPPDATA%\siftrun\siftrun-mcp.exe, and runs siftrun-mcp install.

.PARAMETER Version
Release tag to install. Defaults to the latest GitHub release.

.PARAMETER DryRun
Preview client changes without copying files or editing configuration.

.PARAMETER NoRules
Skip writing siftrun usage rules into client rule files.

.PARAMETER Only
Comma-separated client IDs to configure.

.PARAMETER AuditorDir
Enable the ManuSift auditor with this directory.

.PARAMETER InstallDir
Binary install directory. Defaults to %LOCALAPPDATA%\siftrun.
#>
param(
    [string]$Version = '',
    [switch]$DryRun,
    [switch]$NoRules,
    [string]$Only = '',
    [string]$AuditorDir = '',
    [string]$InstallDir = ''
)

$ErrorActionPreference = 'Stop'

$repo = 'WuP1ao0/siftrun'
$assetName = 'siftrun-mcp-windows-x86_64.exe'
$headers = @{ 'User-Agent' = 'siftrun-installer'; 'Accept' = 'application/vnd.github+json' }

function Assert-SiftrunVersion {
    param([string]$Value)
    if ([string]::IsNullOrWhiteSpace($Value)) {
        throw 'Release tag is empty'
    }
    if ($Value -notmatch '^v?[A-Za-z0-9._-]+$' -or $Value -match '\.\.' -or $Value.StartsWith('-')) {
        throw "Invalid release tag: $Value"
    }
}

$versionValue = ''
if (-not [string]::IsNullOrWhiteSpace($Version)) {
    $versionValue = $Version.Trim()
} elseif (-not [string]::IsNullOrWhiteSpace($env:SIFTRUN_VERSION)) {
    $versionValue = $env:SIFTRUN_VERSION.Trim()
}

$dryRunValue = $DryRun.IsPresent
if (-not $dryRunValue -and -not [string]::IsNullOrWhiteSpace($env:SIFTRUN_DRY_RUN)) {
    $dryRunValue = [bool]($env:SIFTRUN_DRY_RUN.Trim().ToLowerInvariant() -match '^(1|true|yes|on)$')
}

$noRulesValue = $NoRules.IsPresent
if (-not $noRulesValue -and -not [string]::IsNullOrWhiteSpace($env:SIFTRUN_NO_RULES)) {
    $noRulesValue = [bool]($env:SIFTRUN_NO_RULES.Trim().ToLowerInvariant() -match '^(1|true|yes|on)$')
}

$onlyValue = ''
if (-not [string]::IsNullOrWhiteSpace($Only)) {
    $onlyValue = $Only.Trim()
} elseif (-not [string]::IsNullOrWhiteSpace($env:SIFTRUN_ONLY)) {
    $onlyValue = $env:SIFTRUN_ONLY.Trim()
}

$auditorDirValue = ''
if (-not [string]::IsNullOrWhiteSpace($AuditorDir)) {
    $auditorDirValue = $AuditorDir.Trim()
} elseif (-not [string]::IsNullOrWhiteSpace($env:SIFTRUN_AUDITOR_DIR)) {
    $auditorDirValue = $env:SIFTRUN_AUDITOR_DIR.Trim()
}

$installDirValue = ''
if (-not [string]::IsNullOrWhiteSpace($InstallDir)) {
    $installDirValue = $InstallDir.Trim()
} elseif (-not [string]::IsNullOrWhiteSpace($env:SIFTRUN_INSTALL_DIR)) {
    $installDirValue = $env:SIFTRUN_INSTALL_DIR.Trim()
}

if (-not [string]::IsNullOrWhiteSpace($versionValue)) {
    Assert-SiftrunVersion $versionValue
}

if ([string]::IsNullOrWhiteSpace($versionValue)) {
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$repo/releases/latest" -Headers $headers -UseBasicParsing
    $versionValue = [string]$release.tag_name
    if ([string]::IsNullOrWhiteSpace($versionValue)) {
        throw 'Failed to resolve the latest release tag from GitHub API'
    }
    $versionValue = $versionValue.Trim()
}

Assert-SiftrunVersion $versionValue

if ([string]::IsNullOrWhiteSpace($installDirValue)) {
    if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        throw 'LOCALAPPDATA is not set; pass -InstallDir'
    }
    $installDirValue = Join-Path $env:LOCALAPPDATA 'siftrun'
}

$tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ('siftrun-install-' + [System.Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tempDir -Force | Out-Null
$tmpBin = Join-Path $tempDir $assetName
$tmpSums = Join-Path $tempDir 'SHA256SUMS.txt'

try {
    $baseUrl = "https://github.com/$repo/releases/download/$versionValue"
    Write-Host "Downloading siftrun $versionValue for windows-x86_64"
    Invoke-WebRequest -Uri "$baseUrl/$assetName" -Headers $headers -OutFile $tmpBin -UseBasicParsing
    Invoke-WebRequest -Uri "$baseUrl/SHA256SUMS.txt" -Headers $headers -OutFile $tmpSums -UseBasicParsing

    $expected = $null
    foreach ($line in (Get-Content -LiteralPath $tmpSums)) {
        $trimmed = $line.Trim()
        if ($trimmed.Length -eq 0) {
            continue
        }
        if ($trimmed -match '^([0-9a-fA-F]{64})\s+\*?(.+)$') {
            if ($Matches[2].Trim() -eq $assetName) {
                $expected = $Matches[1].ToLowerInvariant()
                break
            }
        }
    }
    if (-not $expected) {
        throw "Checksum entry for $assetName is missing from SHA256SUMS.txt"
    }
    $actual = (Get-FileHash -LiteralPath $tmpBin -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "SHA-256 mismatch for ${assetName}: expected $expected, got $actual"
    }
    Write-Host "Verified SHA-256 for $assetName"

    $installArgs = @('install')
    if ($dryRunValue) {
        $installArgs += '--dry-run'
    } else {
        $installArgs += '--no-copy'
    }
    $installArgs += @('--install-dir', $installDirValue)
    if (-not $noRulesValue) {
        $installArgs += '--with-rules'
    }
    if (-not [string]::IsNullOrWhiteSpace($onlyValue)) {
        $installArgs += @('--only', $onlyValue)
    }
    if (-not [string]::IsNullOrWhiteSpace($auditorDirValue)) {
        $installArgs += @('--auditor-kind', 'manusift', '--auditor-dir', $auditorDirValue)
    }

    if ($dryRunValue) {
        & $tmpBin @installArgs
        if ($LASTEXITCODE -ne 0) {
            throw "siftrun-mcp install --dry-run failed with exit code $LASTEXITCODE"
        }
        Write-Host "Dry run complete. No files were written to $installDirValue"
    } else {
        if (-not (Test-Path -LiteralPath $installDirValue)) {
            New-Item -ItemType Directory -Path $installDirValue -Force | Out-Null
        }
        $destExe = Join-Path $installDirValue 'siftrun-mcp.exe'
        Copy-Item -LiteralPath $tmpBin -Destination $destExe -Force
        & $destExe @installArgs
        if ($LASTEXITCODE -ne 0) {
            throw "siftrun-mcp install failed with exit code $LASTEXITCODE"
        }
        Write-Host "Installed siftrun-mcp to $destExe"
    }
} finally {
    if (Test-Path -LiteralPath $tempDir) {
        Remove-Item -LiteralPath $tempDir -Recurse -Force
    }
}
