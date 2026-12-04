<#
.SYNOPSIS
    Run the RepoStory demo end to end.

.DESCRIPTION
    Indexes the repository, generates the post, writes the run report, then
    runs the evaluation harness.  The default run is deterministic (no model,
    no API key).  Use -WithLlm to add one Ollama polish call.

.EXAMPLE
    .\scripts\demo.ps1

.EXAMPLE
    .\scripts\demo.ps1 -WithLlm -Retrieval hybrid -AllowDownload
#>

[CmdletBinding()]
param(
    [ValidateSet("auto", "openai", "ollama", "template", "none")]
    [string]$Provider = "none",

    [ValidateSet("auto", "bm25", "dense", "hybrid")]
    [string]$Retrieval = "bm25",

    [string]$Angle = "technical",

    [switch]$WithLlm,

    [switch]$AllowDownload
)

$ErrorActionPreference = "Stop"

try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch {
    # Older consoles may not support UTF-8; the run still works.
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if ($WithLlm -and $Provider -eq "none") {
    $Provider = "auto"
}

$agentArgs = @(
    "agent.py",
    "--repo", ".",
    "--provider", $Provider,
    "--retrieval", $Retrieval,
    "--angle", $Angle
)
if ($AllowDownload) {
    $agentArgs += "--allow-download"
}

Write-Host ""
Write-Host "== 1/3  Generate the post ==" -ForegroundColor Cyan
Write-Host "python $($agentArgs -join ' ')" -ForegroundColor DarkGray
python @agentArgs
if ($LASTEXITCODE -ne 0) {
    throw "agent.py failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "== 2/3  Evaluate retrieval and reflection ==" -ForegroundColor Cyan
$evalArgs = @("evaluate.py", "--repo", ".", "--retrieval", $Retrieval)
if ($AllowDownload) {
    $evalArgs += "--allow-download"
}
if ($WithLlm) {
    $evalArgs += "--with-llm"
    $evalArgs += @("--provider", $Provider)
}
Write-Host "python $($evalArgs -join ' ')" -ForegroundColor DarkGray
python @evalArgs
if ($LASTEXITCODE -ne 0) {
    throw "evaluate.py failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "== 3/3  Done ==" -ForegroundColor Cyan
Write-Host "Post:       reports/linkedin_post.md"
Write-Host "Run report: reports/run_latest.md"
Write-Host "Evaluation: reports/evaluation.md"
Write-Host "Card:       reports/social_card.svg"
Write-Host ""
Write-Host "Open the run report to see the tool trace, the evidence ledger and the score delta." -ForegroundColor Green
