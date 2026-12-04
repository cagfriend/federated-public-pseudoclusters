param(
    [switch]$Resume,
    [int]$Jobs = 4,
    [int]$RotationPeriod = 10,
    [int]$GlobalPeriod = 5,
    [double]$AnchorWeight = 0.25,
    [double]$CoverageThreshold = 0.25,
    [string]$Seeds = '1501,1502,1503,1504',
    [string]$Partitions = 'iid,dirichlet_0.1',
    [string]$Methods = 'anchored_stateless,consensus_anchor_knn,consensus_anchor_adaptive_v2',
    [string]$Output = (Join-Path $PSScriptRoot 'outputs/mnist_adaptive_consensus_v2/results_new_300'),
    [string]$DataDir = $env:MNIST_DATA_ROOT,
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

if (-not $DataDir) {
    throw 'Set -DataDir or $env:MNIST_DATA_ROOT to the parent directory that contains MNIST/raw.'
}
if (-not (Test-Path (Join-Path $DataDir 'MNIST/raw'))) {
    throw "MNIST/raw not found under DataDir: $DataDir"
}

$Arguments = @(
    '-B', '-m', 'experiments.public_consensus_kmeans.consensus_study',
    '--rounds', '300',
    '--jobs', "$Jobs",
    '--rotation-period', "$RotationPeriod",
    '--global-period', "$GlobalPeriod",
    '--anchor-weight', "$AnchorWeight",
    '--coverage-threshold', "$CoverageThreshold",
    '--seeds', $Seeds,
    '--partitions', $Partitions,
    '--methods', $Methods,
    '--data-dir', $DataDir,
    '--output', $Output
)
if ($Resume) { $Arguments += '--resume' }

& $Python @Arguments
exit $LASTEXITCODE
