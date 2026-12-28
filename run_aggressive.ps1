[CmdletBinding(DefaultParameterSetName='Aggressive')]
param(
    [Parameter(ParameterSetName='Check')][switch]$CheckOnly,
    [Parameter(ParameterSetName='Mac')][switch]$CompareMac,
    [Parameter(ParameterSetName='Reference')][switch]$ReferenceRuns
)

$runStamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$launch = @'
import os
import random
import runpy
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import numpy as np
import tensorflow as tf

seed = int(sys.argv[1])
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)
sys.argv = ['search.py', *sys.argv[2:]]
print('Seed', seed, *sys.argv, flush=True)
runpy.run_path('search.py', run_name='__main__')
'@

Push-Location -LiteralPath $PSScriptRoot
try {
    if ($CheckOnly) {
        $launch | python -u - 0 --prune-growth --prune-margin 0.02 --help
        if ($LASTEXITCODE -ne 0) { throw 'Launcher check failed.' }
        return
    }
    if ($CompareMac) {
        foreach ($seed in 0..3) {
            # Alternate order to balance warm-up effects between the two modes.
            $modes = if ($seed % 2) { 'on', 'off' } else { 'off', 'on' }
            foreach ($mode in $modes) {
                $flags = @('--prune-early', '--prune-margin', '0.03')
                if ($mode -eq 'on') { $flags += '--mac-prefilter' }
                $logPath = "$runStamp-seed-$seed-mac-$mode.log"
                $launch | python -u - $seed @flags 2>&1 | Tee-Object -FilePath $logPath
                if ($LASTEXITCODE -ne 0) { throw "Search failed. See $logPath." }
            }
        }
        return
    }
    if ($ReferenceRuns) {
        foreach ($seed in 0..3) {
            foreach ($mode in 'baseline', 'early', 'growth') {
                $flags = @()
                if ($mode -ne 'baseline') { $flags = @("--prune-$mode", '--prune-margin', '0.05') }
                $logPath = "$runStamp-seed-$seed-reference-$mode.log"
                $launch | python -u - $seed @flags 2>&1 | Tee-Object -FilePath $logPath
                if ($LASTEXITCODE -ne 0) { throw "Search failed. See $logPath." }
            }
        }
        return
    }
    foreach ($margin in '0.02', '0.03') {
        foreach ($seed in 0..3) {
            foreach ($mode in 'early', 'growth') {
                $logPath = "$runStamp-seed-$seed-$mode-margin-$margin.log"
                $launch | python -u - $seed "--prune-$mode" --prune-margin $margin 2>&1 |
                    Tee-Object -FilePath $logPath
                if ($LASTEXITCODE -ne 0) { throw "Search failed. See $logPath." }
            }
        }
    }
} finally {
    Pop-Location
}
