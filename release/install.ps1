# Per-user Windows PowerShell 5.1 / PowerShell 7 installer and lifecycle manager.
param(
    [switch]$Uninstall,
    [switch]$Status,
    [switch]$Clean,
    [switch]$NoModifyPath,
    [switch]$VerboseOutput,
    [string]$Prefix
)

& {
    $ErrorActionPreference = 'Stop'
    $PSNativeCommandUseErrorActionPreference = $false
    $ProgressPreference = 'SilentlyContinue'

    $tag = 'laptop-2026.12.1'
    $manifestSha = '110a06dfde7d98828826ee915e105a527a7df21f2553adbefd832e88bac6bd5c'
    $uvSha = 'edd61f7f5728a56cc62455386661860bdfc7bab65872f39b0c25bdcc1d8e1beb'
    $suiteCommands = @('chatty', 'text-fetch', 'litkit')

    if ($Prefix) {
        $root = [IO.Path]::GetFullPath($Prefix)
    } elseif ($env:CHATTY_SUITE_HOME) {
        $root = [IO.Path]::GetFullPath($env:CHATTY_SUITE_HOME)
    } else {
        $root = Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'ChattySuite'
    }
    $runtimes = Join-Path $root 'runtimes'
    $logFile = Join-Path $root 'install.log'
    $owned = '^' + [regex]::Escape("$runtimes\") + 'suite\.[0-9a-f]{12}\\commands$'

    function Format-Bytes([long]$Bytes) {
        if ($Bytes -ge 1GB) { return ('{0:N2} GB' -f ($Bytes / 1GB)) }
        if ($Bytes -ge 1MB) { return ('{0:N1} MB' -f ($Bytes / 1MB)) }
        return ('{0:N0} KB' -f [math]::Ceiling($Bytes / 1KB))
    }

    function Get-DirectorySize([string]$Path) {
        if (-not (Test-Path -LiteralPath $Path)) { return [long]0 }
        $sum = (Get-ChildItem -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue |
            Where-Object { -not $_.PSIsContainer } |
            Measure-Object -Property Length -Sum).Sum
        if ($null -eq $sum) { return [long]0 }
        return [long]$sum
    }

    $homeMarker = Join-Path $root '.chatty-suite-home'
    $pythonHome = Join-Path $root 'python'

    function Test-Link([string]$Path) {
        $item = Get-Item -Force -LiteralPath $Path -ErrorAction SilentlyContinue
        return ($null -ne $item -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)
    }

    function Get-ManagedRuntimes {
        if ((Test-Link $root) -or (Test-Link $runtimes)) { return }
        Get-ChildItem -LiteralPath $runtimes -Directory -Filter 'suite.*' -ErrorAction SilentlyContinue |
            Where-Object {
                $dir = $_.FullName
                $marker = Join-Path $dir 'manifest.sha256'
                -not (Test-Link $dir) -and (
                    (Test-Path -LiteralPath (Join-Path $dir '.chatty-suite-runtime') -PathType Leaf) -or
                    ((Test-Path -LiteralPath (Join-Path $dir 'pip-report.json') -PathType Leaf) -and
                     (Test-Path -LiteralPath (Join-Path $dir 'commands') -PathType Container) -and
                     (Test-Path -LiteralPath $marker -PathType Leaf) -and
                     (Get-Content -LiteralPath $marker -Raw).Trim() -match '^[0-9a-f]{64}$')
                )
            }
    }

    function Test-SuiteHome {
        if ((Test-Link $root) -or (Test-Link $runtimes)) { return $false }
        if ((Test-Path -LiteralPath $homeMarker -PathType Leaf) -and
            (Get-Content -LiteralPath $homeMarker -Raw) -eq 'Chatty Suite v1') { return $true }
        return (@(Get-ManagedRuntimes).Count -gt 0)
    }

    function Remove-EmptyDirectory([string]$Path) {
        if ((Test-Path -LiteralPath $Path -PathType Container) -and
            -not (Get-ChildItem -LiteralPath $Path -Force | Select-Object -First 1)) {
            [IO.Directory]::Delete($Path)
        }
    }

    function Get-ActiveRuntime($RegKey, $RawOpt) {
        $userPath = $RegKey.GetValue('Path', '', $RawOpt)
        $activeCmds = $userPath -split ';' | Where-Object { $_ -match $owned } | Select-Object -First 1
        if ($activeCmds) { return (Split-Path -Parent $activeCmds) }
        return $null
    }

    function Send-EnvironmentChange {
        try {
            $sig = '[DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern IntPtr SendMessageTimeoutW(IntPtr hWnd, uint Msg, UIntPtr wParam, string lParam, uint fuFlags, uint uTimeout, out UIntPtr lpdwResult);'
            $win32 = Add-Type -MemberDefinition $sig -Name 'ChattyEnvNotify' -Namespace 'ChattySuite' -PassThru -ErrorAction SilentlyContinue
            $res = [UIntPtr]::Zero
            $null = $win32::SendMessageTimeoutW([IntPtr]65535, 26, [UIntPtr]::Zero, 'Environment', 2, 2000, [ref]$res)
        } catch {
            # Best-effort broadcast; new terminals still read registry Environment.
        }
    }

    # --- Lifecycle: -Status ---
    if ($Status) {
        $registry = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $false)
        $raw = [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        try {
            $activeRt = if ($registry) { Get-ActiveRuntime $registry $raw } else { $null }
        } finally {
            if ($registry) { $registry.Close() }
        }
        if (-not $activeRt -or -not (Test-Path -LiteralPath $activeRt)) {
            Write-Host 'Status:    not installed'
            Write-Host "Home:      $root"
            return
        }
        $tagFile = Join-Path $activeRt 'suite-tag'
        $installedTag = if (Test-Path -LiteralPath $tagFile) { (Get-Content -LiteralPath $tagFile -Raw).Trim() } else { 'unknown' }
        $allRts = @(Get-ManagedRuntimes)
        $inactiveCount = @($allRts | Where-Object { $_.FullName -ne $activeRt }).Count
        Write-Host 'Status:    installed'
        Write-Host "Suite tag: $installedTag"
        Write-Host "Home:      $root"
        Write-Host "Active:    $activeRt"
        Write-Host "Python:    $(Join-Path $root 'python')"
        foreach ($name in $suiteCommands) {
            $exe = Join-Path $activeRt "commands\$name.exe"
            $ver = if (Test-Path -LiteralPath $exe) { (& $exe --version 2>$null) } else { 'unavailable' }
            Write-Host ("  - {0,-10} {1}" -f $name, $ver)
        }
        Write-Host "Runtimes:  $($allRts.Count) total ($inactiveCount inactive)"
        Write-Host "Disk use:  $(Format-Bytes (Get-DirectorySize $root))"
        if (Test-Path -LiteralPath $logFile) {
            Write-Host "Log file:  $logFile"
        }
        return
    }

    # --- Lifecycle: -Clean ---
    if ($Clean) {
        if (-not (Test-SuiteHome)) {
            Write-Host "Nothing to clean at $root."
            return
        }
        $registry = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment', $false)
        $raw = [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        try {
            $activeRt = if ($registry) { Get-ActiveRuntime $registry $raw } else { $null }
        } finally {
            if ($registry) { $registry.Close() }
        }
        $removed = 0
        [long]$reclaimed = 0
        foreach ($dir in @(Get-ManagedRuntimes)) {
            if ($activeRt -and $dir.FullName -eq $activeRt) { continue }
            $reclaimed += Get-DirectorySize $dir.FullName
            Remove-Item -LiteralPath $dir.FullName -Recurse -Force
            $removed++
        }
        if ($removed -eq 0) {
            Write-Host 'No inactive runtimes to remove.'
        } else {
            Write-Host "Removed $removed inactive runtime(s), reclaimed $(Format-Bytes $reclaimed)."
        }
        return
    }

    # --- Lifecycle: -Uninstall ---
    if ($Uninstall) {
        if (-not (Test-SuiteHome)) { Write-Host "No suite files to uninstall at $root."; return }
        $registry = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
        $raw = [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
        $pathCleaned = $false
        try {
            $userPath = $registry.GetValue('Path', $null, $raw)
            if ($null -ne $userPath) {
                $kind = $registry.GetValueKind('Path')
                $entries = @($userPath -split ';' | Where-Object { $_ })
                $kept = @($entries | Where-Object { $_ -notmatch $owned })
                if ($kept.Count -ne $entries.Count) {
                    $registry.SetValue('Path', ($kept -join ';'), $kind)
                    $pathCleaned = $true
                }
            }
        } finally {
            $registry.Close()
        }
        foreach ($dir in @(Get-ManagedRuntimes)) {
            Remove-Item -LiteralPath $dir.FullName -Recurse -Force
        }
        if (-not (Test-Link $pythonHome) -and (Test-Path -LiteralPath $pythonHome)) {
            if (Test-Path -LiteralPath (Join-Path $pythonHome '.chatty-suite-python') -PathType Leaf) {
                Remove-Item -LiteralPath $pythonHome -Recurse -Force
            } else {
                # Older releases installed verified uv interpreters without an ownership marker.
                foreach ($py in @(Get-ChildItem -LiteralPath $pythonHome -Directory -Filter 'cpython-*-windows-x86_64-none')) {
                    if (-not (Test-Link $py.FullName) -and (Test-Path -LiteralPath (Join-Path $py.FullName 'python.exe'))) {
                        Remove-Item -LiteralPath $py.FullName -Recurse -Force
                    }
                }
                Remove-EmptyDirectory $pythonHome
            }
        }
        if ((Test-Path -LiteralPath $logFile -PathType Leaf) -and
            (Get-Content -LiteralPath $logFile -TotalCount 1) -like '=== Chatty Suite laptop-*') {
            Remove-Item -LiteralPath $logFile
        }
        if ((Test-Path -LiteralPath $homeMarker -PathType Leaf) -and
            (Get-Content -LiteralPath $homeMarker -Raw) -eq 'Chatty Suite v1') {
            Remove-Item -LiteralPath $homeMarker
        }
        Remove-EmptyDirectory $runtimes
        Remove-EmptyDirectory $root
        if ($pathCleaned) { Send-EnvironmentChange }
        Write-Host "Uninstalled Chatty Suite from $root."
        Write-Host 'Preserved user configuration (%USERPROFILE%\.config\chatty) and user workspaces (%USERPROFILE%\Chatty\workspace).'
        return
    }

    # --- Action: Install / Upgrade ---
    Write-Host "[1/5] Checking environment and fetching release manifest ($tag)..."

    if ([Environment]::OSVersion.Platform -ne 'Win32NT' -or
        [System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64' -or
        -not [Environment]::Is64BitProcess) {
        throw 'The laptop suite requires a 64-bit PowerShell on Windows x64.'
    }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid().ToString('N'))
    foreach ($reserved in @($root, $runtimes, $pythonHome, $logFile, $homeMarker)) {
        if (Test-Link $reserved) { throw "Cannot install through a reparse point: $reserved" }
    }
    if (-not (Test-SuiteHome)) {
        foreach ($reserved in @($pythonHome, $logFile, $homeMarker)) {
            if (Test-Path -LiteralPath $reserved) { throw "Existing unrelated install path: $reserved" }
        }
    }
    $null = [IO.Directory]::CreateDirectory($runtimes)
    if (-not (Test-Path -LiteralPath $pythonHome)) {
        $null = [IO.Directory]::CreateDirectory($pythonHome)
        [IO.File]::WriteAllText((Join-Path $pythonHome '.chatty-suite-python'), '')
    }
    [IO.File]::WriteAllText($homeMarker, 'Chatty Suite v1')
    $null = [IO.Directory]::CreateDirectory($tmp)
    [IO.File]::WriteAllText($logFile, "=== Chatty Suite $tag install ===`r`n")
    $candidate = $null
    $installSucceeded = $false

    function Write-Log([string]$Line) {
        Add-Content -LiteralPath $logFile -Value $Line
        if ($VerboseOutput) { Write-Host $Line }
    }

    function Get-CheckedFile($Url, $File, $Hash) {
        Write-Log "Downloading $Url"
        try {
            Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $File
        } catch {
            Write-Error "Failed to download $Url. On corporate/institutional networks, check proxy/TLS settings (HTTPS_PROXY)." -ErrorAction Continue
            throw
        }
        if ((Get-FileHash -Algorithm SHA256 -LiteralPath $File).Hash -ne $Hash) {
            throw "SHA-256 mismatch for $Url"
        }
    }

    function Invoke-Checked($Exe, [string[]]$Arguments) {
        Write-Log "Running: $Exe $($Arguments -join ' ')"
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            if ($VerboseOutput) {
                & $Exe @Arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $logFile -Append | Out-Host
            } else {
                & $Exe @Arguments 2>&1 | ForEach-Object { "$_" } | Out-File -LiteralPath $logFile -Append -Encoding utf8
            }
            $exitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($exitCode -ne 0) { throw "$Exe failed (exit $exitCode)." }
    }

    function Test-Runtime($Runtime) {
        $py = Join-Path $Runtime 'Scripts\python.exe'
        $runtimeDll = Join-Path $Runtime 'Library\bin\msvcp140.dll'
        if (-not (Test-Path -LiteralPath $py) -or -not (Test-Path -LiteralPath $runtimeDll)) { return $false }
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            & $py -I -m pip --isolated check 2>&1 | ForEach-Object { "$_" } | Out-File -LiteralPath $logFile -Append -Encoding utf8
            if ($LASTEXITCODE -ne 0) { return $false }
            & $py -I -c 'from torch import tensor; from faiss import IndexFlatIP; import litkit.cli' 2>&1 | ForEach-Object { "$_" } | Out-File -LiteralPath $logFile -Append -Encoding utf8
            if ($LASTEXITCODE -ne 0) { return $false }
        } finally {
            $ErrorActionPreference = $prevEap
        }
        foreach ($name in $suiteCommands) {
            $exe = Join-Path $Runtime "commands\$name.exe"
            if (-not (Test-Path -LiteralPath $exe)) { return $false }
            $version = & $exe --version
            if ($LASTEXITCODE -ne 0 -or ($version -split '\s+')[-1] -ne $manifest.projects.$name.version) {
                return $false
            }
        }
        return $true
    }

    function Test-DiskSpace([string]$TargetPath) {
        try {
            $driveRoot = [IO.Path]::GetPathRoot($TargetPath)
            $drive = New-Object IO.DriveInfo($driveRoot)
            $minBytes = [long]3GB
            if ($drive.AvailableFreeSpace -lt $minBytes) {
                throw "Insufficient free disk space on $driveRoot ($(Format-Bytes $drive.AvailableFreeSpace) available; at least 3.00 GB required)."
            }
        } catch [System.ArgumentException] {
            # Ignore non-standard drive roots.
        }
    }

    $registry = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
    $raw = [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames
    $pythonDir = $env:UV_PYTHON_INSTALL_DIR
    try {
        $manifestFile = Join-Path $tmp 'manifest.json'
        Get-CheckedFile "https://github.com/lanl/chatty/releases/download/$tag/manifest.json" $manifestFile $manifestSha
        $manifest = Get-Content -Raw -LiteralPath $manifestFile | ConvertFrom-Json
        if ($manifest.tag -ne $tag) { throw "Expected suite $tag." }
        $lock = $manifest.platforms.'windows-x64'.requirements
        $requirements = Join-Path $tmp 'requirements.txt'
        Get-CheckedFile $lock.url $requirements $lock.sha256

        $prevRuntime = Get-ActiveRuntime $registry $raw
        $reusedRuntime = $false
        $activeRuntime = $prevRuntime
        if ($prevRuntime) {
            $marker = Join-Path $prevRuntime 'manifest.sha256'
            if ((Test-Path -LiteralPath $marker) -and
                ((Get-Content -LiteralPath $marker -Raw).Trim() -eq $manifestSha) -and (Test-Runtime $prevRuntime)) {
                $reusedRuntime = $true
                Write-Host "[2/5] Private Python ($($manifest.python)) is already set up."
                Write-Host '[3/5] Verified suite packages are already installed.'
                Write-Host '[4/5] Verifying commands and runtime housekeeping...'
                $tagFile = Join-Path $prevRuntime 'suite-tag'
                if (-not (Test-Path -LiteralPath $tagFile)) {
                    [IO.File]::WriteAllText($tagFile, $tag)
                }
            }
        }

        if (-not $reusedRuntime) {
            Test-DiskSpace $root
            Write-Host "[2/5] Setting up private Python ($($manifest.python))..."
            $archive = Join-Path $tmp 'uv.zip'
            Get-CheckedFile 'https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-pc-windows-msvc.zip' $archive $uvSha
            Expand-Archive -LiteralPath $archive -DestinationPath $tmp
            $candidate = Join-Path $runtimes ('suite.' + [Guid]::NewGuid().ToString('N').Substring(0, 12))
            $env:UV_PYTHON_INSTALL_DIR = Join-Path $root 'python'
            Invoke-Checked (Join-Path $tmp 'uv.exe') @('venv', '--no-config', '--no-project', '--managed-python', '--python', $manifest.python, $candidate)
            [IO.File]::WriteAllText((Join-Path $candidate '.chatty-suite-runtime'), '')
            $py = Join-Path $candidate 'Scripts\python.exe'
            Invoke-Checked $py @('-I', '-m', 'ensurepip')

            Write-Host '[3/5] Installing verified suite packages (chatty, text-fetch, litkit)...'
            Invoke-Checked $py @('-I', '-m', 'pip', '--isolated', '--disable-pip-version-check', 'install', '--no-index', '--only-binary=:all:', '--require-hashes', '--report', (Join-Path $candidate 'pip-report.json'), '-r', $requirements)

            Write-Host '[4/5] Verifying runtime health and activating commands...'
            # The locked scikit-learn wheel includes the C++ runtime used by Torch.
            # Torch searches this venv directory even on systems without the redistributable.
            $dllDir = Join-Path $candidate 'Library\bin'
            $null = [IO.Directory]::CreateDirectory($dllDir)
            Copy-Item -LiteralPath (Join-Path $candidate 'Lib\site-packages\sklearn\.libs\msvcp140.dll') -Destination $dllDir
            $commands = Join-Path $candidate 'commands'
            $null = [IO.Directory]::CreateDirectory($commands)
            foreach ($name in $suiteCommands) {
                # pip's native launchers embed the absolute path to this venv's Python.
                Copy-Item -LiteralPath (Join-Path $candidate "Scripts\$name.exe") -Destination $commands
            }
            if (-not (Test-Runtime $candidate)) { throw 'The new suite failed its runtime checks.' }
            [IO.File]::WriteAllText((Join-Path $candidate 'manifest.sha256'), $manifestSha)
            [IO.File]::WriteAllText((Join-Path $candidate 'suite-tag'), $tag)

            if (-not $NoModifyPath) {
                # Re-read the user's PATH after the download. Keep unrelated entries and their type.
                $userPath = $registry.GetValue('Path', $null, $raw)
                $kind = [Microsoft.Win32.RegistryValueKind]::ExpandString
                if ($null -ne $userPath) { $kind = $registry.GetValueKind('Path') }
                $others = @($userPath -split ';' | Where-Object { $_ -and $_ -notmatch $owned })
                $registry.SetValue('Path', (@($commands) + $others -join ';'), $kind)
                # Tell Explorer to pass the new user environment to newly launched terminals.
                $notify = "import ctypes; ctypes.windll.user32.SendMessageTimeoutW(65535, 26, 0, 'Environment', 2, 2000, None)"
                Invoke-Checked $py @('-I', '-c', $notify)
            }
            $activeRuntime = $candidate
            $candidate = $null
        }

        # Auto-prune stale runtimes: retain active + at most 1 previous runtime.
        $prunedCount = 0
        $keepPrev = $null
        if ($prevRuntime -and $prevRuntime -ne $activeRuntime -and (Test-Path -LiteralPath $prevRuntime)) {
            $keepPrev = $prevRuntime
        } else {
            $other = Get-ManagedRuntimes |
                Where-Object { $_.FullName -ne $activeRuntime } |
                Sort-Object LastWriteTime -Descending |
                Select-Object -First 1
            if ($other) { $keepPrev = $other.FullName }
        }
        foreach ($dir in @(Get-ManagedRuntimes)) {
            if ($dir.FullName -ne $activeRuntime -and $dir.FullName -ne $keepPrev) {
                try {
                    Remove-Item -LiteralPath $dir.FullName -Recurse -Force
                    $prunedCount++
                } catch {
                    Write-Log "Could not prune in-use runtime $($dir.FullName): $_"
                }
            }
        }

        Write-Host '[5/5] Finalizing installation summary...'
        $versions = @()
        foreach ($name in $suiteCommands) {
            $exe = Join-Path $activeRuntime "commands\$name.exe"
            $versions += (& $exe --version)
        }
        $installSucceeded = $true

        Write-Host ''
        if ($reusedRuntime) {
            Write-Host "Using installed $tag."
        } else {
            Write-Host "Installed $tag."
        }
        Write-Host "  Versions:  $($versions -join ' | ')"
        Write-Host "  Commands:  $(Join-Path $activeRuntime 'commands')"
        Write-Host "  Runtime:   $root"
        Write-Host "  Log:       $logFile"
        if ($prunedCount -gt 0) {
            Write-Host "  Pruned:    Removed $prunedCount older runtime(s)"
        }
        if ($NoModifyPath) {
            Write-Host '  User PATH: Not modified (-NoModifyPath)'
        }
        Write-Host ''
        Write-Host 'Close Windows Terminal, reopen it, and run: chatty --version'
    } catch {
        if (-not $installSucceeded -and -not $VerboseOutput -and (Test-Path -LiteralPath $logFile)) {
            Write-Host "--- Last 30 lines of install log ($logFile) ---"
            Get-Content -LiteralPath $logFile -Tail 30 | Out-Host
            Write-Host "--- Full install log: $logFile ---"
        }
        throw
    } finally {
        $registry.Close()
        $env:UV_PYTHON_INSTALL_DIR = $pythonDir
        if ($candidate -and (Test-Path -LiteralPath $candidate)) { Remove-Item -LiteralPath $candidate -Recurse -Force }
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force }
    }
}
