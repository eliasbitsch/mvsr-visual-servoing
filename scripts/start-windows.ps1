# Windows side of start.bat: makes sure WSL2 with Ubuntu 24.04 is there, keeps the WSL VM alive
# while the containers run (WSL stops it when no WSL process is left), and runs ./start.sh inside.
#   start.bat [demo|eval|stop]        WSL distribution: $env:VS_WSL_DISTRO, else Ubuntu-24.04
param([string]$Mode = "demo", [switch]$NoPause)  # -NoPause: no "press Enter" (scripted runs)
$ErrorActionPreference = "Stop"
$env:WSL_UTF8 = "1"  # wsl.exe -l prints UTF-16 otherwise
# The overrides of start.sh (README) set in Windows reach WSL too
$env:WSLENV = "VS_GPU_MODE/u:VS_DETECTOR/u:VS_TRACKER/u:VS_VLM_URL/u:VS_VLM_MODEL/u:VS_NO_BROWSER/u"
$distro = if ($env:VS_WSL_DISTRO) { $env:VS_WSL_DISTRO } else { "Ubuntu-24.04" }

function Stop-WithMessage([string]$Text) {
    Write-Host "`n$Text" -ForegroundColor Yellow
    if (-not $NoPause) { Read-Host "Press Enter to close" | Out-Null }
    exit 1
}

# 1. WSL itself (Windows 10 2004+ / Windows 11)
& wsl.exe --status *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "WSL is not installed: installing WSL2 with $distro (administrator prompt follows) ..."
    Start-Process wsl.exe -ArgumentList "--install", "-d", $distro -Verb RunAs -Wait
    Stop-WithMessage "WSL was installed. Restart Windows, open Ubuntu once to create a user, then run start.bat again."
}

# 2. The Ubuntu distribution
$have = (& wsl.exe -l -q) -replace "`0", "" | ForEach-Object { $_.Trim() } | Where-Object { $_ }
if ($have -notcontains $distro) {
    Write-Host "Installing $distro in WSL (asks for a new Linux user name and password) ..."
    & wsl.exe --install -d $distro
    if ($LASTEXITCODE -ne 0) { Stop-WithMessage "Installing $distro failed (see above)." }
}

# 3. Keep the WSL VM running while the containers work
$keep = Get-CimInstance Win32_Process -Filter "Name='wsl.exe'" |
    Where-Object { $_.CommandLine -match 'sleep infinity' -and $_.CommandLine -match [regex]::Escape($distro) }
if (-not $keep -and $Mode -ne "stop") {
    Start-Process wsl.exe -ArgumentList "-d", $distro, "--", "sleep", "infinity" -WindowStyle Hidden
}

# 4. start.sh inside WSL, in this repository
$repo = (& wsl.exe -d $distro -- wslpath -a ($PSScriptRoot -replace '\\', '/')).Trim() -replace '/scripts$', ''
# 2>&1 inside WSL: PowerShell 5.1 turns stderr lines of native programs (docker compose progress)
# into errors when the output is redirected, which would stop this script
& wsl.exe -d $distro -- bash -lc "cd '$repo' && bash ./start.sh $Mode 2>&1"
$code = $LASTEXITCODE
if ($Mode -eq "stop") {
    Get-CimInstance Win32_Process -Filter "Name='wsl.exe'" |
        Where-Object { $_.CommandLine -match 'sleep infinity' -and $_.CommandLine -match [regex]::Escape($distro) } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
}
if ($code -ne 0) { Stop-WithMessage "start.sh stopped with an error (see above)." }
if (-not $NoPause) { Read-Host "`nPress Enter to close (the containers keep running until 'start.bat stop')" | Out-Null }
