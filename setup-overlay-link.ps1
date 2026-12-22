# One-time setup on the lecturer's laptop when CampusCaption runs on another machine (e.g. the GPU server behind
# an SSH tunnel). Afterwards the console's "Desktop overlay" button opens the caption bar directly: it starts this
# computer's Python, which loads the caption bar from the server through the tunnel and runs it. No file is saved.
#
#   powershell -ExecutionPolicy Bypass -File setup-overlay-link.ps1            # set up (port 8080)
#   powershell -ExecutionPolicy Bypass -File setup-overlay-link.ps1 -Remove    # undo
#
# Only changes your own user's settings (HKCU), no administrator rights needed.
param([int]$Port = 8080, [switch]$Remove)

$key = "HKCU:\Software\Classes\campuscaption"
if ($Remove) {
    Remove-Item $key -Recurse -ErrorAction SilentlyContinue
    Write-Host "Removed. The Desktop overlay button no longer opens the caption bar on this computer."
    exit 0
}

# A real Python install, not a project's virtual environment (that may be moved or deleted).
$pythonw = $null
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) {
    $exe = & py -3 -c "import sys; print(sys.base_exec_prefix)" 2>$null
    if ($exe -and (Test-Path "$exe\pythonw.exe")) { $pythonw = "$exe\pythonw.exe" }
}
if (-not $pythonw) {
    $pythonw = Get-Command pythonw -All -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notmatch '\\(\.?venv|env)\\' } | Select-Object -First 1 -ExpandProperty Source
}
if (-not $pythonw) { Write-Error "Python was not found. Install it from python.org (tick 'tcl/tk'), then run this again."; exit 1 }

# Runs when the button is clicked. It only ever talks to this computer (the SSH tunnel), whatever link a page
# uses, and only runs what is really the CampusCaption caption bar.
$bootstrap = @"
import re, socket, sys, time, urllib.request
# The link names the lecture to show; anything else in it is ignored.
found = re.search("session=([0-9a-f-]{36})$", sys.argv[1] if len(sys.argv) > 1 else "")
query = "?session=" + found.group(1) if found else ""
lock = socket.socket()
try:
    lock.bind(("127.0.0.1", 47231))  # one caption bar at a time: a second click does nothing
except OSError:
    sys.exit()
src = None
for _ in range(20):
    try:
        src = urllib.request.urlopen("http://localhost:$Port/api/captions/overlay.py" + query, timeout=5).read()
        break
    except Exception:
        time.sleep(1)
if not src or not src.startswith(b'"""Native transparent, frameless desktop caption overlay'):
    sys.exit()
sys.argv = sys.argv[:1]
exec(compile(src, "CampusCaption caption bar", "exec"), {"__name__": "__main__"})
"@
$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($bootstrap))

New-Item -Path "$key\shell\open\command" -Force | Out-Null
Set-ItemProperty -Path $key -Name "(default)" -Value "URL:CampusCaption caption bar"
Set-ItemProperty -Path $key -Name "URL Protocol" -Value ""
Set-ItemProperty -Path "$key\shell\open\command" -Name "(default)" `
    -Value "`"$pythonw`" -c `"exec(__import__('base64').b64decode('$b64'))`" `"%1`""

Write-Host "Done. With the SSH tunnel open, click 'Desktop overlay' in the console."
Write-Host "The first time, the browser asks whether it may open Python: tick 'Always allow' and click Open."
