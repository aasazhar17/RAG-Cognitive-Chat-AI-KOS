$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
$streamlit = Join-Path $root ".venv\Scripts\streamlit.exe"

if (-not (Test-Path $python)) {
    throw "Python virtual environment not found at $python"
}

if (-not (Test-Path $streamlit)) {
    throw "Streamlit executable not found at $streamlit"
}

function Test-PortOpen {
    param([int]$Port)

    try {
        $client = [System.Net.Sockets.TcpClient]::new()
        $client.Connect("127.0.0.1", $Port)
        $client.Close()
        return $true
    } catch {
        return $false
    }
}

if (Test-PortOpen -Port 8000) {
    Write-Host "Backend already running at http://localhost:8000"
} else {
    Write-Host "Starting backend..."
    Start-Process -FilePath $python -ArgumentList @("-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000") -WorkingDirectory $root -WindowStyle Hidden
}

if (Test-PortOpen -Port 8501) {
    Write-Host "Frontend already running at http://localhost:8501"
} else {
    Write-Host "Starting frontend..."
    Start-Process -FilePath $streamlit -ArgumentList @("run", "frontend/app.py", "--server.port", "8501", "--server.address", "0.0.0.0") -WorkingDirectory $root -WindowStyle Hidden
}

Start-Sleep -Seconds 3

Write-Host ""
Write-Host "Open the app here:"
Write-Host "- Backend: http://localhost:8000"
Write-Host "- Frontend: http://localhost:8501"
Write-Host ""
Write-Host "If you want to stop the processes later, close the terminal windows or run:"
Write-Host "Stop-Process -Name python,streamlit"
